#!/usr/bin/env python3
"""
Solana聪明钱跟单系统
基于gRPC实时监控聪明钱地址的交易，并自动执行跟单操作
"""

import asyncio
import json
import logging
import base58
import base64
import time
from typing import Dict, List, Optional, Set, Tuple, Callable
from dataclasses import dataclass, asdict
from datetime import datetime
import sys
import os

# Solana相关导入
from solana.rpc.async_api import AsyncClient
from solana.rpc.types import TxOpts
from solana.rpc.commitment import Commitment
from solders.transaction import Transaction
from solders.keypair import Keypair
from solders.pubkey import Pubkey as PublicKey
from solders.signature import Signature
from solders.hash import Hash
import aiohttp

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 设置日志
logger = logging.getLogger(__name__)


@dataclass
class TrailingConfig:
    """跟单配置"""

    # 聪明钱地址列表
    smart_money_addresses: List[str]

    # 自己的钱包配置
    wallet_private_key: str  # Base58编码的私钥

    # 交易配置
    fixed_trade_amount_sol: float = 0.001  # 固定交易金额（SOL）
    max_slippage: float = 0.05  # 最大滑点 5%

    # 风险控制
    max_positions: int = 10  # 最大持仓数量
    min_token_balance: float = 0.001  # 最小代币余额（用于判断是否有仓位）

    # 时间过滤配置
    max_transaction_age_seconds: int = 300  # 最大交易年龄（秒），默认5分钟

    # 网络配置
    rpc_url: str = "https://api.mainnet-beta.solana.com"
    jupiter_api_url: str = "https://quote-api.jup.ag/v6"
    grpc_endpoint: str = "https://grpc.chainbuff.com"

    # 监控的DEX程序ID列表
    monitored_programs: list = None

    def __post_init__(self):
        if self.monitored_programs is None:
            self.monitored_programs = [
                {
                    "name": "Pump.fun",
                    "program_id": "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P",
                    "description": "Meme代币启动平台",
                    "type": "launch_platform",
                },
                {
                    "name": "Raydium",
                    "program_id": "675kPX9MHTjS2zt1qfr1NYHuzeLXfQM9H24wFSUt1Mp8",
                    "description": "基于Serum的AMM",
                    "type": "amm",
                },
                {
                    "name": "Jupiter Aggregator",
                    "program_id": "JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4",
                    "description": "最大的交易聚合器",
                    "type": "aggregator",
                },
                {
                    "name": "Jupiter V6",
                    "program_id": "JUP6i4ozu5ydDCnLiMogSckDPpbtr7BJ4FtzYWkb5Rk",
                    "description": "Jupiter V6版本",
                    "type": "aggregator",
                },
                {
                    "name": "Orca",
                    "program_id": "9W959DqEETiGZocYWCQPaJ6sBmUzgfxXfqGeTEdp3aQP",
                    "description": "用户友好的AMM",
                    "type": "amm",
                },
                {
                    "name": "Orca Whirlpools",
                    "program_id": "whirLbMiicVdio4qvUfM5KAg6Ct8VwpYzGff3uctyCc",
                    "description": "Orca集中流动性",
                    "type": "concentrated_liquidity",
                },
                {
                    "name": "Serum DEX",
                    "program_id": "9xQeWvG816bUx9EPjHmaT23yvVM2ZWbrrpZb9PusVFin",
                    "description": "订单簿DEX",
                    "type": "orderbook",
                },
                {
                    "name": "Meteora",
                    "program_id": "LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo",
                    "description": "动态AMM",
                    "type": "dynamic_amm",
                },
                {
                    "name": "Lifinity",
                    "program_id": "EewxydAPCCVuNEyrVN68PuSYdQ7wKn27V9Gjeoi8dy3S",
                    "description": "主动做市商",
                    "type": "proactive_amm",
                },
                {
                    "name": "Phoenix",
                    "program_id": "PhoeNiXZ8ByJGLkxNfZRnkUfjvmuYqLR89jjFHGqdXY",
                    "description": "高性能订单簿",
                    "type": "orderbook",
                },
                {
                    "name": "Saber",
                    "program_id": "SSwpkEEWHvPkLbdF6TLVp5wKBJr3iDJT8dq3qFPCYvv",
                    "description": "稳定币交换",
                    "type": "stable_swap",
                },
            ]

    # 其他配置
    commitment: str = "confirmed"
    enable_trading: bool = False  # 是否启用实际交易（False为仅监控）


@dataclass
class TokenPosition:
    """代币仓位信息"""

    mint: str
    balance: float
    decimals: int
    last_updated: datetime


@dataclass
class TradeSignal:
    """交易信号"""

    smart_money_address: str
    token_mint: str
    token_name: str
    action: str  # "buy" 或 "sell"
    amount_sol: float
    token_amount: float
    tx_hash: str
    timestamp: datetime


class SolanaTransactionMonitor:
    """Solana交易监控器"""

    def __init__(self, rpc_url: str = "https://api.mainnet-beta.solana.com"):
        self.rpc_url = rpc_url
        self.session = None
        self.monitoring = False
        self.callbacks: List[Callable] = []

    async def __aenter__(self):
        """异步上下文管理器入口"""
        connector = aiohttp.TCPConnector()
        timeout = aiohttp.ClientTimeout(total=30)

        if hasattr(config, "proxy_url") and config.proxy_url:
            self.session = aiohttp.ClientSession(
                connector=connector, timeout=timeout, trust_env=True
            )
            logger.info(f"使用代理: {config.proxy_url}")
        else:
            self.session = aiohttp.ClientSession(connector=connector, timeout=timeout)
            logger.info("未使用代理")

        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器出口"""
        self.monitoring = False
        if self.session:
            await self.session.close()

    def add_callback(self, callback: Callable):
        """添加交易回调函数"""
        self.callbacks.append(callback)

    async def _get_latest_signatures(self, address: str, limit: int = 10) -> List[str]:
        """获取地址的最新交易签名"""
        try:

            payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "getSignaturesForAddress",
                "params": [address, {"limit": limit}],
            }

            proxy = getattr(config, "proxy_url", None)
            async with self.session.post(
                self.rpc_url, json=payload, proxy=proxy
            ) as response:
                if response.status == 429:
                    logger.warning(f"API限制，等待重试...")
                    await asyncio.sleep(5)  # 等待5秒后重试
                    return []
                elif response.status != 200:
                    logger.error(f"获取交易签名失败: {response.status}")
                    return []

                data = await response.json()
                if "result" not in data:
                    return []

                return [sig["signature"] for sig in data["result"]]

        except Exception as e:
            logger.error(f"获取交易签名失败: {e}")
            return []

    async def _get_transaction(self, signature: str) -> Optional[Dict]:
        """获取交易详情"""
        try:

            await asyncio.sleep(2)

            payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "getTransaction",
                "params": [
                    signature,
                    {"encoding": "jsonParsed", "maxSupportedTransactionVersion": 0},
                ],
            }

            proxy = getattr(config, "proxy_url", None)
            async with self.session.post(
                self.rpc_url, json=payload, proxy=proxy
            ) as response:
                if response.status == 429:
                    logger.warning(f"获取交易详情API限制，等待重试...")
                    await asyncio.sleep(3)  # 等待3秒后重试
                    return None
                elif response.status != 200:
                    logger.error(f"获取交易详情失败: {response.status}")
                    return None

                data = await response.json()
                if "result" not in data or not data["result"]:
                    return None

                return data["result"]

        except Exception as e:
            logger.error(f"获取交易详情失败: {e}")
            return None

    async def _process_transaction(self, tx_data: Dict, address: str):
        """处理交易数据"""
        try:
            # 构建交易数据格式，与原始教程保持一致
            signatures = tx_data.get("transaction", {}).get("signatures", [])
            if signatures:
                signature = signatures[0]
                if isinstance(signature, str):
                    signature_bytes = base58.b58decode(signature)
                else:
                    signature_bytes = signature
            else:
                signature_bytes = b""

            formatted_data = {
                "transaction": {
                    "slot": tx_data.get("slot", 0),
                    "transaction": {
                        "signature": signature_bytes,
                        "transaction": tx_data.get("transaction", {}),
                        "meta": tx_data.get("meta", {}),
                    },
                }
            }

            # 调用所有回调函数
            for callback in self.callbacks:
                try:
                    await callback(formatted_data)
                except Exception as e:
                    logger.error(f"回调函数执行失败: {e}")

        except Exception as e:
            logger.error(f"处理交易数据失败: {e}")

    async def monitor_address(self, address: str, check_interval: float = 2.0):
        """监控指定地址的交易"""
        logger.info(f"开始监控地址: {address}")
        last_signatures = set()

        while self.monitoring:
            try:
                # 获取最新交易签名
                signatures = await self._get_latest_signatures(address, limit=5)

                # 检查新交易
                has_new_transaction = False
                for signature in signatures:
                    if signature not in last_signatures:
                        logger.info(f"发现新交易: {signature}")
                        has_new_transaction = True

                        # 获取交易详情
                        tx_data = await self._get_transaction(signature)
                        if tx_data:
                            await self._process_transaction(tx_data, address)

                        last_signatures.add(signature)
                if not has_new_transaction:
                    logger.info(f"没有发现新交易")

                # 保持最新的签名列表
                if len(last_signatures) > 20:
                    last_signatures = set(list(last_signatures)[-10:])

                # 等待下次检查
                await asyncio.sleep(check_interval)

            except Exception as e:
                logger.error(f"监控地址失败: {e}")
                await asyncio.sleep(check_interval)

    async def start_monitoring(
        self, addresses: List[str], check_interval: float = 10.0
    ):
        """开始监控多个地址"""
        self.monitoring = True
        logger.info(f"开始监控 {len(addresses)} 个地址")

        # 为每个地址创建监控任务
        tasks = []
        for address in addresses:
            task = asyncio.create_task(self.monitor_address(address, check_interval))
            tasks.append(task)

        try:
            # 等待所有监控任务
            await asyncio.gather(*tasks)
        except KeyboardInterrupt:
            logger.info("收到停止信号")
        finally:
            self.monitoring = False
            # 取消所有任务
            for task in tasks:
                task.cancel()


class SmartMoneyTrailer:
    """聪明钱跟单器"""

    def __init__(self, config: TrailingConfig):
        self.config = config
        self.solana_client = None
        self.wallet_keypair = None
        self.positions: Dict[str, TokenPosition] = {}
        self.session = None

        # 初始化钱包
        self._init_wallet()

        # 显示监控的程序列表
        self._display_monitored_programs()

    def _init_wallet(self):
        """初始化钱包"""
        try:
            # 使用solders的Keypair.from_base58_string方法
            self.wallet_keypair = Keypair.from_base58_string(
                self.config.wallet_private_key
            )
            logger.info(f"钱包地址: {self.wallet_keypair.pubkey()}")
        except Exception as e:
            logger.error(f"初始化钱包失败: {e}")
            raise

    def _display_monitored_programs(self):
        """显示监控的程序列表"""
        logger.info("=" * 80)
        logger.info("🏛️  监控的DEX程序列表:")
        logger.info("=" * 80)

        # 按类型分组显示
        program_types = {}
        for program in self.config.monitored_programs:
            prog_type = program["type"]
            if prog_type not in program_types:
                program_types[prog_type] = []
            program_types[prog_type].append(program)

        type_emojis = {
            "aggregator": "🔄",
            "amm": "💱",
            "launch_platform": "🚀",
            "concentrated_liquidity": "💧",
            "orderbook": "📊",
            "dynamic_amm": "⚡",
            "proactive_amm": "🤖",
            "stable_swap": "💰",
        }

        for prog_type, programs in program_types.items():
            emoji = type_emojis.get(prog_type, "🔹")
            logger.info(f"\n{emoji} {prog_type.replace('_', ' ').title()}:")
            for program in programs:
                logger.info(f"   • {program['name']:<20} : {program['program_id']}")
                logger.info(f"     {program['description']}")

        logger.info(f"\n📊 总计监控 {len(self.config.monitored_programs)} 个DEX程序")
        logger.info("=" * 80)

    def get_program_by_id(self, program_id: str) -> dict:
        """根据程序ID获取程序信息"""
        for program in self.config.monitored_programs:
            if program["program_id"] == program_id:
                return program
        return {"name": "Unknown", "description": "未知程序", "type": "unknown"}

    async def __aenter__(self):
        """异步上下文管理器入口"""
        # 初始化Solana客户端
        self.solana_client = AsyncClient(
            self.config.rpc_url, commitment=Commitment(self.config.commitment)
        )

        # 初始化HTTP会话
        connector = aiohttp.TCPConnector()
        timeout = aiohttp.ClientTimeout(total=30)

        if hasattr(config, "proxy_url") and config.proxy_url:
            self.session = aiohttp.ClientSession(
                connector=connector, timeout=timeout, trust_env=True
            )
            logger.info(f"使用代理: {config.proxy_url}")
        else:
            self.session = aiohttp.ClientSession(connector=connector, timeout=timeout)
            logger.info("未使用代理")

        # 加载当前仓位
        await self._load_positions()

        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器出口"""
        if self.solana_client:
            await self.solana_client.close()
        if self.session:
            await self.session.close()

    async def _load_positions(self):
        """加载当前代币仓位"""
        try:
            wallet_address = str(self.wallet_keypair.pubkey())

            # 获取代币账户
            response = await self.solana_client.get_token_accounts_by_owner(
                PublicKey.from_string(wallet_address),
                {
                    "programId": PublicKey.from_string(
                        "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
                    )
                },
                encoding="jsonParsed",
            )

            self.positions = {}

            for account_info in response.value:
                token_info = account_info.account.data.parsed["info"]
                mint = token_info["mint"]
                amount = float(token_info["tokenAmount"]["amount"])
                decimals = token_info["tokenAmount"]["decimals"]
                balance = amount / (10**decimals)

                if balance >= self.config.min_token_balance:
                    self.positions[mint] = TokenPosition(
                        mint=mint,
                        balance=balance,
                        decimals=decimals,
                        last_updated=datetime.now(),
                    )

            logger.info(f"加载了 {len(self.positions)} 个代币仓位")

        except Exception as e:
            logger.error(f"加载仓位失败: {e}")

    async def _get_token_metadata(self, mint: str) -> Optional[str]:
        """获取代币元数据"""
        try:
            # 这里可以集成Metaplex或其他元数据服务
            # 简化处理，返回mint地址
            return mint[:8] + "..."
        except Exception as e:
            logger.error(f"获取代币元数据失败 {mint}: {e}")
            return mint[:8] + "..."

    async def _get_block_time_from_slot(self, slot: int) -> Optional[int]:
        """通过slot获取区块时间"""
        try:
            payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "getBlockTime",
                "params": [slot],
            }

            # 使用配置中的RPC URL
            rpc_url = self.config.rpc_url
            proxy = getattr(config, "proxy_url", None)

            async with aiohttp.ClientSession() as session:
                async with session.post(rpc_url, json=payload, proxy=proxy) as response:
                    if response.status == 200:
                        data = await response.json()
                        if "result" in data and data["result"]:
                            return data["result"]
                    elif response.status == 429:
                        logger.warning(f"获取区块时间API限制，等待重试...")
                        await asyncio.sleep(2)
                        return None
                    else:
                        logger.error(f"获取区块时间失败: {response.status}")
                        return None
        except Exception as e:
            logger.error(f"获取区块时间失败: {e}")
            return None

    async def _parse_transaction(self, tx_data: dict) -> Optional[TradeSignal]:
        """解析交易数据，提取交易信号"""
        try:

            transaction = tx_data["transaction"]["transaction"]
            meta = transaction.get("meta", {})

            # 如果没有blockTime，尝试通过slot获取时间
            slot = tx_data.get("transaction", {}).get("slot")
            if slot:
                logger.info(f"交易数据中缺少blockTime，尝试通过slot {slot} 获取时间")
                # 通过slot获取区块时间
                block_time = await self._get_block_time_from_slot(slot)
                if block_time:
                    current_time = int(time.time())
                    transaction_age = current_time - block_time
                    if transaction_age > self.config.max_transaction_age_seconds:
                        logger.info(
                            f"跳过过期交易，交易年龄: {transaction_age}秒 (超过{self.config.max_transaction_age_seconds}秒限制)"
                        )
                        return None

                    logger.info(
                        f"通过slot获取交易年龄: {transaction_age}秒 (在{self.config.max_transaction_age_seconds}秒限制内)"
                    )
                else:
                    logger.warning(f"无法通过slot {slot} 获取区块时间，跳过处理")
                    return None

            # 获取账户密钥
            account_keys = transaction["transaction"]["message"]["accountKeys"]
            account_keys_str = [
                base58.b58encode(key).decode() if isinstance(key, bytes) else key
                for key in account_keys
            ]

            # 检查是否包含监控的DEX程序
            dex_programs = [
                program["program_id"] for program in self.config.monitored_programs
            ]
            matched_programs = [
                program
                for program in self.config.monitored_programs
                if program["program_id"] in account_keys_str
            ]

            if not matched_programs:
                logger.info(f"跳过未监控的DEX交易: {account_keys_str}")
                return None

            # 记录匹配到的DEX程序
            matched_program_names = [p["name"] for p in matched_programs]
            logger.info(f"检测到监控的DEX交易: {', '.join(matched_program_names)}")

            # 检查是否包含聪明钱地址
            smart_money_in_tx = None
            for addr in self.config.smart_money_addresses:
                if addr in account_keys_str:
                    smart_money_in_tx = addr
                    break

            if not smart_money_in_tx:
                logger.info(f"跳过非聪明钱地址交易: {account_keys_str}")
                return None

            # 解析余额变化
            pre_balances = meta.get("preBalances", [])
            post_balances = meta.get("postBalances", [])
            pre_token_balances = meta.get("preTokenBalances", [])
            post_token_balances = meta.get("postTokenBalances", [])

            if not pre_balances or not post_balances:
                logger.info(f"跳过非聪明钱地址交易: {account_keys_str}")
                return None

            # 计算SOL余额变化
            sol_balance_change = (post_balances[0] - pre_balances[0]) / 1e9

            # 分析代币余额变化
            for post_token in post_token_balances:
                if post_token.get("owner") == smart_money_in_tx:
                    mint = post_token["mint"]
                    post_amount = float(post_token["uiTokenAmount"]["uiAmount"])

                    # 查找对应的pre余额
                    pre_amount = 0
                    for pre_token in pre_token_balances:
                        if (
                            pre_token.get("owner") == smart_money_in_tx
                            and pre_token.get("mint") == mint
                        ):
                            pre_amount = float(pre_token["uiTokenAmount"]["uiAmount"])
                            break

                    token_change = post_amount - pre_amount

                    # 判断交易类型
                    if token_change > 0 and sol_balance_change < 0:
                        # 买入代币
                        action = "buy"
                        amount_sol = abs(sol_balance_change)
                        token_amount = token_change
                    elif token_change < 0 and sol_balance_change > 0:
                        # 卖出代币
                        action = "sell"
                        amount_sol = sol_balance_change
                        token_amount = abs(token_change)
                    else:
                        continue

                    # 获取代币名称
                    token_name = await self._get_token_metadata(mint)

                    # 获取交易哈希
                    signature = transaction["signature"]
                    if isinstance(signature, bytes):
                        tx_hash = base58.b58encode(signature).decode()
                    else:
                        tx_hash = signature

                    return TradeSignal(
                        smart_money_address=smart_money_in_tx,
                        token_mint=mint,
                        token_name=token_name,
                        action=action,
                        amount_sol=amount_sol,
                        token_amount=token_amount,
                        tx_hash=tx_hash,
                        timestamp=datetime.now(),
                    )

            return None

        except Exception as e:
            logger.error(f"解析交易失败: {e}")
            return None

    async def _execute_buy(self, signal: TradeSignal) -> bool:
        """执行买入操作"""
        try:
            logger.info(f"执行买入: {signal.token_name} ({signal.token_mint})")

            if not self.config.enable_trading:
                logger.info("交易已禁用，仅模拟")
                return True

            # 检查是否已有仓位
            if signal.token_mint in self.positions:
                logger.info(f"已有 {signal.token_name} 仓位，跳过买入")
                return False

            # 检查仓位数量限制
            if len(self.positions) >= self.config.max_positions:
                logger.warning(f"已达到最大仓位数量限制: {self.config.max_positions}")
                return False

            # 使用Jupiter API获取交易路由
            quote_url = f"{self.config.jupiter_api_url}/quote"
            params = {
                "inputMint": "So11111111111111111111111111111111111111112",  # SOL
                "outputMint": signal.token_mint,
                "amount": int(
                    self.config.fixed_trade_amount_sol * 1e9
                ),  # SOL to lamports
                "slippageBps": int(self.config.max_slippage * 10000),
            }

            proxy = getattr(config, "proxy_url", None)
            async with self.session.get(
                quote_url, params=params, proxy=proxy
            ) as response:
                if response.status != 200:
                    logger.error(f"获取交易报价失败: {response.status}")
                    return False

                quote_data = await response.json()

            # 获取交易数据
            swap_url = f"{self.config.jupiter_api_url}/swap"
            swap_payload = {
                "quoteResponse": quote_data,
                "userPublicKey": str(self.wallet_keypair.pubkey()),
                "wrapAndUnwrapSol": True,
            }

            async with self.session.post(
                swap_url, json=swap_payload, proxy=proxy
            ) as response:
                if response.status != 200:
                    logger.error(f"获取交易数据失败: {response.status}")
                    return False

                swap_data = await response.json()

            # 构建并发送交易
            transaction_bytes = base64.b64decode(swap_data["swapTransaction"])
            transaction = Transaction.deserialize(transaction_bytes)

            # 签名交易
            transaction.sign(self.wallet_keypair)

            # 发送交易
            result = await self.solana_client.send_transaction(
                transaction,
                opts=TxOpts(
                    skip_preflight=False, preflight_commitment=Commitment("confirmed")
                ),
            )

            if result.value:
                logger.info(f"买入交易已发送: {result.value}")

                # 更新仓位信息
                self.positions[signal.token_mint] = TokenPosition(
                    mint=signal.token_mint,
                    balance=0,  # 实际余额需要重新查询
                    decimals=9,  # 默认精度
                    last_updated=datetime.now(),
                )

                return True
            else:
                logger.error("买入交易发送失败")
                return False

        except Exception as e:
            logger.error(f"执行买入失败: {e}")
            return False

    async def _execute_sell(self, signal: TradeSignal) -> bool:
        """执行卖出操作"""
        try:
            logger.info(f"执行卖出: {signal.token_name} ({signal.token_mint})")

            if not self.config.enable_trading:
                logger.info("交易已禁用，仅模拟")
                return True

            # 检查是否有仓位
            if signal.token_mint not in self.positions:
                logger.info(f"没有 {signal.token_name} 仓位，跳过卖出")
                return False

            position = self.positions[signal.token_mint]

            # 使用Jupiter API获取交易路由
            quote_url = f"{self.config.jupiter_api_url}/quote"
            params = {
                "inputMint": signal.token_mint,
                "outputMint": "So11111111111111111111111111111111111111112",  # SOL
                "amount": int(position.balance * (10**position.decimals)),
                "slippageBps": int(self.config.max_slippage * 10000),
            }

            proxy = getattr(config, "proxy_url", None)
            async with self.session.get(
                quote_url, params=params, proxy=proxy
            ) as response:
                if response.status != 200:
                    logger.error(f"获取交易报价失败: {response.status}")
                    return False

                quote_data = await response.json()

            # 获取交易数据
            swap_url = f"{self.config.jupiter_api_url}/swap"
            swap_payload = {
                "quoteResponse": quote_data,
                "userPublicKey": str(self.wallet_keypair.pubkey()),
                "wrapAndUnwrapSol": True,
            }

            async with self.session.post(
                swap_url, json=swap_payload, proxy=proxy
            ) as response:
                if response.status != 200:
                    logger.error(f"获取交易数据失败: {response.status}")
                    return False

                swap_data = await response.json()

            # 构建并发送交易
            transaction_bytes = base64.b64decode(swap_data["swapTransaction"])
            transaction = Transaction.deserialize(transaction_bytes)

            # 签名交易
            transaction.sign(self.wallet_keypair)

            # 发送交易
            result = await self.solana_client.send_transaction(
                transaction,
                opts=TxOpts(
                    skip_preflight=False, preflight_commitment=Commitment("confirmed")
                ),
            )

            if result.value:
                logger.info(f"卖出交易已发送: {result.value}")

                # 移除仓位
                del self.positions[signal.token_mint]

                return True
            else:
                logger.error("卖出交易发送失败")
                return False

        except Exception as e:
            logger.error(f"执行卖出失败: {e}")
            return False

    async def _process_signal(self, signal: TradeSignal):
        """处理交易信号"""
        try:
            logger.info(
                f"收到交易信号: {signal.smart_money_address} {signal.action} {signal.token_name}"
            )
            logger.info(f"交易哈希: {signal.tx_hash}")
            logger.info(f"SolScan: https://solscan.io/tx/{signal.tx_hash}")

            if signal.action == "buy":
                await self._execute_buy(signal)
            elif signal.action == "sell":
                await self._execute_sell(signal)

        except Exception as e:
            logger.error(f"处理交易信号失败: {e}")

    async def _on_transaction_received(self, tx_data: dict):
        """处理接收到的交易数据"""
        logger.info(f"处理接收到的交易数据")
        try:
            # 解析交易信号
            signal = await self._parse_transaction(tx_data)

            logger.info(f"解析交易信号: {signal}")
            if signal:
                # 处理交易信号
                await self._process_signal(signal)

        except Exception as e:
            logger.error(f"处理接收到的交易失败: {e}")

    async def start_monitoring(self):
        """开始监控聪明钱交易"""
        logger.info("开始监控聪明钱交易...")
        logger.info(f"监控地址: {self.config.smart_money_addresses}")
        logger.info(f"固定交易金额: {self.config.fixed_trade_amount_sol} SOL")
        logger.info(
            f"交易模式: {'实际交易' if self.config.enable_trading else '仅监控'}"
        )

        # 创建监控器
        async with SolanaTransactionMonitor(self.config.rpc_url) as monitor:
            # 添加交易回调
            monitor.add_callback(self._on_transaction_received)

            # 开始监控
            await monitor.start_monitoring(
                self.config.smart_money_addresses, check_interval=5.0  # 每5秒检查一次
            )


def create_config_from_input() -> TrailingConfig:
    """从用户输入创建配置"""
    smart_money_addresses = [
        "HrSn9RNzohs43msGuvwTWKsNFj2Ez2o9jinbQTQNfVHa",
        # "DNfuF1L62WWyW3pNakVkyGGFzVVhj4Yr52jSmdTyeBHm"
    ]

    # 获取钱包私钥
    # wallet_private_key = input("\n请输入您的钱包私钥（Base58格式）: ").strip()
    # if not wallet_private_key:
    #     logger.error("错误: 必须提供钱包私钥")
    #     sys.exit(1)
    wallet_private_key = "39UHCNmfykAxEzj4rgzncRsNevjz9jDSmvKAHTmFQvaDqou18PKxf9zNdohhMPgkuzcppnMo1F91rgtYv5Yb61a8"

    # 获取交易金额
    trade_amount = 1.0

    # 获取滑点设置
    slippage = 0.0001

    # 获取最大仓位数
    max_positions = 10

    # 获取交易模式
    enable_trading = True

    return TrailingConfig(
        smart_money_addresses=smart_money_addresses,
        wallet_private_key=wallet_private_key,
        fixed_trade_amount_sol=trade_amount,
        max_slippage=slippage,
        max_positions=max_positions,
        enable_trading=enable_trading,
    )


async def run_trailing_system(config: TrailingConfig):
    """运行跟单系统"""
    try:

        # 创建并运行跟单器
        async with SmartMoneyTrailer(config) as trailer:
            await trailer.start_monitoring()

        return True

    except KeyboardInterrupt:
        logger.info("收到停止信号，正在关闭系统...")
        return True
    except Exception as e:
        logger.error(f"运行跟单系统失败: {e}")
        return False


def main():
    """主函数"""
    logger.info("聪明钱跟单系统")
    logger.info("================")

    config = create_config_from_input()

    # 显示配置信息
    logger.info("\n=== 当前配置 ===")
    logger.info(f"聪明钱地址数量: {len(config.smart_money_addresses)}")
    logger.info(f"固定交易金额: {config.fixed_trade_amount_sol} SOL")
    logger.info(f"最大滑点: {config.max_slippage:.1%}")
    logger.info(f"最大仓位数量: {config.max_positions}")
    logger.info(f"最大交易年龄: {config.max_transaction_age_seconds}秒")
    logger.info(f"交易模式: {'实际交易' if config.enable_trading else '仅监控'}")

    # 确认启动
    if not config.enable_trading:
        logger.warning("\n注意: 当前为监控模式，不会执行实际交易")

    # 运行系统
    try:
        success = asyncio.run(run_trailing_system(config))
        if success:
            logger.info("\n系统正常关闭")
        else:
            logger.error("\n系统异常退出")
    except Exception as e:
        logger.error(f"系统运行失败: {e}")
        logger.error(f"\n系统运行失败: {e}")


if __name__ == "__main__":
    main()
