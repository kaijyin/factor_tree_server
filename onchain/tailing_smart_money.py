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
from dataclasses import dataclass, field, asdict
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
    max_slippage: float = 0.001  # 最大滑点 0.1%

    # 风险控制
    max_positions: int = 10  # 最大持仓数量
    min_token_balance: float = 0.001  # 最小代币余额（用于判断是否有仓位）

    # 时间过滤配置
    max_transaction_age_seconds: int = 300  # 最大交易年龄（秒），默认5分钟

    # 网络配置
    rpc_url: str = "https://api.mainnet-beta.solana.com"
    jupiter_api_url: str = "https://quote-api.jup.ag/v6"
    grpc_endpoint: str = "https://grpc.chainbuff.com"

    tokens: Dict[str, str] = field(
        default_factory=lambda: {
            "SOL": "So11111111111111111111111111111111111111112",
            "USDC": "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",
            "USDT": "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB",
            "RAY": "4k3Dyjzvzp8eMZWUXbBCjEvwSkkk59S5iCNLY3QrkX6R",
            "BONK": "DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263",
        }
    )

    # 监控的DEX程序ID列表
    monitored_programs: List[Dict] = field(
        default_factory=lambda: [
            {
                "name": "Jupiter Aggregator",
                "program_id": "JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4",
                "description": "最大的交易聚合器",
                "type": "aggregator",
            },
            {
                "name": "Meteora DAMM v2",
                "program_id": "cpamdpZCGKUy5JxQXB4dcpGPiikHawvSWAd6mEn1sGG",
                "description": "Meteora DAMM v2 做市商",
                "type": "dynamic_amm",
            },
            {
                "name": "Pump.fun AMM",
                "program_id": "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA",
                "description": "Pump.fun 自动做市商",
                "type": "amm",
            },
            {
                "name": "Raydium CPMM",
                "program_id": "CPMMoo8L3F4NbTegBCKVNunggL7H1ZpdTHKxQB5qKP1C",
                "description": "Raydium 恒定产品做市商",
                "type": "cpmm",
            },
        ]
    )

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

    async def _get_latest_signatures(
        self, address: str, limit: int = 10, retry_times: int = 5
    ) -> List[str]:
        """获取地址的最新交易签名"""
        for attempt in range(retry_times):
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
                        retry_delay = 5 + attempt * 2  # 递增等待时间
                        logger.warning(
                            f"API限制，等待 {retry_delay}s 重试... (尝试 {attempt + 1}/{retry_times})"
                        )
                        await asyncio.sleep(retry_delay)
                        continue
                    elif response.status != 200:
                        if attempt < retry_times - 1:
                            logger.warning(
                                f"获取交易签名失败: {response.status}，重试中... (尝试 {attempt + 1}/{retry_times})"
                            )
                            await asyncio.sleep(2 + attempt)
                            continue
                        else:
                            logger.error(f"获取交易签名失败: {response.status}")
                            return []

                    data = await response.json()
                    if "result" not in data:
                        if attempt < retry_times - 1:
                            logger.warning(
                                f"响应格式错误，重试中... (尝试 {attempt + 1}/{retry_times})"
                            )
                            await asyncio.sleep(1 + attempt)
                            continue
                        else:
                            logger.error("响应格式错误")
                            return []

                    return [sig["signature"] for sig in data["result"]]

            except Exception as e:
                if attempt < retry_times - 1:
                    logger.warning(
                        f"获取交易签名失败: {e}，重试中... (尝试 {attempt + 1}/{retry_times})"
                    )
                    await asyncio.sleep(1 + attempt)
                    continue
                else:
                    logger.error(f"获取交易签名失败: {e}")
                    return []

        logger.error(f"获取交易签名失败,重试次数: {retry_times}")
        return []

    async def _get_transaction(
        self, signature: str, retry_times: int = 3
    ) -> Optional[Dict]:
        """获取交易详情"""
        for attempt in range(retry_times):
            try:
                # 第一次不等待，后续等待时间递增
                if attempt > 0:
                    await asyncio.sleep(1 + attempt)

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
                        retry_delay = 3 + attempt * 2  # 递增等待时间
                        logger.warning(
                            f"获取交易详情API限制，等待 {retry_delay}s 重试... (尝试 {attempt + 1}/{retry_times})"
                        )
                        await asyncio.sleep(retry_delay)
                        continue
                    elif response.status != 200:
                        if attempt < retry_times - 1:
                            logger.warning(
                                f"获取交易详情失败: {response.status}，重试中... (尝试 {attempt + 1}/{retry_times})"
                            )
                            await asyncio.sleep(2 + attempt)
                            continue
                        else:
                            logger.error(f"获取交易详情失败: {response.status}")
                            return None

                    data = await response.json()
                    if "result" not in data or not data["result"]:
                        if attempt < retry_times - 1:
                            logger.warning(
                                f"交易数据为空，重试中... (尝试 {attempt + 1}/{retry_times})"
                            )
                            await asyncio.sleep(2 + attempt)
                            continue
                        else:
                            logger.warning("交易数据为空")
                            return None

                    return data["result"]

            except Exception as e:
                if attempt < retry_times - 1:
                    logger.warning(
                        f"获取交易详情失败: {e}，重试中... (尝试 {attempt + 1}/{retry_times})"
                    )
                    await asyncio.sleep(2 + attempt)
                    continue
                else:
                    logger.error(f"获取交易详情失败: {e}")
                    return None

        logger.error(f"获取交易详情失败,重试次数: {retry_times}")
        return None

    async def _process_transaction(self, tx_data: Dict, address: str):
        """处理交易数据"""
        try:
            # 调用所有回调函数
            for callback in self.callbacks:
                try:
                    await callback(tx_data)
                except Exception as e:
                    logger.error(f"回调函数执行失败: {e}")

        except Exception as e:
            logger.error(f"处理交易数据失败: {e}")

    async def monitor_address(self, address: str, check_interval: float = 2.0):
        """监控指定地址的交易"""
        logger.info(f"开始监控地址: {address}")
        last_signatures = await self._get_latest_signatures(
            address, limit=100, retry_times=3
        )
        last_signatures = set(last_signatures)

        while self.monitoring:
            try:
                # 获取最新交易签名
                signatures = await self._get_latest_signatures(
                    address, limit=100, retry_times=3
                )
                # 反过来，最新的放在最后面
                signatures = signatures[::-1]

                # 检查新交易
                has_new_transaction = False
                for signature in signatures:
                    if signature not in last_signatures:
                        has_new_transaction = True
                        logger.info(
                            f"发现新交易,SolScan: https://solscan.io/tx/{signature}, 获取交易详情"
                        )
                        # 获取交易详情，使用重试机制
                        tx_data = await self._get_transaction(signature, retry_times=5)
                        if tx_data:
                            tx_data.update({"signature": signature})
                            logger.info("获取交易详情成功，处理交易数据")
                            await self._process_transaction(tx_data, address)

                        last_signatures.add(signature)
                if not has_new_transaction:
                    logger.info(f"没有发现新交易")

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

    async def _load_positions(self, retry_times: int = 3):
        """加载当前代币仓位"""
        for attempt in range(retry_times):
            try:
                wallet_address = str(self.wallet_keypair.pubkey())
                payload = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "getTokenAccountsByOwner",
                    "params": [
                        wallet_address,
                        {"programId": "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"},
                        {"encoding": "jsonParsed"},
                    ],
                }

                proxy = getattr(config, "proxy_url", None)
                async with self.session.post(
                    self.config.rpc_url, json=payload, proxy=proxy
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        if "result" in data:
                            # 成功获取数据，继续处理
                            self.positions = {}

                            # 处理返回的代币账户数据
                            for account_info in data["result"]["value"]:
                                try:
                                    account_data = account_info["account"]
                                    if account_data["data"]["program"] == "spl-token":
                                        token_info = account_data["data"]["parsed"][
                                            "info"
                                        ]
                                        mint = token_info["mint"]
                                        amount = float(
                                            token_info["tokenAmount"]["amount"]
                                        )
                                        decimals = token_info["tokenAmount"]["decimals"]
                                        balance = amount / (10**decimals)

                                        if balance >= self.config.min_token_balance:
                                            self.positions[mint] = TokenPosition(
                                                mint=mint,
                                                balance=balance,
                                                decimals=decimals,
                                                last_updated=datetime.now(),
                                            )
                                except Exception as parse_error:
                                    logger.warning(
                                        f"解析代币账户数据失败: {parse_error}"
                                    )
                                    continue

                            logger.info(f"加载了 {len(self.positions)} 个代币仓位")
                            return  # 成功完成，退出重试循环
                        else:
                            if attempt < retry_times - 1:
                                logger.warning(
                                    f"获取代币账户返回格式错误，重试中... (尝试 {attempt + 1}/{retry_times})"
                                )
                                await asyncio.sleep(2 + attempt)
                                continue
                            else:
                                logger.error("获取代币账户返回格式错误")
                                return
                    elif response.status == 429:
                        retry_delay = 3 + attempt * 2
                        logger.warning(
                            f"获取代币账户API限制，等待 {retry_delay}s 重试... (尝试 {attempt + 1}/{retry_times})"
                        )
                        await asyncio.sleep(retry_delay)
                        continue
                    else:
                        if attempt < retry_times - 1:
                            logger.warning(
                                f"获取代币账户失败: HTTP {response.status}，重试中... (尝试 {attempt + 1}/{retry_times})"
                            )
                            await asyncio.sleep(2 + attempt)
                            continue
                        else:
                            logger.error(f"获取代币账户失败: HTTP {response.status}")
                            return

            except Exception as e:
                if attempt < retry_times - 1:
                    logger.warning(
                        f"加载仓位失败: {e}，重试中... (尝试 {attempt + 1}/{retry_times})"
                    )
                    await asyncio.sleep(2 + attempt)
                    continue
                else:
                    logger.error(f"加载仓位失败: {e}")
                    return

    async def _get_token_metadata(self, mint: str) -> Optional[str]:
        """获取代币元数据"""
        try:
            return mint[:8] + "..."
        except Exception as e:
            logger.error(f"获取代币元数据失败 {mint}: {e}")
            return mint[:8] + "..."

    async def _parse_transaction(self, tx_data: dict) -> Optional[TradeSignal]:
        """解析交易数据，提取交易信号"""
        try:

            transaction = tx_data["transaction"]
            signature = tx_data["signature"]
            # 获取交易哈希
            if isinstance(signature, bytes):
                tx_hash = base58.b58encode(signature).decode()
            else:
                tx_hash = signature
            meta = tx_data["meta"]
            block_time = tx_data["blockTime"]
            if block_time:
                current_time = int(time.time())
                transaction_age = current_time - block_time
                if transaction_age > self.config.max_transaction_age_seconds:
                    logger.info(
                        f"跳过过期交易，交易年龄: {transaction_age}秒 (超过{self.config.max_transaction_age_seconds}秒限制)"
                    )
                    return None

                logger.info(
                    f"交易年龄: {transaction_age}秒 (在{self.config.max_transaction_age_seconds}秒限制内)"
                )
            else:
                logger.warning(f"无法获取区块时间，跳过处理")
                return None

            # 获取账户密钥
            account_keys = transaction["message"]["accountKeys"]
            account_keys_str = [acc.get("pubkey", "") for acc in account_keys]

            # 检查是否包含监控的DEX程序
            dex_programs = [program for program in self.config.monitored_programs]
            found_dex = [
                dex for dex in dex_programs if dex.get("program_id") in account_keys_str
            ]

            if not found_dex:
                logger.info(f"交易并没有被包含在监控的DEX程序中,跳过")
                return None

            # 记录匹配到的DEX程序
            logger.info(
                f"检测到监控的DEX交易: {', '.join([dex.get('name') for dex in found_dex])}"
            )

            # 检查是否包含聪明钱地址
            smart_money_in_tx = None
            smart_money_list = (
                list(self.config.smart_money_addresses.keys())
                if isinstance(self.config.smart_money_addresses, dict)
                else self.config.smart_money_addresses
            )
            for addr in smart_money_list:
                if addr in account_keys_str:
                    smart_money_in_tx = addr
                    break

            if not smart_money_in_tx:
                logger.info(f"没找到有效的信号,跳过非聪明钱地址交易")
                return None

            # 解析余额变化
            pre_balances = meta.get("preBalances", [])
            post_balances = meta.get("postBalances", [])
            pre_token_balances = meta.get("preTokenBalances", [])
            post_token_balances = meta.get("postTokenBalances", [])

            # 计算SOL余额变化
            if len(pre_balances) > 0 and len(post_balances) > 0:
                sol_balance_change = (post_balances[0] - pre_balances[0]) / 1e9
            else:
                logger.warning("余额数据不完整，跳过解析")
                return None

            # 分析代币余额变化
            for post_token in post_token_balances:
                if post_token.get("owner") == smart_money_in_tx:
                    mint = post_token["mint"]

                    # 安全地获取post_amount，处理None值
                    post_ui_amount = post_token["uiTokenAmount"]["uiAmount"]
                    if post_ui_amount is None:
                        # 如果uiAmount为None，使用原始amount和decimals计算
                        post_amount = float(post_token["uiTokenAmount"]["amount"]) / (
                            10 ** post_token["uiTokenAmount"]["decimals"]
                        )
                    else:
                        post_amount = float(post_ui_amount)

                    # 查找对应的pre余额
                    pre_amount = 0
                    for pre_token in pre_token_balances:
                        if (
                            pre_token.get("owner") == smart_money_in_tx
                            and pre_token.get("mint") == mint
                        ):
                            # 安全地获取pre_amount，处理None值
                            pre_ui_amount = pre_token["uiTokenAmount"]["uiAmount"]
                            if pre_ui_amount is None:
                                # 如果uiAmount为None，使用原始amount和decimals计算
                                pre_amount = float(
                                    pre_token["uiTokenAmount"]["amount"]
                                ) / (10 ** pre_token["uiTokenAmount"]["decimals"])
                            else:
                                pre_amount = float(pre_ui_amount)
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
            logger.info(f"没找到有效的信号,跳过非聪明钱地址交易")
            return None

        except Exception as e:
            import traceback

            logger.error(f"解析交易失败: {e}")
            logger.error(f"详细错误信息: {traceback.format_exc()}")
            # 记录问题数据用于调试
            if "tx_data" in locals():
                logger.error(f"问题交易数据: {tx_data}")
            return None

    async def _execute_buy(self, signal: TradeSignal) -> bool:
        """执行买入操作"""
        try:
            logger.info(f"执行买入: {signal.token_name} ({signal.token_mint})")

            if not self.config.enable_trading:
                logger.info("交易已禁用，仅模拟")
                return True

            # 检查钱包余额
            balance = await self._check_wallet_balance()
            if balance is None:
                logger.error("无法获取钱包余额")
                return False

            required_amount = (
                self.config.fixed_trade_amount_sol + 0.001
            )  # 包含手续费缓冲
            if balance < required_amount:
                logger.error(
                    f"钱包余额不足: {balance:.6f} SOL < {required_amount:.6f} SOL"
                )
                return False

            logger.info(f"钱包余额充足: {balance:.6f} SOL >= {required_amount:.6f} SOL")

            # 检查是否已有仓位
            if signal.token_mint in self.positions:
                logger.info(
                    f"已有 {signal.token_name} 仓位（{self.positions[signal.token_mint].balance:.6f}），跳过买入"
                )
                return True  # 改为True，因为这是正确的业务逻辑，不是错误

            # 检查仓位数量限制
            if len(self.positions) >= self.config.max_positions:
                logger.warning(f"已达到最大仓位数量限制: {self.config.max_positions}")
                return False

            # 使用Jupiter API获取交易路由（带重试机制）
            amount_lamports = int(self.config.fixed_trade_amount_sol * 1e9)
            quote_data = await self._get_jupiter_quote(
                input_mint=self.config.tokens["SOL"],
                output_mint=signal.token_mint,
                amount=amount_lamports,
                retry_times=3,
            )

            if not quote_data:
                logger.error("获取Jupiter报价失败")
                return False

            # 获取交易数据（带重试机制）
            swap_data = await self._get_jupiter_swap_transaction(
                quote_data, retry_times=3
            )

            if not swap_data:
                logger.error("获取Jupiter交易数据失败")
                return False

            # 构建并发送交易 - 使用trading_demo.py的成功方法
            signed_tx_b64 = await self._sign_transaction_correctly(
                swap_data["swapTransaction"]
            )

            if signed_tx_b64:

                # 直接发送已签名的交易
                result_signature = await self._send_raw_transaction(signed_tx_b64)

                if result_signature:
                    logger.info(f"买入交易已发送: {result_signature}")

                    # 从quote中获取预期的输出代币数量
                    expected_output_amount = int(quote_data.get("outAmount", 0))
                    token_decimals = 6  # 大多数代币使用6位精度，可以后续优化为动态获取

                    # 计算实际代币余额（转换为人类可读格式）
                    token_balance = expected_output_amount / (10**token_decimals)

                    # 更新仓位信息
                    self.positions[signal.token_mint] = TokenPosition(
                        mint=signal.token_mint,
                        balance=token_balance,  # 使用预期的代币数量
                        decimals=token_decimals,
                        last_updated=datetime.now(),
                    )

                    logger.info(f"✅ 买入成功，预期获得 {token_balance:.6f} 代币")
                    return True
                else:
                    logger.error("买入交易发送失败")
                    self._log_trading_suggestions("买入", quote_data)
                    return False
            else:
                logger.error("交易签名失败")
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
                return True  # 改为True，因为这是正确的业务逻辑，不是错误

            position = self.positions[signal.token_mint]

            # 使用Jupiter API获取交易路由（带重试机制）
            amount_raw = int(position.balance * (10**position.decimals))
            quote_data = await self._get_jupiter_quote(
                input_mint=signal.token_mint,
                output_mint=self.config.tokens["SOL"],
                amount=amount_raw,
                retry_times=3,
            )

            if not quote_data:
                logger.error("获取Jupiter卖出报价失败")
                return False

            # 获取交易数据（带重试机制）
            swap_data = await self._get_jupiter_swap_transaction(
                quote_data, retry_times=3
            )

            if not swap_data:
                logger.error("获取Jupiter卖出交易数据失败")
                return False

            # 构建并发送交易 - 使用trading_demo.py的成功方法
            logger.info("🔄 使用正确的签名方法...")
            signed_tx_b64 = await self._sign_transaction_correctly(
                swap_data["swapTransaction"]
            )

            if signed_tx_b64:
                logger.info("✅ 交易签名完成")

                # 直接发送已签名的交易
                result_signature = await self._send_raw_transaction(signed_tx_b64)

                if result_signature:
                    logger.info(f"卖出交易已发送: {result_signature}")

                    # 移除仓位
                    del self.positions[signal.token_mint]

                    return True
                else:
                    logger.error("卖出交易发送失败")
                    return False
            else:
                logger.error("交易签名失败")
                return False

        except Exception as e:
            logger.error(f"执行卖出失败: {e}")
            return False

    async def _sign_transaction_correctly(self, transaction_b64: str) -> Optional[str]:
        """
        正确的交易签名方法
        借鉴trading_demo.py中的成功方法
        """
        try:
            from solders.transaction import VersionedTransaction
            from solders.message import to_bytes_versioned

            # 解码交易
            tx_bytes = base64.b64decode(transaction_b64)

            # 解析为VersionedTransaction
            unsigned_tx = VersionedTransaction.from_bytes(tx_bytes)

            # 获取要签名的消息
            message = unsigned_tx.message
            message_bytes = to_bytes_versioned(message)

            # 使用钱包签名
            signature = self.wallet_keypair.sign_message(message_bytes)
            logger.info("✅ 签名生成成功")

            try:
                # 获取签名的字节表示
                sig_bytes = bytes(signature)

                # 直接在原始字节中替换签名
                modified_tx_bytes = bytearray(tx_bytes)

                # 通常签名在交易的开头，替换前64字节（一个签名的长度）
                if len(modified_tx_bytes) >= 64:
                    modified_tx_bytes[1:65] = sig_bytes  # 跳过第一个字节（签名数量）

                    signed_b64 = base64.b64encode(bytes(modified_tx_bytes)).decode(
                        "utf-8"
                    )
                    logger.info("✅ 交易签名成功")
                    return signed_b64
                else:
                    logger.error("❌ 交易字节长度不足")
                    return None

            except Exception as method_error:
                logger.error(f"❌ 手动签名失败: {method_error}")
                return None

        except Exception as e:
            logger.error(f"❌ 签名过程失败: {e}")
            import traceback

            logger.error(f"详细错误: {traceback.format_exc()}")
            return None

    async def _send_raw_transaction(
        self, tx_base64: str, retry_times: int = 2
    ) -> Optional[str]:
        """直接发送base64编码的交易"""
        for attempt in range(retry_times):
            try:
                # 构建RPC请求
                payload = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "sendTransaction",
                    "params": [
                        tx_base64,
                        {
                            "skipPreflight": False,
                            "preflightCommitment": "confirmed",
                            "encoding": "base64",
                            "maxRetries": 3,
                        },
                    ],
                }

                proxy = getattr(config, "proxy_url", None)
                if attempt == 0:  # 只在第一次尝试时记录日志
                    logger.info(f"📡 直接发送Raw交易到: {self.config.rpc_url}")

                async with self.session.post(
                    self.config.rpc_url,
                    json=payload,
                    proxy=proxy,
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as response:

                    if response.status == 200:
                        try:
                            data = await response.json()
                            if "result" in data:
                                logger.info(f"✅ Raw交易提交成功")
                                return data["result"]
                            elif "error" in data:
                                error_info = data["error"]

                                # 检查是否是临时错误
                                error_code = error_info.get("code", 0)
                                if (
                                    error_code in [-32005, -32004]
                                    and attempt < retry_times - 1
                                ):  # 网络拥堵等临时错误
                                    retry_delay = 3 + attempt * 2
                                    logger.warning(
                                        f"交易临时失败，等待 {retry_delay}s 重试... (尝试 {attempt + 1}/{retry_times})"
                                    )
                                    await asyncio.sleep(retry_delay)
                                    continue

                                # 解析Jupiter交易错误
                                error_message = self._parse_jupiter_error(error_info)
                                logger.error(f"❌ Raw交易RPC错误: {error_message}")
                                logger.error(f"详细错误信息: {error_info}")
                                return None
                        except json.JSONDecodeError as json_error:
                            if attempt < retry_times - 1:
                                logger.warning(
                                    f"Raw交易JSON解析失败: {json_error}，重试中... (尝试 {attempt + 1}/{retry_times})"
                                )
                                await asyncio.sleep(2 + attempt)
                                continue
                            else:
                                logger.error(f"❌ Raw交易JSON解析失败: {json_error}")
                                return None
                    elif response.status == 429:
                        retry_delay = 3 + attempt * 2
                        logger.warning(
                            f"发送交易API限制，等待 {retry_delay}s 重试... (尝试 {attempt + 1}/{retry_times})"
                        )
                        await asyncio.sleep(retry_delay)
                        continue
                    else:
                        if attempt < retry_times - 1:
                            logger.warning(
                                f"Raw交易发送失败: HTTP {response.status}，重试中... (尝试 {attempt + 1}/{retry_times})"
                            )
                            await asyncio.sleep(2 + attempt)
                            continue
                        else:
                            logger.error(f"❌ Raw交易发送失败: HTTP {response.status}")
                            return None

            except Exception as e:
                if attempt < retry_times - 1:
                    logger.warning(
                        f"发送Raw交易失败: {e}，重试中... (尝试 {attempt + 1}/{retry_times})"
                    )
                    await asyncio.sleep(2 + attempt)
                    continue
                else:
                    logger.error(f"❌ 发送Raw交易失败: {e}")
                    return None

        return None

    async def _check_wallet_balance(self, retry_times: int = 2) -> Optional[float]:
        """检查钱包SOL余额"""
        for attempt in range(retry_times):
            try:
                # 构建RPC请求
                payload = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "getBalance",
                    "params": [str(self.wallet_keypair.pubkey())],
                }

                proxy = getattr(config, "proxy_url", None)
                async with self.session.post(
                    self.config.rpc_url, json=payload, proxy=proxy
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        if "result" in data and data["result"]["value"] is not None:
                            balance_lamports = data["result"]["value"]
                            balance_sol = balance_lamports / 1e9  # 转换为SOL
                            return balance_sol
                    elif response.status == 429:
                        retry_delay = 2 + attempt
                        logger.warning(
                            f"获取余额API限制，等待 {retry_delay}s 重试... (尝试 {attempt + 1}/{retry_times})"
                        )
                        await asyncio.sleep(retry_delay)
                        continue
                    else:
                        if attempt < retry_times - 1:
                            logger.warning(
                                f"获取余额失败: HTTP {response.status}，重试中... (尝试 {attempt + 1}/{retry_times})"
                            )
                            await asyncio.sleep(1 + attempt)
                            continue
                        else:
                            logger.error(f"获取余额失败: HTTP {response.status}")
                            return None

            except Exception as e:
                if attempt < retry_times - 1:
                    logger.warning(
                        f"获取钱包余额失败: {e}，重试中... (尝试 {attempt + 1}/{retry_times})"
                    )
                    await asyncio.sleep(1 + attempt)
                    continue
                else:
                    logger.error(f"获取钱包余额失败: {e}")
                    return None

        return None

    async def _get_jupiter_quote(
        self, input_mint: str, output_mint: str, amount: int, retry_times: int = 3
    ) -> Optional[dict]:
        """获取Jupiter交易报价，带重试机制"""
        for attempt in range(retry_times):
            try:
                quote_url = f"{self.config.jupiter_api_url}/quote"
                params = {
                    "inputMint": input_mint,
                    "outputMint": output_mint,
                    "amount": str(amount),
                    "slippageBps": int(self.config.max_slippage * 10000),
                }

                proxy = getattr(config, "proxy_url", None)
                async with self.session.get(
                    quote_url, params=params, proxy=proxy
                ) as response:
                    if response.status == 200:
                        return await response.json()
                    elif response.status == 429:
                        retry_delay = 3 + attempt * 2
                        logger.warning(
                            f"Jupiter报价API限制，等待 {retry_delay}s 重试... (尝试 {attempt + 1}/{retry_times})"
                        )
                        await asyncio.sleep(retry_delay)
                        continue
                    else:
                        if attempt < retry_times - 1:
                            logger.warning(
                                f"获取Jupiter报价失败: {response.status}，重试中... (尝试 {attempt + 1}/{retry_times})"
                            )
                            await asyncio.sleep(2 + attempt)
                            continue
                        else:
                            logger.error(f"获取Jupiter报价失败: {response.status}")
                            return None

            except Exception as e:
                if attempt < retry_times - 1:
                    logger.warning(
                        f"获取Jupiter报价失败: {e}，重试中... (尝试 {attempt + 1}/{retry_times})"
                    )
                    await asyncio.sleep(2 + attempt)
                    continue
                else:
                    logger.error(f"获取Jupiter报价失败: {e}")
                    return None

        return None

    async def _get_jupiter_swap_transaction(
        self, quote_data: dict, retry_times: int = 3
    ) -> Optional[dict]:
        """获取Jupiter交易数据，带重试机制"""
        for attempt in range(retry_times):
            try:
                swap_url = f"{self.config.jupiter_api_url}/swap"
                swap_payload = {
                    "quoteResponse": quote_data,
                    "userPublicKey": str(self.wallet_keypair.pubkey()),
                    "wrapAndUnwrapSol": True,
                }

                proxy = getattr(config, "proxy_url", None)
                async with self.session.post(
                    swap_url, json=swap_payload, proxy=proxy
                ) as response:
                    if response.status == 200:
                        return await response.json()
                    elif response.status == 429:
                        retry_delay = 3 + attempt * 2
                        logger.warning(
                            f"Jupiter交易API限制，等待 {retry_delay}s 重试... (尝试 {attempt + 1}/{retry_times})"
                        )
                        await asyncio.sleep(retry_delay)
                        continue
                    else:
                        if attempt < retry_times - 1:
                            logger.warning(
                                f"获取Jupiter交易数据失败: {response.status}，重试中... (尝试 {attempt + 1}/{retry_times})"
                            )
                            await asyncio.sleep(2 + attempt)
                            continue
                        else:
                            logger.error(f"获取Jupiter交易数据失败: {response.status}")
                            return None

            except Exception as e:
                if attempt < retry_times - 1:
                    logger.warning(
                        f"获取Jupiter交易数据失败: {e}，重试中... (尝试 {attempt + 1}/{retry_times})"
                    )
                    await asyncio.sleep(2 + attempt)
                    continue
                else:
                    logger.error(f"获取Jupiter交易数据失败: {e}")
                    return None

        return None

    async def _process_signal(self, signal: TradeSignal):
        """处理交易信号"""
        try:
            logger.info(
                f"聪明钱交易信号: {signal.smart_money_address} {signal.action} {signal.token_name} SolScan: https://solscan.io/tx/{signal.tx_hash}"
            )

            if signal.action == "buy":
                await self._execute_buy(signal)
            elif signal.action == "sell":
                await self._execute_sell(signal)

        except Exception as e:
            logger.error(f"处理交易信号失败: {e}")

    async def _on_transaction_received(self, tx_data: dict):
        """处理接收到的交易数据"""
        try:
            # 解析交易信号
            signal = await self._parse_transaction(tx_data)

            if signal:
                # 处理交易信号
                await self._process_signal(signal)

        except Exception as e:
            logger.error(f"处理接收到的交易失败: {e}")

    async def start_monitoring(self):
        """开始监控聪明钱交易"""
        logger.info("开始监控聪明钱交易...")
        # 处理监控地址显示
        if isinstance(self.config.smart_money_addresses, dict):
            addresses_list = list(self.config.smart_money_addresses.keys())
        else:
            addresses_list = self.config.smart_money_addresses

        logger.info(f"监控地址: {addresses_list}")
        logger.info(f"固定交易金额: {self.config.fixed_trade_amount_sol} SOL")
        logger.info(
            f"交易模式: {'实际交易' if self.config.enable_trading else '仅监控'}"
        )

        # 创建监控器
        async with SolanaTransactionMonitor(self.config.rpc_url) as monitor:
            # 添加交易回调
            monitor.add_callback(self._on_transaction_received)

            # 开始监控
            await monitor.start_monitoring(addresses_list, check_interval=10.0)


def create_config_from_input() -> TrailingConfig:
    """从用户输入创建配置"""
    smart_money_addresses = {
        "DNfuF1L62WWyW3pNakVkyGGFzVVhj4Yr52jSmdTyeBHm": "持仓半小时",
        # "9yYya3F5EJoLnBNKW6z4bZvyQytMXzDcpU5D6yYr4jqL": "持仓1分钟",
        "Ep5SxThYpVp97Xzztw6U3gRVCCRJJbozNZu3NaxEuHdz": "持仓10分钟到小时级别",
        "5THsgJkhz6RjkzVYbLoGXHvnNYZvZMWS9vqEjUS3JypS": "持仓1小时到2小时级别",
    }

    # 获取钱包私钥
    wallet_private_key = "39UHCNmfykAxEzj4rgzncRsNevjz9jDSmvKAHTmFQvaDqou18PKxf9zNdohhMPgkuzcppnMo1F91rgtYv5Yb61a8"

    # 获取交易金额
    trade_amount = 0.01

    # 获取滑点设置
    slippage = 0.005

    # 获取最大仓位数
    max_positions = 10

    # 获取交易模式
    enable_trading = True

    return TrailingConfig(
        smart_money_addresses=list(smart_money_addresses.keys()),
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
    logger.info(f"最大滑点: {config.max_slippage:.2%}")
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
