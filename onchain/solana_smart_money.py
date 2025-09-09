#!/usr/bin/env python3
"""
Solana聪明钱钱包识别系统
分析钱包的DeFi交易历史，判断是否为聪明钱
"""

import asyncio
import aiohttp
import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SmartMoneyConfig:
    """聪明钱识别配置参数"""

    # 收益率和胜率要求
    min_win_rate: float = 0.6  # 最低胜率
    min_avg_return: float = 0.1  # 最低平均收益率
    min_total_return: float = 0.5  # 最低总收益率

    # 交易次数要求
    min_trades: int = 50  # 最少交易次数
    max_trades: int = 1000  # 最多交易次数（避免过于频繁）

    # 资金规模要求
    min_wallet_value: float = 1000  # 最低钱包价值（USD）
    max_wallet_value: float = 1000000  # 最高钱包价值（USD）
    min_trade_size: float = 100  # 最低单笔交易金额（USD）
    max_trade_size: float = 50000  # 最高单笔交易金额（USD）

    # 时间要求
    min_trading_days: int = 30  # 最少交易天数
    max_trading_frequency: float = 10  # 最高日交易频率（次/天）

    # 其他特征
    min_uniq_tokens: int = 5  # 最少交易代币种类
    max_rug_pull_ratio: float = 0.1  # 最高rug pull比例
    min_hold_time_hours: float = 1  # 最短持仓时间（小时）

    # API配置
    rpc_url: str = "https://api.mainnet-beta.solana.com"
    jupiter_api_url: str = "https://quote-api.jup.ag/v6"
    birdeye_api_url: str = "https://public-api.birdeye.so/public/v1"


@dataclass
class TradeRecord:
    """交易记录"""

    timestamp: datetime
    token_in: str
    token_out: str
    amount_in: float
    amount_out: float
    price_in: float
    price_out: float
    value_usd: float
    tx_hash: str
    hold_time_hours: float = 0.0


@dataclass
class WalletMetrics:
    """钱包指标"""

    total_trades: int
    win_rate: float
    avg_return: float
    total_return: float
    wallet_value_usd: float
    avg_trade_size: float
    trading_days: int
    daily_frequency: float
    uniq_tokens: int
    rug_pull_ratio: float
    avg_hold_time: float
    sharpe_ratio: float
    max_drawdown: float


class SolanaSmartMoneyAnalyzer:
    """Solana聪明钱分析器"""

    def __init__(self, config: SmartMoneyConfig = None):
        self.config = config or SmartMoneyConfig()
        self.session = None

    async def __aenter__(self):
        # 使用config中的proxy_url创建连接器
        connector = aiohttp.TCPConnector()
        timeout = aiohttp.ClientTimeout(total=30)  # 设置30秒超时

        # 如果有代理配置，则使用代理
        if hasattr(config, "proxy_url") and config.proxy_url:
            self.session = aiohttp.ClientSession(
                connector=connector,
                timeout=timeout,
                trust_env=True,  # 允许使用环境变量中的代理设置
            )
            logger.info(f"使用代理: {config.proxy_url}")
        else:
            self.session = aiohttp.ClientSession(connector=connector, timeout=timeout)
            logger.info("未使用代理")

        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()

    async def get_wallet_tokens(self, wallet_address: str) -> Dict[str, float]:
        """获取钱包代币余额"""
        try:
            url = f"{self.config.rpc_url}"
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
            # https://web3.okx.com/priapi/v1/dx/market/v2/pnl/wallet-profile/trade-history?walletAddress=EkXQ8cxbf5AoJSvQqmvAfLHDxB1qakiSS9FuTn1cdqBM&chainId=501&pageSize=50&tradeType=1%2C2&globalIndex=3130113790266020001&t=1757350903888
            # https://web3.okx.com/priapi/v1/dx/market/v2/pnl/wallet-profile/trade-history?walletAddress=EkXQ8cxbf5AoJSvQqmvAfLHDxB1qakiSS9FuTn1cdqBM&chainId=501&pageSize=50&tradeType=1%2C2&globalIndex=3130113790266020001&t=1757350903888
            # https://web3.okx.com/priapi/v1/dx/market/v2/pnl/wallet-profile/trade-history?walletAddress=EkXQ8cxbf5AoJSvQqmvAfLHDxB1qakiSS9FuTn1cdqBM&chainId=501&pageSize=50&tradeType=1%2C2&globalIndex=3119313390039020006&t=1757350937235
            # 设置代理
            proxy = config.proxy_url
            logger.info(f"使用代理: {proxy}")

            async with self.session.post(url, json=payload, proxy=proxy) as response:
                data = await response.json()
                logger.info(f"获取钱包数据: {data}")

                if "result" not in data:
                    return {}

                tokens = {}
                for account in data["result"]["value"]:
                    token_info = account["account"]["data"]["parsed"]["info"]
                    mint = token_info["mint"]
                    amount = float(token_info["tokenAmount"]["amount"])
                    decimals = token_info["tokenAmount"]["decimals"]
                    balance = amount / (10**decimals)

                    if balance > 0:
                        tokens[mint] = balance

                return tokens

        except Exception as e:
            logger.error(f"获取钱包代币余额失败: {e}")
            return {}

    async def get_token_price(self, token_address: str) -> float:
        """获取代币价格"""
        try:
            url = f"{self.config.birdeye_api_url}/price"
            params = {"address": token_address}

            # 设置代理
            proxy = config.proxy_url

            async with self.session.get(url, params=params, proxy=proxy) as response:
                data = await response.json()

                if data.get("success") and "data" in data:
                    return float(data["data"]["value"])

                return 0.0

        except Exception as e:
            logger.error(f"获取代币价格失败 {token_address}: {e}")
            return 0.0

    async def get_wallet_value(self, wallet_address: str) -> float:
        """计算钱包总价值"""
        tokens = await self.get_wallet_tokens(wallet_address)
        total_value = 0.0

        for token_address, balance in tokens.items():
            price = await self.get_token_price(token_address)
            total_value += balance * price

        return total_value

    async def get_transaction_history(
        self, wallet_address: str, limit: int = 1000
    ) -> List[Dict]:
        """获取交易历史"""
        try:
            url = f"{self.config.rpc_url}"
            payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "getSignaturesForAddress",
                "params": [wallet_address, {"limit": limit}],
            }

            # 设置代理
            proxy = config.proxy_url

            async with self.session.post(url, json=payload, proxy=proxy) as response:
                data = await response.json()

                if "result" not in data:
                    return []

                return data["result"]

        except Exception as e:
            logger.error(f"获取交易历史失败: {e}")
            return []

    async def parse_swap_transaction(self, tx_hash: str) -> Optional[TradeRecord]:
        """解析swap交易"""
        try:
            url = f"{self.config.rpc_url}"
            payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "getTransaction",
                "params": [
                    tx_hash,
                    {"encoding": "jsonParsed", "maxSupportedTransactionVersion": 0},
                ],
            }

            # 设置代理
            proxy = config.proxy_url

            async with self.session.post(url, json=payload, proxy=proxy) as response:
                data = await response.json()

                if "result" not in data or not data["result"]:
                    return None

                tx_data = data["result"]

                # 解析swap交易（这里需要根据实际的swap程序来解析）
                # 这是一个简化的示例，实际需要根据具体的DEX程序来解析

                # 检查是否为swap交易
                if not self._is_swap_transaction(tx_data):
                    return None

                # 提取交易信息
                pre_balances = tx_data.get("meta", {}).get("preBalances", [])
                post_balances = tx_data.get("meta", {}).get("postBalances", [])

                if len(pre_balances) < 2 or len(post_balances) < 2:
                    return None

                # 计算交易金额（简化处理）
                balance_change = post_balances[0] - pre_balances[0]

                if abs(balance_change) < 1000:  # 过滤小额交易
                    return None

                # 获取时间戳
                block_time = tx_data.get("blockTime")
                if not block_time:
                    return None

                timestamp = datetime.fromtimestamp(block_time)

                # 这里需要更复杂的逻辑来解析具体的代币和金额
                # 简化处理，返回基本信息
                return TradeRecord(
                    timestamp=timestamp,
                    token_in="SOL",  # 简化处理
                    token_out="TOKEN",  # 简化处理
                    amount_in=abs(balance_change) / 1e9,  # SOL精度
                    amount_out=0.0,  # 需要实际解析
                    price_in=0.0,  # 需要获取历史价格
                    price_out=0.0,  # 需要获取历史价格
                    value_usd=abs(balance_change) / 1e9 * 100,  # 简化价格
                    tx_hash=tx_hash,
                )

        except Exception as e:
            logger.error(f"解析交易失败 {tx_hash}: {e}")
            return None

    def _is_swap_transaction(self, tx_data: Dict) -> bool:
        """判断是否为swap交易"""
        try:
            instructions = (
                tx_data.get("transaction", {})
                .get("message", {})
                .get("instructions", [])
            )

            for instruction in instructions:
                program_id = instruction.get("programId")
                # 检查是否为已知的swap程序
                swap_programs = [
                    "9WzDXwBbmkg8ZTbNMqUxvQRAyrZzDsGYdLVL9zYtAWWM",  # Raydium
                    "JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4",  # Jupiter
                    "675kPX9MHTjS2zt1qfr1NYHuzeLXfQM9H24wFSUt1Mp8",  # Orca
                ]

                if program_id in swap_programs:
                    return True

            return False

        except Exception as e:
            logger.error(f"判断swap交易失败: {e}")
            return False

    async def analyze_wallet(
        self, wallet_address: str
    ) -> Tuple[bool, WalletMetrics, str]:
        """
        分析钱包是否为聪明钱

        Returns:
            (is_smart_money, metrics, reason)
        """
        logger.info(f"开始分析钱包: {wallet_address}")

        try:
            # 1. 获取钱包价值
            wallet_value = await self.get_wallet_value(wallet_address)
            logger.info(f"钱包价值: ${wallet_value:.2f}")

            if wallet_value < self.config.min_wallet_value:
                return (
                    False,
                    None,
                    f"钱包价值过低: ${wallet_value:.2f} < ${self.config.min_wallet_value}",
                )

            if wallet_value > self.config.max_wallet_value:
                return (
                    False,
                    None,
                    f"钱包价值过高: ${wallet_value:.2f} > ${self.config.max_wallet_value}",
                )

            # 2. 获取交易历史
            tx_history = await self.get_transaction_history(wallet_address)
            logger.info(f"获取到 {len(tx_history)} 条交易记录")

            if len(tx_history) < self.config.min_trades:
                return (
                    False,
                    None,
                    f"交易次数过少: {len(tx_history)} < {self.config.min_trades}",
                )

            if len(tx_history) > self.config.max_trades:
                return (
                    False,
                    None,
                    f"交易次数过多: {len(tx_history)} > {self.config.max_trades}",
                )

            # 3. 解析swap交易
            trade_records = []
            for tx in tx_history[:100]:  # 限制解析数量
                tx_hash = tx["signature"]
                trade_record = await self.parse_swap_transaction(tx_hash)
                if trade_record:
                    trade_records.append(trade_record)

                # 避免请求过于频繁
                await asyncio.sleep(0.1)

            logger.info(f"解析到 {len(trade_records)} 条swap交易")

            if len(trade_records) < 10:  # 至少需要10条有效交易
                return False, None, f"有效swap交易过少: {len(trade_records)} < 10"

            # 4. 计算指标
            metrics = self._calculate_metrics(trade_records, wallet_value)

            # 5. 判断是否为聪明钱
            is_smart_money, reason = self._evaluate_smart_money(metrics)

            return is_smart_money, metrics, reason

        except Exception as e:
            logger.error(f"分析钱包失败: {e}")
            return False, None, f"分析失败: {str(e)}"

    def _calculate_metrics(
        self, trade_records: List[TradeRecord], wallet_value: float
    ) -> WalletMetrics:
        """计算钱包指标"""
        if not trade_records:
            return WalletMetrics(0, 0, 0, 0, wallet_value, 0, 0, 0, 0, 0, 0, 0, 0)

        # 基本统计
        total_trades = len(trade_records)
        returns = []
        trade_sizes = []
        hold_times = []
        tokens = set()

        for trade in trade_records:
            if trade.value_usd > 0:
                # 计算收益率（简化处理）
                return_rate = (
                    trade.amount_out * trade.price_out
                    - trade.amount_in * trade.price_in
                ) / (trade.amount_in * trade.price_in)
                returns.append(return_rate)
                trade_sizes.append(trade.value_usd)
                hold_times.append(trade.hold_time_hours)
                tokens.add(trade.token_in)
                tokens.add(trade.token_out)

        if not returns:
            return WalletMetrics(0, 0, 0, 0, wallet_value, 0, 0, 0, 0, 0, 0, 0, 0)

        # 计算指标
        returns = np.array(returns)
        win_rate = np.mean(returns > 0)
        avg_return = np.mean(returns)
        total_return = np.sum(returns)
        avg_trade_size = np.mean(trade_sizes)
        avg_hold_time = np.mean(hold_times)
        uniq_tokens = len(tokens)

        # 计算Sharpe比率
        if len(returns) > 1:
            sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252)  # 年化
        else:
            sharpe_ratio = 0

        # 计算最大回撤
        cumulative_returns = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdowns = (cumulative_returns - running_max) / running_max
        max_drawdown = np.min(drawdowns)

        # 计算交易天数
        timestamps = [trade.timestamp for trade in trade_records]
        trading_days = len(set([ts.date() for ts in timestamps]))
        daily_frequency = total_trades / max(trading_days, 1)

        # 计算rug pull比例（简化处理）
        rug_pull_ratio = np.mean(returns < -0.5)  # 亏损超过50%的交易比例

        return WalletMetrics(
            total_trades=total_trades,
            win_rate=win_rate,
            avg_return=avg_return,
            total_return=total_return,
            wallet_value_usd=wallet_value,
            avg_trade_size=avg_trade_size,
            trading_days=trading_days,
            daily_frequency=daily_frequency,
            uniq_tokens=uniq_tokens,
            rug_pull_ratio=rug_pull_ratio,
            avg_hold_time=avg_hold_time,
            sharpe_ratio=sharpe_ratio,
            max_drawdown=max_drawdown,
        )

    def _evaluate_smart_money(self, metrics: WalletMetrics) -> Tuple[bool, str]:
        """评估是否为聪明钱"""
        reasons = []

        # 检查各项指标
        if metrics.win_rate < self.config.min_win_rate:
            reasons.append(
                f"胜率过低: {metrics.win_rate:.2%} < {self.config.min_win_rate:.2%}"
            )

        if metrics.avg_return < self.config.min_avg_return:
            reasons.append(
                f"平均收益率过低: {metrics.avg_return:.2%} < {self.config.min_avg_return:.2%}"
            )

        if metrics.total_return < self.config.min_total_return:
            reasons.append(
                f"总收益率过低: {metrics.total_return:.2%} < {self.config.min_total_return:.2%}"
            )

        if metrics.avg_trade_size < self.config.min_trade_size:
            reasons.append(
                f"平均交易金额过小: ${metrics.avg_trade_size:.2f} < ${self.config.min_trade_size}"
            )

        if metrics.avg_trade_size > self.config.max_trade_size:
            reasons.append(
                f"平均交易金额过大: ${metrics.avg_trade_size:.2f} > ${self.config.max_trade_size}"
            )

        if metrics.trading_days < self.config.min_trading_days:
            reasons.append(
                f"交易天数过少: {metrics.trading_days} < {self.config.min_trading_days}"
            )

        if metrics.daily_frequency > self.config.max_trading_frequency:
            reasons.append(
                f"交易频率过高: {metrics.daily_frequency:.2f} > {self.config.max_trading_frequency}"
            )

        if metrics.uniq_tokens < self.config.min_uniq_tokens:
            reasons.append(
                f"交易代币种类过少: {metrics.uniq_tokens} < {self.config.min_uniq_tokens}"
            )

        if metrics.rug_pull_ratio > self.config.max_rug_pull_ratio:
            reasons.append(
                f"Rug pull比例过高: {metrics.rug_pull_ratio:.2%} > {self.config.max_rug_pull_ratio:.2%}"
            )

        if metrics.avg_hold_time < self.config.min_hold_time_hours:
            reasons.append(
                f"平均持仓时间过短: {metrics.avg_hold_time:.2f}h < {self.config.min_hold_time_hours}h"
            )

        is_smart_money = len(reasons) == 0
        reason = "通过所有检查" if is_smart_money else "; ".join(reasons)

        return is_smart_money, reason


async def analyze_smart_money(
    wallet_address: str, config: SmartMoneyConfig = None
) -> Dict:
    """分析单个钱包是否为聪明钱"""
    config = config or SmartMoneyConfig()

    async with SolanaSmartMoneyAnalyzer(config) as analyzer:
        is_smart_money, metrics, reason = await analyzer.analyze_wallet(wallet_address)

        result = {
            "wallet_address": wallet_address,
            "is_smart_money": is_smart_money,
            "reason": reason,
            "metrics": metrics.__dict__ if metrics else None,
            "config": config.__dict__,
            "analysis_time": datetime.now().isoformat(),
        }

        return result


async def batch_analyze_wallets(
    wallet_addresses: List[str], config: SmartMoneyConfig = None
) -> List[Dict]:
    """批量分析多个钱包"""
    config = config or SmartMoneyConfig()
    results = []

    async with SolanaSmartMoneyAnalyzer(config) as analyzer:
        for wallet_address in wallet_addresses:
            try:
                result = await analyze_smart_money(wallet_address, config)
                results.append(result)

                # 避免请求过于频繁
                await asyncio.sleep(1)

            except Exception as e:
                logger.error(f"分析钱包失败 {wallet_address}: {e}")
                results.append(
                    {
                        "wallet_address": wallet_address,
                        "is_smart_money": False,
                        "reason": f"分析失败: {str(e)}",
                        "metrics": None,
                        "config": config.__dict__,
                        "analysis_time": datetime.now().isoformat(),
                    }
                )

    return results


def save_results(results: List[Dict], filename: str = None):
    """保存分析结果"""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"smart_money_analysis_{timestamp}.json"

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    logger.info(f"结果已保存到: {filename}")


async def main():
    """主函数示例"""
    # 配置参数
    config = SmartMoneyConfig(
        min_win_rate=0.65,
        min_avg_return=0.15,
        min_total_return=0.8,
        min_trades=30,
        max_trades=500,
        min_wallet_value=5000,
        max_wallet_value=500000,
        min_trade_size=200,
        max_trade_size=20000,
        min_trading_days=20,
        max_trading_frequency=8,
        min_uniq_tokens=8,
        max_rug_pull_ratio=0.08,
        min_hold_time_hours=2,
    )

    # 示例钱包地址
    wallet_addresses = [
        "CreQJ2t94QK5dsxUZGXfPJ8Nx7wA9LHr5chxjSMkbNft",
    ]

    # 分析钱包
    results = await batch_analyze_wallets(wallet_addresses, config)

    # 打印结果
    for result in results:
        print(f"\n钱包: {result['wallet_address']}")
        print(f"是否为聪明钱: {result['is_smart_money']}")
        print(f"原因: {result['reason']}")

        if result["metrics"]:
            metrics = result["metrics"]
            print(f"总交易数: {metrics['total_trades']}")
            print(f"胜率: {metrics['win_rate']:.2%}")
            print(f"平均收益率: {metrics['avg_return']:.2%}")
            print(f"总收益率: {metrics['total_return']:.2%}")
            print(f"钱包价值: ${metrics['wallet_value_usd']:.2f}")
            print(f"平均交易金额: ${metrics['avg_trade_size']:.2f}")
            print(f"交易天数: {metrics['trading_days']}")
            print(f"日交易频率: {metrics['daily_frequency']:.2f}")
            print(f"交易代币种类: {metrics['uniq_tokens']}")
            print(f"Sharpe比率: {metrics['sharpe_ratio']:.2f}")
            print(f"最大回撤: {metrics['max_drawdown']:.2%}")

    # 保存结果
    save_results(results)


if __name__ == "__main__":
    asyncio.run(main())
