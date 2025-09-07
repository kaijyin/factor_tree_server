#!/usr/bin/env python3
"""
聪明钱识别API接口
提供简单的函数接口来识别聪明钱钱包
"""

import asyncio
import json
import logging
from typing import List, Dict, Optional, Union
from datetime import datetime

from smart_money_config import SmartMoneyConfig, get_config
from solana_smart_money import SolanaSmartMoneyAnalyzer, analyze_smart_money, batch_analyze_wallets

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SmartMoneyAPI:
    """聪明钱识别API"""

    def __init__(self, config: Optional[SmartMoneyConfig] = None):
        self.config = config or get_config("moderate")

    async def is_smart_money(self, wallet_address: str) -> Dict:
        """
        判断单个钱包是否为聪明钱

        Args:
            wallet_address: 钱包地址

        Returns:
            Dict: 分析结果
        """
        try:
            result = await analyze_smart_money(wallet_address, self.config)
            return result
        except Exception as e:
            logger.error(f"分析钱包失败 {wallet_address}: {e}")
            return {
                "wallet_address": wallet_address,
                "is_smart_money": False,
                "reason": f"分析失败: {str(e)}",
                "metrics": None,
                "config": self.config.to_dict(),
                "analysis_time": datetime.now().isoformat()
            }

    async def batch_analyze(self, wallet_addresses: List[str]) -> List[Dict]:
        """
        批量分析多个钱包

        Args:
            wallet_addresses: 钱包地址列表

        Returns:
            List[Dict]: 分析结果列表
        """
        try:
            results = await batch_analyze_wallets(wallet_addresses, self.config)
            return results
        except Exception as e:
            logger.error(f"批量分析失败: {e}")
            return []

    def get_smart_money_wallets(self, results: List[Dict]) -> List[Dict]:
        """
        从分析结果中提取聪明钱钱包

        Args:
            results: 分析结果列表

        Returns:
            List[Dict]: 聪明钱钱包列表
        """
        smart_money_wallets = []

        for result in results:
            if result.get("is_smart_money", False):
                smart_money_wallets.append(result)

        return smart_money_wallets

    def get_wallet_ranking(self, results: List[Dict], sort_by: str = "sharpe_ratio") -> List[Dict]:
        """
        对钱包进行排名

        Args:
            results: 分析结果列表
            sort_by: 排序字段 ("sharpe_ratio", "win_rate", "total_return", "avg_return")

        Returns:
            List[Dict]: 排序后的结果列表
        """
        valid_results = [r for r in results if r.get("metrics")]

        if not valid_results:
            return []

        # 按指定字段排序
        if sort_by in ["sharpe_ratio", "win_rate", "total_return", "avg_return"]:
            valid_results.sort(
                key=lambda x: x["metrics"].get(sort_by, 0),
                reverse=True
            )

        return valid_results

    def generate_report(self, results: List[Dict]) -> Dict:
        """
        生成分析报告

        Args:
            results: 分析结果列表

        Returns:
            Dict: 分析报告
        """
        total_wallets = len(results)
        smart_money_count = len(self.get_smart_money_wallets(results))
        smart_money_ratio = smart_money_count / total_wallets if total_wallets > 0 else 0

        # 统计指标
        valid_results = [r for r in results if r.get("metrics")]

        if valid_results:
            avg_win_rate = sum(r["metrics"]["win_rate"] for r in valid_results) / len(valid_results)
            avg_return = sum(r["metrics"]["avg_return"] for r in valid_results) / len(valid_results)
            avg_sharpe = sum(r["metrics"]["sharpe_ratio"] for r in valid_results) / len(valid_results)
            avg_wallet_value = sum(r["metrics"]["wallet_value_usd"] for r in valid_results) / len(valid_results)
        else:
            avg_win_rate = avg_return = avg_sharpe = avg_wallet_value = 0

        # 找出最佳钱包
        best_wallet = None
        if valid_results:
            best_wallet = max(valid_results, key=lambda x: x["metrics"]["sharpe_ratio"])

        report = {
            "summary": {
                "total_wallets": total_wallets,
                "smart_money_count": smart_money_count,
                "smart_money_ratio": smart_money_ratio,
                "analysis_time": datetime.now().isoformat()
            },
            "statistics": {
                "avg_win_rate": avg_win_rate,
                "avg_return": avg_return,
                "avg_sharpe_ratio": avg_sharpe,
                "avg_wallet_value": avg_wallet_value
            },
            "best_wallet": best_wallet,
            "config": self.config.to_dict()
        }

        return report


# 便捷函数
async def quick_check(wallet_address: str, config_template: str = "moderate") -> bool:
    """
    快速检查钱包是否为聪明钱

    Args:
        wallet_address: 钱包地址
        config_template: 配置模板 ("conservative", "moderate", "aggressive")

    Returns:
        bool: 是否为聪明钱
    """
    config = get_config(config_template)
    api = SmartMoneyAPI(config)
    result = await api.is_smart_money(wallet_address)
    return result.get("is_smart_money", False)


async def find_smart_money(wallet_addresses: List[str], config_template: str = "moderate") -> List[str]:
    """
    从钱包列表中找出聪明钱

    Args:
        wallet_addresses: 钱包地址列表
        config_template: 配置模板

    Returns:
        List[str]: 聪明钱钱包地址列表
    """
    config = get_config(config_template)
    api = SmartMoneyAPI(config)
    results = await api.batch_analyze(wallet_addresses)
    smart_money_wallets = api.get_smart_money_wallets(results)
    return [w["wallet_address"] for w in smart_money_wallets]


async def analyze_and_rank(wallet_addresses: List[str], config_template: str = "moderate") -> List[Dict]:
    """
    分析并排名钱包

    Args:
        wallet_addresses: 钱包地址列表
        config_template: 配置模板

    Returns:
        List[Dict]: 按Sharpe比率排序的结果列表
    """
    config = get_config(config_template)
    api = SmartMoneyAPI(config)
    results = await api.batch_analyze(wallet_addresses)
    ranked_results = api.get_wallet_ranking(results, "sharpe_ratio")
    return ranked_results


# 使用示例
async def example_usage():
    """使用示例"""

    # 示例钱包地址
    wallet_addresses = [
        "7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsU",
        "9WzDXwBbmkg8ZTbNMqUxvQRAyrZzDsGYdLVL9zYtAWWM",
        "JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4",
    ]

    print("=== 聪明钱识别示例 ===\n")

    # 1. 快速检查单个钱包
    print("1. 快速检查单个钱包:")
    wallet = wallet_addresses[0]
    is_smart = await quick_check(wallet, "moderate")
    print(f"钱包 {wallet}: {'是' if is_smart else '不是'}聪明钱")

    # 2. 找出所有聪明钱
    print("\n2. 找出所有聪明钱:")
    smart_money_list = await find_smart_money(wallet_addresses, "moderate")
    print(f"聪明钱钱包: {smart_money_list}")

    # 3. 详细分析并排名
    print("\n3. 详细分析并排名:")
    ranked_results = await analyze_and_rank(wallet_addresses, "moderate")

    for i, result in enumerate(ranked_results[:3]):  # 显示前3名
        print(f"\n排名 {i+1}:")
        print(f"  钱包: {result['wallet_address']}")
        print(f"  是否为聪明钱: {result['is_smart_money']}")

        if result.get("metrics"):
            metrics = result["metrics"]
            print(f"  Sharpe比率: {metrics['sharpe_ratio']:.2f}")
            print(f"  胜率: {metrics['win_rate']:.2%}")
            print(f"  平均收益率: {metrics['avg_return']:.2%}")
            print(f"  总收益率: {metrics['total_return']:.2%}")
            print(f"  钱包价值: ${metrics['wallet_value_usd']:.2f}")

    # 4. 生成报告
    print("\n4. 生成分析报告:")
    config = get_config("moderate")
    api = SmartMoneyAPI(config)
    results = await api.batch_analyze(wallet_addresses)
    report = api.generate_report(results)

    print(f"总钱包数: {report['summary']['total_wallets']}")
    print(f"聪明钱数量: {report['summary']['smart_money_count']}")
    print(f"聪明钱比例: {report['summary']['smart_money_ratio']:.2%}")
    print(f"平均胜率: {report['statistics']['avg_win_rate']:.2%}")
    print(f"平均收益率: {report['statistics']['avg_return']:.2%}")
    print(f"平均Sharpe比率: {report['statistics']['avg_sharpe_ratio']:.2f}")


if __name__ == "__main__":
    asyncio.run(example_usage())
