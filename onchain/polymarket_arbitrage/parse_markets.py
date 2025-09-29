#!/usr/bin/env python3
"""
Polymarket 市场解析脚本
解析所有可用的预测市场数据，包括市场状态、代币价格、事件信息等
"""

import requests
import json
import time
from datetime import datetime
from typing import Dict, List, Optional
import pandas as pd


class PolymarketParser:
    """Polymarket 市场数据解析器"""

    def __init__(self):
        self.base_url = "https://gamma-api.polymarket.com"
        self.markets_endpoint = "/markets"
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
        )

    def fetch_all_markets(self) -> List[Dict]:
        """
        一次性获取所有市场数据

        Returns:
            包含所有市场数据的列表
        """
        url = f"{self.base_url}{self.markets_endpoint}"

        try:
            print("正在获取所有市场数据...")
            response = self.session.get(url, timeout=60)
            response.raise_for_status()
            markets_data = response.json()

            # Gamma API 直接返回市场列表，不需要分页
            if isinstance(markets_data, list):
                print(f"成功获取 {len(markets_data)} 个市场")
                return markets_data
            else:
                print(f"意外的响应格式: {type(markets_data)}")
                return []

        except requests.exceptions.RequestException as e:
            print(f"请求失败: {e}")
            return []

    def parse_market_data(self, market: Dict) -> Dict:
        """
        解析单个市场数据

        Args:
            market: 原始市场数据字典

        Returns:
            解析后的市场数据
        """
        # 基础市场信息 - 根据 Gamma API 文档调整字段名
        parsed = {
            "id": market.get("id", ""),
            "slug": market.get("slug", ""),
            "question": market.get("question", ""),
            "description": market.get("description", ""),
            "conditionId": market.get("conditionId", ""),
            "questionID": market.get("questionID", ""),
            # 市场状态
            "active": market.get("active", False),
            "closed": market.get("closed", False),
            "archived": market.get("archived", False),
            "acceptingOrders": market.get("acceptingOrders", False),
            "enableOrderBook": market.get("enableOrderBook", False),
            # 时间信息
            "endDateIso": market.get("endDateIso", ""),
            "startDateIso": market.get("startDateIso", ""),
            "gameStartTime": market.get("gameStartTime", ""),
            # 交易配置
            "orderMinSize": market.get("orderMinSize", 0),
            "orderPriceMinTickSize": market.get("orderPriceMinTickSize", 0),
            "makerBaseFee": market.get("makerBaseFee", 0),
            "takerBaseFee": market.get("takerBaseFee", 0),
            # 市场类型和特性
            "marketType": market.get("marketType", ""),
            "category": market.get("category", ""),
            "new": market.get("new", False),
            "featured": market.get("featured", False),
            "restricted": market.get("restricted", False),
            # 流动性和交易量
            "volume": market.get("volume", ""),
            "liquidity": market.get("liquidity", ""),
            "volumeNum": market.get("volumeNum", 0),
            "liquidityNum": market.get("liquidityNum", 0),
            "volume24hr": market.get("volume24hr", 0),
            # 媒体资源
            "icon": market.get("icon", ""),
            "image": market.get("image", ""),
            # 结果和价格
            "outcomes": market.get("outcomes", ""),
            "outcomePrices": market.get("outcomePrices", ""),
            "clobTokenIds": market.get("clobTokenIds", ""),
        }

        # 解析价格信息 - Gamma API 中价格以字符串形式存储
        try:
            if parsed["outcomePrices"]:
                # 尝试解析价格字符串，格式可能是 JSON 数组
                import json

                prices = (
                    json.loads(parsed["outcomePrices"])
                    if isinstance(parsed["outcomePrices"], str)
                    else parsed["outcomePrices"]
                )
                parsed["parsed_prices"] = prices
        except (json.JSONDecodeError, TypeError):
            parsed["parsed_prices"] = []

        # 解析结果信息
        try:
            if parsed["outcomes"]:
                outcomes = (
                    json.loads(parsed["outcomes"])
                    if isinstance(parsed["outcomes"], str)
                    else parsed["outcomes"]
                )
                parsed["parsed_outcomes"] = outcomes
        except (json.JSONDecodeError, TypeError):
            parsed["parsed_outcomes"] = []

        # 计算衍生字段
        parsed["has_prices"] = bool(parsed["parsed_prices"])
        parsed["outcome_count"] = (
            len(parsed["parsed_outcomes"]) if parsed["parsed_outcomes"] else 0
        )

        return parsed

    def get_all_markets(self) -> List[Dict]:
        """
        获取所有市场数据

        Returns:
            所有市场的列表
        """
        # 直接获取所有市场数据
        raw_markets = self.fetch_all_markets()

        if not raw_markets:
            print("未获取到任何市场数据")
            return []

        print("开始解析市场数据...")

        # 解析市场数据
        all_markets = []
        for i, market in enumerate(raw_markets):
            try:
                parsed_market = self.parse_market_data(market)
                all_markets.append(parsed_market)

                # 每解析1000个市场显示一次进度
                if (i + 1) % 1000 == 0:
                    print(f"已解析 {i + 1}/{len(raw_markets)} 个市场")

            except Exception as e:
                print(f"解析第 {i+1} 个市场时出错: {e}")
                continue

        print(f"成功解析了 {len(all_markets)} 个市场")
        return all_markets

    def analyze_markets(self, markets: List[Dict]) -> Dict:
        """
        分析市场数据统计

        Args:
            markets: 市场数据列表

        Returns:
            统计分析结果
        """
        if not markets:
            return {}

        # 基础统计
        total_markets = len(markets)
        active_markets = sum(1 for m in markets if m["active"])
        closed_markets = sum(1 for m in markets if m["closed"])
        archived_markets = sum(1 for m in markets if m["archived"])
        accepting_orders = sum(1 for m in markets if m["acceptingOrders"])
        enable_order_book = sum(1 for m in markets if m["enableOrderBook"])

        # 市场类型统计
        featured_markets = sum(1 for m in markets if m["featured"])
        new_markets = sum(1 for m in markets if m["new"])
        restricted_markets = sum(1 for m in markets if m["restricted"])

        # 价格和流动性统计
        markets_with_prices = sum(1 for m in markets if m["has_prices"])

        # 交易量统计
        volumes = [
            m["volumeNum"]
            for m in markets
            if m["volumeNum"] is not None and m["volumeNum"] > 0
        ]
        avg_volume = sum(volumes) / len(volumes) if volumes else 0

        # 流动性统计
        liquidities = [
            m["liquidityNum"]
            for m in markets
            if m["liquidityNum"] is not None and m["liquidityNum"] > 0
        ]
        avg_liquidity = sum(liquidities) / len(liquidities) if liquidities else 0

        # 分类统计
        categories = {}
        market_types = {}
        for market in markets:
            if market["category"]:
                categories[market["category"]] = (
                    categories.get(market["category"], 0) + 1
                )
            if market["marketType"]:
                market_types[market["marketType"]] = (
                    market_types.get(market["marketType"], 0) + 1
                )

        return {
            "total_markets": total_markets,
            "active_markets": active_markets,
            "closed_markets": closed_markets,
            "archived_markets": archived_markets,
            "accepting_orders": accepting_orders,
            "enable_order_book": enable_order_book,
            "featured_markets": featured_markets,
            "new_markets": new_markets,
            "restricted_markets": restricted_markets,
            "markets_with_prices": markets_with_prices,
            "avg_volume": round(avg_volume, 2),
            "avg_liquidity": round(avg_liquidity, 2),
            "top_categories": sorted(
                categories.items(), key=lambda x: x[1], reverse=True
            )[:10],
            "top_market_types": sorted(
                market_types.items(), key=lambda x: x[1], reverse=True
            )[:10],
        }

    def save_to_files(self, markets: List[Dict], output_dir: str = "."):
        """
        保存数据到文件

        Args:
            markets: 市场数据
            output_dir: 输出目录
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 保存为 JSON
        json_file = f"{output_dir}/polymarket_markets_{timestamp}.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(markets, f, ensure_ascii=False, indent=2)
        print(f"JSON 数据已保存到: {json_file}")

        # 保存为 CSV
        if markets:
            df = pd.DataFrame(markets)

            # 处理嵌套字段 - 将列表和字典字段转换为字符串
            for col in df.columns:
                if df[col].dtype == "object":
                    df[col] = df[col].apply(
                        lambda x: str(x) if isinstance(x, (list, dict)) else x
                    )

            csv_file = f"{output_dir}/polymarket_markets_{timestamp}.csv"
            df.to_csv(csv_file, index=False, encoding="utf-8-sig")
            print(f"CSV 数据已保存到: {csv_file}")

            # 创建简化版本的 CSV（只包含关键字段）
            key_fields = [
                "id",
                "slug",
                "question",
                "category",
                "marketType",
                "active",
                "closed",
                "enableOrderBook",
                "acceptingOrders",
                "volumeNum",
                "liquidityNum",
                "volume24hr",
            ]

            simple_df = df[[col for col in key_fields if col in df.columns]]
            simple_csv = f"{output_dir}/polymarket_markets_simple_{timestamp}.csv"
            simple_df.to_csv(simple_csv, index=False, encoding="utf-8-sig")
            print(f"简化 CSV 数据已保存到: {simple_csv}")


def main():
    """主函数"""
    print("=" * 60)
    print("Polymarket 市场解析器")
    print("=" * 60)

    # 创建解析器实例
    parser = PolymarketParser()

    try:
        # 获取所有市场数据
        markets = parser.get_all_markets()

        if not markets:
            print("未获取到任何市场数据")
            return

        # 分析数据
        print("\n" + "=" * 40)
        print("市场数据分析")
        print("=" * 40)

        analysis = parser.analyze_markets(markets)
        for key, value in analysis.items():
            if key == "top_tags":
                print(f"{key}: {value[:5]}")  # 只显示前5个标签
            else:
                print(f"{key}: {value}")

        # 保存数据
        print("\n" + "=" * 40)
        print("保存数据")
        print("=" * 40)

        parser.save_to_files(markets)

        # 显示一些示例市场
        print("\n" + "=" * 40)
        print("示例市场数据")
        print("=" * 40)

        active_markets = [m for m in markets if m["active"] and not m["closed"]][:5]
        for i, market in enumerate(active_markets, 1):
            print(f"\n{i}. {market['question']}")
            print(f"   ID: {market['id']}")
            print(f"   分类: {market['category']}")
            print(f"   状态: {'活跃' if market['active'] else '非活跃'}")
            print(f"   接受订单: {'是' if market['acceptingOrders'] else '否'}")
            print(f"   交易量: {market['volumeNum']}")
            if market["parsed_outcomes"] and market["parsed_prices"]:
                for j, (outcome, price) in enumerate(
                    zip(market["parsed_outcomes"], market["parsed_prices"])
                ):
                    print(f"   结果{j+1}: {outcome} - 价格: {price}")

    except Exception as e:
        print(f"解析过程中发生错误: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
