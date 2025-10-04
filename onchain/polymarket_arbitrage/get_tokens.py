#!/usr/bin/env python3
"""
Polymarket数据获取脚本
根据给定的slug_id列表，获取事件数据并解析出markets的slug和token_id
"""

import requests
import json
from typing import Dict, List


def get_polymarket_event_data(slug_ids: List[str]) -> Dict[str, Dict[str, List[str]]]:
    """
    获取Polymarket事件数据并解析出所需格式

    Args:
        slug_ids: 事件slug ID列表

    Returns:
        {event_slug: {market_slug: [token_id1, token_id2], ...}, ...} 格式的字典
    """
    base_url = "https://gamma-api.polymarket.com"
    result = {}

    for slug_id in slug_ids:
        print(f"正在获取事件: {slug_id}")

        try:
            # 发送GET请求
            url = f"{base_url}/events/slug/{slug_id}"
            response = requests.get(url, timeout=30)
            response.raise_for_status()

            # 解析JSON数据
            event_data = response.json()

            # 提取markets数据
            markets_data = {}
            if "markets" in event_data:
                for market in event_data["markets"]:
                    market_slug = market.get("slug", "")
                    clob_token_ids = market.get("clobTokenIds", [])

                    # 确保token_ids是列表格式，去除字符串转义
                    if isinstance(clob_token_ids, str):
                        try:
                            clob_token_ids = json.loads(clob_token_ids)
                        except json.JSONDecodeError:
                            clob_token_ids = []

                    if market_slug and clob_token_ids:
                        markets_data[market_slug] = clob_token_ids
                        print(f"  市场: {market_slug} -> {len(clob_token_ids)} 个token")

            if markets_data:
                result[slug_id] = markets_data
                print(f"事件 {slug_id} 解析完成，包含 {len(markets_data)} 个市场")
            else:
                print(f"事件 {slug_id} 没有有效的市场数据")

        except Exception as e:
            print(f"获取事件 {slug_id} 失败: {e}")
            continue

    return result


def main():
    """主函数示例"""
    # 示例slug IDs
    slug_ids = [
        # "mlb-det-cle-2025-10-01",
        # "mlb-sd-chc-2025-10-01",
        # "mlb-bos-nyy-2025-10-01",
        # "mlb-cin-lad-2025-10-01",
        # "uel-lud-bet-2025-10-02",
        # "nfl-sf-la-2025-10-02",
        # "mlb-det-cle-2025-10-02",
        # "mlb-sd-chc-2025-10-02",
        # "mlb-bos-nyy-2025-10-02",
        # "nba-phx-lal-2025-10-03",
        # "epl-bou-ful-2025-10-03",
        # "arg-tig-def-2025-10-03",
        # buy only
        "sea-laz-tor-2025-10-04",
        "sea-par-lec-2025-10-04",
        "bun-dor-lei-2025-10-04",
        "bun-wer-pau-2025-10-04",
        "lal-gir-val-2025-10-04",
        "epl-che-liv-2025-10-04",
        "nba-nyk-phi-2025-10-04",
        "fl1-met-olm-2025-10-04",
        "lal-rea-vil-2025-10-04",
        "mlb-chc-mil-2025-10-04",
        "mlb-nyy-tor-2025-10-04",
        "mlb-det-sea-2025-10-04",
    ]
    # slug_ids = [
    #     "lol-misa-esports-partizan-sangal-2025-10-01",
    #     "lol-vitalitybee-geekay-2025-10-01",
    #     "lol-team-orange-gaming-galions-2025-10-01",
    # ]

    # 获取数据
    events_data = get_polymarket_event_data(slug_ids)

    print("\n最终结果:")
    print(json.dumps(events_data, indent=2, ensure_ascii=False))

    return events_data


if __name__ == "__main__":
    result = main()
