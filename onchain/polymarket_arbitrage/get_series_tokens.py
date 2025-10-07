#!/usr/bin/env python3
"""
Polymarket系列数据获取脚本
根据给定的series_id和event_week，获取事件数据并解析出markets的slug和token_id
"""

import requests
import json
from typing import Dict, List, Optional


def get_polymarket_series_data(
    series_id: str, event_week: int, limit: int = 300, focus=True
) -> Dict[str, Dict[str, List[str]]]:
    """
    获取Polymarket系列数据并解析出所需格式

    Args:
        series_id: 系列ID
        event_week: 事件周数
        limit: 限制返回的事件数量，默认300

    Returns:
        {event_slug: {market_slug: [token_id1, token_id2], ...}, ...} 格式的字典
    """
    base_url = "https://gamma-api.polymarket.com"

    # 构建请求URL
    url = f"{base_url}/events?series_id={series_id}&limit={limit}&event_week={event_week}&include_chat=true&closed=false"

    print(f"正在获取系列数据:")
    print(f"  Series ID: {series_id}")
    print(f"  Event Week: {event_week}")
    print(f"  URL: {url}")

    result = {}

    try:
        # 发送GET请求
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        # 解析JSON数据
        events_data = response.json()

        print(f"成功获取 {len(events_data)} 个事件")

        # 处理每个事件
        for event in events_data:
            event_slug = event.get("slug", "")
            event_title = event.get("title", "")

            if not event_slug:
                continue

            # print(f"\n处理事件: {event_slug} - {event_title}")

            # 提取markets数据
            markets_data = {}
            if "markets" in event:
                for market in event["markets"]:
                    market_slug = market.get("slug", "")
                    if market_slug != event_slug and focus:
                        continue
                    market_question = market.get("question", "")
                    clob_token_ids = market.get("clobTokenIds", [])

                    # 确保token_ids是列表格式，去除字符串转义
                    if isinstance(clob_token_ids, str):
                        try:
                            clob_token_ids = json.loads(clob_token_ids)
                        except json.JSONDecodeError:
                            clob_token_ids = []

                    if market_slug and clob_token_ids:
                        markets_data[market_slug] = clob_token_ids

            if markets_data:
                result[event_slug] = markets_data
            else:
                print(f"事件 {event_slug} 没有有效的市场数据")

    except Exception as e:
        print(f"获取系列数据失败: {e}")
        return {}

    return result


def get_series_info(series_id: str) -> Optional[Dict]:
    """
    获取系列基本信息

    Args:
        series_id: 系列ID

    Returns:
        系列信息字典
    """
    base_url = "https://gamma-api.polymarket.com"
    url = f"{base_url}/series/{series_id}"

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"获取系列信息失败: {e}")
        return None


def main():
    """主函数"""
    series_id = "10187"
    # series_id = "3"
    event_week = 28

    events = {
        # 橄榄球
        "nfl": {
            "series_id": "10187",
            "event_week": 6,
        },
        "mlb": {
            "series_id": "3",
            "event_week": 29,
        },
        "nhl": {
            "series_id": "10346",
            "event_week": 1,
        },
        "nba": {
            "series_id": "10345",
            "event_week": 2,
        },
    }

    print("Polymarket系列数据获取工具")

    seriese_events_data = {}

    for series_name, series_info in events.items():
        series_id = series_info["series_id"]
        event_week = series_info["event_week"]
        # 获取系列信息
        series_info = get_series_info(series_id)
        if series_info:
            print(f"系列名称: {series_name}, 系列ID: {series_id}, 事件周: {event_week}")
            print(f"系列名称: {series_info.get('title', 'Unknown')}")
            print(f"系列类型: {series_info.get('seriesType', 'Unknown')}")
            print(f"是否活跃: {series_info.get('active', False)}")
            print(f"总流动性: {series_info.get('liquidity', 0):,.2f}")
            print(f"总交易量: {series_info.get('volume', 0):,.2f}")

        # 获取事件数据
        events = get_polymarket_series_data(series_id, event_week)
        seriese_events_data[series_name] = events

    if seriese_events_data:
        # 统计信息
        total_series = len(seriese_events_data)
        total_events = sum(len(events) for events in seriese_events_data.values())

        total_markets = sum(
            len(markets)
            for events in seriese_events_data.values()
            for markets in events.values()
        )
        total_tokens = sum(
            len(tokens)
            for events in seriese_events_data.values()
            for markets in events.values()
            for tokens in markets.values()
        )
        print(f"总系列数: {total_series}")
        print(f"总事件数: {total_events}")
        print(f"总市场数: {total_markets}")
        print(f"总Token数: {total_tokens}")

        # print("\n详细数据:")
        print(json.dumps(seriese_events_data, indent=2, ensure_ascii=False))

        # 生成Python代码格式的输出
        # print("token_ids = [")
        # for series_name, events in seriese_events_data.items():
        #     print(f"    # {series_name}")
        #     for event_slug, markets in events.items():
        #         print(f"    # {event_slug}")
        #         for market_slug, tokens in markets.items():
        #             for token in tokens:
        #                 print(f'    "{token}",')
        # print("]")

    else:
        print("没有获取到有效数据")

    return seriese_events_data


if __name__ == "__main__":
    result = main()
