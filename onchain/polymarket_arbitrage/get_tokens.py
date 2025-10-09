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
        "caf-som-alg-2025-10-09",
        "caf-lbr-nam-2025-10-09",
        "caf-bot-uga-2025-10-09",
        "caf-mal-eqg-2025-10-09",
    ]
    {
        "caf-som-alg-2025-10-09": {
            "caf-som-alg-2025-10-09-alg": [
                "69413724574370190637792635219297472256731983203195236497438837500068601777541",
            ],
            "caf-som-alg-2025-10-09-draw": [
                "103729730916468568836491828077939612964075563177482467424885438386069904951367",
            ],
            "caf-som-alg-2025-10-09-som": [
                "57527283336714528708641908658509703511975842509568953829918215896011032858752",
            ],
        },
        "caf-lbr-nam-2025-10-09": {
            "caf-lbr-nam-2025-10-09-lbr": [
                "12001051337104701147001472376792017630532712436167555062121399156150329905692",
            ],
            "caf-lbr-nam-2025-10-09-nam": [
                "42420882289300685319571077703744583589964998304612916582650028298504997767906",
            ],
            "caf-lbr-nam-2025-10-09-draw": [
                "104880686980340780571470066101570560023361788629253008282090769658773982375601",
            ],
        },
        "caf-bot-uga-2025-10-09": {
            "caf-bot-uga-2025-10-09-draw": [
                "19250662576248185277088321251546723050777664356913480568757752806878861898132",
            ],
            "caf-bot-uga-2025-10-09-bot": [
                "52158271231516610498663941257284735576470945328808715961257116217859984553610",
            ],
            "caf-bot-uga-2025-10-09-uga": [
                "31620061673358817358535650627329805250407740062682778620742881505591263953894",
            ],
        },
        "caf-mal-eqg-2025-10-09": {
            "caf-mal-eqg-2025-10-09-draw": [
                "59756462131680099747236890205122394056546984366636141777465281508353864016904",
            ],
            "caf-mal-eqg-2025-10-09-mal": [
                "94504898218852886407250197712118872520160446341334505320600395150546487087665",
            ],
            "caf-mal-eqg-2025-10-09-eqg": [
                "105115310197800047818728948416855315965959867584913213373816667646751773963396",
            ],
        },
    }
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
