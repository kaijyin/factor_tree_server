import ccxt
import pandas as pd
import requests
from datetime import datetime
import logging
import sys
import os
import math

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 设置日志
logger = logging.getLogger(__name__)


def get_binance_perpetual_symbols():
    """
    获取币安永续期货合约列表

    Returns:
        pd.DataFrame: 包含合约信息的DataFrame
    """
    # 使用代理配置
    proxies = (
        {"http": config.proxy_url, "https": config.proxy_url}
        if hasattr(config, "proxy_url")
        else None
    )

    try:
        logger.info("尝试直接调用币安API...")
        url = "https://fapi.binance.com/fapi/v1/exchangeInfo"

        session = requests.Session()
        if proxies:
            session.proxies.update(proxies)

        response = session.get(url, timeout=30)
        response.raise_for_status()

        data = response.json()
        symbols_data = []

        # 获取24小时交易量数据
        logger.info("获取24小时交易数据...")
        ticker_url = "https://fapi.binance.com/fapi/v1/ticker/24hr"
        ticker_response = session.get(ticker_url, timeout=30)
        ticker_response.raise_for_status()
        ticker_data = {item["symbol"]: item for item in ticker_response.json()}

        for symbol_info in data["symbols"]:
            if (
                symbol_info["contractType"] == "PERPETUAL"
                and symbol_info["status"] == "TRADING"
                and symbol_info["quoteAsset"] == "USDT"
            ):
                print(symbol_info)

                # 获取价格和数量精度
                min_notional = None  # 最小下单金额
                market_min_qty = None  # 市价单最小数量
                market_step_size = None  # 市价单步进

                for filter_info in symbol_info.get("filters", []):
                    # 计算数量精度
                    if filter_info["filterType"] == "MIN_NOTIONAL":
                        min_notional = float(filter_info["notional"])
                    if filter_info["filterType"] == "MARKET_LOT_SIZE":
                        market_min_qty = float(filter_info.get("minQty", 0))
                        market_step_size = float(filter_info.get("stepSize", 0))

                # 获取24小时交易量和交易额
                symbol_name = symbol_info["symbol"]
                ticker_info = ticker_data.get(symbol_name, {})
                quote_volume_24h = float(
                    ticker_info.get("quoteVolume", 0)
                )  # 24小时交易额(USDT)
                price = float(ticker_info.get("lastPrice", 0))  # 最新价格

                # 获取上市时间
                listing_time = listing_time = datetime.fromtimestamp(
                    symbol_info["onboardDate"] / 1000
                ).strftime("%Y-%m-%d")

                # 计算满足所有约束的最小合法成交量
                valid_min_qty = None
                if (
                    market_min_qty is not None
                    and market_step_size is not None
                    and min_notional is not None
                    and price > 0
                ):
                    # 首先计算满足最小名义价值的数量
                    qty_for_notional = min_notional / price
                    # 取最小数量和名义价值要求的较大值
                    min_qty_required = max(market_min_qty, qty_for_notional)
                    # 向上取整到最近的步进倍数
                    if market_step_size > 0:
                        steps = math.ceil(min_qty_required / market_step_size)
                        valid_min_qty = round(steps * market_step_size, 5)

                symbols_data.append(
                    {
                        "symbol": f"{symbol_info['baseAsset']}{symbol_info['quoteAsset']}",
                        "quote": symbol_info["quoteAsset"],
                        "type": "future",
                        "price": price,  # 最新价格
                        "min_notional": min_notional,  # 最小下单金额(USDT)
                        "market_min_qty": market_min_qty,
                        "market_step_size": market_step_size,
                        "valid_min_qty": valid_min_qty,  # 满足所有约束的最小合法成交量
                        "quote_volume_24h": quote_volume_24h,
                        "listing_date": listing_time,
                    }
                )

        df = pd.DataFrame(symbols_data)
        logger.info(f"通过API获取到 {len(df)} 个永续期货合约")

    except Exception as e2:
        logger.error(f"直接调用API也失败: {e2}")
        raise e2

    return df


def save_symbols_to_csv(df, filename="symbols.csv"):
    """
    保存合约信息到CSV文件

    Args:
        df: 包含合约信息的DataFrame
        filename: 保存的文件名
    """
    filepath = os.path.join(config.repositorydir, filename)

    # 保留listing_date在20240501之前上市的币，取成交量前80%，并按成交量排序
    df_filtered = df[df["listing_date"] < "2025-09-01"]
    df_sorted = df_filtered.sort_values(
        "quote_volume_24h", ascending=False
    ).reset_index(drop=True)

    # 保存到CSV
    df_sorted.to_csv(filepath, index=False, encoding="utf-8")
    # 显示统计信息
    logger.info(f"总共 {len(df_sorted)} 个永续期货合约")
    print(list(df_sorted["symbol"]))

    return filepath


if __name__ == "__main__":
    try:
        # 获取币安永续期货合约列表
        logger.info("正在获取币安永续期货合约列表...")
        symbols_df = get_binance_perpetual_symbols()

        # 保存到CSV文件
        csv_path = save_symbols_to_csv(symbols_df)

        print(f"\n合约信息已保存到: {csv_path}")
        print(f"您可以从这些合约中选择更新config.py中的symbols配置")

    except Exception as e:
        logger.error(f"获取合约信息失败: {e}")
        sys.exit(1)
