import ccxt
import pandas as pd
import requests
from datetime import datetime
import logging
import sys
import os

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
                price_precision = None
                amount_precision = None
                min_qty = None
                max_qty = None
                min_price = None
                max_price = None

                for filter_info in symbol_info.get("filters", []):
                    if filter_info["filterType"] == "PRICE_FILTER":
                        min_price = float(filter_info["minPrice"])
                        max_price = float(filter_info["maxPrice"])
                        # 计算价格精度
                        tick_size = float(filter_info["tickSize"])
                        price_precision = len(str(tick_size).split(".")[-1].rstrip("0"))
                    elif filter_info["filterType"] == "LOT_SIZE":
                        min_qty = float(filter_info["minQty"])
                        max_qty = float(filter_info["maxQty"])
                        # 计算数量精度
                        step_size = float(filter_info["stepSize"])
                        amount_precision = len(
                            str(step_size).split(".")[-1].rstrip("0")
                        )

                # 获取24小时交易量和交易额
                symbol_name = symbol_info["symbol"]
                ticker_info = ticker_data.get(symbol_name, {})
                volume_24h = float(ticker_info.get("volume", 0))  # 24小时交易量
                quote_volume_24h = float(
                    ticker_info.get("quoteVolume", 0)
                )  # 24小时交易额(USDT)

                # 获取上市时间
                listing_time = listing_time = datetime.fromtimestamp(
                    symbol_info["onboardDate"] / 1000
                ).strftime("%Y-%m-%d")

                symbols_data.append(
                    {
                        "symbol": f"{symbol_info['baseAsset']}{symbol_info['quoteAsset']}",
                        "base": symbol_info["baseAsset"],
                        "quote": symbol_info["quoteAsset"],
                        "active": symbol_info["status"] == "TRADING",
                        "type": "future",
                        "contract": "perpetual",
                        "contractSize": None,
                        "precision_amount": amount_precision,
                        "precision_price": price_precision,
                        "limits_amount_min": min_qty,
                        "limits_amount_max": max_qty,
                        "limits_price_min": min_price,
                        "limits_price_max": max_price,
                        "volume_24h": volume_24h,
                        "quote_volume_24h": quote_volume_24h,
                        "listing_date": listing_time,
                        "info": symbol_info["symbol"],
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
    df_filtered = df[df["listing_date"] < "2024-05-01"]
    # top_n = int(len(df_filtered) * 0.8)
    # top_n = 200
    df_sorted = (
        df_filtered.sort_values("quote_volume_24h", ascending=False)
        # .head(top_n)
        .reset_index(drop=True)
    )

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
