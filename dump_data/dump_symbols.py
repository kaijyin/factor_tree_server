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

                # 计算每分钟平均交易额
                avg_amount_per_minute = (
                    quote_volume_24h / (24 * 60) if quote_volume_24h > 0 else 0
                )

                # 获取上市时间
                listing_time = listing_time = datetime.fromtimestamp(
                    symbol_info["onboardDate"] / 1000
                ).strftime("%Y-%m-%d")

                # 计算满足所有约束的最小合法成交量（张数）
                # Binance: ct_val=1，张数 = 币数
                valid_min_qty = None
                if (
                    market_min_qty is not None
                    and market_step_size is not None
                    and min_notional is not None
                    and price > 0
                ):
                    # 首先计算满足最小名义价值的数量（币数）
                    qty_for_notional = min_notional / price
                    # 取最小数量和名义价值要求的较大值（都是币数，对于Binance币数=张数）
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
                        "ct_val": 1.0,  # 合约面值（1张合约 = ctVal个币）
                        "quote_volume_24h": quote_volume_24h,
                        "avg_amount_per_minute": avg_amount_per_minute,  # 每分钟平均交易额(USDT)
                        "listing_date": listing_time,
                    }
                )

        df = pd.DataFrame(symbols_data)
        logger.info(f"通过API获取到 {len(df)} 个永续期货合约")

    except Exception as e2:
        logger.error(f"直接调用API也失败: {e2}")
        raise e2

    return df


def get_okx_perpetual_symbols():
    """
    获取OKX永续期货合约列表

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
        logger.info("尝试调用OKX API...")

        session = requests.Session()
        if proxies:
            session.proxies.update(proxies)

        # 获取交易对基本信息
        instruments_url = "https://www.okx.com/api/v5/public/instruments?instType=SWAP"
        response = session.get(instruments_url, timeout=30)
        response.raise_for_status()

        instruments_data = response.json()
        if instruments_data.get("code") != "0":
            raise Exception(f"OKX API返回错误: {instruments_data.get('msg')}")

        # 获取24小时ticker数据
        logger.info("获取24小时交易数据...")
        ticker_url = "https://www.okx.com/api/v5/market/tickers?instType=SWAP"
        ticker_response = session.get(ticker_url, timeout=30)
        ticker_response.raise_for_status()

        ticker_data_raw = ticker_response.json()
        if ticker_data_raw.get("code") != "0":
            raise Exception(f"OKX Ticker API返回错误: {ticker_data_raw.get('msg')}")

        # 构建ticker字典
        ticker_data = {item["instId"]: item for item in ticker_data_raw.get("data", [])}

        symbols_data = []

        for inst in instruments_data.get("data", []):
            # 只处理USDT永续合约
            if inst.get("settleCcy") == "USDT" and inst.get("state") == "live":
                inst_id = inst["instId"]  # 例如: BTC-USDT-SWAP

                # 从instId解析symbol名称：BTC-USDT-SWAP -> BTCUSDT
                # instId格式: BASE-QUOTE-SWAP
                parts = inst_id.split("-")
                if len(parts) >= 3:
                    base_ccy = parts[0]  # BTC
                    quote_ccy = parts[1]  # USDT
                    symbol = f"{base_ccy}{quote_ccy}"  # BTCUSDT
                else:
                    # 如果格式不对，跳过
                    logger.warning(f"跳过格式异常的交易对: {inst_id}")
                    continue

                # 获取ticker信息
                ticker_info = ticker_data.get(inst_id, {})
                price = float(ticker_info.get("last", 0))  # 最新价格
                base_volume_24h = float(
                    ticker_info.get("volCcy24h", 0)
                )  # 24小时交易量(基础货币)
                quote_volume_24h = base_volume_24h * price  # 24小时交易额(USDT)

                # 计算每分钟平均交易额
                avg_amount_per_minute = (
                    quote_volume_24h / (24 * 60) if quote_volume_24h > 0 else 0
                )

                # 获取交易规则
                min_size = float(inst.get("minSz", 0))  # 最小下单数量（张数）
                lot_size = float(inst.get("lotSz", 0))  # 下单数量精度（张数）
                tick_size = float(inst.get("tickSz", 0))  # 价格精度
                ct_val = float(inst.get("ctVal"))  # 合约面值（1张合约 = ctVal个币）

                # OKX的最小下单金额限制（一般是5 USDT）
                min_notional = 5.0  # OKX永续合约最小下单金额

                # 计算满足所有约束的最小合法成交量（张数）
                valid_min_qty = None
                if (
                    min_size is not None
                    and lot_size is not None
                    and price > 0
                    and ct_val > 0
                ):
                    # 首先计算满足最小名义价值的币数
                    qty_for_notional_coins = min_notional / price
                    # 转换为张数（1张 = ct_val个币）
                    qty_for_notional_contracts = qty_for_notional_coins / ct_val
                    # 取最小数量和名义价值要求的较大值（都是张数）
                    min_qty_required = max(min_size, qty_for_notional_contracts)
                    # 向上取整到最近的步进倍数
                    if lot_size > 0:
                        steps = math.ceil(min_qty_required / lot_size)
                        valid_min_qty = round(steps * lot_size, 8)

                # 获取上市时间（OKX API中的listTime是毫秒时间戳）
                list_time = inst.get("listTime")
                if list_time:
                    listing_date = datetime.fromtimestamp(
                        int(list_time) / 1000
                    ).strftime("%Y-%m-%d")
                else:
                    listing_date = "2019-01-01"  # 默认日期

                symbols_data.append(
                    {
                        "symbol": symbol,
                        "quote": quote_ccy,
                        "type": "future",
                        "price": price,
                        "min_notional": min_notional,
                        "market_min_qty": min_size,  # 最小下单数量（张数）
                        "market_step_size": lot_size,  # 下单数量精度（张数）
                        "valid_min_qty": valid_min_qty,  # 满足所有约束的最小合法成交量（张数）
                        "ct_val": ct_val,  # 合约面值（1张合约 = ctVal个币）
                        "quote_volume_24h": quote_volume_24h,
                        "avg_amount_per_minute": avg_amount_per_minute,  # 每分钟平均交易额(USDT)
                        "listing_date": listing_date,
                    }
                )

        df = pd.DataFrame(symbols_data)
        logger.info(f"通过OKX API获取到 {len(df)} 个永续期货合约")

    except Exception as e:
        logger.error(f"调用OKX API失败: {e}")
        raise e

    return df


def get_binance_okx_intersection():
    """
    获取Binance和OKX两个交易所的交集，使用Binance的数据

    Returns:
        pd.DataFrame: 交集合约信息（使用Binance数据）
    """
    try:
        logger.info("开始获取Binance和OKX的交集...")

        # 获取Binance数据
        logger.info("1. 获取Binance交易对...")
        binance_df = get_binance_perpetual_symbols()
        binance_symbols = set(binance_df["symbol"].values)
        logger.info(f"   Binance共有 {len(binance_symbols)} 个USDT永续合约")

        # 获取OKX数据
        logger.info("2. 获取OKX交易对...")
        okx_df = get_okx_perpetual_symbols()
        okx_symbols = set(okx_df["symbol"].values)
        logger.info(f"   OKX共有 {len(okx_symbols)} 个USDT永续合约")

        # 计算交集
        intersection_symbols = binance_symbols.intersection(okx_symbols)
        logger.info(f"3. 计算交集: {len(intersection_symbols)} 个共同交易对")

        # 从Binance数据中筛选出交集部分
        intersection_df = binance_df[
            binance_df["symbol"].isin(intersection_symbols)
        ].copy()

        # 按交易额排序
        intersection_df = intersection_df.sort_values(
            "quote_volume_24h", ascending=False
        ).reset_index(drop=True)

        logger.info(f"4. 交集数据已准备完成")

        # 显示统计信息
        logger.info(f"\n交集统计:")
        logger.info(f"  Binance独有: {len(binance_symbols - okx_symbols)} 个")
        logger.info(f"  OKX独有: {len(okx_symbols - binance_symbols)} 个")
        logger.info(f"  共同拥有: {len(intersection_symbols)} 个")
        logger.info(
            f"  交集占Binance比例: {len(intersection_symbols)/len(binance_symbols)*100:.1f}%"
        )
        logger.info(
            f"  交集占OKX比例: {len(intersection_symbols)/len(okx_symbols)*100:.1f}%"
        )

        return intersection_df

    except Exception as e:
        logger.error(f"获取交集失败: {e}")
        raise e


def save_symbols_to_csv(df, filename="symbols.csv"):
    """
    保存合约信息到CSV文件

    Args:
        df: 包含合约信息的DataFrame
        filename: 保存的文件名
    """
    filepath = os.path.join(config.repositorydir, "symbols", filename)

    df_filtered = df[df["listing_date"] < "2025-10-01"]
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
        # 根据market选择对应的函数
        logger.info("正在获取Binance永续期货合约列表...")
        bn_symbols_df = get_binance_perpetual_symbols()
        save_symbols_to_csv(bn_symbols_df, filename="binance_symbols.csv")

        logger.info("正在获取OKX永续期货合约列表...")
        okx_symbols_df = get_okx_perpetual_symbols()
        save_symbols_to_csv(okx_symbols_df, filename="okx_symbols.csv")

        # 计算交集（使用已获取的数据，避免重复API调用）
        logger.info("\n正在计算Binance和OKX的交集...")

        # 直接计算交集
        bn_symbols = set(bn_symbols_df["symbol"].values)
        okx_symbols = set(okx_symbols_df["symbol"].values)
        intersection_symbols = bn_symbols.intersection(okx_symbols)

        logger.info(f"   Binance: {len(bn_symbols)} 个")
        logger.info(f"   OKX: {len(okx_symbols)} 个")
        logger.info(f"   交集: {len(intersection_symbols)} 个")
        logger.info(f"   Binance独有: {len(bn_symbols - okx_symbols)} 个")
        logger.info(f"   OKX独有: {len(okx_symbols - bn_symbols)} 个")

        # 从Binance数据中筛选交集部分
        intersection_df = bn_symbols_df[
            bn_symbols_df["symbol"].isin(intersection_symbols)
        ].copy()
        intersection_df = intersection_df.sort_values(
            "quote_volume_24h", ascending=False
        ).reset_index(drop=True)

        intersection_path = save_symbols_to_csv(
            intersection_df, filename="bn_okx_symbols.csv"
        )

        print(f"\n✅ 所有数据已成功保存:")
        print(f"   - Binance: {len(bn_symbols_df)} 个合约")
        print(f"   - OKX: {len(okx_symbols_df)} 个合约")
        print(f"   - 交集: {len(intersection_df)} 个合约 (已保存到 bn_okx_symbols.csv)")

    except Exception as e:
        logger.error(f"获取合约信息失败: {e}")
        sys.exit(1)
