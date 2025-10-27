#!/usr/bin/env python3
import logging
import os
import sys
import pandas as pd

from binance_sdk_derivatives_trading_usds_futures.derivatives_trading_usds_futures import (
    DerivativesTradingUsdsFutures,
    ConfigurationRestAPI,
    DERIVATIVES_TRADING_USDS_FUTURES_REST_API_PROD_URL,
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env_config import BINANCE_API_KEY, BINANCE_API_SECRET
import config
from dump_data.dump_symbols import get_binance_perpetual_symbols, save_symbols_to_csv

logger = logging.getLogger(__name__)


def create_um_futures_client(
    api_key: str,
    api_secret: str,
):
    config_rest_api = ConfigurationRestAPI(
        api_key=api_key,
        api_secret=api_secret,
        base_path=DERIVATIVES_TRADING_USDS_FUTURES_REST_API_PROD_URL,
    )
    return DerivativesTradingUsdsFutures(config_rest_api=config_rest_api)


def place_umfutures_market_order(
    client: DerivativesTradingUsdsFutures,
    symbol: str,
    side: str,
    quantity: float,
) -> dict:
    params = {
        "symbol": symbol,
        "side": side,
        "type": "MARKET",
        "quantity": quantity,
    }

    resp = client.rest_api.new_order(**params)
    return resp.data().to_dict()


def get_latest_price(client: DerivativesTradingUsdsFutures, symbol: str) -> float:
    mp = client.rest_api.mark_price(symbol=symbol)
    mp = mp.data().to_dict()
    price = float(mp.get("markPrice"))
    return price


def set_leverage(
    client: DerivativesTradingUsdsFutures, symbol: str, leverage: int
) -> dict:
    """
    设置合约杠杆倍数

    Args:
        client: Binance客户端
        symbol: 交易对符号
        leverage: 杠杆倍数

    Returns:
        设置结果
    """
    resp = client.rest_api.change_initial_leverage(symbol=symbol, leverage=leverage)
    return resp.data().to_dict()


def set_all_leverage(
    client: DerivativesTradingUsdsFutures, symbols: list, leverage: int = 1
):
    """
    批量设置所有交易对的杠杆

    Args:
        client: Binance客户端
        symbols: 交易对列表
        leverage: 杠杆倍数，默认1倍
    """
    success_count = 0
    failed_count = 0

    print(f"\n开始为 {len(symbols)} 个交易对设置 {leverage}x 杠杆...")

    for i, symbol in enumerate(symbols):
        try:
            result = set_leverage(client, symbol, leverage)
            logger.info(f"设置杠杆成功: {symbol} -> {leverage}x, {result}")
            success_count += 1

            if (i + 1) % 10 == 0:
                print(f"  已处理 {i+1}/{len(symbols)} 个交易对...")

        except Exception as e:
            logger.warning(f"设置杠杆失败: {symbol} -> {leverage}x, 错误: {e}")
            failed_count += 1

    print(f"杠杆设置完成: 成功 {success_count} 个, 失败 {failed_count} 个\n")


def load_symbols_from_csv(csv_path: str, last_n: int = 150) -> list:
    """
    从CSV文件加载交易对信息，选择最后N个币

    Args:
        csv_path: CSV文件路径
        top_n: 选择最后N个币种

    Returns:
        包含订单信息的列表
    """
    df = pd.read_csv(csv_path)

    # 选择最后150个币
    df_selected = df.tail(last_n)

    orders = []
    for _, row in df_selected.iterrows():
        symbol = row["symbol"]
        valid_min_qty = row.get("valid_min_qty")

        # 如果valid_min_qty为空或无效，跳过
        if pd.isna(valid_min_qty) or valid_min_qty <= 0:
            logger.warning(f"跳过 {symbol}: valid_min_qty 无效 ({valid_min_qty})")
            continue

        orders.append(
            {
                "symbol": symbol,
                "action": "SELL",
                "qty": valid_min_qty,
            }
        )

    return orders


def main():
    api_key = BINANCE_API_KEY
    api_secret = BINANCE_API_SECRET
    print(f"api:{api_key},secret:{api_secret}.")
    bn_symbols_df = get_binance_perpetual_symbols()
    save_symbols_to_csv(bn_symbols_df, filename="binance_symbols.csv")

    # 从CSV加载订单
    csv_path = config.binance_symbols_file_path
    orders = load_symbols_from_csv(csv_path, last_n=150)

    print(f"从 symbols.csv 加载了 {len(orders)} 个交易对")

    results = []
    errors = []

    client = create_um_futures_client(
        api_key,
        api_secret,
    )

    # 先为所有交易对设置1倍杠杆
    symbols_list = [order["symbol"] for order in orders]
    set_all_leverage(client, symbols_list, leverage=1)

    # 开始下单
    print(f"开始批量下单...")
    for i, order in enumerate(orders):
        symbol = order["symbol"]
        side = order["action"]
        qty = order["qty"]

        try:
            res = place_umfutures_market_order(
                client,
                symbol=symbol,
                side=side,
                quantity=qty,
            )
            logger.info(f"下单成功: {symbol} {side} qty:{qty} {res}")
            results.append(res)
        except Exception as e:
            msg = f"下单失败/异常[USDS] {symbol} {side} qty:{qty}: {e}"
            logger.error(msg)
            errors.append(msg)

    print(f"\n=== 下单汇总 ===")
    print(f"成功: {len(results)} 个")
    print(f"失败: {len(errors)} 个")

    if errors:
        print(f"\n失败详情:")
        for err in errors:
            print(f"  - {err}")


if __name__ == "__main__":
    main()
