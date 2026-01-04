#!/usr/bin/env python3
import logging
import os
import sys
import pandas as pd
from datetime import datetime, timedelta

from binance_sdk_derivatives_trading_usds_futures.derivatives_trading_usds_futures import (
    DerivativesTradingUsdsFutures,
    ConfigurationRestAPI,
    DERIVATIVES_TRADING_USDS_FUTURES_REST_API_PROD_URL,
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env_config import BINANCE_API_KEY, BINANCE_API_SECRET
import config
from dump_data.dump_symbols import get_binance_perpetual_symbols, save_symbols_to_csv
from load_data.trades_field_loader import get_trade_field_by_month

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
    reduce_only: bool = False,
) -> dict:
    params = {
        "symbol": symbol,
        "side": side,
        "type": "MARKET",
        "quantity": quantity,
    }

    # 如果是平仓操作，添加reduceOnly参数
    if reduce_only:
        params["reduce_only"] = "true"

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


def get_current_positions(client: DerivativesTradingUsdsFutures) -> dict:
    """
    查询当前USDT合约持仓

    Args:
        client: Binance客户端

    Returns:
        dict: {symbol: {"side": "LONG/SHORT", "positionAmt": float, "entryPrice": float}}
    """
    try:
        resp = client.rest_api.account_information_v3()
        account_data = resp.data()

        # v3接口返回的是AccountInformationV3Response对象
        # 需要先转换为字典，然后访问positions字段
        account_dict = account_data.to_dict()

        # positions是一个列表
        positions_list = account_dict.get("positions", [])
        logger.info(f"API返回 {len(positions_list)} 个交易对信息")

        positions = {}
        for pos in positions_list:
            symbol = pos.get("symbol")
            # v3接口实际返回的是驼峰命名（camelCase）
            position_amt = float(pos.get("positionAmt", 0))

            # 只记录有持仓的（持仓量不为0）
            if position_amt != 0:
                positions[symbol] = {
                    "side": "LONG" if position_amt > 0 else "SHORT",
                    "positionAmt": abs(position_amt),
                    "entryPrice": float(pos.get("entryPrice", 0)),
                    "unrealizedProfit": float(pos.get("unrealizedProfit", 0)),
                }

        logger.info(f"查询到 {len(positions)} 个持仓")
        return positions

    except Exception as e:
        logger.error(f"查询持仓失败: {e}")
        import traceback

        logger.error(traceback.format_exc())
        return {}


def close_position(
    client: DerivativesTradingUsdsFutures,
    symbol: str,
    position_side: str,
    position_amt: float,
) -> dict:
    """
    平仓操作

    Args:
        client: Binance客户端
        symbol: 交易对
        position_side: 持仓方向 ("LONG" or "SHORT")
        position_amt: 持仓数量

    Returns:
        平仓结果
    """
    # 平仓时，做多平仓用SELL，做空平仓用BUY
    close_side = "SELL" if position_side == "LONG" else "BUY"

    return place_umfutures_market_order(
        client,
        symbol=symbol,
        side=close_side,
        quantity=position_amt,
        reduce_only=True,  # 平仓时启用reduceOnly，确保只平仓不开反向仓
    )


def calculate_last_month_volume(symbols_df: pd.DataFrame) -> pd.DataFrame:
    """
    计算每个symbol上个月的总成交额

    Args:
        symbols_df: 包含symbol列的DataFrame

    Returns:
        pd.DataFrame: 添加了last_month_volume列的DataFrame
    """
    # 获取上个月的日期范围
    today = datetime.now()
    first_day_this_month = today.replace(day=1)
    last_day_last_month = first_day_this_month - timedelta(days=1)
    first_day_last_month = last_day_last_month.replace(day=1)

    year_month = first_day_last_month.strftime("%Y%m")

    logger.info(f"计算上个月 ({year_month}) 的成交额...")

    volume_data = []

    for symbol in symbols_df["symbol"]:
        try:
            # 使用get_trade_field_by_month函数读取上个月的数据
            df = get_trade_field_by_month(
                symbol=symbol,
                start_month=year_month,
                end_month=year_month,
                frequency="30m",
                columns=["amount"],
                print_info=False,
            )

            # 计算该月总成交额（直接对30m数据求和）
            total_volume = df["amount"].sum()

            if total_volume > 0:
                volume_data.append(
                    {"symbol": symbol, "last_month_volume": total_volume}
                )
            else:
                volume_data.append({"symbol": symbol, "last_month_volume": 0})

        except Exception as e:
            logger.debug(f"读取 {symbol} 在 {year_month} 的数据失败: {e}")
            volume_data.append({"symbol": symbol, "last_month_volume": 0})

    # 合并数据
    volume_df = pd.DataFrame(volume_data)
    result_df = symbols_df.merge(volume_df, on="symbol", how="left")
    result_df["last_month_volume"] = result_df["last_month_volume"].fillna(0)

    logger.info(f"计算完成，有效数据: {(result_df['last_month_volume'] > 0).sum()} 个")

    return result_df


def load_symbols_from_csv(
    csv_path: str, last_n: int = 150, short_amt_type: str = "last_day"
) -> list:
    """
    从CSV文件加载交易对信息，选择最后N个币

    Args:
        csv_path: CSV文件路径
        last_n: 选择最后N个币种
        short_amt_type: 成交额类型
            - "last_day": 使用过去24小时成交额 (quote_volume_24h)
            - "last_month": 使用上个月总成交额

    Returns:
        包含订单信息的列表
    """
    df = pd.read_csv(csv_path)

    # 根据short_amt_type选择排序方式
    if short_amt_type == "last_month":
        logger.info(f"使用上个月成交额排序...")
        # 计算上个月成交额
        df = calculate_last_month_volume(df)

        # 过滤掉上个月没有数据的币种（可能是新上市的）
        df = df[df["last_month_volume"] > 0].copy()

        # 按上个月成交额排序（升序），取最后last_n个（成交额最小的）
        df = df.sort_values("last_month_volume", ascending=True)
        df_selected = df.tail(last_n)

        logger.info(
            f"上个月成交额范围: "
            f"{df_selected['last_month_volume'].min():.2f} - "
            f"{df_selected['last_month_volume'].max():.2f} USDT"
        )
    else:
        # 默认使用last_day (quote_volume_24h)
        logger.info(f"使用过去24小时成交额排序...")

        # CSV文件已经按quote_volume_24h排序（降序），直接取最后last_n个
        df_selected = df.tail(last_n)

        if "quote_volume_24h" in df_selected.columns:
            logger.info(
                f"24h成交额范围: "
                f"{df_selected['quote_volume_24h'].min():.2f} - "
                f"{df_selected['quote_volume_24h'].max():.2f} USDT"
            )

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

    logger.info(f"最终选择 {len(orders)} 个币种进行做空")
    return orders


def main(last_n: int = 100, short_amt_type: str = "last_day", test: bool = False):
    """
    执行智能调仓

    Args:
        last_n: 选择最后N个币种做空
        short_amt_type: 成交额类型
            - "last_day": 使用过去24小时成交额 (quote_volume_24h)
            - "last_month": 使用上个月总成交额
        test: 测试模式，如果为True则不进行实际交易（默认False）
    """
    api_key = BINANCE_API_KEY
    api_secret = BINANCE_API_SECRET

    print(f"\n" + "=" * 70)
    print(f"交易策略参数:")
    print(f"  做空币种数量: {last_n}")
    print(f"  成交额类型: {short_amt_type}")
    print(f"  模式: {'🔍 测试模式 (不实际交易)' if test else '💰 实盘模式'}")
    print(f"=" * 70 + "\n")

    if test:
        logger.warning("⚠️  测试模式已启用，将不会执行实际交易操作")
        print("⚠️  测试模式：所有交易操作将被模拟，不会真实执行\n")

    # 更新symbols数据
    logger.info("更新Binance永续合约列表...")
    bn_symbols_df = get_binance_perpetual_symbols()
    save_symbols_to_csv(bn_symbols_df, filename="binance_symbols.csv")

    # 从CSV加载目标订单
    csv_path = config.binance_symbols_file_path
    target_orders = load_symbols_from_csv(
        csv_path, last_n=last_n, short_amt_type=short_amt_type
    )

    print(f"从 symbols.csv 加载了 {len(target_orders)} 个目标交易对")

    client = create_um_futures_client(
        api_key,
        api_secret,
    )

    # 1. 查询当前持仓
    print(f"\n=== 第1步：查询当前持仓 ===")
    current_positions = get_current_positions(client)
    print(f"当前持仓数量: {len(current_positions)}")

    # 打印当前持仓摘要
    if current_positions:
        print(f"\n当前持仓摘要:")
        for symbol, pos in current_positions.items():
            print(
                f"  {symbol}: {pos['side']} {pos['positionAmt']}, "
                f"未实现盈亏: {pos['unrealizedProfit']:.2f} USDT"
            )

    # 2. 分析持仓变化
    print(f"\n=== 第2步：分析持仓变化 ===")

    # 构建目标持仓集合（只包含做空的，action="SELL"）
    target_short_symbols = {
        order["symbol"]: order for order in target_orders if order["action"] == "SELL"
    }
    print(f"目标做空币种数量: {len(target_short_symbols)}")

    # 当前持仓集合（排除BTCUSDT多头）
    current_short_symbols = {}
    btc_long_position = None

    for symbol, pos in current_positions.items():
        if symbol == "BTCUSDT" and pos["side"] == "LONG":
            btc_long_position = pos
            print(f"  保留 BTCUSDT 多头持仓: {pos['positionAmt']}")
        elif pos["side"] == "SHORT":
            current_short_symbols[symbol] = pos

    print(f"当前做空币种数量: {len(current_short_symbols)} (排除BTC多头)")

    # 计算交集和差集
    keep_symbols = set(target_short_symbols.keys()) & set(current_short_symbols.keys())
    close_symbols = set(current_short_symbols.keys()) - set(target_short_symbols.keys())
    open_symbols = set(target_short_symbols.keys()) - set(current_short_symbols.keys())

    print(f"\n持仓分析:")
    print(f"  保持不变: {len(keep_symbols)} 个")
    print(f"  需要平仓: {len(close_symbols)} 个")
    print(f"  需要开仓: {len(open_symbols)} 个")

    # 3. 平仓操作
    print(f"\n=== 第3步：平仓不需要的持仓 ===")
    close_results = []
    close_errors = []

    if close_symbols:
        print(f"{'[模拟] ' if test else ''}开始平仓 {len(close_symbols)} 个币种...")
        for symbol in close_symbols:
            pos = current_short_symbols[symbol]
            try:
                if test:
                    # 测试模式：只输出信息，不实际执行
                    logger.info(
                        f"[模拟] 平仓: {symbol} {pos['side']} qty:{pos['positionAmt']}"
                    )
                    print(f"  ✓ [模拟] 平仓 {symbol}")
                    close_results.append({"symbol": symbol, "simulated": True})
                else:
                    # 实盘模式：执行实际平仓
                    res = close_position(
                        client,
                        symbol=symbol,
                        position_side=pos["side"],
                        position_amt=pos["positionAmt"],
                    )
                    logger.info(
                        f"平仓成功: {symbol} {pos['side']} qty:{pos['positionAmt']} {res}"
                    )
                    close_results.append(res)
                    print(f"  ✓ 平仓 {symbol}")
            except Exception as e:
                msg = f"平仓失败: {symbol} {pos['side']} qty:{pos['positionAmt']}: {e}"
                logger.error(msg)
                close_errors.append(msg)
                print(f"  ✗ 平仓失败 {symbol}: {e}")
    else:
        print(f"无需平仓")

    # 4. 为新币种设置杠杆
    print(f"\n=== 第4步：为新币种设置杠杆 ===")
    if open_symbols:
        if test:
            print(f"[模拟] 为 {len(open_symbols)} 个新币种设置 1x 杠杆")
            logger.info(f"[模拟] 跳过设置杠杆操作")
        else:
            set_all_leverage(client, list(open_symbols), leverage=1)
    else:
        print(f"无需设置杠杆")

    # 5. 开仓新币种
    print(f"\n=== 第5步：开仓新币种 ===")
    open_results = []
    open_errors = []

    open_symbols = []

    if open_symbols:
        print(f"{'[模拟] ' if test else ''}开始开仓 {len(open_symbols)} 个新币种...")
        for symbol in open_symbols:
            order = target_short_symbols[symbol]
            try:
                if test:
                    # 测试模式：只输出信息，不实际执行
                    logger.info(
                        f"[模拟] 开仓: {symbol} {order['action']} qty:{order['qty']}"
                    )
                    print(f"  ✓ [模拟] 开仓 {symbol}")
                    open_results.append({"symbol": symbol, "simulated": True})
                else:
                    # 实盘模式：执行实际开仓
                    res = place_umfutures_market_order(
                        client,
                        symbol=symbol,
                        side=order["action"],
                        quantity=order["qty"],
                    )
                    logger.info(
                        f"开仓成功: {symbol} {order['action']} qty:{order['qty']} {res}"
                    )
                    open_results.append(res)
                    print(f"  ✓ 开仓 {symbol}")
            except Exception as e:
                msg = f"开仓失败: {symbol} {order['action']} qty:{order['qty']}: {e}"
                logger.error(msg)
                open_errors.append(msg)
                print(f"  ✗ 开仓失败 {symbol}: {e}")
    else:
        print(f"无需开仓")

    # 6. 汇总结果
    print(f"\n" + "=" * 60)
    print(f"=== 调仓完成汇总 {'[测试模式]' if test else ''} ===")
    print(f"=" * 60)
    print(f"保持不变: {len(keep_symbols)} 个")
    print(
        f"平仓操作: {'[模拟] ' if test else ''}成功 {len(close_results)} 个, 失败 {len(close_errors)} 个"
    )
    print(
        f"开仓操作: {'[模拟] ' if test else ''}成功 {len(open_results)} 个, 失败 {len(open_errors)} 个"
    )
    print(f"总交易次数: {len(close_results) + len(open_results)}")

    if test:
        print(f"\n✅ 测试模式：所有操作均为模拟，未执行实际交易")

    all_errors = close_errors + open_errors
    if all_errors:
        print(f"\n失败详情:")
        for err in all_errors:
            print(f"  - {err}")


if __name__ == "__main__":

    main(last_n=150, short_amt_type="last_day", test=False)
