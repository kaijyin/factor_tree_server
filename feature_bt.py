from load_data.kline_loader import get_kline
from datetime import datetime
from math_helper import (
    calculate_ic,
    calculate_ir,
    calculate_seg_sharpe,
)
import multiprocessing
from typing import Tuple, List
from dump_data.factors import dump_factors, remove_factors
from filter_corr_features import (
    filter_new_feature,
    add_new_feature,
    add_new_feature_seg_sharpe,
)
import factor_tree_py as ft
import numpy as np
import pandas as pd
import config
import logging

from concurrent.futures import ThreadPoolExecutor, as_completed


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/feature_bt.log"),  # 输出到日志文件
        # logging.StreamHandler(),  # 输出到终端
    ],
)
# 配置日志
logger = logging.getLogger(__name__)


def calculate_metrics_for_interval(
    df: pd.DataFrame, expression: str
) -> Tuple[float, float, list, float]:
    """
    计算单个时间区间的 IC 值、IR 和 Sharpe 比率。

    参数:
        df: 包含时间区间数据的 DataFrame
        expression: 因子表达式
        ret_frequency: 收益率计算的周期（如 "15m"）

    返回:
        (IC 值, IR 值, Sharpe 比率)
    """
    # 初始化因子树
    stock_count = len(df["symbol"].unique())
    init_args = ft.InitArgs(stock_count)
    factor_tree = ft.FactorTree(init_args)
    factor_tree.create_tree(expression)

    factors = []
    returns = []

    for timestamp, group in df.groupby("timestamp"):
        # 创建数据字典
        data = {
            "open": group["open"].values.astype(np.float64),
            "high": group["high"].values.astype(np.float64),
            "low": group["low"].values.astype(np.float64),
            "close": group["close"].values.astype(np.float64),
            "volume": group["volume"].values.astype(np.float64),
        }

        # 更新因子树
        factor_values = factor_tree.update(data)
        factors.append(factor_values)
        next_returns = group["next_return"].values.astype(np.float64)
        returns.append(next_returns)

    # 转换为 numpy 数组
    factors = np.array(factors)
    returns = np.array(returns)

    ic_values, nan_num = calculate_ic(
        factors, returns, timeserise=config.timeserease_ic
    )
    nan_ratio = float(nan_num) / (factors.shape[0] * factors.shape[1])
    seg_sharpe = calculate_seg_sharpe(
        factors,
        returns,
        config.segregate_num,
    )

    return ic_values, seg_sharpe, nan_ratio


def caculate_ic_ir_sharpe(
    symbols: List[str],
    expression: str,
    reason: str,
    start_date: str,
    end_date: str,
    frequency: str,
    ret_frequency: str,
    interval_days: int,
    force_bt: bool = False,
) -> Tuple[float, float, float, float, float, str]:
    """
    按照 interval_days 分段回测，计算 IC、IR 和 Sharpe 比率。

    参数:
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        expression: 因子表达式，例如 "ts_mean(@close, 5)"
        start_date: 起始日期（格式：YYYYMMDD）
        end_date: 截止日期（格式：YYYYMMDD）
        frequency: 时间频率，例如 "5m"

    返回:
        (IC 平均值, IR, Sharpe 平均值): 所有区间的 IC 平均值、IR 和 Sharpe 平均值
    """

    logger.info(f"Testing performance of expression: {expression}")
    logger.info(f"Reason: {reason}")
    logger.info(
        f"Start date: {start_date}, End date: {end_date}, frequency: {frequency}, ret_frequency: {ret_frequency}, interval_days: {interval_days}"
    )
    logger.info(f"Backtesting symbols: {symbols}")

    ret_msg = ""
    # 大模型生成的因子有很多都不完整但能够解析计算，先将因子表达式统一成完整的表达式
    # 方便后续去重、存储
    try:
        expression = expression.replace(" ", "")  # 去除所有空格
        parse_expression = ft.FactorTree.parse_expression(expression)
        if parse_expression != expression:
            msg = f"warning: parsing expression with: {parse_expression} do not match origin expression."
            logger.warning(msg)
            ret_msg += msg + "."
        expression = parse_expression

    except Exception as e:
        msg = f"Error in parsing expression: {e}"
        logger.error(msg)
        ret_msg += msg
        return 0, 0, 0, 0, ret_msg

    # 检查是否已经回测过
    if not force_bt:
        try:
            # 使用pandas读取CSV文件
            df = pd.read_csv(config.feature_file_path)
            # 检查表达式是否已存在
            existing_row = df[df["expression"] == expression]
            if not existing_row.empty:
                # 如果表达式存在，获取第一个匹配行
                row = existing_row.iloc[0]
                logger.info(f"Expression {expression} already backtested. Skipping.")
                logger.info(
                    f"IC: {row['ic']}, IR: {row['ir']}, Sharpe: {row['sharpe']} "
                    f"Bot_sharpe: {row['bot_sharpe']} Top_sharpe: {row['top_sharpe']}"
                )
                # 返回已有的回测结果
                return (
                    row["ic"],
                    row["ir"],
                    row["bot_sharpe"],
                    row["top_sharpe"],
                    "Already backtested",
                )
        except Exception as e:
            logger.warning(f"Error checking existing backtest: {e}")
            return (0, 0, 0, 0, "Error checking existing backtest")

    is_normalized = expression.startswith("ts_zscore") and expression.endswith(
        f",{config.normalize_window})"
    )
    if config.auto_normalize and not is_normalized:
        expression = f"ts_zscore({expression},{config.normalize_window})"
        is_normalized = True
        logger.info(f"Auto-normalizing expression: {expression}")
        ret_msg += f"Auto-normalizing expression: {expression}."

    all_ic_values = []
    all_nan_ratio_values = []
    all_seg_sharpe_values = []

    # 按 interval_days 分段
    start_time = pd.to_datetime(start_date, format="%Y%m%d")
    end_time = pd.to_datetime(end_date, format="%Y%m%d")
    # 计算收益率的时间步长
    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(frequency).total_seconds()
    )
    with ThreadPoolExecutor(max_workers=multiprocessing.cpu_count()) as executor:
        futures = []
        while start_time + pd.Timedelta(days=interval_days) <= end_time:
            interval_start = start_time
            interval_end = start_time + pd.Timedelta(days=interval_days)

            # 单独读取每个 interval 的数据
            data_frames = []
            for symbol in symbols:
                df = get_kline(
                    symbol,
                    interval_start.strftime("%Y%m%d"),
                    interval_end.strftime("%Y%m%d"),
                    frequency,
                )
                df["symbol"] = symbol  # 添加品种标识
                df["next_return"] = (
                    df["close"].pct_change(ret_step).shift(-ret_step)
                )  # 计算下一步收益率
                data_frames.append(df)

            # 合并所有 symbols 的数据
            interval_df = (
                pd.concat(data_frames)
                .sort_values(by=["timestamp", "symbol"])
                .reset_index()
            )

            # 提交任务到线程池
            futures.append(
                executor.submit(calculate_metrics_for_interval, interval_df, expression)
            )

            # 将 interval 的起止时间与 future 绑定
            futures[-1].interval_start = interval_start
            futures[-1].interval_end = interval_end

            start_time += pd.Timedelta(days=interval_days)

        # 收集结果
        for future in as_completed(futures):
            try:
                ic_values, seg_sharpe, nan_ratio = future.result()
                interval_start = future.interval_start
                interval_end = future.interval_end
                bot_sharpe = seg_sharpe[0]
                top_sharpe = seg_sharpe[-1]
                logger.info(
                    f"Metrics for interval {interval_start} to {interval_end}: IC={np.nanmean(ic_values)}, Bot_sharpe={bot_sharpe}, Top_sharpe={top_sharpe}, Nan_ratio={nan_ratio}"
                )
                all_ic_values.append(ic_values)
                all_nan_ratio_values.append(nan_ratio)
                all_seg_sharpe_values.append(seg_sharpe)  # 添加这行
            except Exception as e:
                msg = f"Error in calculating metrics for interval {future.interval_start} to {future.interval_end}: {e}"
                logger.error(f"{msg}")
                ret_msg += f"{msg}."
                return 0, 0, 0, 0, ret_msg
    # 计算 IC 平均值、IR 和 Sharpe 平均值
    if all_ic_values:
        # 先计算每个时间段的IC平均值
        ic_means = [np.nanmean(ic) for ic in all_ic_values]
        # 然后计算整体平均
        ic_mean = np.nanmean(ic_means)

        # 同理计算标准差
        ic_stds = [np.nanstd(ic) if len(ic) > 1 else 0 for ic in all_ic_values]
        ic_std = np.nanmean(ic_stds)

        nan_ratio = np.nanmean(all_nan_ratio_values)

        ir = calculate_ir(ic_mean=ic_mean, ic_std=ic_std)
        # 注意：seg_sharpe 是一个二维数组，第一维是时间区间，第二维是分层
        seg_sharpe = np.nanmean(all_seg_sharpe_values, axis=0)
        top_sharpe = seg_sharpe[-1]
        bot_sharpe = seg_sharpe[0]
        logger.info(
            f"Combined IC: {ic_mean:.4f}, IR: {ir:.4f}, Bot_sharpe: {seg_sharpe[0]:.4f}, Top_sharpe: {seg_sharpe[-1]:.4f}, Nan_ratio: {nan_ratio:.4f}"
        )
        current_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        add_new_feature(
            new_expression=expression,
            input_csv_path=config.feature_file_path,
            reason=reason,
            ic=ic_mean,
            ir=ir,
            seg_sharpe=seg_sharpe,
            nan_ratio=nan_ratio,
            start_date=start_date,
            end_date=end_date,
            frequency=frequency,
            ret_frequency=ret_frequency,
            interval_days=interval_days,
            delete=False,
            timestamp=current_timestamp,
        )

        add_new_feature_seg_sharpe(
            new_expression=expression,
            seg_sharpe=seg_sharpe,
            input_csv_path=config.feature_seg_file_path,
        )

        # if abs(ir) > 1 and (abs(top_sharpe) > 0.5 or abs(bot_sharpe) > 0.5):
        if True:
            msg = ""
            valid = False
            input_file = (
                config.normalized_features_file_path
                if is_normalized
                else config.filtered_features_file_path
            )
            if config.check_corr_within_bt:
                dump_factors(
                    symbols=symbols,
                    expressions=[expression],
                    start_date=config.factor_start_date,
                    end_date=config.factor_end_date,
                    frequency=frequency,
                )
                msg = filter_new_feature(
                    new_expression=expression,
                    input_csv_path=input_file,
                    correlation_threshold=config.correlation_threshold,
                )
                valid = msg == "success"
                if not valid:
                    ret_msg += f"因子相关性测试失败: {msg}."

            add_new_feature(
                new_expression=expression,
                input_csv_path=input_file,
                reason=reason,
                ic=ic_mean,
                ir=ir,
                seg_sharpe=seg_sharpe,
                nan_ratio=nan_ratio,
                start_date=start_date,
                end_date=end_date,
                frequency=frequency,
                ret_frequency=ret_frequency,
                interval_days=interval_days,
                delete=not valid,
                timestamp=current_timestamp,
            )

        return (
            ic_mean,
            ir,
            bot_sharpe,
            top_sharpe,
            nan_ratio,
            ret_msg + " result:success",
        )
    else:
        logger.warning("No valid metrics calculated.")
        return 0, 0, 0, 0, "No valid metrics calculated."


if __name__ == "__main__":

    df = pd.read_csv(f"{config.normalized_features_file_path}")

    # for expression, reason in zip(
    #     df["expression"].to_list(),
    #     df["reason"].to_list(),
    # ):
    # gen_str = ""
    # new_features[f"{col}_std_{15}"] = df[col].rolling(window=15).std()
    # new_features[f"{col}_std_{60}"] = df[col].rolling(window=60).std()
    # new_features[f"{col}_std_{5}"] = df[col].rolling(window=5).std()
    # 移动平均
    # ts_mean(alpha,window)
    # new_features[f"{col}_ma_{window}"] = (
    #     df[col].rolling(window=window).mean()
    # )

    # # 标准差
    # # ts_std(alpha,window)
    # new_features[f"{col}_std_{window}"] = (
    #     df[col].rolling(window=window).std()
    # )

    # # Z-Score
    # # ts_zscore(alpha,window)
    # new_features[f"{col}_zscore_{window}"] = (
    #     df[col] - new_features[f"{col}_ma_{window}"]
    # ) / new_features[f"{col}_std_{window}"].replace(0, 1)

    # # 动量（变化率）,实际对应文档的
    # # subtract(divide(@alpha,ts_delay(@alpha,window)),#1)
    # new_features[f"{col}_mom_{window}"] = (
    #     df[col] / df[col].shift(window) - 1
    # )

    # # 相对强度 实际对应文档的
    # # ts_mom(@alpha,window)
    # new_features[f"{col}_rs_{window}"] = (
    #     df[col] / new_features[f"{col}_ma_{window}"]
    # )
    # result = caculate_ic_ir_sharpe(
    #     symbols=config.symbols,
    #     expression=expression,
    #     reason=reason,
    #     start_date=config.start_date,
    #     end_date=config.end_date,
    #     frequency=config.frequency,
    #     ret_frequency=config.ret_frequency,
    #     interval_days=config.bt_interval_days,
    #     force_bt=True,
    # )
    expressions = [
        "ts_wmean(@close,@volume,5)",
        "ts_wmean(@close,@volume,15)",
        "ts_wmean(@close,@volume,30)",
        "ts_wmean(@close,@volume,60)",
        "ts_wmean(@close,@volume,120)",
    ]
    for expression in expressions:
        result = caculate_ic_ir_sharpe(
            symbols=config.symbols,
            expression=expression,
            reason="成交量的指数移动平均线",
            start_date=config.start_date,
            end_date=config.end_date,
            frequency=config.frequency,
            ret_frequency=config.ret_frequency,
            interval_days=config.bt_interval_days,
            force_bt=True,
        )
        logger.info(
            f"测试结果: IC={result[0]}, IR={result[1]}, bot_sharpe={result[2]}, top_sharpe={result[3]},nan_ratio={result[4]} "
        )
    # result = caculate_ic_ir_sharpe(
    #     symbols=config.symbols,
    #     expression="ts_std(@close,5)",
    #     reason=config.reason,
    #     start_date=config.start_date,
    #     end_date=config.end_date,
    #     frequency=config.frequency,
    #     ret_frequency=config.ret_frequency,
    #     interval_days=config.bt_interval_days,
    #     force_bt=True,
    # )
    # logger.info(
    #     f"重新测试结果: IC={result[0]}, IR={result[1]}, bot_sharpe={result[2]}, top_sharpe={result[3]},nan_ratio={result[4]} "
    # )
