from load_data.kline_loader import get_kline_by_month
from datetime import datetime
from math_helper import (
    calculate_ic,
    calculate_ir,
    calculate_return,
    calculate_seg_sharpe,
    calculate_seg_return,
)
from typing import Tuple, List
from dump_data.factors import dump_factors_by_month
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
    df: pd.DataFrame, expression: str, columns: List[str], ret_steps: int = 1
) -> Tuple[list, list, list, float, float]:
    """
    计算单个时间区间的 IC 值、IR 和 Sharpe 比率。

    参数:
        df: 包含时间区间数据的 DataFrame
        expression: 因子表达式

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
        data = {
            col: group[col].values.astype(np.float64)
            for col in columns
            if col in group.columns
        }

        # 更新因子树
        factor_values = factor_tree.update(data)
        factors.append(factor_values)
        next_returns = group["next_return"].values.astype(np.float64)
        returns.append(next_returns)

    # 转换为 numpy 数组
    factors = np.array(factors)
    returns = np.array(returns)

    # 在计算IC之前先对时序因子值做ADF稳定性检验
    from statsmodels.tsa.stattools import adfuller

    # 检查每个股票的因子时序是否平稳
    # for stock_idx in range(factors.shape[1]):
    factor_series = factors[:, 0]

    # 去除NaN值
    factor_series_clean = factor_series[~np.isnan(factor_series)]

    try:
        # 执行ADF检验
        adf_result = adfuller(factor_series_clean)
        p_value = adf_result[1]

        # 如果p值大于0.05，认为序列非平稳，直接返回0
        if p_value > 0.05:
            logger.warning(f"因子时序非平稳 (ADF p-value: {p_value:.6f})，返回IC=0")
            return [0], 0, [0 for _ in range(config.segregate_num)], 1.0, 0

    except Exception as e:
        logger.warning(f"ADF检验失败: {e}，跳过平稳性检验")

    logger.info(f"因子{expression}的时序稳定性检验通过，开始计算IC和IR")

    ic_values, nan_num = calculate_ic(
        factors=factors,
        returns=returns,
        timeserise=config.timeserise_ic,
        rankic=config.rank_ic,
    )
    ret = calculate_return(
        factors=factors, returns=returns, top_ratio=0.15, ret_steps=ret_steps
    )
    nan_ratio = float(nan_num) / (factors.shape[0] * factors.shape[1])
    # seg_sharpe = calculate_seg_sharpe(
    #     factors,
    #     returns,
    #     config.segregate_num,
    # )
    seg_sharpe = [0 for _ in range(config.segregate_num)]
    # seg_return = calculate_seg_return(
    #     factors,
    #     returns,
    #     config.segregate_num,
    # )
    seg_return = [0 for _ in range(config.segregate_num)]

    return ic_values, seg_sharpe, seg_return, nan_ratio, ret


def caculate_ic_ir_sharpe(
    symbols: List[str],
    expression: str,
    reason: str,
    start_month: str,
    end_month: str,
    frequency: str,
    ret_frequency: str,
    interval_months: int = 1,
    force_bt: bool = False,
) -> Tuple[float, float, float, float, str]:
    """
    按照 interval_days 分段回测，计算 IC、IR 和 Sharpe 比率。

    参数:
        symbols: 品种列表，例如 ["BTC/USDT", "ETH/USDT"]
        expression: 因子表达式，例如 "ts_mean(@close, 5)"
        start_month: 回测开始日期，例如 "202301"
        end_month: 回测结束日期，例如 "202312"
        frequency: 时间频率，例如 "5m"

    返回:
        (IC 平均值, IR, Sharpe 平均值): 所有区间的 IC 平均值、IR 和 Sharpe 平均值
    """

    logger.info(f"Testing performance of expression: {expression}")
    logger.info(f"Reason: {reason}")
    logger.info(
        f"Start month: {start_month}, End month: {end_month}, frequency: {frequency}, ret_frequency: {ret_frequency}, interval_months: {interval_months}"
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
        input_columes = ft.FactorTree.get_input_names(expression)

    except Exception as e:
        msg = f"Error in parsing expression: {e}"
        logger.error(msg)
        ret_msg += msg
        return 0, 0, 0, 0, ret_msg
    logger.info(f"input_columes: {input_columes}")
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
                    f"IC: {row['ic']}, IR: {row['ir']} "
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

    is_normalized = (
        expression.startswith("ts_zscore")
        or expression.startswith("ts_rank")
        or expression.startswith("ts_minmax")
    )
    if config.auto_normalize and not is_normalized:
        expression = f"ts_zscore({expression},{config.normalize_window})"
        is_normalized = True
        logger.info(f"Auto-normalizing expression: {expression}")
        ret_msg += f"Auto-normalizing expression: {expression}."

    all_ic_values = []
    all_nan_ratio_values = []
    all_seg_sharpe_values = []
    all_seg_return_values = []

    # 按 interval_days 分段
    start_time = pd.to_datetime(start_month, format="%Y%m")
    end_time = pd.to_datetime(end_month, format="%Y%m")
    # 计算收益率的时间步长
    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(frequency).total_seconds()
    )
    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
        futures = []
        current_time = start_time

        while current_time <= end_time:
            interval_start = current_time
            # 计算区间结束时间（当前时间加上指定的月数）
            interval_end = current_time + pd.DateOffset(months=interval_months)

            if interval_end > end_time:
                interval_end = end_time

            # 单独读取每个 interval 的数据
            data_frames = []
            for symbol in symbols:
                df = get_kline_by_month(
                    symbol=symbol,
                    start_month=interval_start.strftime("%Y%m"),
                    end_month=interval_end.strftime("%Y%m"),
                    frequency=frequency,
                    columns=(
                        input_columes + ["close"]
                        if "close" not in input_columes
                        else input_columes
                    ),
                )

                if not df.empty:
                    df["symbol"] = symbol
                    df["next_return"] = (
                        df["close"].pct_change(ret_step).shift(-ret_step)
                    )
                    data_frames.append(df)

            # 只有当有数据时才处理
            if data_frames:
                # 合并所有 symbols 的数据
                interval_df = (
                    pd.concat(data_frames)
                    .sort_values(by=["timestamp", "symbol"])
                    .reset_index()
                )

                # 提交任务到线程池
                futures.append(
                    executor.submit(
                        calculate_metrics_for_interval,
                        df=interval_df,
                        expression=expression,
                        columns=input_columes,
                        ret_steps=ret_step,
                    )
                )

                # 将 interval 的起止时间与 future 绑定
                futures[-1].interval_start = interval_start
                futures[-1].interval_end = interval_end

            # 更新为下一个时间段的开始（前进指定的月数）
            current_time = interval_end + pd.DateOffset(days=1)

        # 收集结果
        for future in as_completed(futures):
            try:
                ic_values, seg_sharpe, seg_return, nan_ratio, ret = future.result()
                interval_start = future.interval_start  # type: ignore
                interval_end = future.interval_end  # type: ignore
                bot_sharpe = seg_sharpe[0]
                top_sharpe = seg_sharpe[-1]
                logger.info(
                    f"Metrics for interval {interval_start} to {interval_end}: IC={np.nanmean(ic_values)}, Bot_sharpe={bot_sharpe}, Top_sharpe={top_sharpe}, Nan_ratio={nan_ratio}, Ret={ret}"
                )
                all_ic_values.append(ic_values)
                all_nan_ratio_values.append(nan_ratio)
                all_seg_sharpe_values.append(seg_sharpe)
                all_seg_return_values.append(seg_return)
            except Exception as e:
                msg = f"Error in calculating metrics for interval {future.interval_start} to {future.interval_end}: {e}"  # type: ignore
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
        ic_std = np.nanmean(np.array(ic_stds, dtype=np.float64))

        nan_ratio = np.nanmean(all_nan_ratio_values)

        ir = calculate_ir(ic_mean=float(ic_mean), ic_std=float(ic_std))
        # 注意：seg_sharpe 是一个二维数组，第一维是时间区间，第二维是分层
        seg_sharpe = np.nanmean(all_seg_sharpe_values, axis=0)
        seg_return = np.nanmean(all_seg_return_values, axis=0)
        top_sharpe = seg_sharpe[-1]
        bot_sharpe = seg_sharpe[0]
        logger.info(
            f"Combined IC: {ic_mean:.4f}, IR: {ir:.4f}, Bot_sharpe: {seg_sharpe[0]:.4f}, Top_sharpe: {seg_sharpe[-1]:.4f}, Nan_ratio: {nan_ratio:.4f}"
        )
        logger.info(f"seg_return: {[f'{x:.5f}' for x in seg_return]}")
        current_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        add_new_feature(
            new_expression=expression,
            input_csv_path=config.feature_file_path,
            reason=reason,
            ic=float(ic_mean),
            ir=ir,
            seg_sharpe=seg_sharpe,
            nan_ratio=float(nan_ratio),
            start_date=start_month + "01",
            end_date=end_month + "01",
            interval_days=interval_months * 30,
            frequency=frequency,
            ret_frequency=ret_frequency,
            delete=False,
            timestamp=current_timestamp,
        )

        # add_new_feature_seg_sharpe(
        #     new_expression=expression,
        #     seg_sharpe=seg_sharpe,
        #     input_csv_path=config.feature_seg_file_path,
        # )

        if True:
            msg = ""
            valid = False
            input_file = (
                config.normalized_features_file_path
                if is_normalized
                else config.filtered_features_file_path
            )
            if config.check_corr_within_bt:
                dump_factors_by_month(
                    symbols=symbols,
                    expressions=[expression],
                    start_month=config.factor_start_month,
                    end_month=config.factor_end_month,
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
                start_date=start_month + "01",
                end_date=end_month + "01",
                interval_days=interval_months * 30,
                frequency=frequency,
                ret_frequency=ret_frequency,
                delete=not valid,
                timestamp=current_timestamp,
            )

        return (
            ic_mean,
            ir,
            bot_sharpe,
            top_sharpe,
            ret_msg + " result:success",
        )
    else:
        logger.warning("No valid metrics calculated.")
        return 0, 0, 0, 0, "No valid metrics calculated."


if __name__ == "__main__":

    # df = pd.read_csv(f"{config.normalized_features_file_path}")
    # last_end = "ts_zscore(ts_std(@volume,15),10000)"
    # last_flag = True
    # for idx, expression in enumerate(df["expression"]):
    #     if last_flag and expression != last_end:
    #         continue
    #     if expression == last_end:
    #         last_flag = False
    #     result = caculate_ic_ir_sharpe(
    #         symbols=config.symbols,
    #         expression=expression,
    #         reason="",
    #         start_month=config.start_month,
    #         end_month=config.end_month,
    #         frequency=config.frequency,
    #         ret_frequency=config.ret_frequency,
    #         interval_months=config.bt_interval_months,
    #         force_bt=True,
    #     )
    #     logger.info(
    #         f"测试结果: IC={result[0]}, IR={result[1]}, bot_sharpe={result[2]}, top_sharpe={result[3]},nan_ratio={result[4]} "
    #     )

    result = caculate_ic_ir_sharpe(
        symbols=config.symbols,
        expression=config.expression,
        reason=config.reason,
        start_month=config.start_month,
        end_month=config.end_month,
        frequency=config.frequency,
        ret_frequency=config.ret_frequency,
        interval_months=config.bt_interval_months,
        force_bt=True,
    )
    logger.info(
        f"重新测试结果: IC={result[0]}, IR={result[1]}, bot_sharpe={result[2]}, top_sharpe={result[3]},nan_ratio={result[4]} "
    )
