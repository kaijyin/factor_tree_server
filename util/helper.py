import pandas as pd
import polars as pl
import numpy as np
import datetime as dt
import os


from util.math import ols


def load_symbols_with_listing_date(symbols_file_path: str) -> pd.DataFrame:
    """
    从CSV文件加载symbols及其上市日期

    Args:
        symbols_file_path: symbols.csv文件路径

    Returns:
        包含symbol和listing_date列的DataFrame
    """
    df = pd.read_csv(symbols_file_path)

    # 确保必要的列存在
    if "symbol" not in df.columns or "listing_date" not in df.columns:
        raise ValueError("symbols.csv文件必须包含'symbol'和'listing_date'列")

    # 转换listing_date为datetime类型
    df["listing_date"] = pd.to_datetime(df["listing_date"])

    df = df.sort_values("quote_volume_24h", ascending=False)

    return df[["symbol", "listing_date"]]


def get_symbols_listed_before_month_from_file(
    symbols_file_path: str, target_month: str, delay_month: int = 0
) -> list:
    """
    获取在指定月份1号之前上市的所有symbol，并可选择增加上市时间延迟

    Args:
        symbols_file_path: symbols.csv文件路径
        target_month: 目标月份 (格式: YYYYMM)
        delay_month: 上市延迟月数，只聚合上市超过delay_month之后的数据 (默认: 0)
    """
    symbols_df = load_symbols_with_listing_date(symbols_file_path)
    return get_symbols_listed_before_month(symbols_df, target_month, delay_month)


def get_symbols_listed_before_month(
    symbols_df: pd.DataFrame, target_month: str, delay_month: int = 0
) -> list:
    """
    获取在指定月份1号之前上市的所有symbol，并可选择增加上市时间延迟

    Args:
        symbols_df: 包含symbol和listing_date的DataFrame
        target_month: 目标月份 (格式: YYYYMM)
        delay_month: 上市延迟月数，只聚合上市超过delay_month之后的数据 (默认: 0)

    Returns:
        符合条件的symbol列表
    """
    # 解析目标月份，构建该月1号的日期
    year = int(target_month[:4])
    month = int(target_month[4:6])
    month_first_day = dt.datetime(year, month, 1)

    # 过滤出在该月1号之前上市的symbols，同时考虑delay_month
    # listing_date + delay_month < target_month_first_day
    if delay_month > 0:
        filtered_symbols = symbols_df[
            symbols_df["listing_date"] + pd.DateOffset(months=delay_month)
            < month_first_day
        ]["symbol"].tolist()
    else:
        filtered_symbols = symbols_df[symbols_df["listing_date"] < month_first_day][
            "symbol"
        ].tolist()

    return filtered_symbols


# 转化为可以dump为json字符串的格式
def serialize_for_json(obj, decimals=4):
    if isinstance(obj, pd.DataFrame):
        return obj.round(decimals).to_dict()
    elif isinstance(obj, pd.Series):
        return obj.round(decimals).to_list()
    elif isinstance(obj, np.ndarray):
        return np.round(obj, decimals).tolist()
    elif isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    elif isinstance(obj, (np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.float64, np.float32, float)):
        return round(float(obj), decimals)
    elif isinstance(obj, float):
        return round(float(obj), decimals)
    elif isinstance(obj, dict):
        return {k: serialize_for_json(v, decimals) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [serialize_for_json(v, decimals) for v in obj]
    else:
        return obj


def create_time_decay_weights(n: int, decay: float = 0.9) -> np.ndarray:
    """反向时间衰减权重：越新的数据权重越大"""
    positions = np.arange(n)
    normalized = positions / (n - 1) if n > 1 else positions
    weights = decay ** (1.0 - normalized)
    return weights * n / weights.sum()


# 高频信号组合，以降低换手率
def get_coef(signal_a: pd.Series, signal_b: pd.Series):
    btc_a = signal_a[: -24 * 60 * 7]
    btc_b = signal_b[: -24 * 60 * 7]
    # 找出a与b信号相反的部分
    mask = (btc_a > 0) & (btc_b < 0) | (btc_a < 0) & (btc_b > 0)
    diff_a = btc_a[mask]
    diff_b = btc_b[mask]
    from sklearn.linear_model import LinearRegression

    model = LinearRegression(fit_intercept=False)
    model.fit(diff_a.values.reshape(-1, 1), diff_b.values.reshape(-1, 1))
    coef = model.coef_[0][0]
    return coef


def clip_extreme_signals(
    signals: pd.DataFrame | pd.Series,
    window: int = 24 * 60 * 7,
    upper: float = 0.9999,
    lower: float = 0.0001,
) -> pd.DataFrame | pd.Series:
    """
    对信号进行去极值处理，默认上下分位点为0.9999和0.0001
    """
    is_series = isinstance(signals, pd.Series)
    if isinstance(signals, pd.Series):
        signals = signals.to_frame()
    signals = signals.copy()
    for col in signals.columns:
        lower_bound = signals[col].rolling(window, min_periods=window).quantile(lower)
        upper_bound = signals[col].rolling(window, min_periods=window).quantile(upper)
        signals[col] = signals[col].clip(lower=lower_bound, upper=upper_bound)
    return signals.iloc[:, 0] if is_series else signals


def orthogonalize(y: pd.Series, X: pd.DataFrame) -> pd.Series:
    # 计算回归系数: β = (X'X)^(-1) * X'y
    XTX = X.T @ X
    XTy = X.T @ y
    beta = np.linalg.solve(XTX, XTy)

    # 计算预测值和残差
    y_pred = X @ beta
    residuals = y - y_pred
    return residuals


def stepwise_ic_selection(
    df: pd.DataFrame,
    selected: list = [],
    target_col: str = "label",
    ic_threshold: float = 0.006,
    max_steps: int = 100,
    verbose: bool = True,
):
    """
    使用逐步IC正交筛选因子。

    参数：
    - df: DataFrame，包含所有因子和target
    - target_col: 目标列名
    - ic_threshold: 残差IC的最小阈值
    - max_steps: 最大筛选因子数（可选）
    - verbose: 是否输出每步信息

    返回：
    - selected_factors: 筛选出来的因子名列表
    - ic_history: 每轮IC值记录
    """
    remaining = [col for col in df.columns if col != target_col and col not in selected]
    target = df[target_col]
    ic_history = []
    step = 0

    while True:
        step += 1
        if len(remaining) == 0:
            break
        ic_values = {}

        for factor in remaining:
            if selected:
                # 正交化
                resid = orthogonalize(df[factor], df[selected])
            else:
                resid = df[factor]
            ic = resid.corr(target)
            ic_values[factor] = ic

        # 找到最大IC因子
        best_factor, best_ic = max(
            ic_values.items(), key=lambda x: abs(x[1]) if x[1] is not None else -np.inf
        )

        if verbose:
            print(f"[Step {step}] Selected: {best_factor}, Residual IC = {best_ic:.6f}")

        if abs(best_ic) < ic_threshold:
            if verbose:
                print(f"停止：IC={best_ic:.6f} 低于阈值 {ic_threshold}")
            break

        selected.append(best_factor)
        remaining.remove(best_factor)
        ic_history.append((best_factor, best_ic))

        if max_steps and len(selected) >= max_steps:
            break

    return selected, pd.DataFrame(ic_history, columns=["factor", "residual_ic"])


def norm_signals(
    signals: pd.DataFrame, window: int = 24 * 60 * 7, norm_func: str = "zscore"
):
    """归一化信号，对每一列单独处理"""
    normalized_signals = pd.DataFrame(index=signals.index, columns=signals.columns)

    for col in signals.columns:
        signal_col = signals[col]
        if norm_func == "demean_absmax":
            demean_signal = (
                signal_col - signal_col.rolling(window, min_periods=window).mean()
            )
            max_abs_value = (
                demean_signal.abs().rolling(window, min_periods=window).max()
            )
            normalized_signals[col] = demean_signal / max_abs_value
        elif norm_func == "zscore":
            mean = signal_col.rolling(window, min_periods=window).mean()
            std = signal_col.rolling(window, min_periods=window).std()
            normalized_signals[col] = (signal_col - mean) / std

    return normalized_signals.fillna(0)


def trades_loss_ratio(df: pd.DataFrame) -> float:
    df = df.copy()
    df["id_diff"] = df["id"].diff().fillna(1).astype(int)
    trade_loss = 0
    not_equal_df = df[~df["id_diff"].eq(1)]
    trade_loss += not_equal_df["id_diff"].sum() - len(not_equal_df)
    loss_ratio = trade_loss / len(df) if len(df) > 0 else 0
    return loss_ratio


def trades_loss_ratio_pl(df: pl.DataFrame) -> float:
    """
    计算trades数据的丢失比例 (Polars版本)

    Args:
        df: 包含id列的Polars DataFrame

    Returns:
        float: 数据丢失比例
    """
    df = df.with_columns(
        (pl.col("id").diff().fill_null(1).cast(pl.Int64)).alias("id_diff")
    )

    not_equal_df = df.filter(pl.col("id_diff") != 1)

    if len(not_equal_df) > 0:
        trade_loss = not_equal_df["id_diff"].sum() - len(not_equal_df)
    else:
        trade_loss = 0

    loss_ratio = trade_loss / len(df) if len(df) > 0 else 0
    return float(loss_ratio)


def calculate_ols_signals(
    symbol: str,
    factor_df: pd.DataFrame,
    return_df: pd.Series,
    ret_step: int,
    window: int = 60 * 24 * 30 * 6,
    predicate_window: int = 60 * 24 * 7,
    fit_intercept: bool = True,
) -> pd.DataFrame:
    """
    根据因子序列和收益率序列生成预测仓位及对应时间戳。
    参数:
      factor_df: 因子值DataFrame，index为时间戳，columns为品种
      return_df: 收益率Series，对应factor_df.index
      ret_step: 预测步长(bar数)
      window: 回看窗口大小(bar数)
      predicate_window: 预测窗口大小(bar数)
      fit_intercept: 是否拟合截距
    返回:
      dict:
      positions: 一维数组，每个元素为一次预测的仓位
      timestamps: 对应的时间戳索引
    """
    gap = ret_step
    all_positions = []
    all_timestamps = []

    for i in range(0, len(factor_df) - window - predicate_window + 1, predicate_window):
        # 预测窗口因子
        X = factor_df.iloc[i : i + window - gap].values
        y = return_df.iloc[i : i + window - gap].values

        # 预测窗口数据
        X_pred = factor_df.iloc[i + window : i + window + predicate_window].values
        pred_timestamps = factor_df.iloc[
            i + window : i + window + predicate_window
        ].index

        beta = ols(X, y, fit_intercept=fit_intercept)
        intercept = beta[0] if fit_intercept else 0
        coef = beta[-1]
        positions = X_pred * coef + intercept
        # # 存储结果
        all_positions.extend(positions.flatten())
        all_timestamps.extend(pred_timestamps)

    sig_df = pd.DataFrame({symbol: all_positions}, index=all_timestamps)
    sig_df.reindex(factor_df.index).fillna(0)
    sig_df = sig_df * 1000
    return sig_df


def filter_top_bottom_signals(
    signal_series, window=60 * 24 * 7, top_ratio=0.1, bottom_ratio=0.1
):
    """
    保留信号的前10%和后10%，中间80%设置为0

    Args:
        signal_series: 信号序列
        window: 滚动窗口大小
        top_ratio: 保留顶部信号的比例
        bottom_ratio: 保留底部信号的比例

    Returns:
        过滤后的信号序列
    """

    # 计算滚动的上下分位数
    rolling_top_threshold = signal_series.rolling(window=window).quantile(1 - top_ratio)
    rolling_bottom_threshold = signal_series.rolling(window=window).quantile(
        bottom_ratio
    )

    # 创建过滤后的信号
    filtered_signal = signal_series.copy()

    # 中间的信号设置为0
    mask = (signal_series <= rolling_top_threshold) & (
        signal_series >= rolling_bottom_threshold
    )
    filtered_signal[mask] = 0

    #  最小值归零
    # 对正信号：减去top_threshold使最小正信号变为0
    positive_mask = filtered_signal > 0
    filtered_signal[positive_mask] = (
        filtered_signal[positive_mask] - rolling_top_threshold[positive_mask]
    )
    # / rolling_top_threshold[positive_mask].abs()

    # 对负信号：减去bottom_threshold使最大负信号变为0
    negative_mask = filtered_signal < 0
    filtered_signal[negative_mask] = (
        filtered_signal[negative_mask] - rolling_bottom_threshold[negative_mask]
    )
    # / rolling_bottom_threshold[negative_mask].abs()

    # 方法3: 标准化到[0,1]范围 (备选)
    # positive_mask = filtered_signal > 0
    # negative_mask = filtered_signal < 0
    # if positive_mask.any():
    #     pos_signals = filtered_signal[positive_mask]
    #     filtered_signal[positive_mask] = (pos_signals - rolling_top_threshold[positive_mask]) / (pos_signals.max() - rolling_top_threshold[positive_mask].min())
    # if negative_mask.any():
    #     neg_signals = filtered_signal[negative_mask]
    #     filtered_signal[negative_mask] = (neg_signals - rolling_bottom_threshold[negative_mask]) / (rolling_bottom_threshold[negative_mask].max() - neg_signals.min())

    return filtered_signal


FREQUENCY_MAP = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1H",
    "4h": "4H",
    "1d": "1D",
}


def create_date_full_time_index(
    start_date: str, end_date: str, frequency: str
) -> pd.DatetimeIndex:
    """创建指定日期的完整时间索引，覆盖该日期内的所有周期"""
    if frequency not in FREQUENCY_MAP:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {list(FREQUENCY_MAP.keys())}"
        )
    start_time = pd.to_datetime(f"{start_date}", format="%Y%m%d", utc=True)
    end_time = pd.to_datetime(f"{end_date}", format="%Y%m%d", utc=True) + pd.DateOffset(
        days=1
    )

    # 生成完整的时间索引
    complete_index = pd.date_range(
        start=start_time,
        end=end_time,
        freq=FREQUENCY_MAP[frequency],
        tz=start_time.tz,
        inclusive="left",
    )

    return complete_index


def create_complete_time_index(
    start_month: str, end_month: str, frequency: str
) -> pd.DatetimeIndex:
    """创建完整的时间索引，覆盖指定时间范围内的所有周期"""
    if frequency not in FREQUENCY_MAP:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {list(FREQUENCY_MAP.keys())}"
        )
    start_time = pd.to_datetime(f"{start_month}01", format="%Y%m%d", utc=True)
    end_time = pd.to_datetime(
        f"{end_month}01", format="%Y%m%d", utc=True
    ) + pd.DateOffset(months=1)

    # 生成完整的时间索引
    complete_index = pd.date_range(
        start=start_time,
        end=end_time,
        freq=FREQUENCY_MAP[frequency],
        tz=start_time.tz,
        inclusive="left",
    )

    # 统一转换为毫秒精度，避免与从毫秒时间戳转换的索引比较时出现精度不一致
    complete_index = complete_index.as_unit("ms")

    return complete_index


def get_month_range(start_month: str, end_month: str):
    """
    生成月份范围列表

    Args:
        start_month: 起始月份（格式：YYYYMM）
        end_month: 结束月份（格式：YYYYMM）

    Returns:
        list: 包含所有月份的列表
    """
    start = dt.datetime.strptime(start_month, "%Y%m")
    end = dt.datetime.strptime(end_month, "%Y%m")
    months = pd.date_range(start=start, end=end, freq="MS").strftime("%Y%m").tolist()
    return months


def get_date_range(start_month: str, end_month: str) -> list[str]:
    """生成日期范围内所有日期的列表"""
    dates = []

    # 解析开始和结束月份
    start_year = int(start_month[:4])
    start_month_num = int(start_month[4:])
    end_year = int(end_month[:4])
    end_month_num = int(end_month[4:])

    current_date = dt.datetime(start_year, start_month_num, 1)
    end_date = (
        dt.datetime(end_year, end_month_num + 1, 1)
        if end_month_num < 12
        else dt.datetime(end_year + 1, 1, 1)
    )

    while current_date < end_date:
        dates.append(current_date.strftime("%Y%m%d"))
        current_date += dt.timedelta(days=1)

    return dates


def get_previous_month(month: str) -> str:
    """
    获取给定月份的前一个月份

    Args:
        month: 当前月份（格式：YYYYMM）

    Returns:
        str: 前一个月份（格式：YYYYMM）
    """
    date = dt.datetime.strptime(month, "%Y%m")
    previous_date = date - pd.DateOffset(months=1)
    return previous_date.strftime("%Y%m")


def path_exists(path: str) -> bool:
    """
    检查路径是否存在

    Args:
        path: 要检查的路径

    Returns:
        bool: 如果路径存在则返回True，否则返回False
    """
    return os.path.exists(path)


def create_directory(path: str):
    """
    创建目录，如果目录已存在则不做任何操作

    Args:
        path: 要创建的目录路径
    """
    os.makedirs(path, exist_ok=True)


def paths(*args) -> str:
    """
    连接多个路径组件

    Args:
        *args: 路径组件

    Returns:
        str: 连接后的完整路径
    """
    return os.path.join(*args)


if __name__ == "__main__":
    import pandas as pd

    # 月初序列
    months = (
        pd.date_range(start="2024-01-01", end="2024-12-31", freq="MS")
        .strftime("%Y%m")
        .tolist()
    )

    # 月末序列
    month_ends = pd.date_range(start="2024-01-01", end="2024-12-31", freq="M")
    print("Months:", months)
    print("Month Ends:", month_ends)
    prev_month = get_previous_month("202401")
    print("Previous Month of 202401:", prev_month)


def backtest_ts_signal(
    signal: pd.Series,
    close: pd.Series,
    ret_step: int,
    factor_name: str = "",
    output_dir: str = None,
    if_draw: bool = True,
) -> dict:
    """
    对时序信号进行回测，计算指标并绘制图表

    Args:
        signal: 信号序列（因子值），index为时间
        close: pd.Series,收盘价序列，index为时间
        ret_step: 收益率计算步长
        factor_name: 因子名称
        output_dir: 输出目录
        if_draw: 是否绘图

    Returns:
        dict: 包含IC指标、信号、收盘价等信息
    """
    import logging
    from util.evaluate import (
        draw_curve,
        draw_seg_return,
        draw_pos_neg_curve,
    )
    from feature_bt_ts import calculate_ic_metrics

    logger = logging.getLogger(__name__)

    result = {}
    result["signal"] = signal
    result["close"] = close

    # 计算IC指标：因子值与未来收益率的相关性
    try:
        future_returns = close.pct_change(ret_step).shift(-ret_step)
        ic_metrics = calculate_ic_metrics(
            factor_values=signal,
            returns=future_returns,
        )
        result["ic_metrics"] = ic_metrics
        logger.info(
            f"IC指标 - IC: {ic_metrics.get('ic', 0):.4f}, "
            f"RankIC: {ic_metrics.get('rankic', 0):.4f}"
        )
    except Exception as e:
        logger.warning(f"计算IC指标失败: {e}")
        result["ic_metrics"] = {}

    # 绘图
    if if_draw and output_dir is not None:
        symbol = signal.name if signal.name else "symbol"

        # 转换为DataFrame格式
        sig_df = pd.DataFrame({symbol: signal})
        close_df = pd.DataFrame({symbol: close})

        try:
            draw_curve(
                df_close=close_df,
                sig=sig_df,
                if_draw=True,
                plot_path=f"{output_dir}/pnl_curve_{symbol}.png",
                factor_name=factor_name,
            )
        except Exception as e:
            logger.warning(f"绘制pnl_curve失败: {e}")

        try:
            draw_seg_return(
                df_close=close_df,
                sig=sig_df,
                plot_path=f"{output_dir}/seg_return_{symbol}.png",
                factor_name=factor_name,
            )
        except Exception as e:
            logger.warning(f"绘制seg_return失败: {e}")

        try:
            draw_pos_neg_curve(
                df_close=close_df,
                sig=sig_df,
                plot_path=f"{output_dir}/pnl_pos_neg_curve_{symbol}.png",
                factor_name=factor_name,
            )
        except Exception as e:
            logger.warning(f"绘制pnl_pos_neg_curve失败: {e}")

    return result
