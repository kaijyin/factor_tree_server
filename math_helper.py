import numpy as np
from scipy.stats import t
from typing import Tuple


# 指标	优秀范围	有用范围	较弱范围
# IC	> 0.02	0.01 ≤ IC ≤ 0.02	< 0.01
# IR	> 0.5	0.3 ≤ IR ≤ 0.5	< 0.3
# Sharpe	> 1.0	0.5 ≤ Sharpe ≤ 1.0	< 0.5
# t 值	> 2.0	1.5 ≤ t ≤ 2.0	< 1.5
# p 值	< 0.05	0.05 ≤ p ≤ 0.1	> 0.1
def calculate_time_series_ic(
    factors: np.ndarray, returns: np.ndarray
) -> Tuple[float, float]:
    """
    计算时序 IC（Time-series IC）

    参数:
        factors: 形状为 [days, stocks] 的因子值数组
        returns: 形状为 [days, stocks] 的收益率数组

    返回:
        (ic_mean, ic_std): 时序 IC 的均值和标准差
    """
    stock_count = factors.shape[1]
    time_series_ic = []
    for stock in range(stock_count):
        # 获取单只股票的因子值和收益率
        factor_values = factors[:, stock]
        return_values = returns[:, stock]

        # 去除 nan 值
        valid_mask = ~(np.isnan(factor_values) | np.isnan(return_values))
        # nan表示因子无信号，所以当时的ret不该计算
        if np.sum(valid_mask) > 1:  # 至少需要两个有效点计算相关系数
            ic = np.corrcoef(factor_values[valid_mask], return_values[valid_mask])[0, 1]
            time_series_ic.append(ic)

    # 计算时序 IC 的均值和标准差
    if (
        len(time_series_ic) > 0 and np.nansum(np.abs(time_series_ic)) > 0
    ):  # 使用len而不是count
        ic_mean = np.nanmean(time_series_ic)
        ic_std = np.nanstd(time_series_ic)
    else:
        ic_mean, ic_std = 0.0, 0.0

    return ic_mean, ic_std


def calculate_cross_sectional_ic(
    factors: np.ndarray, returns: np.ndarray
) -> Tuple[float, float]:
    """
    计算截面 IC（Cross-sectional IC）

    参数:
        factors: 形状为 [days, stocks] 的因子值数组
        returns: 形状为 [days, stocks] 的收益率数组

    返回:
        (ic_mean, ic_std): 截面 IC 的均值和标准差
    """
    day_count = factors.shape[0]
    cross_sectional_ic = []

    for day in range(day_count):
        # 获取单天的因子值和收益率
        factor_values = factors[day, :]
        return_values = returns[day, :]

        # 去除 nan 值
        valid_mask = ~(np.isnan(factor_values) | np.isnan(return_values))
        if np.sum(valid_mask) > 1:  # 至少需要两个有效点计算相关系数
            ic = np.corrcoef(factor_values[valid_mask], return_values[valid_mask])[0, 1]
            cross_sectional_ic.append(ic)

    # 计算截面 IC 的均值和标准差
    if cross_sectional_ic:
        ic_mean = np.nanmean(cross_sectional_ic)
        ic_std = np.nanstd(cross_sectional_ic)
    else:
        ic_mean, ic_std = 0.0, 0.0

    return ic_mean, ic_std


def calculate_ic(factors: np.ndarray, returns: np.ndarray) -> Tuple[float, float]:
    """
    计算时序 IC 和截面 IC

    参数:
        factors: 形状为 [days, stocks] 的因子值数组
        returns: 形状为 [days, stocks] 的收益率数组

    返回:
        ((time_series_ic_mean, time_series_ic_std), (cross_sectional_ic_mean, cross_sectional_ic_std)):
        时序 IC 和截面 IC 的均值和标准差
    """
    time_series_ic = calculate_time_series_ic(factors, returns)
    # cross_sectional_ic = calculate_cross_sectional_ic(factors, returns)
    # return time_series_ic, cross_sectional_ic
    return time_series_ic


def calculate_ir(ic_mean: float, ic_std: float) -> float:
    """
    计算信息比率(IR)

    参数:
        ic_mean: IC均值
        ic_std: IC标准差

    返回:
        ir: 信息比率
    """
    return ic_mean / ic_std if ic_std > 0 else 0


# TODO:具体怎么计算时序收益率,需要找专门做这个的问问
def calculate_time_series_sharpe(factors: np.ndarray, returns: np.ndarray) -> float:
    """
    计算时序 Sharpe 比率（Time-series Sharpe）

    参数:
        factors: 形状为 [days, stocks] 的因子值数组
        returns: 形状为 [days, stocks] 的收益率数组

    返回:
        sharpe: 时序 Sharpe 比率
    """
    stock_count = factors.shape[1]
    strategy_returns = []

    for stock in range(stock_count):
        # 获取单只股票的因子值和收益率
        factor_values = factors[:, stock]
        return_values = returns[:, stock]

        # 将factor_values中的NaN填充为0
        factor_values_filled = np.nan_to_num(factor_values, nan=0.0)
        # 仅过滤掉return_values中的NaN值
        valid_mask = ~np.isnan(return_values)

        if np.sum(valid_mask) > 1:  # 至少需要两个有效点
            # 不应该做任何标准化,
            # 1.默认因子值已经标准化了
            # 2.满足因子值>0为多头信号，<0为空头信号
            normalized_factor = factor_values_filled[valid_mask]
            # 按因子值加权的收益
            # 去绝对值的含义是
            # 因子为正就做多,因子为负就做空,且对因子值大小加权,即越靠近两端对收益的影响越大
            abs_sum = np.sum(np.abs(normalized_factor))
            weighted_return = (
                np.sum(normalized_factor * return_values[valid_mask]) / abs_sum
                if abs_sum > 0
                else 0
            )
            strategy_returns.append(weighted_return)

    return (
        (np.mean(strategy_returns) / np.std(strategy_returns))
        if np.std(strategy_returns) > 0
        else 0
    )


def calculate_time_series_seg_sharpe(
    factors: np.ndarray, returns: np.ndarray, segregate_num: int
) -> list:
    """
    计算时序分组Sharpe比率

    将每只股票的因子值分成segregate_num组，计算每组的Sharpe比率

    Args:
        factors: 因子值矩阵，形状为 [time_steps, stock_count]
        returns: 收益率矩阵，形状为 [time_steps, stock_count]
        segregate_num: 分组数量

    Returns:
        list: 每个分组的Sharpe比率列表
    """
    stock_count = factors.shape[1]
    group_returns = [[] for _ in range(segregate_num)]  # 每个分组的收益率列表

    # 对每只股票单独处理
    for stock in range(stock_count):
        # 获取单只股票的因子值和收益率序列
        factor_values = factors[:, stock]
        return_values = returns[:, stock]

        # 过滤NaN值
        # TODO:这里应该过滤无信号时的数据吗?
        # 但没有标准化，所以也不好直接设一个值,最好是设均值
        valid_mask = ~(np.isnan(factor_values) | np.isnan(return_values))
        valid_factors = factor_values[valid_mask]
        valid_returns = return_values[valid_mask]

        if len(valid_factors) < segregate_num * 2:  # 确保每组至少有2个样本
            continue

        # 按因子值大小排序
        sorted_indices = np.argsort(valid_factors)
        sorted_factors = valid_factors[sorted_indices]
        sorted_returns = valid_returns[sorted_indices]

        # 计算每组的大小
        group_size = len(sorted_factors) // segregate_num

        # 为每个分组计算平均收益率
        for g in range(segregate_num):
            start_idx = g * group_size
            end_idx = (
                (g + 1) * group_size if g < segregate_num - 1 else len(sorted_factors)
            )

            if start_idx >= len(sorted_factors):
                continue

            group_factor = sorted_factors[start_idx:end_idx]
            group_return = sorted_returns[start_idx:end_idx]

            # 使用因子值作为权重（正为多头，负为空头）
            abs_sum = np.sum(np.abs(group_factor))
            if abs_sum > 0:
                weighted_return = np.sum(group_factor * group_return) / abs_sum
                group_returns[g].append(weighted_return)

    # 计算每个分组的Sharpe比率
    group_sharpes = []

    for g, returns_list in enumerate(group_returns):
        if len(returns_list) > 1 and np.nansum(np.abs(returns_list)) > 0:
            mean_return = np.nanmean(returns_list)
            std_return = np.nanstd(returns_list)

            if std_return > 0:
                sharpe = mean_return / std_return
            else:
                sharpe = 0.0
        else:
            sharpe = 0.0

        group_sharpes.append(sharpe)

    return group_sharpes


def calculate_cross_sectional_sharpe(factors: np.ndarray, returns: np.ndarray) -> float:
    """
    计算截面 Sharpe 比率（Cross-sectional Sharpe）

    参数:
        factors: 形状为 [days, stocks] 的因子值数组
        returns: 形状为 [days, stocks] 的收益率数组

    返回:
        sharpe: 截面 Sharpe 比率
    """
    day_count = factors.shape[0]
    strategy_returns = []

    for day in range(day_count):
        # 获取单天的因子值和收益率
        factor_values = factors[day, :]
        return_values = returns[day, :]

        # 去除 nan 值
        valid_mask = ~(np.isnan(factor_values) | np.isnan(return_values))
        if np.sum(valid_mask) > 1:  # 至少需要两个有效点
            # 标准化因子值
            std = np.std(factor_values[valid_mask])
            normalized_factor = (
                (factor_values[valid_mask] - np.mean(factor_values[valid_mask])) / std
                if std > 0
                else np.zeros_like(factor_values[valid_mask])
            )

            # 按因子值加权的收益
            abs_sum = np.sum(np.abs(normalized_factor))
            weighted_return = (
                np.sum(normalized_factor * return_values[valid_mask]) / abs_sum
                if abs_sum > 0
                else 0
            )
            strategy_returns.append(weighted_return)

    # 计算截面 Sharpe 比率
    strategy_returns = np.array(strategy_returns)
    return (
        (np.mean(strategy_returns) / np.std(strategy_returns) * np.sqrt(252))
        if np.std(strategy_returns) > 0
        else 0
    )


def calculate_sharpe(factors: np.ndarray, returns: np.ndarray) -> float:
    """
    计算时序 Sharpe 和截面 Sharpe 比率

    参数:
        factors: 形状为 [days, stocks] 的因子值数组
        returns: 形状为 [days, stocks] 的收益率数组

    返回:
        (time_series_sharpe, cross_sectional_sharpe): 时序 Sharpe 和截面 Sharpe 比率
    """
    time_series_sharpe = calculate_time_series_sharpe(factors, returns)
    # cross_sectional_sharpe = calculate_cross_sectional_sharpe(factors, returns)
    # return time_series_sharpe, cross_sectional_sharpe
    return time_series_sharpe


def calculate_seg_sharpe(factors: np.ndarray, returns: np.ndarray, seg: int) -> list:
    """
    计算时序 Sharpe 和截面 Sharpe 比率

    参数:
        factors: 形状为 [days, stocks] 的因子值数组
        returns: 形状为 [days, stocks] 的收益率数组

    返回:
        (time_series_sharpe, cross_sectional_sharpe): 时序 Sharpe 和截面 Sharpe 比率
    """
    return calculate_time_series_seg_sharpe(factors, returns, seg)


# 结合 t 值和 p 值判断因子质量
# 高质量因子：
# ( |t| > 2 ) 且 ( p < 0.05 )
# 表示因子对收益的预测能力显著，且置信水平较高。
# 中等质量因子：
# ( |t| \in [1.5, 2] ) 且 ( p \in [0.01, 0.05] )
# 表示因子有一定预测能力，但显著性较弱。
# 低质量因子：
# ( |t| < 1.5 ) 或 ( p > 0.05 )
# 表示因子预测能力较弱或无显著性。


def calculate_t_statistic(ic_mean: float, ic_std: float, n: int) -> Tuple[float, float]:
    """
    计算 t 统计量和显著性水平 (p 值)

    参数:
        ic_mean: IC 均值
        ic_std: IC 标准差
        n: 样本数量

    返回:
        (t_stat, p_value): t 统计量和 p 值
    """
    if ic_std == 0 or n <= 1:
        return 0.0, 1.0  # 如果标准差为 0 或样本数不足，返回默认值

    # 计算 t 统计量
    t_stat = ic_mean / (ic_std / np.sqrt(n))

    # 计算双侧 p 值
    p_value = 2 * (1 - t.cdf(abs(t_stat), df=n - 1))

    return t_stat, p_value
