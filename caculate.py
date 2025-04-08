import numpy as np
from scipy.stats import t
from typing import Tuple


# 指标	反映的特征	经验判断标准
# IC	因子对未来收益的预测能力	( \text{IC Mean} > 0.03 ) 较好
# IR	因子预测能力的稳定性	( \text{IR} > 0.5 ) 较好
# Sharpe	因子构建组合的风险调整收益率	( \text{Sharpe} > 1.0 ) 较好
# t 值	因子预测能力的显著性	(
# p 值	因子预测能力的置信水平	( p < 0.05 ) 较好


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
    print("stock_count:", stock_count)
    for stock in range(stock_count):
        # 获取单只股票的因子值和收益率
        factor_values = factors[:, stock]
        return_values = returns[:, stock]

        # 去除 nan 值
        valid_mask = ~(np.isnan(factor_values) | np.isnan(return_values))
        if np.sum(valid_mask) > 1:  # 至少需要两个有效点计算相关系数
            ic = np.corrcoef(factor_values[valid_mask], return_values[valid_mask])[0, 1]
            print("ic:", ic)
            time_series_ic.append(ic)

    # 计算时序 IC 的均值和标准差
    if time_series_ic:
        ic_mean = np.mean(time_series_ic)
        ic_std = np.std(time_series_ic)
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
        ic_mean = np.mean(cross_sectional_ic)
        ic_std = np.std(cross_sectional_ic)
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

    # 计算时序 Sharpe 比率
    strategy_returns = np.array(strategy_returns)
    return (
        (np.mean(strategy_returns) / np.std(strategy_returns) * np.sqrt(252))
        if np.std(strategy_returns) > 0
        else 0
    )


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
        n: 样本数量 (即天数)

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
