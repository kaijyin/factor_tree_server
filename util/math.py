import numpy as np
import pandas as pd
from scipy.stats import t
from typing import Tuple


# 指标	优秀范围	有用范围	较弱范围
# IC	> 0.02	0.01 ≤ IC ≤ 0.02	< 0.01
# IR	> 0.5	0.3 ≤ IR ≤ 0.5	< 0.3
# Sharpe	> 1.0	0.5 ≤ Sharpe ≤ 1.0	< 0.5
# t 值	> 2.0	1.5 ≤ t ≤ 2.0	< 1.5
# p 值	< 0.05	0.05 ≤ p ≤ 0.1	> 0.1


def calculate_cross_sectional_ic_values(
    factors: np.ndarray,
    returns: np.ndarray,
    rankic=True,
    min_valid_count=100,  # 至少100个有效样本
) -> Tuple[list, float]:
    """
    计算截面Rank IC（使用Spearman秩相关系数）

    参数:
        factors: 形状为 [days, stocks] 的因子值数组
        returns: 形状为 [days, stocks] 的收益率数组

    返回:
        ic_mean_values: 时序 Rank IC
    """
    from scipy.stats import spearmanr

    timestamp_count = factors.shape[0]
    cross_sectional_ic = []
    nan_count = 0
    for timestamp_idx in range(timestamp_count):
        factor_values = factors[timestamp_idx, :]
        return_values = returns[timestamp_idx, :]

        # 去除 nan 值
        valid_mask = ~(np.isnan(factor_values) | np.isnan(return_values))
        nan_count += np.sum(~valid_mask)

        valid_count = np.sum(valid_mask)

        # nan表示因子无信号，所以当时的ret不该计算
        if valid_count >= min_valid_count:
            if rankic:
                # spearmanr返回(correlation, pvalue)，我们只需要correlation
                ic, _ = spearmanr(factor_values[valid_mask], return_values[valid_mask])
            else:
                # 计算皮尔逊相关系数
                ic = np.corrcoef(factor_values[valid_mask], return_values[valid_mask])[
                    0, 1
                ]
            # 检查结果是否为NaN (可能由于常数序列导致)
            if not np.isnan(ic):
                cross_sectional_ic.append(ic)

    return cross_sectional_ic, nan_count


# def calculate_time_series_ic_values(
#     factors: np.ndarray, returns: np.ndarray, rankic: bool = False
# ) -> Tuple[list, float]:
#     """
#     计算时序 IC

#     参数:
#         factors: 形状为 [days, stocks] 的因子值数组
#         returns: 形状为 [days, stocks] 的收益率数组
#         rankic: 是否使用秩相关

#     返回:
#         ic_values: 时序 IC 列表
#         nan_count: NaN 计数
#     """
#     from scipy.stats import spearmanr

#     stock_count = factors.shape[1] if factors.ndim > 1 else 1
#     time_series_ic = []
#     signal_position = []
#     nan_count = 0

#     # 处理 NaN 值
#     factors = np.nan_to_num(factors, nan=0.0)
#     returns = np.nan_to_num(returns, nan=0.0)

#     print("计算时序IC")

#     for stock in range(stock_count):

#         factor_values = factors[:, stock]
#         return_values = returns[:, stock]

#         # 设置合理的窗口大小
#         window = 144000

#         for start in range(0, len(factor_values) - window + 1, 1440):
#             end = start + window
#             window_factor = factor_values[start:end]
#             window_return = return_values[start:end]

#             # 计算相关系数
#             if rankic:
#                 ic, _ = spearmanr(window_factor, window_return)
#             else:
#                 ic = np.corrcoef(window_factor, window_return)[0, 1]

#             time_series_ic.append(ic)
#             print(ic)

#         # 画出ic随时间变化的图
#         import matplotlib.pyplot as plt

#         plt.figure(figsize=(12, 6))
#         plt.plot(time_series_ic, label=f"Stock {stock} Rolling IC (window={window})")
#         plt.axhline(y=0, color="red", linestyle="--", alpha=0.5)
#         plt.ylabel("IC值")
#         plt.grid(True, alpha=0.3)
#         plt.legend()
#         plt.savefig(f"ic_stock_{stock}.png")

#     return time_series_ic, nan_count


def calculate_time_series_ic_values(
    factors: np.ndarray,
    returns: np.ndarray,
    rankic=True,
    min_valid_count=100,  # 至少100个有效样本
) -> Tuple[list, float]:
    """
    计算时序 IC

    参数:
        factors: 形状为 [days, stocks] 的因子值数组
        returns: 形状为 [days, stocks] 的收益率数组

    返回:
        ic_mean_values: 时序 IC
    """
    from scipy.stats import spearmanr

    stock_count = factors.shape[1]
    time_series_ic = []
    nan_count = 0
    for stock in range(stock_count):
        # 获取单只股票的因子值和收益率
        factor_values = factors[:, stock]
        return_values = returns[:, stock]

        # 去除 nan 值
        valid_mask = ~(np.isnan(factor_values) | np.isnan(return_values))
        nan_count += np.sum(~valid_mask)

        if np.sum(valid_mask) > min_valid_count:
            # 使用spearmanr计算秩相关系数
            try:
                # spearmanr返回(correlation, pvalue)，我们只需要correlation
                if rankic:
                    ic, _ = spearmanr(
                        factor_values[valid_mask], return_values[valid_mask]
                    )
                else:
                    ic = np.corrcoef(
                        factor_values[valid_mask], return_values[valid_mask]
                    )[0, 1]

                if not np.isnan(ic):
                    time_series_ic.append(ic)
            except Exception as e:
                # 处理可能的计算错误
                print(f"计算相关系数时出错: {e}")
                continue

    return time_series_ic, nan_count


def calculate_ic(
    factors: np.ndarray, returns: np.ndarray, timeserise=True, rankic=True
) -> Tuple[list, float]:
    """
    计算时序 IC 和截面 IC

    参数:
        factors: 形状为 [days, stocks] 的因子值数组
        returns: 形状为 [days, stocks] 的收益率数组

    返回:
        (time_series_ic_mean):
        时序 IC 和截面 IC, Nan样本数量
    """
    if timeserise:
        ic_values, nan_count = calculate_time_series_ic_values(
            factors=factors, returns=returns, rankic=rankic
        )
    else:
        ic_values, nan_count = calculate_cross_sectional_ic_values(
            factors=factors, returns=returns, rankic=rankic
        )
    return ic_values, nan_count


def calculate_cross_secitonal_seg_metrics(
    factors: pd.DataFrame, returns: pd.DataFrame, segregate_num: int
) -> dict:
    """
    计算截面分层指标

    参数:
        factors: 因子值DataFrame
        returns: 收益率DataFrame
        segregate_num: 分组数量

    返回:
        各组的收益率列表，从低因子值组到高因子值组排序
    """
    group_returns = [[] for _ in range(segregate_num)]  # 每组的收益序列
    # 这个函数需要检查是否正确
    # 对每个时间点进行截面分析
    for (_, factor_row), (_, next_return_row) in zip(
        factors.iterrows(), returns.iterrows()
    ):
        next_returns = next_return_row[factor_row.index].values
        factors = factor_row.values

        # 过滤掉NaN值
        valid_mask = ~(np.isnan(factors) | np.isnan(next_returns))
        if np.sum(valid_mask) <= segregate_num:  # 确保有足够的数据点
            continue

        valid_factors = factors[valid_mask]
        valid_returns = next_returns[valid_mask]

        # 按因子值排序
        sort_indices = np.argsort(valid_factors)
        sorted_factors = valid_factors[sort_indices]
        sorted_returns = valid_returns[sort_indices]

        # 分组
        group_size = len(sorted_factors) // segregate_num

        for g in range(segregate_num):
            start_idx = g * group_size
            end_idx = (
                (g + 1) * group_size if g < segregate_num - 1 else len(sorted_factors)
            )
            group_return_list = sorted_returns[start_idx:end_idx]

            # 等权平均
            group_return = np.mean(group_return_list)
            group_returns[g].append(group_return)

    seg_return = []
    for returns_list in group_returns:
        seg_return.append(np.mean(returns_list))

    result = {"seg_return": seg_return}
    return result


def calculate_timeseries_seg_metrics(
    factors: pd.DataFrame, returns: pd.DataFrame, segregate_num: int
) -> dict:
    """
    计算时序分组收益率
    将因子值分成segregate_num组，计算每组的收益率
    Args:
        factors: 因子值DataFrame
        returns: 收益率DataFrame
        segregate_num: 分组数量
    Returns:
        dict: 每个分组的收益率和夏普比率
    """
    group_sharpes = [[] for _ in range(segregate_num)]
    group_returns = [[] for _ in range(segregate_num)]
    seg_sharpe = {}
    seg_return = {}

    # 对每只股票单独处理
    for symbol in factors.columns:
        # 获取单只股票的因子值和收益率序列
        factor_values = factors[symbol].values
        return_values = returns[symbol].values
        # 过滤NaN值
        valid_mask = ~(np.isnan(factor_values) | np.isnan(return_values))
        valid_factors = factor_values[valid_mask]
        valid_returns = return_values[valid_mask]

        if len(valid_factors) < segregate_num * 100:  # 确保每组至少有10个样本
            continue

        # 按因子值大小排序,argsort:返回排序后的索引，sort:返回排序后的值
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
            group_return_list = sorted_returns[start_idx:end_idx]

            # 等权平均
            group_return = np.mean(group_return_list)
            group_sharpe = group_return / np.std(group_return_list)
            group_returns[g].append(group_return)
            group_sharpes[g].append(group_sharpe)

    for g in range(segregate_num):
        seg_sharpe[g] = np.mean(group_sharpes[g])
        seg_return[g] = np.mean(group_returns[g])

    result = {"seg_sharpe": seg_sharpe, "seg_return": seg_return}

    return result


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


# 计算多空收益率，每隔steps个时间点，等权重做多因子值前top_ratio的股票，做空因子值后top_ratio的股票
def calculate_return(
    factors: np.ndarray,
    returns: np.ndarray,
    ret_steps: int,
    top_ratio: float,
) -> float:
    """
    计算收益率

    参数:
        factors: 形状为 [days, stocks] 的因子值数组
        returns: 形状为 [days, stocks] 的收益率数组
        steps: 计算年化收益率的步数
        top_ratio: 选取因子值最高的比例

    返回:
        return: 收益率
    """
    #
    timestamps, stocks = factors.shape
    if timestamps < ret_steps or stocks == 0:
        return 0.0  # 如果数据不足，返回0
    top_count = int(stocks * top_ratio)  # 计算每次选取的股票数量
    total_return = 0.0
    for timestamp in range(0, timestamps - ret_steps, ret_steps):
        # 获取当前时间点的因子值和收益率
        factor_values = factors[timestamp, :]
        return_values = returns[timestamp, :]

        # 去除 NaN 值
        valid_mask = ~(np.isnan(factor_values) | np.isnan(return_values))
        if np.sum(valid_mask) < top_count * 2:  # 至少需要两倍于top_count的有效数据
            continue

        valid_factors = factor_values[valid_mask]
        valid_returns = return_values[valid_mask]

        # 按因子值排序
        sorted_indices = np.argsort(valid_factors)
        sorted_returns = valid_returns[sorted_indices]

        # 选取做多和做空的股票
        long_stocks = sorted_returns[-top_count:]  # 因子值最高的股票
        short_stocks = sorted_returns[:top_count]  # 因子值最低的股票

        # 计算多空组合收益率
        long_return = np.mean(long_stocks) if len(long_stocks) > 0 else 0.0
        short_return = np.mean(short_stocks) if len(short_stocks) > 0 else 0.0

        total_return += long_return - short_return

    return total_return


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


def calculate_seg_return(factors: np.ndarray, returns: np.ndarray, seg: int) -> list:
    """
    计算时序收益率和截面收益率

    参数:
        factors: 形状为 [days, stocks] 的因子值数组
        returns: 形状为 [days, stocks] 的收益率数组

    返回:
        (time_series_return, cross_sectional_return): 时序收益率和截面收益率
    """
    return calculate_cross_sectional_seg_metrics(factors, returns, seg)


def adf_test(factors: np.ndarray, alpha: float = 0.05) -> bool:
    """
    进行ADF检验，判断时间序列是否平稳

    支持一维和二维数组：
    - 一维数组：直接对该序列进行ADF检验
    - 二维数组：对每一列（每只股票）分别进行ADF检验，所有列都平稳才返回True

    参数:
        factors: 时间序列数据，可以是一维或二维数组
                一维：形状为 [时间]
                二维：形状为 [时间, 股票]
        alpha: 显著性水平，默认0.05

    返回:
        bool: 如果p值小于alpha，则返回True，表示序列平稳
    """
    from statsmodels.tsa.stattools import adfuller

    # 处理NaN值
    factors_clean = factors.copy()
    factors_clean[np.isnan(factors_clean)] = 0

    # 检查数组维度
    if factors_clean.ndim == 1:
        # 一维数组：直接检验
        if len(factors_clean) < 10:
            return False  # 数据太少，认为不平稳

        if np.var(factors_clean) == 0:
            return True  # 常数序列，认为平稳

        try:
            result = adfuller(factors_clean)
            p_value = result[1]
            return p_value < alpha
        except:
            return False

    elif factors_clean.ndim == 2:
        # 二维数组：对每一列分别检验
        stock_count = factors_clean.shape[1]

        for stock in range(stock_count):
            factor_values = factors_clean[:, stock]

            # 检查数据长度和方差
            if len(factor_values) < 10:
                return False  # 数据太少，认为不平稳

            if np.var(factor_values) == 0:
                continue  # 常数序列，认为平稳，继续检查下一列

            try:
                result = adfuller(factor_values)
                p_value = result[1]
                if p_value > alpha:
                    return False  # 任何一列不平稳就返回False
            except:
                return False  # 检验失败，认为不平稳

        return True  # 所有列都平稳

    else:
        # 不支持的维度
        raise ValueError(f"不支持的数组维度: {factors_clean.ndim}，只支持1维或2维数组")


def calculate_position(
    X: np.ndarray, y: np.ndarray, X_pred: np.ndarray, threshold: float = 1e-8
) -> np.ndarray:
    """
    计算仓位

    参数:
        X: 特征矩阵
        y: 目标变量
        threshold: 阈值，低于该值的仓位设为0

    返回:
        position: 仓位数组
    """
    # 不添加截距项，直接使用因子数据
    X_design = X  # (n_samples, n_factors)

    # 使用正规方程求解线性回归参数: β = (X'X)^(-1)X'y
    XTX = X_design.T @ X_design
    XTy = X_design.T @ y.reshape(-1, 1)

    # 检查矩阵是否可逆
    if np.linalg.det(XTX) == 0:
        return np.zeros(X_pred.shape[0])  # 返回全0数组

    beta = np.linalg.inv(XTX) @ XTy  # (n_factors, 1)
    coefficients = beta[:, 0]  # 所有系数，没有截距

    # 计算预测仓位（没有截距项）
    positions = X_pred @ coefficients
    # 如果某行的所有因子值绝对值都小于阈值，则该行对应的仓位设为0
    zero_mask = np.all(np.abs(X_pred) < threshold, axis=1)
    positions[zero_mask] = 0  # 将对应位置的仓位设为0

    return positions


def ols(X, y, fit_intercept=True, sample_weight=None):
    """
    普通最小二乘法（OLS）回归
    :param X: 特征矩阵
    :param y: 目标变量
    :param sample_weight: 样本权重（可选）
    :param fit_intercept: 是否拟合截距项
    :return: 回归系数
    """

    if fit_intercept:
        # 如果需要截距项，则在 X 中添加一列全 1
        ones = np.ones((X.shape[0], 1))
        X_design = np.hstack([ones, X])
    else:
        X_design = X

    # 加权最小二乘法求解 beta（含截距）
    if sample_weight is not None:
        # 如果有样本权重，则构造加权矩阵 W
        W = np.diag(sample_weight)
        # 使用加权最小二乘法公式
        XTW = X_design.T @ W
    else:
        XTW = X_design.T
    XTWX = XTW @ X_design
    XTWy = XTW @ y.reshape(-1, 1)
    # 最小二乘法解：(X^T W X)^(-1) X^T W y
    beta = np.linalg.inv(XTWX) @ XTWy
    return beta.flatten()
