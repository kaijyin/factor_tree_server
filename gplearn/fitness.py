"""用于评估程序适应度的指标。

:mod:`gplearn.fitness` 模块包含一些用于评估 :mod:`gplearn.genetic` 模块创建的计算机程序的指标。
"""

# 作者：Trevor Stephens <trevorstephens.com>
#
# 许可证：BSD 3 clause

import numbers

import numpy as np
from joblib import wrap_non_picklable_objects
from scipy.stats import rankdata

__all__ = ["make_fitness"]


class _Fitness(object):
    """用于衡量因子质量的指标。

    这个对象能够用 NumPy 向量化参数调用，并返回一个 resulting 浮点数分数,表示这个因子的质量

    Parameters
    ----------
    function : callable
        一个函数，带有签名 function(list[str])，返回一个浮点数, 表示指标。

    greater_is_better : bool
        是否 `function` 的较高值表示更好的拟合。一般来说，对于指示误差大小的指标，这将为 False，
        而对于指示拟合质量的指标，这将为 True。

    """

    def __init__(self, function, greater_is_better):
        self.function = function
        self.greater_is_better = greater_is_better
        self.sign = 1 if greater_is_better else -1

    def __call__(self, *args):
        return self.function(*args)


def make_fitness(*, function, greater_is_better):
    """创建一个适应度度量，一个用于评分程序拟合质量的指标。

    这个工厂函数创建一个适应度度量对象，该对象衡量程序拟合的质量，从而衡量其进行遗传操作进入下一代的可能性。
    resulting 对象能够用 NumPy 向量化参数调用，并返回一个 resulting 浮点数分数，用于量化程序对真实关系的表示质量。

    Parameters
    ----------
    function : callable
        一个函数，带有签名 function(expression)，返回一个浮点数。
        其中 `expression` 是遗传因子的表达式。

    greater_is_better : bool
        是否 `function` 的较高值表示更好的拟合。一般来说，对于指示误差大小的指标，这将为 False，
        而对于指示拟合质量的指标，这将为 True。

    """
    if not isinstance(greater_is_better, bool):
        raise ValueError(
            "greater_is_better must be bool, got %s" % type(greater_is_better)
        )
    return _Fitness(function=function, greater_is_better=greater_is_better)


def _weighted_pearson(y, y_pred, w):
    """计算加权 Pearson 相关系数。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        y_pred_demean = y_pred - np.average(y_pred, weights=w)
        y_demean = y - np.average(y, weights=w)
        corr = (np.sum(w * y_pred_demean * y_demean) / np.sum(w)) / np.sqrt(
            (np.sum(w * y_pred_demean**2) * np.sum(w * y_demean**2)) / (np.sum(w) ** 2)
        )
    if np.isfinite(corr):
        return np.abs(corr)
    return 0.0


def _weighted_spearman(y, y_pred, w):
    """计算加权 Spearman 相关系数。"""
    y_pred_ranked = np.apply_along_axis(rankdata, 0, y_pred)
    y_ranked = np.apply_along_axis(rankdata, 0, y)
    return _weighted_pearson(y_pred_ranked, y_ranked, w)


weighted_pearson = _Fitness(function=_weighted_pearson, greater_is_better=True)
weighted_spearman = _Fitness(function=_weighted_spearman, greater_is_better=True)

_fitness_map = {
    "pearson": weighted_pearson,
    "spearman": weighted_spearman,
}
