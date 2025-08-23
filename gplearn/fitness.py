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
    """用于衡量程序适应度的指标。

    这个对象能够用 NumPy 向量化参数调用，并返回一个 resulting 浮点数分数，用于量化程序对真实关系的表示质量。

    Parameters
    ----------
    function : callable
        一个函数，带有签名 function(y, y_pred, sample_weight)，返回一个浮点数。
        其中 `y` 是输入目标 y 向量，`y_pred` 是遗传程序预测的值，`sample_weight` 是样本权重向量。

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


def make_fitness(*, function, greater_is_better, wrap=True):
    """创建一个适应度度量，一个用于评分程序拟合质量的指标。

    这个工厂函数创建一个适应度度量对象，该对象衡量程序拟合的质量，从而衡量其进行遗传操作进入下一代的可能性。
    resulting 对象能够用 NumPy 向量化参数调用，并返回一个 resulting 浮点数分数，用于量化程序对真实关系的表示质量。

    Parameters
    ----------
    function : callable
        一个函数，带有签名 function(y, y_pred, sample_weight)，返回一个浮点数。
        其中 `y` 是输入目标 y 向量，`y_pred` 是遗传程序预测的值，`sample_weight` 是样本权重向量。

    greater_is_better : bool
        是否 `function` 的较高值表示更好的拟合。一般来说，对于指示误差大小的指标，这将为 False，
        而对于指示拟合质量的指标，这将为 True。

    wrap : bool, optional (default=True)
        当并行运行时，Python 的默认 pickler 不支持自定义指标的 pickling。这个选项会使用 cloudpickle 包装该函数，
        允许你 pickle 你的解决方案，但是进化可能会运行得稍微慢一些。如果你在交互式的 Python 会话中单线程运行，
        或者不需要保存模型，设置为 `False` 以获得更快的运行速度。

    """
    if not isinstance(greater_is_better, bool):
        raise ValueError(
            "greater_is_better must be bool, got %s" % type(greater_is_better)
        )
    if not isinstance(wrap, bool):
        raise ValueError("wrap must be an bool, got %s" % type(wrap))
    if function.__code__.co_argcount != 3:
        raise ValueError(
            "function requires 3 arguments (y, y_pred, w),"
            " got %d." % function.__code__.co_argcount
        )
    if not isinstance(
        function(np.array([1, 1]), np.array([2, 2]), np.array([1, 1])), numbers.Number
    ):
        raise ValueError("function must return a numeric.")

    if wrap:
        return _Fitness(
            function=wrap_non_picklable_objects(function),
            greater_is_better=greater_is_better,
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


def _mean_absolute_error(y, y_pred, w):
    """计算平均绝对误差。"""
    return np.average(np.abs(y_pred - y), weights=w)


def _mean_square_error(y, y_pred, w):
    """计算均方误差。"""
    return np.average(((y_pred - y) ** 2), weights=w)


def _root_mean_square_error(y, y_pred, w):
    """计算均方根误差。"""
    return np.sqrt(np.average(((y_pred - y) ** 2), weights=w))


def _log_loss(y, y_pred, w):
    """计算对数损失。"""
    eps = 1e-15
    inv_y_pred = np.clip(1 - y_pred, eps, 1 - eps)
    y_pred = np.clip(y_pred, eps, 1 - eps)
    score = y * np.log(y_pred) + (1 - y) * np.log(inv_y_pred)
    return np.average(-score, weights=w)


weighted_pearson = _Fitness(function=_weighted_pearson, greater_is_better=True)
weighted_spearman = _Fitness(function=_weighted_spearman, greater_is_better=True)
mean_absolute_error = _Fitness(function=_mean_absolute_error, greater_is_better=False)
mean_square_error = _Fitness(function=_mean_square_error, greater_is_better=False)
root_mean_square_error = _Fitness(
    function=_root_mean_square_error, greater_is_better=False
)
log_loss = _Fitness(function=_log_loss, greater_is_better=False)

_fitness_map = {
    "pearson": weighted_pearson,
    "spearman": weighted_spearman,
    "mean absolute error": mean_absolute_error,
    "mse": mean_square_error,
    "rmse": root_mean_square_error,
    "log loss": log_loss,
}
