"""用于创建程序的函数。

:mod:`gplearn.functions` 模块包含 gplearn 程序使用的所有函数。它还包含一个帮助方法，供用户定义他们自己的自定义函数。
"""

# 作者：Trevor Stephens <trevorstephens.com>
#
# 许可证：BSD 3 clause

import numpy as np
from joblib import wrap_non_picklable_objects

__all__ = ["make_function"]


class _Function(object):
    """数学关系的表示，程序中的一个节点。

    这个对象能够用 NumPy 向量化参数调用，并返回一个基于数学关系的 resulting 向量。

    Parameters
    ----------
    function : callable
        一个函数，带有签名 function(x1, *args)，返回一个与它的参数具有相同形状的 Numpy 数组。

    name : str
        该函数在程序及其可视化中应该表示的名称。

    arity : int
        ``function`` 接受的参数数量。

    """

    def __init__(self, function, name, arity):
        self.function = function
        self.name = name
        self.arity = arity

    def __call__(self, *args):
        return self.function(*args)


def make_function(*, function, name, arity, wrap=True):
    """创建一个函数节点，一个数学关系的表示。

    这个工厂函数创建一个函数节点，任何程序中的核心节点之一。resulting 对象能够用 NumPy 向量化
    参数调用，并返回一个基于数学关系的 resulting 向量。

    Parameters
    ----------
    function : callable
        一个函数，带有签名 `function(x1, *args)`，返回一个与它的参数具有相同形状的 Numpy 数组。

    name : str
        该函数在程序及其可视化中应该表示的名称。

    arity : int
        `function` 接受的参数数量。

    wrap : bool, optional (default=True)
        当并行运行时，Python 的默认 pickler 不支持自定义函数的 pickling。这个选项会使用
        cloudpickle 包装该函数，允许你 pickle 你的解决方案，但是进化可能会运行得稍微慢一些。
        如果你在交互式的 Python 会话中单线程运行，或者不需要保存模型，设置为 `False` 以获得更快的运行速度。

    """
    if not isinstance(arity, int):
        raise ValueError("arity 必须是一个 int，得到 %s" % type(arity))
    if not isinstance(function, np.ufunc):
        if function.__code__.co_argcount != arity:
            raise ValueError(
                "arity %d 与 %d 的函数参数所需数量不匹配。"
                % (arity, function.__code__.co_argcount)
            )
    if not isinstance(name, str):
        raise ValueError("name 必须是一个字符串，得到 %s" % type(name))
    if not isinstance(wrap, bool):
        raise ValueError("wrap 必须是一个 bool，得到 %s" % type(wrap))

    # 检查输出形状
    args = [np.ones(10) for _ in range(arity)]
    try:
        function(*args)
    except (ValueError, TypeError):
        raise ValueError("提供的函数 %s 不支持 %d 的 arity。" % (name, arity))
    if not hasattr(function(*args), "shape"):
        raise ValueError("提供的函数 %s 没有返回一个 numpy 数组。" % name)
    if function(*args).shape != (10,):
        raise ValueError("提供的函数 %s 没有返回与输入向量相同的形状。" % name)

    # 检查闭包以获得零和负输入参数
    args = [np.zeros(10) for _ in range(arity)]
    if not np.all(np.isfinite(function(*args))):
        raise ValueError("提供的函数 %s 在参数向量中没有针对零的闭包。" % name)
    args = [-1 * np.ones(10) for _ in range(arity)]
    if not np.all(np.isfinite(function(*args))):
        raise ValueError("提供的函数 %s 在参数向量中没有针对负数的闭包。" % name)

    if wrap:
        return _Function(
            function=wrap_non_picklable_objects(function), name=name, arity=arity
        )
    return _Function(function=function, name=name, arity=arity)


def _protected_division(x1, x2):
    """除法 (x1/x2) 的闭包，用于零分母。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(x2) > 0.001, np.divide(x1, x2), 1.0)


def _protected_sqrt(x1):
    """平方根的闭包，用于负参数。"""
    return np.sqrt(np.abs(x1))


def _protected_log(x1):
    """log 的闭包，用于零和负参数。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(x1) > 0.001, np.log(np.abs(x1)), 0.0)


def _protected_inverse(x1):
    """inverse 的闭包，用于零参数。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(x1) > 0.001, 1.0 / x1, 0.0)


def _sigmoid(x1):
    """logistic 函数的特殊情况，用于转换为概率。"""
    with np.errstate(over="ignore", under="ignore"):
        return 1 / (1 + np.exp(-x1))


add2 = _Function(function=np.add, name="add", arity=2)
sub2 = _Function(function=np.subtract, name="sub", arity=2)
mul2 = _Function(function=np.multiply, name="mul", arity=2)
div2 = _Function(function=_protected_division, name="div", arity=2)
sqrt1 = _Function(function=_protected_sqrt, name="sqrt", arity=1)
log1 = _Function(function=_protected_log, name="log", arity=1)
neg1 = _Function(function=np.negative, name="neg", arity=1)
inv1 = _Function(function=_protected_inverse, name="inv", arity=1)
abs1 = _Function(function=np.abs, name="abs", arity=1)
max2 = _Function(function=np.maximum, name="max", arity=2)
min2 = _Function(function=np.minimum, name="min", arity=2)
sin1 = _Function(function=np.sin, name="sin", arity=1)
cos1 = _Function(function=np.cos, name="cos", arity=1)
tan1 = _Function(function=np.tan, name="tan", arity=1)
sig1 = _Function(function=_sigmoid, name="sig", arity=1)

_function_map = {
    "add": add2,
    "sub": sub2,
    "mul": mul2,
    "div": div2,
    "sqrt": sqrt1,
    "log": log1,
    "abs": abs1,
    "neg": neg1,
    "inv": inv1,
    "max": max2,
    "min": min2,
    "sin": sin1,
    "cos": cos1,
    "tan": tan1,
}
