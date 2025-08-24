"""用于创建程序的函数。

:mod:`gplearn.functions` 模块包含 gplearn 程序使用的所有函数。它还包含一个帮助方法，供用户定义他们自己的自定义函数。
"""

# 作者：Trevor Stephens <trevorstephens.com>
#
# 许可证：BSD 3 clause

import numpy as np

__all__ = ["make_function"]


class _Function(object):
    """函数，表达式(树)中的一个非叶子节点。

    Parameters
    ----------
    name : str
        该函数在程序及其可视化中应该表示的名称。
    arity : int
        函数接受的参数数量。
    """

    def __init__(self, name, arity):
        self.name = name
        self.arity = arity

    def __str__(self):
        return self.name


def make_function(*, name, arity):
    """创建一个函数节点，一个数学关系的表示。

    这个工厂函数创建一个函数节点，任何程序中的核心节点之一。

    Parameters
    ----------
    name : str
        该函数在程序及其可视化中应该表示的名称。

    arity : int
         函数接受的参数数量。
    """
    if not isinstance(arity, int):
        raise ValueError("arity 必须是一个 int，得到 %s" % type(arity))
    if not isinstance(name, str):
        raise ValueError("name 必须是一个字符串，得到 %s" % type(name))

    return _Function(name=name, arity=arity)


# TODO:把我的因子定义全部在这里加上

add2 = _Function(name="add", arity=2)
sub2 = _Function(name="sub", arity=2)
mul2 = _Function(name="mul", arity=2)
div2 = _Function(name="div", arity=2)
sqrt1 = _Function(name="sqrt", arity=1)
log1 = _Function(name="log", arity=1)
neg1 = _Function(name="neg", arity=1)
inv1 = _Function(name="inv", arity=1)
abs1 = _Function(name="abs", arity=1)
max2 = _Function(name="max", arity=2)
min2 = _Function(name="min", arity=2)
sin1 = _Function(name="sin", arity=1)
cos1 = _Function(name="cos", arity=1)
tan1 = _Function(name="tan", arity=1)
sig1 = _Function(name="sig", arity=1)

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
