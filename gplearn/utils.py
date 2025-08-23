"""gplearn所需的实用工具。

这些函数大多是scikit-learn中一些关键实用函数的略微修改版本，gplearn依赖于这些函数。
它们驻留在此处是为了保持跨不同scikit-learn版本的兼容性。

"""

import numbers

import numpy as np
from joblib import cpu_count


def check_random_state(seed):
    """将种子转换为np.random.RandomState实例

    Parameters
    ----------
    seed : None | int | instance of RandomState
        如果seed为None，则返回np.random使用的RandomState单例。
        如果seed是一个int，则返回一个新的RandomState实例，该实例以seed为种子。
        如果seed已经是一个RandomState实例，则返回它。
        否则引发ValueError。

    """
    if seed is None or seed is np.random:
        return np.random.mtrand._rand
    if isinstance(seed, (numbers.Integral, np.integer)):
        return np.random.RandomState(seed)
    if isinstance(seed, np.random.RandomState):
        return seed
    raise ValueError(
        "%r cannot be used to seed a numpy.random.RandomState" " instance" % seed
    )


def _get_n_jobs(n_jobs):
    """获取计算的作业数。

    此函数重新实现了joblib的逻辑，以根据cpu计数确定实际的作业数。
    如果为-1，则使用所有CPU。如果给定1，则不使用任何并行计算代码，这对于调试很有用。
    对于低于-1的n_jobs，将使用（n_cpus + 1 + n_jobs）。因此，对于n_jobs = -2，将使用除一个以外的所有CPU。

    Parameters
    ----------
    n_jobs : int
        joblib约定中声明的作业数。

    Returns
    -------
    n_jobs : int
        实际的作业数，为正整数。

    """
    if n_jobs < 0:
        return max(cpu_count() + 1 + n_jobs, 1)
    elif n_jobs == 0:
        raise ValueError("Parameter n_jobs == 0 has no meaning.")
    else:
        return n_jobs


def _partition_estimators(n_estimators, n_jobs):
    """用于在作业之间划分估计器的私有函数。"""
    # 计算作业数
    n_jobs = min(_get_n_jobs(n_jobs), n_estimators)

    # 在作业之间划分估计器
    n_estimators_per_job = (n_estimators // n_jobs) * np.ones(n_jobs, dtype=int)
    n_estimators_per_job[: n_estimators % n_jobs] += 1
    starts = np.cumsum(n_estimators_per_job)

    return n_jobs, n_estimators_per_job.tolist(), [0] + starts.tolist()
