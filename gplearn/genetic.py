"""Python中的遗传编程，具有受scikit-learn启发的API

:mod:`gplearn.genetic` 模块实现了遗传编程。这些是基于对计算机因子应用进化操作的监督学习方法。
"""

# 作者：Trevor Stephens <trevorstephens.com>
#
# 许可证：BSD 3 clause

import itertools
from abc import ABCMeta, abstractmethod
from time import time
from warnings import warn

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.base import BaseEstimator
from sklearn.base import RegressorMixin, TransformerMixin, ClassifierMixin
from sklearn.exceptions import NotFittedError
from sklearn.utils import compute_sample_weight
from sklearn.utils.validation import check_array, _check_sample_weight
from sklearn.utils.multiclass import check_classification_targets

from ._program import _Program
from .fitness import _fitness_map, _Fitness
from .functions import _function_map, _Function, sig1 as sigmoid
from .utils import _partition_estimators
from .utils import check_random_state

__all__ = ["SymbolicRegressor", "SymbolicClassifier", "SymbolicTransformer"]

MAX_INT = np.iinfo(np.int32).max


def _parallel_evolve(n_programs, parents, X, y, sample_weight, seeds, params):
    """用于并发构建一批因子的私有函数。"""
    n_samples, n_features = X.shape
    # 解包参数
    tournament_size = params["tournament_size"]
    function_set = params["function_set"]
    arities = params["arities"]
    init_depth = params["init_depth"]
    init_method = params["init_method"]
    const_range = params["const_range"]
    metric = params["_metric"]
    transformer = params["_transformer"]
    parsimony_coefficient = params["parsimony_coefficient"]
    method_probs = params["method_probs"]
    p_point_replace = params["p_point_replace"]
    max_samples = params["max_samples"]
    feature_names = params["feature_names"]

    max_samples = int(max_samples * n_samples)

    def _tournament():
        """随机从从父节点中挑选指标靠前的因子。"""
        # 从父节点中随机找一批竞争者出来，选择指标最好的
        contenders = random_state.randint(0, len(parents), tournament_size)
        fitness = [parents[p].fitness_ for p in contenders]
        if metric.greater_is_better:
            parent_index = contenders[np.argmax(fitness)]
        else:
            parent_index = contenders[np.argmin(fitness)]
        return parents[parent_index], parent_index

    # 构建因子
    programs = []

    for i in range(n_programs):

        random_state = check_random_state(seeds[i])

        if parents is None:
            program = None
            genome = None
        else:
            method = random_state.uniform()
            parent, parent_index = _tournament()

            if method < method_probs[0]:
                # 交叉:父节点的某个子树替换为捐赠者的某个子树
                # 其中选到子树节点的概率是0.9，叶子节点的概率是0.1
                donor, donor_index = _tournament()
                program, removed, remains = parent.crossover(
                    donor.program, random_state
                )
                genome = {
                    "method": "Crossover",
                    "parent_idx": parent_index,
                    "parent_nodes": removed,
                    "donor_idx": donor_index,
                    "donor_nodes": remains,
                }
            elif method < method_probs[1]:
                # 子树突变
                # 用随机生成的子树替换原有的子树,感觉误差较大
                # 但是交叉的方法，选择的子树来自于捐赠者，而捐赠者是已经适应度较高的个体,合成更好的因子的概率更高。
                program, removed, _ = parent.subtree_mutation(random_state)
                genome = {
                    "method": "Subtree Mutation",
                    "parent_idx": parent_index,
                    "parent_nodes": removed,
                }
            elif method < method_probs[2]:
                # 提升突变.
                # 类似于剪枝,用子树的子树替换子树,有助于防止因子过拟合.
                program, removed = parent.hoist_mutation(random_state)
                genome = {
                    "method": "Hoist Mutation",
                    "parent_idx": parent_index,
                    "parent_nodes": removed,
                }
            elif method < method_probs[3]:
                # 点突变
                # 每个节点都有p_point_replace的概率被替换为其他函数或字段
                program, mutated = parent.point_mutation(random_state)
                genome = {
                    "method": "Point Mutation",
                    "parent_idx": parent_index,
                    "parent_nodes": mutated,
                }
            else:
                # 繁殖,直接复制父节点
                program = parent.reproduce()
                genome = {
                    "method": "Reproduction",
                    "parent_idx": parent_index,
                    "parent_nodes": [],
                }

        # 如果是
        program = _Program(
            function_set=function_set,
            arities=arities,
            init_depth=init_depth,
            init_method=init_method,
            n_features=n_features,
            metric=metric,
            transformer=transformer,
            const_range=const_range,
            p_point_replace=p_point_replace,
            parsimony_coefficient=parsimony_coefficient,
            feature_names=feature_names,
            random_state=random_state,
            program=program,
        )

        program.parents = genome

        # 抽取样本，使用样本权重，然后进行拟合
        if sample_weight is None:
            curr_sample_weight = np.ones((n_samples,))
        else:
            curr_sample_weight = sample_weight.copy()
        oob_sample_weight = curr_sample_weight.copy()

        indices, not_indices = program.get_all_indices(
            n_samples, max_samples, random_state
        )
        # 样本内外权重互补为0
        curr_sample_weight[not_indices] = 0
        oob_sample_weight[indices] = 0

        program.raw_fitness_ = program.raw_fitness(X, y, curr_sample_weight)
        if max_samples < n_samples:
            # 计算样本外(OOB)指标
            program.oob_fitness_ = program.raw_fitness(X, y, oob_sample_weight)

        programs.append(program)

    return programs


class BaseSymbolic(BaseEstimator, metaclass=ABCMeta):
    """符号回归/分类估计器的基类。

    警告：这个类不应该直接使用。
    请使用派生类代替。

    """

    @abstractmethod
    def __init__(
        self,
        *,
        population_size=1000,
        hall_of_fame=None,
        n_components=None,
        generations=20,
        tournament_size=20,
        stopping_criteria=0.0,
        const_range=(-1.0, 1.0),
        init_depth=(2, 6),
        init_method="half and half",
        function_set=("add", "sub", "mul", "div"),
        transformer=None,
        metric="mean absolute error",
        parsimony_coefficient=0.001,
        p_crossover=0.9,
        p_subtree_mutation=0.01,
        p_hoist_mutation=0.01,
        p_point_mutation=0.01,
        p_point_replace=0.05,
        max_samples=1.0,
        class_weight=None,
        feature_names=None,
        warm_start=False,
        low_memory=False,
        n_jobs=1,
        verbose=0,
        random_state=None
    ):

        self.population_size = population_size
        self.hall_of_fame = hall_of_fame
        self.n_components = n_components
        self.generations = generations
        self.tournament_size = tournament_size
        self.stopping_criteria = stopping_criteria
        self.const_range = const_range
        self.init_depth = init_depth
        self.init_method = init_method
        self.function_set = function_set
        self.transformer = transformer
        self.metric = metric
        self.parsimony_coefficient = parsimony_coefficient
        self.p_crossover = p_crossover
        self.p_subtree_mutation = p_subtree_mutation
        self.p_hoist_mutation = p_hoist_mutation
        self.p_point_mutation = p_point_mutation
        self.p_point_replace = p_point_replace
        self.max_samples = max_samples
        self.class_weight = class_weight
        self.feature_names = feature_names
        self.warm_start = warm_start
        self.low_memory = low_memory
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.random_state = random_state

    def _verbose_reporter(self, run_details=None):
        """进化过程的进度报告。

        Parameters
        ----------
        run_details : dict
            关于进化的信息。

        """
        if run_details is None:
            print("    |{:^25}|{:^42}|".format("Population Average", "Best Individual"))
            print("-" * 4 + " " + "-" * 25 + " " + "-" * 42 + " " + "-" * 10)
            line_format = "{:>4} {:>8} {:>16} {:>8} {:>16} {:>16} {:>10}"
            print(
                line_format.format(
                    "Gen",
                    "Length",
                    "Fitness",
                    "Length",
                    "Fitness",
                    "OOB Fitness",
                    "Time Left",
                )
            )

        else:
            # 估计运行剩余时间
            gen = run_details["generation"][-1]
            generation_time = run_details["generation_time"][-1]
            remaining_time = (self.generations - gen - 1) * generation_time
            if remaining_time > 60:
                remaining_time = "{0:.2f}m".format(remaining_time / 60.0)
            else:
                remaining_time = "{0:.2f}s".format(remaining_time)

            oob_fitness = "N/A"
            line_format = "{:4d} {:8.2f} {:16g} {:8d} {:16g} {:>16} {:>10}"
            if self.max_samples < 1.0:
                oob_fitness = run_details["best_oob_fitness"][-1]
                line_format = "{:4d} {:8.2f} {:16g} {:8d} {:16g} {:16g} {:>10}"

            print(
                line_format.format(
                    run_details["generation"][-1],
                    run_details["average_length"][-1],
                    run_details["average_fitness"][-1],
                    run_details["best_length"][-1],
                    run_details["best_fitness"][-1],
                    oob_fitness,
                    remaining_time,
                )
            )

    def fit(self, X, y, sample_weight=None):
        """根据X，y拟合遗传因子。

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            训练向量，其中n_samples是样本数，n_features是特征数。

        y : array-like, shape = [n_samples]
            目标值。

        sample_weight : array-like, shape = [n_samples], optional
            应用于各个样本的权重。

        Returns
        -------
        self : object
            返回self。

        """
        random_state = check_random_state(self.random_state)

        # 一些简单的参数检查
        if sample_weight is not None:
            sample_weight = _check_sample_weight(sample_weight, X)

        X, y = self._validate_data(X, y, y_numeric=True)

        hall_of_fame = self.hall_of_fame
        if hall_of_fame is None:
            hall_of_fame = self.population_size
        if hall_of_fame > self.population_size or hall_of_fame < 1:
            raise ValueError(
                "hall_of_fame (%d) 必须小于或等于 population_size (%d)。"
                % (self.hall_of_fame, self.population_size)
            )
        n_components = self.n_components
        if n_components is None:
            n_components = hall_of_fame
        if n_components > hall_of_fame or n_components < 1:
            raise ValueError(
                "n_components (%d) 必须小于或等于 hall_of_fame (%d)。"
                % (self.n_components, self.hall_of_fame)
            )

        self._function_set = []
        for function in self.function_set:
            if isinstance(function, str):
                if function not in _function_map:
                    raise ValueError(
                        "在 `function_set` 中找到无效的函数名 %s。" % function
                    )
                self._function_set.append(_function_map[function])
            elif isinstance(function, _Function):
                self._function_set.append(function)
            else:
                raise ValueError(
                    "在 `function_set` 中找到无效的类型 %s。" % type(function)
                )
        if not self._function_set:
            raise ValueError("在 `function_set` 中没有找到有效的函数。")

        # 记录{参数数:[函数列表]}，用于点突变以找到兼容的替换节点
        self._arities = {}
        for function in self._function_set:
            arity = function.arity
            self._arities[arity] = self._arities.get(arity, [])
            self._arities[arity].append(function)

        if isinstance(self.metric, _Fitness):
            self._metric = self.metric
        elif isinstance(self, TransformerMixin):
            if self.metric not in ("pearson", "spearman"):
                raise ValueError("不支持的度量：%s" % self.metric)
            self._metric = _fitness_map[self.metric]

        self._method_probs = np.array(
            [
                self.p_crossover,
                self.p_subtree_mutation,
                self.p_hoist_mutation,
                self.p_point_mutation,
            ]
        )
        # 对每个概率求和
        self._method_probs = np.cumsum(self._method_probs)

        if self._method_probs[-1] > 1:
            raise ValueError(
                "p_crossover、p_subtree_mutation、p_hoist_mutation 和 p_point_mutation 的总和应小于等于 1.0。"
            )

        if self.init_method not in ("half and half", "grow", "full"):
            raise ValueError(
                '有效的因子初始化方法包括 "grow"、"full" 和 "half and half"。给定 %s。'
                % self.init_method
            )

        if not (
            (isinstance(self.const_range, tuple) and len(self.const_range) == 2)
            or self.const_range is None
        ):
            raise ValueError("const_range 应该是一个长度为 2 的元组，或者为 None。")

        if not isinstance(self.init_depth, tuple) or len(self.init_depth) != 2:
            raise ValueError("init_depth 应该是一个长度为 2 的元组。")
        if self.init_depth[0] > self.init_depth[1]:
            raise ValueError(
                "init_depth 应该按递增的数字顺序排列：(min_depth, max_depth)。"
            )

        if self.feature_names is not None:
            if self.n_features_in_ != len(self.feature_names):
                raise ValueError(
                    "提供的 `feature_names` 的长度与 n_features 不同。预期 %d，得到 %d。"
                    % (self.n_features_in_, len(self.feature_names))
                )
            for feature_name in self.feature_names:
                if not isinstance(feature_name, str):
                    raise ValueError(
                        "在 `feature_names` 中找到无效的类型 %s。" % type(feature_name)
                    )

        if self.transformer is not None:
            if isinstance(self.transformer, _Function):
                self._transformer = self.transformer
            elif self.transformer == "sigmoid":
                self._transformer = sigmoid
            else:
                raise ValueError(
                    '无效的 `transformer`。预期为 "sigmoid" 或 _Function 对象，得到 %s'
                    % type(self.transformer)
                )
            if self._transformer.arity != 1:
                raise ValueError(
                    "`transformer` 的无效 arity。预期为 1，得到 %d。"
                    % (self._transformer.arity)
                )

        params = self.get_params()
        params["_metric"] = self._metric
        if hasattr(self, "_transformer"):
            params["_transformer"] = self._transformer
        else:
            params["_transformer"] = None
        params["function_set"] = self._function_set
        params["arities"] = self._arities
        params["method_probs"] = self._method_probs

        if not self.warm_start or not hasattr(self, "_programs"):
            self._programs = []
            self.run_details_ = {
                "generation": [],
                "average_length": [],
                "average_fitness": [],
                "best_length": [],
                "best_fitness": [],
                "best_oob_fitness": [],
                "generation_time": [],
            }

        # 如果warm_start==True，从之前fit过的因子中继续进化
        prior_generations = len(self._programs)
        n_more_generations = self.generations - prior_generations

        if n_more_generations < 0:
            raise ValueError(
                "当 warm_start==True 时，generations=%d 必须大于或等于 len(_programs)=%d"
                % (self.generations, len(self._programs))
            )
        elif n_more_generations == 0:
            fitness = [program.raw_fitness_ for program in self._programs[-1]]
            warn("在不增加 n_estimators 的情况下进行热启动拟合不会拟合新的因子。")

        if self.warm_start:
            # 生成并丢弃将在初始拟合调用中生成的种子。
            for i in range(len(self._programs)):
                _ = random_state.randint(MAX_INT, size=self.population_size)

        if self.verbose:
            # 打印标题字段
            self._verbose_reporter()

        for gen in range(prior_generations, self.generations):

            start_time = time()

            if gen == 0:
                parents = None
            else:
                # 每次迭代都使用前一代的因子作为父代
                parents = self._programs[gen - 1]

            # 并行循环
            n_jobs, n_programs, starts = _partition_estimators(
                self.population_size, self.n_jobs
            )
            seeds = random_state.randint(MAX_INT, size=self.population_size)

            population = Parallel(n_jobs=n_jobs, verbose=int(self.verbose > 1))(
                delayed(_parallel_evolve)(
                    n_programs[i],
                    parents,
                    X,
                    y,
                    sample_weight,
                    seeds[starts[i] : starts[i + 1]],
                    params,
                )
                for i in range(n_jobs)
            )

            # 减少，保持不同 n_jobs 之间的顺序
            population = list(itertools.chain.from_iterable(population))

            fitness = [program.raw_fitness_ for program in population]
            length = [program.length_ for program in population]

            parsimony_coefficient = None
            if self.parsimony_coefficient == "auto":
                parsimony_coefficient = np.cov(length, fitness)[1, 0] / np.var(length)
            for program in population:
                program.fitness_ = program.fitness(parsimony_coefficient)

            self._programs.append(population)

            # 删除未进入新群体的旧因子。
            if not self.low_memory:
                for old_gen in np.arange(gen, 0, -1):
                    indices = []
                    for program in self._programs[old_gen]:
                        if program is not None:
                            for idx in program.parents:
                                if "idx" in idx:
                                    indices.append(program.parents[idx])
                    indices = set(indices)
                    for idx in range(self.population_size):
                        if idx not in indices:
                            self._programs[old_gen - 1][idx] = None
            elif gen > 0:
                # 删除除当前世代外的旧的世代
                self._programs[gen - 1] = None

            # 记录运行详细信息
            if self._metric.greater_is_better:
                best_program = population[np.argmax(fitness)]
            else:
                best_program = population[np.argmin(fitness)]

            self.run_details_["generation"].append(gen)
            self.run_details_["average_length"].append(np.mean(length))
            self.run_details_["average_fitness"].append(np.mean(fitness))
            self.run_details_["best_length"].append(best_program.length_)
            self.run_details_["best_fitness"].append(best_program.raw_fitness_)
            oob_fitness = np.nan
            if self.max_samples < 1.0:
                # 计算样本外(OOB)指标值
                oob_fitness = best_program.oob_fitness_
            self.run_details_["best_oob_fitness"].append(oob_fitness)
            generation_time = time() - start_time
            self.run_details_["generation_time"].append(generation_time)

            if self.verbose:
                self._verbose_reporter(self.run_details_)

            # 检查是否提前停止
            if self._metric.greater_is_better:
                best_fitness = fitness[np.argmax(fitness)]
                if best_fitness >= self.stopping_criteria:
                    break
            else:
                best_fitness = fitness[np.argmin(fitness)]
                if best_fitness <= self.stopping_criteria:
                    break
        # 从最后一代中选择最佳个体
        if isinstance(self, TransformerMixin):
            # TansformerMixin是同时选择多个因子,而其他是只有一个最佳因子
            fitness = np.array(fitness)
            if self._metric.greater_is_better:
                hall_of_fame = fitness.argsort()[::-1][: self.hall_of_fame]
            else:
                hall_of_fame = fitness.argsort()[: self.hall_of_fame]
            evaluation = np.array(
                [gp.execute(X) for gp in [self._programs[-1][i] for i in hall_of_fame]]
            )
            if self.metric == "spearman":
                evaluation = np.apply_along_axis(rankdata, 1, evaluation)

            with np.errstate(divide="ignore", invalid="ignore"):
                correlations = np.abs(np.corrcoef(evaluation))
            np.fill_diagonal(correlations, 0.0)
            components = list(range(self.hall_of_fame))
            indices = list(range(self.hall_of_fame))
            # 迭代地删除相关性最高的对中适应度最差的个体
            while len(components) > self.n_components:
                most_correlated = np.unravel_index(
                    np.argmax(correlations), correlations.shape
                )
                # 相关矩阵按适应度排序，因此识别
                # 对中适应度最差的个体只是获得更高的索引
                worst = max(most_correlated)
                components.pop(worst)
                indices.remove(worst)
                correlations = correlations[:, indices][indices, :]
                indices = list(range(len(components)))
            self._best_programs = [
                self._programs[-1][i] for i in hall_of_fame[components]
            ]

        else:
            # 在最终世代中找到最佳因子
            if self._metric.greater_is_better:
                self._program = self._programs[-1][np.argmax(fitness)]
            else:
                self._program = self._programs[-1][np.argmin(fitness)]

        return self


class SymbolicTransformer(BaseSymbolic, TransformerMixin):
    """遗传编程符号转换器。

    符号转换器是一种监督转换器，它首先构建一个由朴素随机公式组成的群体来表示关系。
    这些公式表示为树状结构，其中数学函数递归地应用于变量和常量。
    然后，通过选择群体中最适合的个体进行交叉、变异或繁殖等遗传操作，
    使每个连续世代的因子从前一个世代进化而来。
    搜索最终群体，找到彼此相关性最小的最适合的个体。

    参数
    ----------
    population_size : integer, optional (default=1000)
        每一代中的因子数量。
        一轮生成population_size个因子，并迭代generations次。

    hall_of_fame : integer, or None, optional (default=100)K
        用于在寻找 n_components 的最小相关个体时进行比较的最适合因子的数量。
        如果为 `None`，将使用整个最终世代。
        最终选择最后的n_components个因子前，先把最后一次迭代生成的population个因子按照metric大小排序，
        选择排名靠前的hall_of_fame个因子。

    n_components : integer, or None, optional (default=10)
        在搜索 hall_of_fame 中相关性最小的个体后返回的最佳因子数量。
        如果为 `None`，将使用整个 hall_of_fame。
        从hall_of_fame个因子中选择n_components个因子，要求这n_components个因子值两两之间的相关性尽可能小。
        这里是必须缩减为n_components个因子，并不看具体相关性大小
        具体过程：每次迭代删除相关性最高的对中适应度最差的个体，直到剩下n_components个因子为止。

    generations : integer, optional (default=20)
        要进化的世代数。

    tournament_size : integer, optional (default=20)
        将竞争成为下一代一部分的因子数量。

    stopping_criteria : float, optional (default=1.0)
        提前停止进化所需的度量值。
        如果某一轮的因子中最大的metric值>=此值，则停止进化。
        就是metric函数输出的值，如果是sharpe就是sharpe值，不是复杂度减权后的值。

    const_range : tuple of two floats, or None, optional (default=(-1., 1.))
        公式中包含的常量范围。如果为 None，则因子中不包含常量。

    init_depth : tuple of two ints, optional (default=(2, 6))
        初始朴素公式群体的树深度范围。
        单个树将从此范围中随机选择最大深度。
        当与 `init_method='half and half'` 结合使用时，会产生众所周知的
        “ramped half and half”初始化方法。

    init_method : str, optional (default='half and half')
        - 'grow' : 节点是从函数和终端中随机选择的，允许比 `init_depth` 允许的更小的树。
          倾向于生成不对称的树。
        - 'full' : 选择函数直到达到 `init_depth`，然后选择终端。
          倾向于生成“bushy”树。
        - 'half and half' : 树通过 'full' 和 'grow' 的 50/50 混合生长，
          从而在初始群体中形成混合的树形状。

    function_set : iterable, optional (default=('add', 'sub', 'mul', 'div'))
        构建和进化因子时使用的函数。可以使用函数名，也可以使用make_function构建出来的函数对象
        以指示如下所述的单个函数，或者您也可以包含使用
        ``functions`` 模块中的 ``make_function`` 工厂构建的您自己的函数。
        可用的单个函数包括：
        - 'add' : 加法，arity=2。
        - 'sub' : 减法，arity=2。
        - 'mul' : 乘法，arity=2。
        - 'div' : 受保护的除法，其中接近零的分母返回 1.，arity=2。
        - 'sqrt' : 受保护的平方根，其中使用参数的绝对值，arity=1。
        - 'log' : 受保护的对数，其中使用参数的绝对值，并且接近零的参数返回 0.，arity=1。
        - 'abs' : 绝对值，arity=1。
        - 'neg' : 负数，arity=1。
        - 'inv' : 受保护的倒数，其中接近零的参数返回 0.，arity=1。
        - 'max' : 最大值，arity=2。
        - 'min' : 最小值，arity=2。
        - 'sin' : 正弦（弧度），arity=1。
        - 'cos' : 余弦（弧度），arity=1。
        - 'tan' : 正切（弧度），arity=1。

    metric : str, optional (default='pearson')
        原始适应度度量的名称。可以传入make_fitness的fitness对象即可
        可用选项包括：
        - 'pearson'，用于 Pearson 乘积矩相关系数。
        - 'spearman'，用于 Spearman 等级相关系数。

    parsimony_coefficient : float or "auto", optional (default=0.001)
        此常量通过调整因子的适应度以使其不太利于选择来惩罚大型因子。
        较大的值会更多地惩罚因子，这可以控制称为“膨胀”的现象。
        当进化在没有显着增加适应度的情况下增加因子的大小时，就会发生膨胀，
        这对于计算时间来说是昂贵的，并且会使最终结果不太容易理解。

        在生成一批因子之后，根据参数删除哪些很复杂的因子，直接不计算


        如果为“auto”，则使用 c = Cov(l,f)/Var(l) 为每一代重新计算简约系数，
        其中 Cov(l,f) 是群体中因子大小 l 和因子适应度 f 之间的协方差，
        Var(l) 是因子大小的方差。

    p_crossover : float, optional (default=0.9)
        对锦标赛获胜者执行交叉的概率。
        交叉选择锦标赛的获胜者，并从中选择一个随机子树进行替换。
        执行第二次锦标赛以找到捐赠者。捐赠者还随机选择一个子树，
        并将其插入到原始父节点中，以在下一代中形成后代。

    p_subtree_mutation : float, optional (default=0.01)
        对锦标赛获胜者执行子树突变的概率。
        子树突变选择锦标赛的获胜者，并从中选择一个随机子树进行替换。
        随机生成一个供体子树，并将其插入到原始父节点中，以在下一代中形成后代。

    p_hoist_mutation : float, optional (default=0.01)
        对锦标赛获胜者执行提升突变的概率。
        提升突变选择锦标赛的获胜者，并从中选择一个随机子树。
        然后选择该子树的随机子树，并将其“提升”到原始子树的位置，
        以在下一代中形成后代。此方法有助于控制膨胀。

    p_point_mutation : float, optional (default=0.01)
        对锦标赛获胜者执行点突变的概率。
        点突变选择锦标赛的获胜者，并从中选择随机节点进行替换。
        终端被其他终端替换，函数被需要与原始节点相同数量参数的其他函数替换。
        生成的树在下一代中形成后代。

        注意：上述遗传操作概率的总和必须小于 1。
        概率的平衡被分配给“繁殖”，其中锦标赛获胜者被克隆并未经修改地进入下一代。

    p_point_replace : float, optional (default=0.05)
        仅对于点突变，任何给定节点发生突变的概率。

    max_samples : float, optional (default=1.0)
        要从 X 中抽取的样本的比例，用于评估每个因子。
        如果小于 1.0，则每个因子都将在随机选择的 X 的子集上进行评估，
        并且将计算袋外 (OOB) 指标值以评估其在未见数据上的泛化能力。
        这可以防止过度拟合，并且可以显着加快大型数据集的评估速度。
        注意：如果样本数量少于 1000，则不会进行采样。

    feature_names : list, optional (default=None)
        可选的特征名称列表，仅用于 `print` 操作或 `export_graphviz` 中的表示。
        如果为 None，则 X0、X1 等将用于表示。

    warm_start : bool, optional (default=False)
        设置为 ``True`` 时，重用先前调用 fit 的解决方案，并向进化添加更多世代，
        否则，只需拟合新的进化。
        就是之前fit过，可以继续fit

    low_memory : bool, optional (default=False)
        设置为 ``True`` 时，仅保留当前世代。父信息被丢弃。
        对于非常大的群体或具有许多世代的运行，这可以显着减少内存使用。
        目前每次生成新因子都只和直系父辈相关，和更前的都无关了，所以可以丢弃。


    n_jobs : integer, optional (default=1)
        用于 `fit` 的并行运行的作业数。如果为 -1，则作业数设置为核心数。

    verbose : int, optional (default=0)
        控制进化构建过程的详细程度。

    random_state : int, RandomState instance or None, optional (default=None)
        如果为 int，则 random_state 是随机数生成器使用的种子；
        如果为 RandomState 实例，则 random_state 是随机数生成器；
        如果为 None，则随机数生成器是 `np.random` 使用的 RandomState 实例。

    Attributes
    ----------
    run_details_ : dict
        进化过程的详细信息。包括以下元素：

        - 'generation' : 世代索引。
        - 'average_length' : 世代的平均因子长度。
        - 'average_fitness' : 世代的平均因子适应度。
        - 'best_length' : 世代中最佳因子的长度。
        - 'best_fitness' : 世代中最佳因子的适应度。
        - 'best_oob_fitness' : 世代中最佳因子的袋外适应度（需要 `max_samples` < 1.0）。
        - 'generation_time' : 世代进化所花费的时间。

    See Also
    --------
    SymbolicRegressor

    References
    ----------
    .. [1] J. Koza, "Genetic Programming", 1992.

    .. [2] R. Poli, et al. "A Field Guide to Genetic Programming", 2008.

    """

    def __init__(
        self,
        *,
        population_size=1000,
        hall_of_fame=100,
        n_components=10,
        generations=20,
        tournament_size=20,
        stopping_criteria=1.0,
        const_range=(-1.0, 1.0),
        init_depth=(2, 6),
        init_method="half and half",
        function_set=("add", "sub", "mul", "div"),
        metric="pearson",
        parsimony_coefficient=0.001,
        p_crossover=0.9,
        p_subtree_mutation=0.01,
        p_hoist_mutation=0.01,
        p_point_mutation=0.01,
        p_point_replace=0.05,
        max_samples=1.0,
        feature_names=None,
        warm_start=False,
        low_memory=False,
        n_jobs=1,
        verbose=0,
        random_state=None
    ):
        super(SymbolicTransformer, self).__init__(
            population_size=population_size,
            hall_of_fame=hall_of_fame,
            n_components=n_components,
            generations=generations,
            tournament_size=tournament_size,
            stopping_criteria=stopping_criteria,
            const_range=const_range,
            init_depth=init_depth,
            init_method=init_method,
            function_set=function_set,
            metric=metric,
            parsimony_coefficient=parsimony_coefficient,
            p_crossover=p_crossover,
            p_subtree_mutation=p_subtree_mutation,
            p_hoist_mutation=p_hoist_mutation,
            p_point_mutation=p_point_mutation,
            p_point_replace=p_point_replace,
            max_samples=max_samples,
            feature_names=feature_names,
            warm_start=warm_start,
            low_memory=low_memory,
            n_jobs=n_jobs,
            verbose=verbose,
            random_state=random_state,
        )

    def __len__(self):
        """重载 `len` 输出为已拟合组件的数量。"""
        if not hasattr(self, "_best_programs"):
            return 0
        return self.n_components

    def __getitem__(self, item):
        """返回已拟合组件的第 i 个项目。"""
        if item >= len(self):
            raise IndexError
        return self._best_programs[item]

    def __str__(self):
        """重载对象的 `print` 输出以类似于 LISP 树。"""
        if not hasattr(self, "_best_programs"):
            return self.__repr__()
        output = str([gp.__str__() for gp in self])
        return output.replace("',", ",\n").replace("'", "")

    def _more_tags(self):
        return {
            "_xfail_checks": {
                "check_sample_weights_invariance": (
                    "zero sample_weight is not equivalent to removing samples"
                ),
            }
        }

    def transform(self, X):
        """根据拟合的转换器转换 X。

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            输入向量，其中 n_samples 是样本数，n_features 是特征数。

        Returns
        -------
        X_new : array-like, shape = [n_samples, n_components]
            转换后的数组。

        """
        if not hasattr(self, "_best_programs"):
            raise NotFittedError("SymbolicTransformer not fitted.")

        X = check_array(X)
        _, n_features = X.shape
        if self.n_features_in_ != n_features:
            raise ValueError(
                "模型的特征数量必须与输入匹配。模型 n_features 为 %s，输入 n_features 为 %s。"
                % (self.n_features_in_, n_features)
            )

        X_new = np.array([gp.execute(X) for gp in self._best_programs]).T

        return X_new

    def fit_transform(self, X, y, sample_weight=None):
        """拟合数据，然后转换它。

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            训练向量，其中 n_samples 是样本数，n_features 是特征数。

        y : array-like, shape = [n_samples]
            目标值。

        sample_weight : array-like, shape = [n_samples], optional
            应用于各个样本的权重。

        Returns
        -------
        X_new : array-like, shape = [n_samples, n_components]
            转换后的数组。

        """
        return self.fit(X, y, sample_weight).transform(X)
