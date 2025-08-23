"""gplearn 中使用的底层数据结构。

:mod:`gplearn._program` 模块包含计算机因子的底层表示。它用于创建和进化 :mod:`gplearn.genetic` 模块中使用的因子。
"""

# 作者：Trevor Stephens <trevorstephens.com>
#
# 许可证：BSD 3 clause

from copy import copy

import numpy as np
from sklearn.utils.random import sample_without_replacement

from .functions import _Function
from .utils import check_random_state


class _Program(object):
    """进化因子的类似因子的表示。

    这是 :mod:`gplearn.genetic` 模块中公共类使用的底层数据结构。不应由用户直接使用。

    Parameters
    ----------
    function_set : list
        要在因子中使用的一系列有效函数。

    arities : dict
        形式为 `{arity: [functions]}` 的字典。arity 是函数接受的参数数量，函数必须与 `function_set` 参数中的函数匹配。

    init_depth : tuple of two ints
        初始朴素公式群体的树深度范围。单个树将从此范围中随机选择最大深度。

    init_method : str
        - 'grow' : 节点是从函数和字段中随机选择的，允许比 `init_depth` 允许的更小的树。倾向于生成不对称的树。
        - 'full' : 选择函数直到达到 `init_depth`，然后选择字段。倾向于生成“bushy”树。
        - 'half and half' : 树通过 'full' 和 'grow' 的 50/50 混合生长，从而在初始群体中形成混合的树形状。

    n_features : int
        `X` 中的特征数量。

    const_range : tuple of two floats
        公式中包含的常量范围,也就是除我们给出的字段(feature_names)外，还可以自动添加浮点数作为字段

    metric : _Fitness object
        原始适应度度量。

    p_point_replace : float
        在点突变期间，任何给定节点发生突变的概率。

    parsimony_coefficient : float
        此常量通过调整因子的适应度以使其不太利于选择来惩罚大型因子。较大的值会更多地惩罚因子，这可以控制称为“膨胀”的现象。膨胀是指进化在没有显着增加适应度的情况下增加因子的大小时，这对于计算时间来说是昂贵的，并且会使最终结果不太容易理解。可能需要在连续运行中调整此参数。

    random_state : RandomState instance
        随机数生成器。请注意，不允许使用 ints 或 None。传递此参数的原因是，在并行进化期间，多个并行进程可能会访问同一因子对象。

    feature_names : list, optional (default=None)
        可选的特征名称列表，仅用于 `print` 操作或 `export_graphviz` 中的表示。如果为 None，则用 X0、X1... 表示。

    program : list, optional (default=None)
        因子的前缀表达式列表。如果为 None，将生成一个新的朴素随机树。如果提供，将对其进行验证。

    Attributes
    ----------
    program : list
        因子的前缀表达式列表。

    raw_fitness_ : float
        单个因子的原始适应度。

    fitness_ : float
        单个因子的惩罚适应度。

    oob_fitness_ : float
        单个因子的样本外原始适应度。仅当通过指定 `max_samples` < 1.0 在估计器中使用子采样时才存在。

    parents : dict, or None
        如果为 None，则这是来自初始群体的朴素随机因子。否则，它包括有关因子父项的元数据以及为生成当前因子而执行的遗传操作。这由控制进化循环在此类外部设置。

    depth_ : int
        因子树的最大深度。

    length_ : int
        因子中函数和字段的数量。

    """

    def __init__(
        self,
        function_set,
        arities,
        init_depth,
        init_method,
        n_features,
        const_range,
        metric,
        p_point_replace,
        parsimony_coefficient,
        random_state,
        feature_names=None,
        program=None,
    ):

        self.function_set = function_set
        self.arities = arities
        self.init_depth = (init_depth[0], init_depth[1] + 1)
        self.init_method = init_method
        self.n_features = n_features
        self.const_range = const_range
        self.metric = metric
        self.p_point_replace = p_point_replace
        self.parsimony_coefficient = parsimony_coefficient
        self.feature_names = feature_names
        self.program = program

        # 保存和返回的是前缀表达式列表。示例：[add,0,sub,2,1],实际表示add(f0,sub(f2,f1))
        if self.program is not None:
            if not self.validate_program():
                raise ValueError("提供的因子不完整。")
        else:
            # 创建一个朴素随机因子
            self.program = self.build_program(random_state)

        self.raw_fitness_ = None
        self.fitness_ = None
        self.parents = None
        self._n_samples = None
        self._max_samples = None
        self._indices_state = None

    def build_program(self, random_state):
        """构建一个朴素随机因子。

        Parameters
        ----------
        random_state : RandomState instance
            随机数生成器。

        Returns
        -------
        program : list
            因子的前缀表达式列表。

        """
        if self.init_method == "half and half":  # 本轮随机选择grow or full
            method = "full" if random_state.randint(2) else "grow"
        else:
            method = self.init_method
        max_depth = random_state.randint(
            *self.init_depth
        )  # 这一轮的因子表达式的最大深度也是随机的

        # 从一个函数开始因子，以避免退化因子
        function = random_state.randint(len(self.function_set))
        # 随机选择一个函数
        function = self.function_set[function]
        # 保存和返回的是前缀表达式列表。示例：[add,0,sub,2,1],实际表示add(f0,sub(f2,f1))
        program = [function]
        # arity是函数的参数个数
        field_stack = [function.arity]  # 当前栈深度,也就是当前嵌套函数个数

        while field_stack:
            depth = len(field_stack)
            choice = self.n_features + len(self.function_set)
            choice = random_state.randint(choice)
            # 确定我们是添加函数还是字段
            # 如果是full,就只能选择添加函数，最后一层才开始用字段，类似完全多叉树
            # 如果是grow,就随机选择函数或字段k
            if (depth < max_depth) and (
                method == "full" or choice <= len(self.function_set)
            ):
                function = random_state.randint(len(self.function_set))
                function = self.function_set[function]
                program.append(function)
                field_stack.append(function.arity)
            else:
                # 选择字段
                if self.const_range is not None:
                    field = random_state.randint(self.n_features + 1)
                else:
                    field = random_state.randint(self.n_features)
                if field == self.n_features:
                    field = random_state.uniform(*self.const_range)
                    if self.const_range is None:
                        # 我们不应该到这里
                        raise ValueError("使用 const_range=None 生成了一个常量。")
                program.append(field)
                field_stack[-1] -= 1  # 选择出一个字段，当前函数少了一个参数
                # 递归地减少堆栈
                while field_stack[-1] == 0:
                    field_stack.pop()
                    if not field_stack:
                        return program
                    field_stack[-1] -= 1

        # 我们不应该到这里
        return None

    def validate_program(self):
        """粗略检查对象中嵌入的表达式是否有效。字段和函数的参数是否匹配"""
        fields = [0]
        # 保存的是前缀表达式。示例：[add,1,sub,2,3]表示add(1,sub(2,3))
        for node in self.program:
            if isinstance(node, _Function):
                fields.append(node.arity)
            else:
                fields[-1] -= 1
                while fields[-1] == 0:
                    fields.pop()
                    fields[-1] -= 1
        return fields == [-1]

    def __str__(self):
        """重载对象的 `print` 输出以类似于 LISP 树。"""
        # 后期可以定制化,直接print返回factor_tree可以解析的表达式
        fields = [0]
        output = ""
        # 将前缀表达式列表转化为因子表达式，示例：[add,0,sub,2,1],转化为 "add(f0,sub(f2,f1))”,其中f0是字段名
        for i, node in enumerate(self.program):
            if isinstance(node, _Function):
                fields.append(node.arity)
                output += node.name + "("
            else:
                if isinstance(node, int):
                    if self.feature_names is None:
                        output += "X%s" % node
                    else:
                        output += self.feature_names[node]
                else:
                    # 如果是常数参数，保留三位小数
                    output += "%.3f" % node
                fields[-1] -= 1
                while fields[-1] == 0:
                    fields.pop()
                    fields[-1] -= 1
                    output += ")"
                if i != len(self.program) - 1:
                    output += ", "
        return output

    def export_graphviz(self, fade_nodes=None):
        """返回一个字符串，Graphviz 脚本，用于可视化因子。

        Parameters
        ----------
        fade_nodes : list, optional
            要淡出的节点索引列表，用于显示在进化过程中删除了哪些节点。

        Returns
        -------
        output : string
            用于绘制因子树表示的 Graphviz 脚本。

        """
        fields = []
        if fade_nodes is None:
            fade_nodes = []
        output = "digraph program {\nnode [style=filled]\n"
        for i, node in enumerate(self.program):
            fill = "#cecece"
            if isinstance(node, _Function):
                if i not in fade_nodes:
                    fill = "#136ed4"
                fields.append([node.arity, i])
                output += '%d [label="%s", fillcolor="%s"] ;\n' % (i, node.name, fill)
            else:
                if i not in fade_nodes:
                    fill = "#60a6f6"
                if isinstance(node, int):
                    if self.feature_names is None:
                        feature_name = "X%s" % node
                    else:
                        feature_name = self.feature_names[node]
                    output += '%d [label="%s", fillcolor="%s"] ;\n' % (
                        i,
                        feature_name,
                        fill,
                    )
                else:
                    output += '%d [label="%.3f", fillcolor="%s"] ;\n' % (i, node, fill)
                if i == 0:
                    # 一个只有一个节点的退化因子
                    return output + "}"
                fields[-1][0] -= 1
                fields[-1].append(i)
                while fields[-1][0] == 0:
                    output += "%d -> %d ;\n" % (fields[-1][1], fields[-1][-1])
                    fields[-1].pop()
                    if len(fields[-1]) == 2:
                        parent = fields[-1][-1]
                        fields.pop()
                        if not fields:
                            return output + "}"
                        fields[-1].append(parent)
                        fields[-1][0] -= 1

        # 我们不应该到这里
        return None

    def _depth(self):
        """计算因子树的最大深度。"""
        fields = [0]
        depth = 1
        for node in self.program:
            if isinstance(node, _Function):
                fields.append(node.arity)
                depth = max(len(fields), depth)
            else:
                fields[-1] -= 1
                while fields[-1] == 0:
                    fields.pop()
                    fields[-1] -= 1
        return depth - 1

    def _length(self):
        """计算因子中函数和字段的数量。"""
        return len(self.program)

    def execute(self, X):
        """根据输入字段,计算因子值。

        Parameters
        ----------
        X : {array-like}, shape = [n_samples, n_features]
            训练向量，其中 n_samples 是样本数，n_features 是特征数。

        Returns
        -------
        y_hats : array-like, shape = [n_samples]
            在 X 上执行因子的结果。

        """
        # 后期可以定制化，用factor_tree来计算
        node = self.program[0]
        if isinstance(node, float):
            return np.repeat(node, X.shape[0])
        if isinstance(node, int):
            return X[:, node]

        apply_stack = []

        for node in self.program:

            if isinstance(node, _Function):
                apply_stack.append([node])
            else:
                # 稍后延迟评估
                apply_stack[-1].append(node)

            while len(apply_stack[-1]) == apply_stack[-1][0].arity + 1:
                # 应用具有足够参数的函数
                function = apply_stack[-1][0]
                fields = [
                    (
                        # 三种情况.
                        # 1.常数，生成并返回常数数组
                        # 2.字段，返回字段数组
                        # 3.函数，将函数添加到应用栈,等待下次循环计算
                        np.repeat(t, X.shape[0])
                        if isinstance(t, float)
                        else X[:, t] if isinstance(t, int) else t
                    )
                    for t in apply_stack[-1][1:]
                ]
                intermediate_result = function(*fields)
                if len(apply_stack) != 1:
                    apply_stack.pop()
                    apply_stack[-1].append(intermediate_result)
                else:
                    return intermediate_result

        # 我们不应该到这里
        return None

    def get_all_indices(self, n_samples=None, max_samples=None, random_state=None):
        """获取用于评估因子适应度的索引。

        Parameters
        ----------
        n_samples : int
            样本数。

        max_samples : int
            要使用的最大样本数。

        random_state : RandomState instance
            随机数生成器。

        Returns
        -------
        indices : array-like, shape = [n_samples]
            样本内索引。

        not_indices : array-like, shape = [n_samples]
            样本外索引。

        """
        if self._indices_state is None and random_state is None:
            raise ValueError("尚未评估因子的适应度，索引不可用。")

        if n_samples is not None and self._n_samples is None:
            self._n_samples = n_samples
        if max_samples is not None and self._max_samples is None:
            self._max_samples = max_samples
        if random_state is not None and self._indices_state is None:
            self._indices_state = random_state.get_state()

        indices_state = check_random_state(None)
        indices_state.set_state(self._indices_state)

        not_indices = sample_without_replacement(
            self._n_samples,
            self._n_samples - self._max_samples,
            random_state=indices_state,
        )
        sample_counts = np.bincount(not_indices, minlength=self._n_samples)
        indices = np.where(sample_counts == 0)[0]

        return indices, not_indices

    def _indices(self):
        """获取用于衡量因子适应度的索引。"""
        return self.get_all_indices()[0]

    def raw_fitness(self, X, y, sample_weight):
        """根据 X、y 评估因子的原始适应度。

        Parameters
        ----------
        X : {array-like}, shape = [n_samples, n_features]
            训练向量，其中 n_samples 是样本数，n_features 是特征数。

        y : array-like, shape = [n_samples]
            目标值。

        sample_weight : array-like, shape = [n_samples]
            应用于各个样本的权重。

        Returns
        -------
        raw_fitness : float
            因子的原始适应度。

        """
        y_pred = self.execute(X)
        raw_fitness = self.metric(y, y_pred, sample_weight)

        return raw_fitness

    def fitness(self, parsimony_coefficient=None):
        """根据 X、y 评估因子的惩罚适应度。

        Parameters
        ----------
        parsimony_coefficient : float, optional
            如果正在使用自动简约，则根据总体计算的值。否则，使用初始化的值。

        Returns
        -------
        fitness : float
            因子的对复杂度减权的指标:(原始指标-复杂度惩罚)。

        """
        if parsimony_coefficient is None:
            parsimony_coefficient = self.parsimony_coefficient
        penalty = parsimony_coefficient * len(self.program) * self.metric.sign
        return self.raw_fitness_ - penalty

    def get_subtree(self, random_state, program=None):
        """从因子中获取一个随机子树。

        Parameters
        ----------
        random_state : RandomState instance
            随机数生成器。

        program : list, optional (default=None)
            因子的前缀表达式列表。如果为 None，将使用对象自己的因子树。

        Returns
        -------
        start, end : tuple of two ints
            随机子树的开始和结束索引。

        """
        if program is None:
            program = self.program
        # 交叉点的选择遵循 Koza (1992) 广泛使用的方法，即 90% 的时间选择函数（子树），10% 的时间选择字段(叶子)。
        probs = np.array(
            [0.9 if isinstance(node, _Function) else 0.1 for node in program]
        )
        probs = np.cumsum(probs / probs.sum())
        start = np.searchsorted(probs, random_state.uniform())

        stack = 1
        end = start
        while stack > end - start:
            node = program[end]
            if isinstance(node, _Function):
                stack += node.arity
            end += 1

        return start, end

    def reproduce(self):
        """返回嵌入因子的副本。"""
        return copy(self.program)

    def crossover(self, donor, random_state):
        """对因子执行交叉遗传操作。

        交叉选择要替换的嵌入因子中的随机子树。捐赠者还在随机选择的子树中插入到原始父节点中以形成后代。

        父节点的某个子树替换为捐赠者的某个子树，其中选到子树节点的概率是0.9，叶子节点的概率是0.1
        Parameters
        ----------
        donor : list
            捐赠者因子的前缀表达式列表。

        random_state : RandomState instance
            随机数生成器。

        Returns
        -------
        program : list
            因子的前缀表达式列表。

        """
        # 获取要替换的子树
        start, end = self.get_subtree(random_state)
        removed = range(start, end)
        # 获取要捐赠的子树
        donor_start, donor_end = self.get_subtree(random_state, donor)
        donor_removed = list(
            set(range(len(donor))) - set(range(donor_start, donor_end))
        )
        # 插入来自捐赠者的遗传物质
        return (
            (self.program[:start] + donor[donor_start:donor_end] + self.program[end:]),
            removed,
            donor_removed,
        )

    def subtree_mutation(self, random_state):
        """对因子执行子树突变操作。

        子树突变选择要替换的嵌入因子中的随机子树。
        随机生成一个新的子树，并将其插入到原始父节点中以形成后代。
        但是交叉的方法，选择的子树来自于捐赠者，而捐赠者是已经适应度较高的个体,合成更好的因子的概率更高。

        Parameters
        ----------
        random_state : RandomState instance
            随机数生成器。

        Returns
        -------
        program : list
            因子的前缀表达式列表。

        """
        # 构建一个新的朴素因子
        chicken = self.build_program(random_state)
        return self.crossover(chicken, random_state)

    def hoist_mutation(self, random_state):
        """对因子执行提升突变操作。

        提升突变选择要替换的嵌入因子中的随机子树,然后选择该子树的随机子树，并将其“提升”到原始子树的位置以形成后代。
        类似于剪枝,用子树的子树替换子树。
        此方法有助于控制膨胀。

        Parameters
        ----------
        random_state : RandomState instance
            随机数生成器。

        Returns
        -------
        program : list
            因子的前缀表达式列表。

        """
        # 获取要替换的子树
        start, end = self.get_subtree(random_state)
        subtree = self.program[start:end]
        # 获取要提升的子树的子树
        sub_start, sub_end = self.get_subtree(random_state, subtree)
        hoist = subtree[sub_start:sub_end]
        # 确定为绘图删除了哪些节点
        removed = list(
            set(range(start, end)) - set(range(start + sub_start, start + sub_end))
        )
        return self.program[:start] + hoist + self.program[end:], removed

    def point_mutation(self, random_state):
        """对因子执行点突变操作。

        点突变选择要替换的嵌入因子中的随机节点。
        字段被其他字段替换，函数被需要与原始节点相同数量参数的其他函数替换。

        Parameters
        ----------
        random_state : RandomState instance
            随机数生成器。

        Returns
        -------
        program : list
            因子的前缀表达式列表。

        """
        program = copy(self.program)

        # 获取要修改的节点
        mutate = np.where(
            random_state.uniform(size=len(program)) < self.p_point_replace
        )[0]

        for node in mutate:
            if isinstance(program[node], _Function):
                arity = program[node].arity
                # 找到具有相同 arity 的有效替换
                replacement = len(self.arities[arity])
                replacement = random_state.randint(replacement)
                replacement = self.arities[arity][replacement]
                program[node] = replacement
            else:
                # 我们有一个字段，添加一个常量或变量
                if self.const_range is not None:
                    field = random_state.randint(self.n_features + 1)
                else:
                    field = random_state.randint(self.n_features)
                if field == self.n_features:
                    field = random_state.uniform(*self.const_range)
                program[node] = field

        return program, list(mutate)

    depth_ = property(_depth)
    length_ = property(_length)
    indices_ = property(_indices)
