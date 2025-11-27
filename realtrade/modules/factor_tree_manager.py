"""因子树管理器"""

import os
import hashlib
import logging
from typing import List, Dict
import numpy as np
import polars as pl

try:
    import factor_tree_py as ft
except ImportError:
    ft = None

logger = logging.getLogger(__name__)


class FactorTreeManager:
    """
    因子树管理器

    使用FactorTree库计算因子，内部自动维护历史状态。
    """

    def __init__(
        self,
        factor_expressions: List[str],
        symbols: List[str],
        state_dir: str = "cache/factor_tree_states",
    ):
        """
        初始化

        Args:
            factor_expressions: 因子表达式列表
            symbols: symbol列表
            state_dir: 状态保存目录
        """
        if ft is None:
            raise RuntimeError("factor_tree库未安装或导入失败")

        self.factor_expressions = factor_expressions
        self.symbols = symbols
        self.state_dir = state_dir
        os.makedirs(state_dir, exist_ok=True)

        # 创建因子树
        self.factor_trees = {}
        for expr in factor_expressions:
            tree = ft.FactorTree(len(symbols))
            tree.create_tree(expr)
            self.factor_trees[expr] = tree

        # 加载历史状态
        # NOTE:24小时交易，不加载历史状态
        self._load_states()

        logger.info(
            f"因子树管理器初始化: {len(factor_expressions)} 个因子, {len(symbols)} 个symbol"
        )

    def _get_factor_hash(self, expr: str) -> str:
        """
        获取因子表达式的确定性哈希值（用于文件名）

        Args:
            expr: 因子表达式

        Returns:
            十六进制哈希字符串
        """
        # 使用MD5生成确定性哈希（不同进程中相同字符串产生相同哈希）
        return hashlib.md5(expr.encode("utf-8")).hexdigest()[:16]

    def _load_states(self):
        """加载历史状态"""
        load_num = 0
        for expr in self.factor_expressions:
            factor_hash = self._get_factor_hash(expr)
            state_file = os.path.join(self.state_dir, f"factor_{factor_hash}.state")
            if os.path.exists(state_file):
                try:
                    self.factor_trees[expr].load_checkpoint(state_file)
                    logger.debug(f"加载因子树状态: {expr[:50]}... (hash={factor_hash})")
                    load_num += 1
                except Exception as e:
                    logger.warning(f"加载状态失败 {expr[:50]}: {e}")
        logger.info(
            f"加载因子树状态目录: {self.state_dir}, 加载成功数量: {load_num},加载成功率: {load_num / len(self.factor_expressions):.2%}"
        )

    def save_states(self):
        """保存状态"""
        for expr, tree in self.factor_trees.items():
            factor_hash = self._get_factor_hash(expr)
            state_file = os.path.join(self.state_dir, f"factor_{factor_hash}.state")
            try:
                tree.save_checkpoint(state_file)
            except Exception as e:
                logger.error(f"保存状态失败 {expr[:50]}: {e}")

        logger.info(f"因子树状态已保存到 {self.state_dir}")

    def compute_all_factors(
        self, field_data_dict: Dict[str, pl.DataFrame]
    ) -> np.ndarray:
        """
        计算所有因子

        Args:
            field_data_dict: {symbol: field_df} 最新字段数据

        Returns:
            factor_matrix: shape (n_factors, n_symbols)
        """
        n_factors = len(self.factor_expressions)
        n_symbols = len(self.symbols)
        factor_matrix = np.full((n_factors, n_symbols), np.nan)

        # 提取输入字段
        input_fields = self._extract_input_fields()

        # 构建截面数据
        cross_section_data = {}
        for field in input_fields:
            field_values = []
            for symbol in self.symbols:
                if symbol in field_data_dict and field_data_dict[symbol] is not None:
                    try:
                        # 从DataFrame中提取字段值
                        value = field_data_dict[symbol][field][0]
                        field_values.append(value if not np.isnan(value) else np.nan)
                    except Exception as e:
                        logger.warning(f"提取字段 {field} 失败 ({symbol}): {e}")
                        field_values.append(np.nan)
                else:
                    field_values.append(np.nan)

            cross_section_data[field] = np.array(field_values, dtype=np.float64)

        # 计算因子
        for i, expr in enumerate(self.factor_expressions):
            try:
                tree = self.factor_trees[expr]
                factor_values = tree.update(cross_section_data)
                factor_matrix[i, :] = factor_values
            except Exception as e:
                logger.error(f"计算因子失败 {expr[:50]}: {e}")
                factor_matrix[i, :] = np.nan

        return factor_matrix

    def _extract_input_fields(self) -> List[str]:
        """提取所需的输入字段"""
        input_fields = set()
        for expr in self.factor_expressions:
            try:
                fields = ft.FactorTree.get_input_names(expr)
                input_fields.update(fields)
            except Exception as e:
                logger.warning(f"提取输入字段失败 {expr[:50]}: {e}")
        return list(input_fields)

    def get_factor_count(self) -> int:
        """获取因子数量"""
        return len(self.factor_expressions)

    def get_symbol_count(self) -> int:
        """获取symbol数量"""
        return len(self.symbols)
