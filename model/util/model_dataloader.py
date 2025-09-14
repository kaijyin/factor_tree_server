import os
import sys
import logging
import json
import pandas as pd
import pickle
import numpy as np
import hashlib
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Optional
from tqdm import tqdm
from datetime import datetime
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.preprocessing import StandardScaler

from util.helper import norm_signals, stepwise_ic_selection
from concurrent.futures import ProcessPoolExecutor, as_completed
from load_data.factor_loader import get_factor_data_by_month, load_factor_mapping
import factor_tree_py as ft

# 将上层目录添加到模块搜索路径
sys.path.append("/home/yin/code/agent/factor_tree_server")
import config


logger = logging.getLogger(__name__)


class FactorDataLoader:
    """因子数据加载器"""

    def __init__(
        self,
        start_month: str,
        end_month: str,
        frequency: str,
        train_symbols: List[str],
        data_format: str = "parquet",
    ):
        """
        初始化因子数据加载器

        Args:
            start_month: 开始月份 (YYYYMM)
            end_month: 结束月份 (YYYYMM)
            frequency: 数据频率
            train_symbols: 品种列表
            data_format: 数据格式
        """
        self.start_month = start_month
        self.end_month = end_month
        self.frequency = frequency
        self.train_symbols = train_symbols
        self.data_format = data_format

        # 加载映射文件

        self.expression_mapping = load_factor_mapping()

        # 表达式到索引的反向映射
        self.idx_to_expression = {
            idx: expr for expr, idx in self.expression_mapping.items()
        }

        logger.info(f"总共 {len(self.expression_mapping)} 个因子表达式")

    def split_train_val(self, data, val_size=0.2):
        """
        将时间序列数据拆分为训练集和验证集

        Args:
            data: 要拆分的数据，可以是DataFrame或numpy数组
            val_size: 验证集占比，默认0.2

        Returns:
            tuple: (train_data, val_data) 训练集和验证集
        """
        if val_size <= 0 or val_size >= 1:
            raise ValueError("验证集占比必须在区间 (0, 1) 内")

        # 确保是按时间排序的
        if isinstance(data, pd.DataFrame) and not data.index.is_monotonic_increasing:
            logger.warning("数据可能未按时间排序，时间序列拆分可能不正确")

        # 计算拆分点
        n_samples = len(data)
        split_idx = int(n_samples * (1 - val_size))

        # 拆分数据
        if isinstance(data, pd.DataFrame):
            train_data = data.iloc[:split_idx]
            val_data = data.iloc[split_idx:]
        elif isinstance(data, pd.Series):
            train_data = data.iloc[:split_idx]
            val_data = data.iloc[split_idx:]
        elif isinstance(data, np.ndarray):
            train_data = data[:split_idx]
            val_data = data[split_idx:]
        else:
            raise TypeError("不支持的数据类型，必须是DataFrame、Series或numpy数组")

        logger.info(f"训练集样本数: {len(train_data)}, 验证集样本数: {len(val_data)}")
        return train_data, val_data

    def generate_features(
        self, factor_df, windows=config.generate_feature_windows, inplace=False
    ):
        """生成技术指标特征（并行版本）"""
        logger.info("开始生成技术指标特征...")
        if windows is None or len(windows) == 0:
            logger.warning("不生成任何特征")
            return factor_df

        # 如果不是就地修改，创建副本
        if not inplace:
            df = factor_df.copy()
        else:
            df = factor_df

        # 获取因子列名
        factor_columns = [
            col for col in df.columns if col not in ["timestamp", "symbol", "index"]
        ]

        def compute_features(col):
            features = {}

            for window in windows:
                # 移动平均
                # ts_mean(alpha,window)
                features[f"{col}_ma_{window}"] = df[col].rolling(window=window).mean()
                # features[f"{col}_lag_{window}"] = df[col].shift(window)

                # 标准差
                # ts_std(alpha,window)
                features[f"{col}_std_{window}"] = df[col].rolling(window=window).std()

                # Z-Score
                # ts_zscore(alpha,window)
                features[f"{col}_zscore_{window}"] = (
                    df[col] - features[f"{col}_ma_{window}"]
                ) / features[f"{col}_std_{window}"].replace(0, 1)

                # 动量（变化率）,实际对应文档的
                # subtract(divide(@alpha,ts_delay(@alpha,window)),#1)
                features[f"{col}_mom_{window}"] = df[col] / df[col].shift(window) - 1

                # 相对强度 实际对应文档的
                # ts_mom(@alpha,window)
                features[f"{col}_rs_{window}"] = (
                    df[col] / features[f"{col}_ma_{window}"]
                )
            return features

        # 并行计算所有因子的特征
        new_features = {}
        with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
            futures = []
            for factor in factor_columns:
                if "btc" in factor and (not config.generate_beta):
                    continue
                # 提交任务到线程池
                futures.append(executor.submit(compute_features, factor))
            # 等待所有任务完成
            for future in tqdm(as_completed(futures), desc="计算特征", unit="因子"):
                try:
                    feature_dict = future.result()
                    new_features.update(feature_dict)
                except Exception as e:
                    logger.error(f"计算特征失败: {e}")

        # 一次性添加所有新特征
        new_features_df = pd.DataFrame(new_features, index=df.index)
        result_df = pd.concat([df, new_features_df], axis=1)

        if config.replace_nan_feature:
            # 填充NaN值
            result_df = result_df.fillna(0)
            # 移除无穷大值
            result_df = result_df.replace([np.inf, -np.inf], 0)

        logger.info(
            f"特征生成完成，从 {len(factor_columns)} 个原始特征生成 {len(new_features)} 个衍生特征"
        )

        return result_df

    def get_feature_expressions(self, feature_names: list[str]) -> dict:
        """
        获取特征名到因子表达式的映射

        Args:
            feature_names: 特征名列表(如 "123_btcusdt")

        Returns:
            特征名到表达式的字典
        """
        feature_expressions = {}
        for feature in feature_names:
            # 特征名可能有多种格式，尝试提取因子ID
            parts = feature.split("_")
            if len(parts) >= 2:
                factor_idx = parts[0]
                if factor_idx.isdigit() and int(factor_idx) in self.idx_to_expression:
                    feature_expressions[feature] = self.idx_to_expression[
                        int(factor_idx)
                    ]

            # 处理时间特征和衍生特征
            if feature in [
                "hour_sin",
                "hour_cos",
                "minute_sin",
                "minute_cos",
                "day_of_week_sin",
                "day_of_week_cos",
                "is_weekend",
                "is_night",
                "month_sin",
                "month_cos",
                "day_of_month_sin",
                "day_of_month_cos",
                "week_of_year_sin",
                "week_of_year_cos",
            ]:
                feature_expressions[feature] = f"时间特征: {feature}"

            # 处理衍生特征
            if (
                "_ma_" in feature
                or "_std_" in feature
                or "_zscore_" in feature
                or "_mom_" in feature
                or "_rs_" in feature
            ):
                base_feature = feature.split("_")[0]
                if base_feature in self.idx_to_expression:
                    feature_expressions[feature] = (
                        f"衍生特征: {feature} (基于 {self.idx_to_expression[base_feature]})"
                    )

        return feature_expressions

    def load_factor_data(
        self, factors_to_use: List[str], force_recache=False
    ) -> pd.DataFrame:
        """
        加载指定因子的所有数据,把因子数据按照timestamp为索引合并成一个数据框,
        使用文件缓存加速重复加载

        Args:
            factors_to_use: 要加载的因子列表

        Returns:
            合并后的因子数据框
        """
        import hashlib
        import os
        import pickle
        from datetime import datetime

        # 创建缓存目录(如果不存在)
        cache_dir = os.path.join(config.cachedir, ".factor_data")
        os.makedirs(cache_dir, exist_ok=True)

        # 生成缓存键
        factors_str = (
            "_".join(sorted(factors_to_use)) if factors_to_use else "all_factors"
        )
        symbols_str = "_".join(sorted(self.train_symbols))
        # time_range = f"{self.start_date}_{self.end_date}_{self.frequency}"
        time_range = f"{self.start_month}_{self.end_month}_{self.frequency}"

        # 创建唯一缓存文件名
        cache_key = f"{factors_str}_{symbols_str}_{time_range}"
        # 使用MD5生成固定长度文件名，避免文件名过长
        cache_filename = hashlib.md5(cache_key.encode()).hexdigest() + ".pkl"
        cache_path = os.path.join(cache_dir, cache_filename)

        # 检查是否存在有效缓存
        if os.path.exists(cache_path) and not force_recache:
            try:
                # 尝试加载缓存数据
                logger.info(f"从缓存加载因子数据: {cache_path}")
                with open(cache_path, "rb") as f:
                    cache_data = pickle.load(f)

                # 验证缓存元数据匹配当前请求
                if (
                    cache_data.get("factors") == factors_to_use
                    and cache_data.get("symbols") == self.train_symbols
                    and cache_data.get("start_month") == self.start_month
                    and cache_data.get("end_month") == self.end_month
                    and cache_data.get("frequency") == self.frequency
                ):

                    logger.info(f"缓存命中，加载 {len(cache_data['data'])} 行数据")
                    return cache_data["data"]
                else:
                    logger.info("缓存元数据不匹配，重新加载数据")
            except Exception as e:
                logger.warning(f"加载缓存失败: {e}，重新加载数据")

        # 导入因子加载器

        # 调用独立的因子加载函数获取数据
        logger.info("从原始数据源加载因子数据...")
        start_time = datetime.now()
        factor_data = get_factor_data_by_month(
            factors_to_use=factors_to_use,
            symbols=self.train_symbols,
            start_month=self.start_month,
            end_month=self.end_month,
            frequency=self.frequency,
            data_format=self.data_format,
        )
        end_time = datetime.now()
        logger.info(
            f"因子数据加载完成，用时 {(end_time - start_time).total_seconds():.2f} 秒"
        )

        # 将数据和元数据一起存入缓存
        cache_data = {
            "factors": factors_to_use,
            "symbols": self.train_symbols,
            "start_month": self.start_month,
            "end_month": self.end_month,
            "frequency": self.frequency,
            "data": factor_data,
            "created_at": datetime.now().isoformat(),
        }

        try:
            logger.info(f"保存因子数据到缓存: {cache_path}")
            with open(cache_path, "wb") as f:
                pickle.dump(cache_data, f, protocol=4)
        except Exception as e:
            logger.warning(f"保存缓存失败: {e}")

        return factor_data

    def load_target_returns(self, ret_frequency: str) -> pd.DataFrame:
        """
        加载目标收益率数据，正确处理跨天K线

        Args:
            ret_frequency: 收益率频率，如"30m"

        Returns:
            收益率数据框
        """
        # 计算收益率的时间步长
        from load_data.kline_loader import get_target_price_by_month

        logger.info("Loading target price data...")
        price_df = get_target_price_by_month(
            symbols=self.train_symbols,
            start_month=self.start_month,
            end_month=self.end_month,
            frequency=self.frequency,
        )

        ret_step = int(
            pd.Timedelta(ret_frequency).total_seconds()
            / pd.Timedelta(self.frequency).total_seconds()
        )

        # 准备所有列的数据字典
        columns_data = {}

        logger.info("Calculating returns for each symbol...")

        # 为每个品种计算收益率
        for symbol in self.train_symbols:
            price_col = price_df[f"{symbol}_close"]

            columns_data[f"{symbol}_close"] = price_col
            # 计算收益率
            columns_data[f"{symbol}_next_return"] = price_col.pct_change(
                ret_step
            ).shift(-ret_step)
            # 反转序列顺序，这样普通的rolling就变成了向前看
            reverse_price = price_col.iloc[::-1]

            # 使用常规rolling计算滚动最大值和最小值
            reverse_max = reverse_price.rolling(window=ret_step + 1).max()
            reverse_min = reverse_price.rolling(window=ret_step + 1).min()

            # 将结果再次反转回正常顺序
            forward_max = reverse_max.iloc[::-1]
            forward_min = reverse_min.iloc[::-1]

            # 计算最大收益率和最小收益率
            columns_data[f"{symbol}_max_return"] = (forward_max - price_col) / price_col
            columns_data[f"{symbol}_min_return"] = (forward_min - price_col) / price_col

        # 一次性创建DataFrame
        returns_df = pd.DataFrame(columns_data, index=price_df.index)

        logger.info(
            f"成功加载 {len(self.train_symbols)} 个品种的收益率数据, {len(returns_df)} 行"
        )

        return returns_df

    def filter_factors(
        self,
        factors_to_use: List[str],
        factor_info: dict,
        normalize_features: bool = False,
        filter_method: str = "hierarchical_clustering",
        filter_params: dict = {"n_clusters": 10},
    ) -> List[str]:
        """
        过滤因子
        """
        if filter_method == "hierarchical_clustering":
            return self.hierarchical_clustering_filter(
                factors_to_use=factors_to_use,
                factor_info=factor_info,
                normalize_features=normalize_features,
                filter_params=filter_params,
            )
        # 正交化
        elif filter_method == "orthogonalization":
            return self.orthogonalization_filter(
                factors_to_use=factors_to_use,
                factor_info=factor_info,
                normalize_features=normalize_features,
                filter_params=filter_params,
            )
        else:
            raise ValueError(f"不支持的过滤方法: {filter_method}")

    def orthogonalization_filter(
        self,
        factors_to_use: List[str],
        factor_info: dict,
        normalize_features: bool = False,
        filter_params: dict = {},
    ) -> List[str]:
        """
        使用逐步IC选择进行正交化因子筛选

        Args:
            factors_to_use: 要筛选的因子列表
            factor_info: 因子信息，包含目标收益率等
            normalize_features: 是否标准化特征
            filter_params: 过滤参数，包含以下字段：
                - ic_threshold: IC阈值，默认为0.006
                - max_steps: 最大选择因子数，默认为10
                - target_symbol: 目标列名,默认为self.train_symbols[0]
                - ret_frequency: 目标收益率频率，默认为config.ret_frequency
                - verbose: 是否显示详细过程，默认为True

        Returns:
            筛选后的因子列表
        """

        # 设置默认参数
        ic_threshold = filter_params.get("ic_threshold", 0.006)
        max_steps = filter_params.get("max_steps", 10)
        verbose = filter_params.get("verbose", False)
        target_symbol = filter_params.get("target_symbol", self.train_symbols[0])

        logger.info(f"开始正交化筛选，初始因子数量: {len(factors_to_use)}")
        logger.info(f"筛选参数: ic_threshold={ic_threshold}, max_steps={max_steps}")

        try:
            # 使用load_factor_data加载因子数据
            # 临时设置end_month为start_month以只加载一个月的数据用于IC计算
            original_end_month = self.end_month
            self.end_month = self.start_month
            factor_data = self.load_factor_data(factors_to_use)
            # 恢复原始的end_month
            self.end_month = original_end_month

            if factor_data.empty:
                logger.warning("因子数据为空，返回原始因子列表")
                return factors_to_use

            if normalize_features:
                factor_data = norm_signals(signals=factor_data)

            target_ret_frequency = filter_params.get(
                "ret_frequency", config.ret_frequency
            )

            # 临时设置end_month以加载目标收益率
            self.end_month = self.start_month
            target_returns = self.load_target_returns(target_ret_frequency)
            self.end_month = original_end_month

            if target_returns.empty:
                logger.warning("无法获取目标收益率数据，返回原始因子列表")
                return factors_to_use

            # 获取目标品种的收益率作为目标
            target_data = target_returns[f"{target_symbol}_next_return"].rename(
                target_symbol
            )

            merged_data = pd.concat([factor_data, target_data], axis=1)

            merged_data = merged_data.dropna()

            logger.info(f"用于IC筛选的有效数据点: {len(merged_data)}")

            # 获取特征名到因子表达式的映射
            feature_to_factor = self.get_feature_expressions(factor_data.columns)

            merged_data.rename(columns=feature_to_factor, inplace=True)

            # 执行逐步IC选择
            selected_factors, ic_history = stepwise_ic_selection(
                df=merged_data,
                selected=[],
                target_col=target_symbol,
                ic_threshold=ic_threshold,
                max_steps=max_steps,
                verbose=verbose,
            )

            logger.info(f"正交化筛选完成，选择的因子数量: {len(selected_factors)}")
            logger.info(f"选择的因子: {selected_factors}")

            # 显示IC历史
            if not ic_history.empty and verbose:
                logger.info("IC选择历史:")
                for idx, row in ic_history.iterrows():
                    factor_expr = feature_to_factor.get(row["factor"], row["factor"])
                    logger.info(f"  {factor_expr}: IC={row['residual_ic']:.6f}")

            return selected_factors if selected_factors else factors_to_use

        except Exception as e:
            logger.error(f"正交化筛选过程中出现错误: {str(e)}")
            import traceback

            logger.error(traceback.format_exc())
            logger.warning("返回原始因子列表")
            return factors_to_use

    def hierarchical_clustering_filter(
        self,
        factors_to_use: List[str],
        factor_info: dict,
        normalize_features: bool = False,
        filter_params: dict = {},
    ) -> List[str]:
        """
        使用分层聚类来筛选因子，基于因子间的Pearson相关性作为距离度量

        Args:
            factors_to_use: 要筛选的因子列表
            normalize_features: 是否标准化特征，默认为False
            factor_info: 因子信息，包含以下字段：
                - sharpe_ratio: 因子夏普比率字典
            filter_params: 过滤参数，包含以下字段：
                - n_clusters: 聚类数量，默认为10
                - linkage_method: 聚类连接方法，默认为'average'
                  可选值：'average', 'complete', 'single', 'ward'(会自动转为average)
                - distance_threshold: 距离阈值，用于确定聚类数量(可选，与n_clusters二选一)

        Returns:
            筛选后的因子列表
        """

        # 设置默认参数
        n_clusters = filter_params.get("n_clusters", 10)
        linkage_method = filter_params.get(
            "linkage_method", "average"
        )  # 默认使用average，更适合相关性距离
        distance_threshold = filter_params.get("distance_threshold", None)

        logger.info(f"开始分层聚类过滤，初始因子数量: {len(factors_to_use)}")

        try:
            # 加载因子数据,只用一个月的数据来计算相关性矩阵
            end_month = self.end_month
            self.end_month = self.start_month
            factor_data = self.load_factor_data(factors_to_use)
            self.end_month = end_month

            feature_to_factor = self.get_feature_expressions(factor_data.columns)

            if factor_data.empty:
                logger.warning("因子数据为空，返回原始因子列表")
                return factors_to_use

            if normalize_features:
                factor_data = norm_signals(signals=factor_data)

            # 过滤掉包含所有NaN值的因子
            valid_factors = []
            factor_values = {}

            for feature in factor_data.columns:
                factor = feature_to_factor[feature]
                factor_col = factor_data[feature]
                # 移除NaN值
                factor_col_clean = factor_col.dropna()

                if len(factor_col_clean) > 0 and factor_col_clean.var() > 1e-8:
                    valid_factors.append(factor)
                    factor_values[factor] = factor_col_clean
                else:
                    logger.warning(f"因子 {factor} 数据无效或方差过小，将被移除")

            if len(valid_factors) <= 1:
                logger.warning(f"有效因子数量过少 ({len(valid_factors)})，无法进行聚类")
                return valid_factors

            logger.info(f"有效因子数量: {len(valid_factors)}")

            # 计算因子间的相关性矩阵
            correlation_matrix = self._calculate_factor_correlation_matrix(
                factor_values, valid_factors
            )

            if correlation_matrix is None:
                logger.warning("无法计算相关性矩阵，返回原始因子列表")
                return valid_factors

            # 转换相关性为距离：distance = 1 - |correlation|
            # 使用绝对值是因为正相关和负相关都表示因子间的相关性
            distance_matrix = 1 - np.abs(correlation_matrix)

            # 确保距离矩阵为对称正定矩阵
            distance_matrix = np.maximum(distance_matrix, distance_matrix.T)
            np.fill_diagonal(distance_matrix, 0)

            # 转换为距离向量（上三角矩阵）用于scipy聚类
            condensed_distances = squareform(distance_matrix)

            # 执行分层聚类
            if linkage_method == "ward":
                # Ward方法需要欧式距离，但我们使用的是相关性距离
                logger.warning("Ward方法需要欧式距离，使用Average方法替代")
            linkage_matrix = linkage(condensed_distances, method=linkage_method)

            # 确定聚类标签
            if distance_threshold is not None:
                cluster_labels = fcluster(
                    linkage_matrix, distance_threshold, criterion="distance"
                )
            else:
                n_clusters = min(n_clusters, len(valid_factors))
                cluster_labels = fcluster(
                    linkage_matrix, n_clusters, criterion="maxclust"
                )

            # 从每个聚类中选择代表性因子
            selected_factors = self._select_representative_factors(
                valid_factors=valid_factors,
                cluster_labels=cluster_labels,
                factor_info=factor_info,
            )

            logger.info(f"聚类完成，选择的因子数量: {len(selected_factors)}")
            logger.info(f"选择的因子: {selected_factors}")

            return selected_factors

        except Exception as e:
            logger.error(f"分层聚类过滤过程中出现错误: {str(e)}")
            logger.warning("返回原始因子列表")
            return factors_to_use

    def _calculate_factor_correlation_matrix(
        self, factor_values: dict, valid_factors: List[str]
    ) -> np.ndarray:
        """
        计算因子间的Pearson相关性矩阵

        Args:
            factor_values: 因子值字典
            valid_factors: 有效因子列表

        Returns:
            相关性矩阵
        """
        try:
            n_factors = len(valid_factors)
            correlation_matrix = np.eye(n_factors)

            for i in range(n_factors):
                for j in range(i + 1, n_factors):
                    factor1 = valid_factors[i]
                    factor2 = valid_factors[j]

                    # 获取两个因子的有效数据
                    data1 = factor_values[factor1]
                    data2 = factor_values[factor2]

                    # 找到两个因子都有数据的时间点
                    common_index = data1.index.intersection(data2.index)

                    if len(common_index) > 10:  # 至少需要10个有效数据点
                        common_data1 = data1.loc[common_index]
                        common_data2 = data2.loc[common_index]

                        # 计算Pearson相关系数
                        correlation = np.corrcoef(common_data1, common_data2)[0, 1]

                        if not np.isnan(correlation):
                            correlation_matrix[i, j] = correlation
                            correlation_matrix[j, i] = correlation
                        else:
                            logger.warning(f"因子 {factor1} 和 {factor2} 的相关性为NaN")
                    else:
                        logger.warning(
                            f"因子 {factor1} 和 {factor2} 的公共数据点过少 ({len(common_index)})"
                        )

            return correlation_matrix

        except Exception as e:
            logger.error(f"计算相关性矩阵时出现错误: {str(e)}")
            return None

    def _select_representative_factors(
        self,
        valid_factors: List[str],
        cluster_labels: np.ndarray,
        factor_info: dict,
    ) -> List[str]:
        """
        从每个聚类中选择代表性因子

        Args:
            valid_factors: 有效因子列表
            cluster_labels: 聚类标签
            factor_info: 因子信息

        Returns:
            选择的代表性因子列表
        """
        try:
            selected_factors = []
            unique_clusters = np.unique(cluster_labels)

            for cluster_id in unique_clusters:
                # 获取当前聚类中的因子索引
                cluster_indices = np.where(cluster_labels == cluster_id)[0]

                best_factor = None
                max_sharpe = -float("inf")

                for factor_idx in cluster_indices:
                    factor = valid_factors[factor_idx]
                    sharpe = factor_info[factor]["sharpe_ratio"]
                    if sharpe > max_sharpe:
                        max_sharpe = sharpe
                        best_factor = factor

                selected_factors.append(best_factor)

                logger.debug(
                    f"聚类 {cluster_id}: {len(cluster_indices)} 个因子，选择了 {selected_factors[-1] if selected_factors else 'None'}"
                )

            return selected_factors

        except Exception as e:
            logger.error(f"选择代表性因子时出现错误: {str(e)}")
            return valid_factors

    def prepare_merged_data(
        self,
        factors_to_use: List[str],
        target_symbol: str,
        ret_frequency: str,
        generate_features: bool = True,
        normalize_features: bool = False,
        force_recache=False,
        purpose="model",
    ):
        """
        准备合并的因子和目标数据，统一实现缓存机制

        Args:
            factors_to_use: 要使用的因子列表
            target_symbol: 目标品种
            ret_frequency: 收益率频率
            generate_features: 是否生成衍生特征
            normalize_features: 是否标准化特征
            force_recache: 是否强制重新计算缓存
            purpose: 数据用途，可选值为"model"、"eval"、"merged"

        Returns:
            如果purpose="model"或"eval": 返回相应的处理后数据字典
            如果purpose="merged": 返回原始合并数据和特征列名
        """
        # 创建缓存目录
        cache_dir = os.path.join(config.cachedir, ".model_data")
        os.makedirs(cache_dir, exist_ok=True)

        # 生成缓存文件名(基于关键参数)
        cache_params = {
            "target": target_symbol,
            "gen_features": generate_features,
            "normalize_features": normalize_features,
            "feature_windows": config.generate_feature_windows,
            "generate_beta": config.generate_beta,
            "start": self.start_month,
            "end": self.end_month,
            "ret_freq": ret_frequency,
            "train_symbols": self.train_symbols,
            "test_months": config.test_months,
            "freq": self.frequency,
            "factors": "_".join(factors_to_use) if factors_to_use else "all",
            "purpose": purpose,
        }
        param_str = "_".join(f"{k}={v}" for k, v in cache_params.items())
        cache_key = hashlib.md5(param_str.encode()).hexdigest()
        cache_file = os.path.join(cache_dir, f"{purpose}_data_{cache_key}.pkl")

        # 检查缓存是否存在
        if (not force_recache) and os.path.exists(cache_file):
            logger.info(f"从缓存加载{purpose}数据: {cache_file}")
            try:
                with open(cache_file, "rb") as f:
                    cached_result = pickle.load(f)
                    if purpose == "merged":
                        return (
                            cached_result["merged_df"],
                            cached_result["feature_columns"],
                        )
                    else:
                        return cached_result["data"]
            except Exception as e:
                logger.warning(f"加载缓存失败: {e}，将重新处理数据")

        # 如果没有缓存或缓存加载失败，执行数据处理流程
        logger.info(f"处理{purpose}数据并创建新缓存...")

        # 获取因子数据
        factor_df = self.load_factor_data(factors_to_use, force_recache=force_recache)

        # 去除label为NaN的行，就最末尾的几行数据
        nan_count_before = len(factor_df)

        # 生成衍生特征
        if generate_features:
            factor_df = self.generate_features(factor_df=factor_df)

        if normalize_features:
            factor_df = norm_signals(signals=factor_df)

        if config.replace_nan_feature:
            # 对因子异常值用0填充
            factor_df = factor_df.replace([np.inf, -np.inf], 0)  # 处理无穷值
            factor_df = factor_df.fillna(0)  # 填充NaN值为0

        # 获取收益率数据
        returns_df = self.load_target_returns(ret_frequency)

        if len(factor_df) != len(returns_df):
            logger.warning(
                f"因子数据和收益率数据长度不匹配: {len(factor_df)} vs {len(returns_df)}"
            )

        if not factor_df.index.equals(returns_df.index):
            logger.warning("因子数据和收益率数据索引不匹配，尝试对齐索引...")
            raise ValueError("因子数据和收益率数据索引不匹配")
        # 合并因子和收益率数据
        merged_df = pd.concat([factor_df, returns_df], axis=1)

        logger.info(f"合并后的数据: {len(merged_df)} 行")

        # 目标品种的列名
        symbol_key = target_symbol
        actual_return_colname = f"{symbol_key}_next_return"
        max_return_colname = f"{symbol_key}_max_return"
        min_return_colname = f"{symbol_key}_min_return"
        actual_close_colname = f"{symbol_key}_close"

        # 只对收益率列应用dropna
        merged_df = merged_df.dropna(subset=[actual_return_colname])

        logger.info(
            f"去除NaN后的数据: {len(merged_df)} 行 (删除了 {nan_count_before - len(merged_df)} 行)"
        )

        # 识别不同类型的列
        return_columns = [col for col in merged_df.columns if "next_return" in col]
        max_return_columns = [col for col in merged_df.columns if "max_return" in col]
        min_return_columns = [col for col in merged_df.columns if "min_return" in col]
        close_columns = [col for col in merged_df.columns if col.endswith("_close")]

        # 特征列：排除时间戳、收益率相关列、索引列等
        feature_columns = [
            col
            for col in merged_df.columns
            if col
            not in return_columns
            + close_columns
            + max_return_columns
            + min_return_columns
        ]

        # 时间特征
        # merged_df["hour_sin"] = np.sin(2 * np.pi * merged_df["timestamp"].dt.hour / 24)
        # merged_df["hour_cos"] = np.cos(2 * np.pi * merged_df["timestamp"].dt.hour / 24)
        # merged_df["minute_sin"] = np.sin(
        #     2 * np.pi * merged_df["timestamp"].dt.minute / 60
        # )
        # merged_df["minute_cos"] = np.cos(
        #     2 * np.pi * merged_df["timestamp"].dt.minute / 60
        # )
        # merged_df["day_of_week_sin"] = np.sin(
        #     2 * np.pi * merged_df["timestamp"].dt.dayofweek / 7
        # )
        # merged_df["day_of_week_cos"] = np.cos(
        #     2 * np.pi * merged_df["timestamp"].dt.dayofweek / 7
        # )
        # merged_df["day_of_month_sin"] = np.sin(
        #     2 * np.pi * merged_df["timestamp"].dt.day / 31
        # )
        # merged_df["day_of_month_cos"] = np.cos(
        #     2 * np.pi * merged_df["timestamp"].dt.day / 31
        # )
        # merged_df["is_weekend"] = (merged_df["timestamp"].dt.dayofweek >= 5).astype(int)
        # merged_df["is_night"] = (
        #     (merged_df["timestamp"].dt.hour >= 22)
        #     | (merged_df["timestamp"].dt.hour <= 5)
        # ).astype(int)

        # time_features = [
        #     "hour_sin",
        #     "hour_cos",
        #     "minute_sin",
        #     "minute_cos",
        #     "day_of_week_sin",
        #     "day_of_week_cos",
        #     "is_weekend",
        #     "is_night",
        # ]

        # feature_columns = feature_columns + time_features

        # 检查是否已按时间排序
        if not merged_df.index.is_monotonic_increasing:
            logger.info("数据未按时间排序，执行排序操作")
            merged_df = merged_df.sort_index()
        else:
            logger.info("数据已按时间排序，跳过排序操作")

        # 根据purpose处理不同的数据返回格式
        if purpose == "merged":
            # 返回原始合并数据，让调用者自己处理
            result = {
                "merged_df": merged_df,
                "feature_columns": feature_columns,
            }

            # 缓存处理后的数据
            with open(cache_file, "wb") as f:
                pickle.dump(
                    {**result, "created_at": datetime.now().isoformat()}, f, protocol=4
                )
            logger.info(f"原始合并数据已缓存: {cache_file}")

            return merged_df, feature_columns

        elif purpose == "model":
            # 使用时间戳判断每条数据所属的月份，将数据集按月份划分
            merged_df["month"] = merged_df.index.strftime("%Y%m")

            # 获取所有月份并排序
            all_months = sorted(merged_df["month"].unique())

            # 确定测试集的月份（最后test_months个月）
            test_months_list = all_months[-config.test_months :]
            logger.info(f"测试集月份: {test_months_list}")

            # 根据月份划分训练集和测试集
            train_df = merged_df[~merged_df["month"].isin(test_months_list)]
            test_df = merged_df[merged_df["month"].isin(test_months_list)]

            # 删除辅助列
            train_df = train_df.drop(columns=["month"])
            test_df = test_df.drop(columns=["month"])

            # 准备特征和目标变量 - 目标变量现在是包含多种收益率的DataFrame
            train_features = train_df[feature_columns]
            test_features = test_df[feature_columns]

            # 目标变量：包含多种收益率信息的DataFrame
            train_targets = train_df[
                [actual_return_colname, max_return_colname, min_return_colname]
            ]
            test_targets = test_df[
                [actual_return_colname, max_return_colname, min_return_colname]
            ]

            data = {
                "X_all": train_features,
                "y_all": train_targets,
                "timestamp": train_df.index.values,
                "actual_return": train_df[actual_return_colname].values,
                "actual_close": train_df[actual_close_colname].values,
                "test_data": {
                    "X_test": test_features,
                    "y_test": test_targets,
                    "timestamp": test_df.index.values,
                    "actual_return": test_df[actual_return_colname].values,
                    "actual_close": test_df[actual_close_colname].values,
                },
                "feature_names": feature_columns,
                "target_symbol": target_symbol,
            }

            # 缓存处理后的数据
            with open(cache_file, "wb") as f:
                pickle.dump(
                    {"data": data, "created_at": datetime.now().isoformat()},
                    f,
                    protocol=4,
                )
            logger.info(f"训练数据已缓存: {cache_file}")

            return data

        elif purpose == "eval":
            # 准备评估数据
            eval_targets = merged_df[
                [actual_return_colname, max_return_colname, min_return_colname]
            ]

            data = {
                "X_eval": merged_df[feature_columns],
                "y_eval": eval_targets,
                "actual_return": merged_df[actual_return_colname].values,
                "actual_close": merged_df[actual_close_colname].values,
                "timestamp": merged_df.index.values,
                "feature_names": feature_columns,
                "target_symbol": target_symbol,
            }

            # 缓存处理后的数据
            with open(cache_file, "wb") as f:
                pickle.dump(
                    {"data": data, "created_at": datetime.now().isoformat()},
                    f,
                    protocol=4,
                )
            logger.info(f"评估数据已缓存: {cache_file}")

            return data

    def get_target_label(self, targets_df, prediction_type: str):
        """
        根据预测类型将收益率数据转换为相应的标签

        Args:
            targets_df: 包含收益率信息的DataFrame，列名格式为 {symbol}_next_return, {symbol}_max_return, {symbol}_min_return
            prediction_type: 预测类型

        Returns:
            转换后的标签数据
        """
        import pandas as pd
        import numpy as np

        # 获取第一个品种的列名（假设只有一个目标品种）
        symbol_cols = [
            col for col in targets_df.columns if col.endswith("_next_return")
        ]
        if not symbol_cols:
            raise ValueError("未找到收益率列")

        symbol_key = symbol_cols[0].replace("_next_return", "")
        next_return_col = f"{symbol_key}_next_return"
        max_return_col = f"{symbol_key}_max_return"
        min_return_col = f"{symbol_key}_min_return"

        # 获取收益率数据
        next_returns = targets_df[next_return_col]
        max_returns = targets_df[max_return_col]
        min_returns = targets_df[min_return_col]

        if prediction_type == "regression":
            return next_returns
            # 回归：返回对数收益率
            # 将简单收益率转换为对数收益率：log(1 + r)
            # log_returns = np.log(1 + next_returns)
            # # 处理可能的异常值
            # log_returns = log_returns.replace([np.inf, -np.inf], 0)
            # log_returns = log_returns.fillna(0)
            # return log_returns
        elif prediction_type == "binary":
            # 直接二分类,将收益率大于0的标记为1，小于等于0的标记为0
            labels = np.where(next_returns > 0, 1, 0)
            return labels

        elif (
            prediction_type == "triple_classification"
            or prediction_type == "classification"
        ):
            # 三分类：正向为1，负向为-1，其他为0
            min_return_threshold = config.min_return
            max_loss_threshold = config.max_loss

            labels = np.zeros(len(targets_df))

            # 正向：最大收益 >= min_return 且 最小收益 >= -max_loss
            positive_mask = (max_returns >= min_return_threshold) & (
                min_returns >= -max_loss_threshold
            )
            labels[positive_mask] = 1

            # 负向：最小收益 <= -min_return 且 最大收益 <= max_loss
            negative_mask = (min_returns <= -min_return_threshold) & (
                max_returns <= max_loss_threshold
            )
            labels[negative_mask] = -1

            return labels

        elif prediction_type == "binary_classification":
            # 二分类：根据binary_direction只预测一个方向
            min_return_threshold = config.min_return
            max_loss_threshold = config.max_loss
            binary_direction = config.binary_direction

            labels = np.zeros(len(targets_df))

            if binary_direction == "bull":
                # 只预测多头：最大收益 >= min_return 且 最小收益 >= -max_loss
                positive_mask = (max_returns >= min_return_threshold) & (
                    min_returns >= -max_loss_threshold
                )
                labels[positive_mask] = 1
            elif binary_direction == "bear":
                # 只预测空头：最小收益 <= -min_return 且 最大收益 <= max_loss
                negative_mask = (min_returns <= -min_return_threshold) & (
                    max_returns <= max_loss_threshold
                )
                labels[negative_mask] = 1
            else:
                raise ValueError(f"不支持的binary_direction: {binary_direction}")

            return labels

        elif prediction_type == "multi_classification":
            # 多层次分类
            min_returns_thresholds = (
                config.min_returns
            )  # 数组，如[0.005, 0.01, 0.015, 0.02]
            max_loss_threshold = config.max_loss

            labels = np.zeros(len(targets_df))

            # 多头分类 - 检查多头损失限制
            bull_valid_mask = min_returns >= -max_loss_threshold
            for i, threshold in enumerate(min_returns_thresholds):
                if i == 0:
                    # 第一层：[threshold, next_threshold)
                    if len(min_returns_thresholds) > 1:
                        mask = (
                            (max_returns >= threshold)
                            & (max_returns < min_returns_thresholds[i + 1])
                            & bull_valid_mask
                        )
                    else:
                        mask = (max_returns >= threshold) & bull_valid_mask
                    labels[mask] = i + 1
                elif i == len(min_returns_thresholds) - 1:
                    # 最后一层：>= threshold
                    mask = (max_returns >= threshold) & bull_valid_mask
                    labels[mask] = i + 1
                else:
                    # 中间层：[threshold, next_threshold)
                    mask = (
                        (max_returns >= threshold)
                        & (max_returns < min_returns_thresholds[i + 1])
                        & bull_valid_mask
                    )
                    labels[mask] = i + 1

            # 空头分类 - 检查空头损失限制
            bear_valid_mask = max_returns <= max_loss_threshold
            for i, threshold in enumerate(min_returns_thresholds):
                if i == 0:
                    # 第一层：[-threshold, -next_threshold)
                    if len(min_returns_thresholds) > 1:
                        mask = (
                            (min_returns <= -threshold)
                            & (min_returns > -min_returns_thresholds[i + 1])
                            & bear_valid_mask
                        )
                    else:
                        mask = (min_returns <= -threshold) & bear_valid_mask
                    labels[mask] = -(i + 1)
                elif i == len(min_returns_thresholds) - 1:
                    # 最后一层：<= -threshold
                    mask = (min_returns <= -threshold) & bear_valid_mask
                    labels[mask] = -(i + 1)
                else:
                    # 中间层：[-threshold, -next_threshold)
                    mask = (
                        (min_returns <= -threshold)
                        & (min_returns > -min_returns_thresholds[i + 1])
                        & bear_valid_mask
                    )
                    labels[mask] = -(i + 1)

            return labels

        elif prediction_type == "binary_multi_classification":
            # 二分类多层次分类
            min_returns_thresholds = config.min_returns
            max_loss_threshold = config.max_loss
            binary_direction = config.binary_direction

            labels = np.zeros(len(targets_df))

            if binary_direction == "bull":
                # 只预测多头方向的多层次分类 - 检查多头损失限制
                bull_valid_mask = min_returns >= -max_loss_threshold
                for i, threshold in enumerate(min_returns_thresholds):
                    if i == 0:
                        if len(min_returns_thresholds) > 1:
                            mask = (
                                (max_returns >= threshold)
                                & (max_returns < min_returns_thresholds[i + 1])
                                & bull_valid_mask
                            )
                        else:
                            mask = (max_returns >= threshold) & bull_valid_mask
                        labels[mask] = i + 1
                    elif i == len(min_returns_thresholds) - 1:
                        mask = (max_returns >= threshold) & bull_valid_mask
                        labels[mask] = i + 1
                    else:
                        mask = (
                            (max_returns >= threshold)
                            & (max_returns < min_returns_thresholds[i + 1])
                            & bull_valid_mask
                        )
                        labels[mask] = i + 1

            elif binary_direction == "bear":
                # 只预测空头方向的多层次分类 - 检查空头损失限制
                bear_valid_mask = max_returns <= max_loss_threshold
                for i, threshold in enumerate(min_returns_thresholds):
                    if i == 0:
                        if len(min_returns_thresholds) > 1:
                            mask = (
                                (min_returns <= -threshold)
                                & (min_returns > -min_returns_thresholds[i + 1])
                                & bear_valid_mask
                            )
                        else:
                            mask = (min_returns <= -threshold) & bear_valid_mask
                        labels[mask] = i + 1
                    elif i == len(min_returns_thresholds) - 1:
                        mask = (min_returns <= -threshold) & bear_valid_mask
                        labels[mask] = i + 1
                    else:
                        mask = (
                            (min_returns <= -threshold)
                            & (min_returns > -min_returns_thresholds[i + 1])
                            & bear_valid_mask
                        )
                        labels[mask] = i + 1
            else:
                raise ValueError(f"不支持的binary_direction: {binary_direction}")

            return labels

        else:
            raise ValueError(f"不支持的预测类型: {prediction_type}")

    def prepare_model_data(
        self,
        factors_to_use: List[str],
        target_symbol: str,
        ret_frequency: str,
        prediction_type: str = "regression",
        generate_features: bool = True,
        normalize_features: bool = False,
        force_recache=False,
    ) -> dict:
        """
        准备用于模型训练的数据

        Args:
        factors_to_use: 要使用的因子列表
        target_symbol: 目标品种
        ret_frequency: 收益率频率
        prediction_type: 预测类型，默认为回归
        generate_features: 是否生成衍生特征
        normalize_features: 是否标准化特征
        force_recache: 是否强制重新计算缓存

        Returns:
            准备好的数据
        """

        # prediction_type 有5种类型
        # "triple_classification":三分类，要求在目标收益在上届min_return以上，且损失低于max_loss，正向为1，负向为-1，其他为0
        # "binary_classification":二分类，要求目标收益在上届min_return以上，且损失低于max_loss,
        # 并且binary_direction="bull"表示只预测正向或"bear"表示只预测负向
        # "multi_classification":多层次分类，要求目标收益在上届min_returns数组分层，每一层单独一个类别，且所有情况的损失低于max_loss,
        # 举例假设min_returns=[0.005, 0.01, 0.015, 0.02]
        # 则多头收益率在[0.005, 0.01)类别为1，(0.01, 0.015)类别为2，(0.015, 0.02)类别为3，>=0.02类别为4，<=0.005类别为0
        # 反过来，空头收益率在[-0.005, -0.01)类别为-1，(-0.01, -0.015)类别为-2，(-0.015, -0.02)类别为-3，<=-0.02类别为-4，>=-0.005类别为0
        # 波动范围在[-0.005,0.005]和(满足收益率限制但不满足最大损失限制的类别)都设置为0
        # "binary_multi_classification":二分类多层次分类，要求目标收益在上届min_returns数组分层，每一层单独一个类别，且所有情况的损失低于max_loss,
        # 但根据binary_direction="bull"或"bear"只预测正向或负向
        # "regression":回归，要求预测目标收益的具体数值,直接返回目标收益率序列即可

        # "binary"

        merged_data = self.prepare_merged_data(
            factors_to_use=factors_to_use,
            target_symbol=target_symbol,
            ret_frequency=ret_frequency,
            generate_features=generate_features,
            normalize_features=normalize_features,
            force_recache=force_recache,
            purpose="model",
        )
        merged_data["y_all"] = self.get_target_label(
            targets_df=merged_data["y_all"], prediction_type=prediction_type
        )
        merged_data["test_data"]["y_test"] = self.get_target_label(
            targets_df=merged_data["test_data"]["y_test"],
            prediction_type=prediction_type,
        )
        return merged_data

    def prepare_eval_data(
        self,
        factors_to_use: List[str],
        target_symbol: str,
        prediction_type: str = "regression",
        generate_features: bool = True,
        force_recache=False,
    ) -> dict:
        """
        准备用于模型评估的数据（不划分训练集和测试集）

        Args:
            factors_to_use: 要使用的因子列表
            target_symbol: 目标品种
            generate_features: 是否生成衍生特征
            force_recache: 是否强制重新计算缓存

        Returns:
            准备好的评估数据
        """
        merged_data = self.prepare_merged_data(
            factors_to_use=factors_to_use,
            target_symbol=target_symbol,
            generate_features=generate_features,
            force_recache=force_recache,
            purpose="eval",
        )
        merged_data["y_eval"] = self.get_target_label(
            targets_df=merged_data["y_eval"], prediction_type=prediction_type
        )
        return merged_data
