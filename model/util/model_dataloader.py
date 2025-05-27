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
from concurrent.futures import ThreadPoolExecutor, as_completed
from load_data.factor_loader import load_factor_mapping
import factor_tree_py as ft

# 将上层目录添加到模块搜索路径
sys.path.append("/home/yin/code/agent/factor_tree_server")
import config

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/lgbm_model_training.log"),
        logging.StreamHandler(),
    ],
)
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
        with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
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

    def get_feature_expressions(self, feature_names):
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

    def load_factor_data(self, factors_to_use: List[str]) -> pd.DataFrame:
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
        if os.path.exists(cache_path):
            try:
                # 尝试加载缓存数据
                logger.info(f"从缓存加载因子数据: {cache_path}")
                with open(cache_path, "rb") as f:
                    cache_data = pickle.load(f)

                # 验证缓存元数据匹配当前请求
                if (
                    cache_data.get("factors") == factors_to_use
                    and cache_data.get("symbols") == self.train_symbols
                    # and cache_data.get("start_date") == self.start_date
                    # and cache_data.get("end_date") == self.end_date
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
        from load_data.factor_loader import get_factor_data_by_month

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
            # "start_date": self.start_date,
            # "end_date": self.end_date,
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

        price_df = get_target_price_by_month(
            symbols=self.train_symbols,
            # start_date=self.start_date,
            # end_date=self.end_date,
            start_month=self.start_month,
            end_month=self.end_month,
            frequency=self.frequency,
        )
        # 计算对数收益率
        ret_step = int(
            pd.Timedelta(ret_frequency).total_seconds()
            / pd.Timedelta(self.frequency).total_seconds()
        )

        # 创建结果DataFrame，保留时间戳列
        returns_df = pd.DataFrame()
        returns_df["timestamp"] = price_df["timestamp"]

        # 为每个品种计算收益率
        # for symbol in self.train_symbols:
        #     symbol_key = symbol.lower().replace("/", "_")
        #     price_col = price_df[f"{symbol_key}_close"]
        # log_prices = np.log(price_df[price_col])
        # 对数收益率
        # returns_df[f"{symbol_key}_next_return"] = (
        #     log_prices.shift(-ret_step) - log_prices
        # )

        # returns_df[f"{symbol_key}_next_return"] = price_col.pct_change(
        #     ret_step
        # ).shift(-ret_step)

        # returns_df[f"{symbol_key}_close"] = price_col

        # 先搞一个基础版，就max判断收益率和min判断损失
        for symbol in self.train_symbols:
            symbol_key = symbol.lower().replace("/", "_")
            price_col = price_df[f"{symbol_key}_close"]

            returns_df[f"{symbol_key}_close"] = price_col

            # 计算对数价格
            # log_price = np.log(price_col)

            # 反转序列顺序，这样普通的rolling就变成了向前看
            # reverse_log_price = log_price.iloc[::-1]
            reverse_log_price = price_col.iloc[::-1]

            # 使用常规rolling计算滚动最大值和最小值
            reverse_max = reverse_log_price.rolling(window=ret_step + 1).max()
            reverse_min = reverse_log_price.rolling(window=ret_step + 1).min()

            # 将结果再次反转回正常顺序
            forward_max = reverse_max.iloc[::-1]
            forward_min = reverse_min.iloc[::-1]

            returns_df[f"{symbol_key}_next_return"] = price_col.pct_change(
                ret_step
            ).shift(-ret_step)

            # 计算最大收益率和最小收益率
            # returns_df[f"{symbol_key}_max_return"] = forward_max - log_price
            # returns_df[f"{symbol_key}_min_return"] = forward_min - log_price
            returns_df[f"{symbol_key}_max_return"] = (
                forward_max - price_col
            ) / price_col
            returns_df[f"{symbol_key}_min_return"] = (
                forward_min - price_col
            ) / price_col

        logger.info(
            f"成功加载 {len(self.train_symbols)} 个品种的收益率数据, {len(returns_df)} 行"
        )

        return returns_df

    def prepare_merged_data(
        self,
        factors_to_use: List[str],
        target_symbol: str,
        generate_features: bool = True,
        force_recache=False,
        purpose="model",
    ):
        """
        准备合并的因子和目标数据，统一实现缓存机制

        Args:
            factors_to_use: 要使用的因子列表
            target_symbol: 目标品种
            generate_features: 是否生成衍生特征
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
            "feature_windows": config.generate_feature_windows,
            "generate_beta": config.generate_beta,
            "start": self.start_month,
            "end": self.end_month,
            "ret_freq": config.ret_frequency,
            "train_symbols": self.train_symbols,
            "train_and_valid_size": config.train_and_valid_size,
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
        factor_df = self.load_factor_data(factors_to_use)

        # 去除label为NaN的行，就最末尾的几行数据
        nan_count_before = len(factor_df)

        # 生成衍生特征
        if generate_features:
            factor_df = self.generate_features(factor_df=factor_df)

        if config.replace_nan_feature:
            # 对因子异常值用0填充
            factor_df = factor_df.replace([np.inf, -np.inf], 0)  # 处理无穷值
            factor_df = factor_df.fillna(0)  # 填充NaN值为0

        # 获取收益率数据
        returns_df = self.load_target_returns(config.ret_frequency)

        if len(factor_df) != len(returns_df):
            raise ValueError(
                f"因子数据和收益率数据长度不匹配: {len(factor_df)} vs {len(returns_df)}"
            )

        # 合并因子和收益率数据
        merged_df = pd.merge(factor_df, returns_df, on=["timestamp"], how="inner")
        logger.info(f"合并后的数据: {len(merged_df)} 行")

        # 目标品种的列名
        symbol_key = target_symbol.lower().replace("/", "_")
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
        index_columns = [col for col in merged_df.columns if "index" in col]
        close_columns = [col for col in merged_df.columns if col.endswith("_close")]

        # 特征列：排除时间戳、收益率相关列、索引列等
        feature_columns = [
            col
            for col in merged_df.columns
            if col
            not in [
                "timestamp",
            ]
            + return_columns
            + close_columns
            + max_return_columns
            + min_return_columns
            + index_columns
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
        if not merged_df["timestamp"].is_monotonic_increasing:
            logger.info("数据未按时间排序，执行排序操作")
            merged_df = merged_df.sort_values("timestamp")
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
            train_val_size = int(len(merged_df) * config.train_and_valid_size)

            # 划分数据集
            train_df = merged_df.iloc[:train_val_size]
            test_df = merged_df.iloc[train_val_size:]

            logger.info(f"训练集: {len(train_df)} 行,  测试集: {len(test_df)} 行")
            logger.info(
                f"训练集时间范围: {train_df['timestamp'].min()} - {train_df['timestamp'].max()}"
            )
            logger.info(
                f"测试集时间范围: {test_df['timestamp'].min()} - {test_df['timestamp'].max()}"
            )

            # 准备特征和目标变量 - 目标变量现在是包含多种收益率的DataFrame
            train_features = train_df[feature_columns]
            test_features = test_df[feature_columns]

            # 在模型训练前检查并确保排除index
            if "index" in train_features.columns:
                train_features = train_features.drop(columns=["index"])
            if "index" in test_features.columns:
                test_features = test_features.drop(columns=["index"])

            # 目标变量：包含多种收益率信息的DataFrame
            train_targets = train_df[
                [actual_return_colname, max_return_colname, min_return_colname]
            ]
            test_targets = test_df[
                [actual_return_colname, max_return_colname, min_return_colname]
            ]

            # 重命名列以便模型使用
            train_targets = train_targets.rename(
                columns={
                    actual_return_colname: f"{symbol_key}_next_return",
                    max_return_colname: f"{symbol_key}_max_return",
                    min_return_colname: f"{symbol_key}_min_return",
                }
            )

            test_targets = test_targets.rename(
                columns={
                    actual_return_colname: f"{symbol_key}_next_return",
                    max_return_colname: f"{symbol_key}_max_return",
                    min_return_colname: f"{symbol_key}_min_return",
                }
            )

            data = {
                "X_all": train_features,
                "y_all": train_targets,
                "test_data": {
                    "X_test": test_features,
                    "y_test": test_targets,
                    "actual_return": test_df[actual_return_colname].values,
                    "actual_close": test_df[actual_close_colname].values,
                    "timestamp": test_df["timestamp"].values,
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
            eval_targets = eval_targets.rename(
                columns={
                    actual_return_colname: f"{symbol_key}_next_return",
                    max_return_colname: f"{symbol_key}_max_return",
                    min_return_colname: f"{symbol_key}_min_return",
                }
            )

            data = {
                "X_eval": merged_df[feature_columns],
                "y_eval": eval_targets,
                "actual_return": merged_df[actual_return_colname].values,
                "actual_close": merged_df[actual_close_colname].values,
                "timestamp": merged_df["timestamp"].values,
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
            # 回归：直接返回目标收益率
            return next_returns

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
        prediction_type: str = "regression",
        generate_features: bool = True,
        force_recache=False,
    ) -> dict:
        """
        准备用于模型训练的数据

        Args:
        factors_to_use: 要使用的因子列表
        target_symbol: 目标品种
        prediction_type: 预测类型，默认为回归
        generate_features: 是否生成衍生特征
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

        merged_data = self.prepare_merged_data(
            factors_to_use=factors_to_use,
            target_symbol=target_symbol,
            generate_features=generate_features,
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
