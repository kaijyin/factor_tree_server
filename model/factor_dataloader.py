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
from sklearn.preprocessing import StandardScaler
from typing import List, Tuple, Optional
from tqdm import tqdm
from datetime import datetime

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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
        start_date: str,
        end_date: str,
        frequency: str,
        train_symbols: List[str],
        data_format: str = "parquet",
    ):
        """
        初始化因子数据加载器

        Args:
            start_date: 开始日期 (YYYYMMDD)
            end_date: 结束日期 (YYYYMMDD)
            frequency: 数据频率
            train_symbols: 品种列表
            data_format: 数据格式
        """
        self.start_date = start_date
        self.end_date = end_date
        self.frequency = frequency
        self.train_symbols = train_symbols
        self.data_format = data_format

        # 生成日期范围
        self.date_range = (
            pd.date_range(start=start_date, end=end_date, freq="D")
            .strftime("%Y%m%d")
            .tolist()
        )

        # 加载映射文件
        self.mapping_file = os.path.join(
            config.datadir, "future/kline", "expression_mapping.json"
        )

        if not os.path.exists(self.mapping_file):
            raise FileNotFoundError(f"映射文件不存在: {self.mapping_file}")

        with open(self.mapping_file, "r", encoding="utf-8") as f:
            self.expression_mapping = json.load(f)

        # 表达式到索引的反向映射
        self.idx_to_expression = {
            idx: expr for expr, idx in self.expression_mapping.items()
        }

        logger.info(f"加载了 {len(self.expression_mapping)} 个因子表达式")

    def load_factor_data(
        self, factors_to_use: List[str]
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        加载指定因子的所有数据,把因子数据按照timestamp为索引合并成一个数据框,
        [timestamp,factor1_symbol1,factor1_symbol2,factor2_symbol1,...]

        Args:
            factors_to_use: 要加载的因子列表

        Returns:
            合并后的因子数据框和实际使用的因子列表
        """

        # 获取因子索引
        factor_indices = {
            expr: idx
            for expr, idx in self.expression_mapping.items()
            if expr in factors_to_use
        }

        if not factor_indices:
            raise ValueError("没有有效的因子可加载")

        # 存储每个因子每个日期的数据
        all_factor_dfs = []

        # 遍历日期加载数据
        for day in tqdm(self.date_range, desc="加载因子数据"):
            day_dfs = []
            for expr, idx in factor_indices.items():
                # 构建因子文件路径
                factor_path = os.path.join(
                    config.datadir,
                    "future/kline",
                    day,
                    self.frequency,
                    f"factor_{idx}.{self.data_format}",
                )

                # 检查文件是否存在
                if not os.path.exists(factor_path):
                    continue

                # 读取因子数据
                try:
                    # 只读取与train_symbols相关的列
                    symbol_cols = []
                    for symbol in self.train_symbols:
                        symbol_key = symbol.lower().replace("/", "_")
                        symbol_cols.append(symbol_key)

                    # 应该根据train_symbols来挑选对应的标的的特征来训练
                    if self.data_format == "parquet":
                        df = pd.read_parquet(
                            factor_path, columns=["timestamp"] + symbol_cols
                        )
                    else:
                        df = pd.read_csv(
                            factor_path, colnums=["timestamp"] + symbol_cols
                        )

                    # 重置索引，确保时间戳是列
                    if df.index.name == "timestamp":
                        df = df.reset_index()

                    # 重命名列，使其包含因子信息
                    for col in df.columns:
                        if col != "timestamp":
                            df = df.rename(columns={col: f"{idx}_{col}"})

                    # 确保时间戳是datetime类型
                    if "timestamp" in df.columns:
                        df["timestamp"] = pd.to_datetime(df["timestamp"])
                        df["date"] = day  # 添加日期列
                        day_dfs.append(df)

                except Exception as e:
                    logger.warning(f"读取因子文件失败: {factor_path}, 错误: {e}")
                    continue

            # 合并当天的所有因子数据
            if day_dfs:
                # 按时间戳合并所有因子
                day_df = day_dfs[0]
                for i in range(1, len(day_dfs)):
                    day_df = pd.merge(
                        day_df, day_dfs[i], on=["timestamp", "date"], how="outer"
                    )
                all_factor_dfs.append(day_df)

        # 合并所有日期的数据
        if not all_factor_dfs:
            raise ValueError("没有加载到任何因子数据")

        combined_df = pd.concat(all_factor_dfs, ignore_index=True)
        combined_df = combined_df.sort_values(by=["timestamp"]).reset_index()

        # 获取成功加载的因子列表
        loaded_factors = []
        symbol_columns = []
        for col in combined_df.columns:
            if col != "timestamp" and col != "date":
                col_parts = col.split("_")
                if len(col_parts) > 1:
                    col_idx = col_parts[0]
                    # 检查是否是数字(因子ID)
                    if col_idx.isdigit():
                        # 如果有映射，找到对应的表达式
                        expr = self.idx_to_expression.get(col_idx)
                        if expr and expr in factors_to_use:
                            if expr not in loaded_factors:
                                loaded_factors.append(expr)
                            symbol_columns.append(col)

        logger.info(
            f"成功加载 {len(loaded_factors)}/{len(factors_to_use)} 个因子, {len(combined_df)} 行数据"
        )

        return combined_df, loaded_factors, symbol_columns

    def load_target_returns(self, ret_frequency: str) -> pd.DataFrame:
        """
        加载目标收益率数据，正确处理跨天K线

        Args:
            ret_frequency: 收益率频率，如"30m"

        Returns:
            收益率数据框
        """
        # 计算收益率的时间步长
        ret_step = int(
            pd.Timedelta(ret_frequency).total_seconds()
            / pd.Timedelta(self.frequency).total_seconds()
        )

        # 存储所有K线数据，以便按时间排序处理
        all_klines = []

        for symbol in tqdm(self.train_symbols, desc="加载收益率数据"):
            for day in self.date_range:
                try:
                    # 构建K线文件路径
                    kline_path = os.path.join(
                        config.datadir,
                        "future/kline",
                        day,
                        self.frequency,
                        f"{symbol.lower().replace('/', '_')}.parquet",
                    )

                    if not os.path.exists(kline_path):
                        continue

                    # 读取K线数据
                    df = pd.read_parquet(kline_path)

                    # 保留原始索引中的时间戳信息
                    if df.index.name == "timestamp":
                        df = df.reset_index()

                    # 确保时间戳是datetime类型，但保留其原始日期时间信息
                    if "timestamp" in df.columns:
                        if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
                            df["timestamp"] = pd.to_datetime(df["timestamp"])

                        # 添加来源日期信息，用于调试和验证
                        df["source_date"] = day
                        df["symbol"] = symbol

                        # 只保留需要的列
                        all_klines.append(
                            df[["timestamp", "source_date", "symbol", "close"]]
                        )

                except Exception as e:
                    logger.warning(f"读取{symbol} {day}的K线数据失败: {e}")

        if not all_klines:
            raise ValueError("没有加载到任何K线数据")

        # 合并所有K线数据
        combined_df = pd.concat(all_klines, ignore_index=True)

        # 按时间戳和品种排序，确保时间序列正确
        combined_df = combined_df.sort_values(["timestamp", "symbol"]).reset_index(
            drop=True
        )

        # 计算每个品种的未来收益率
        returns_df = pd.DataFrame()
        returns_df["timestamp"] = combined_df["timestamp"].unique()
        returns_df = returns_df.sort_values("timestamp").reset_index()

        # 为每个品种单独计算收益率
        for symbol in self.train_symbols:
            symbol_data = combined_df[combined_df["symbol"] == symbol].copy()
            symbol_data["next_return"] = (
                symbol_data["close"].pct_change(ret_step).shift(-ret_step)
            )

            # 使用正确排序的时间戳作为基准进行合并
            symbol_returns = symbol_data[["timestamp", "next_return"]].rename(
                columns={"next_return": f"{symbol}_next_return"}
            )
            returns_df = pd.merge(
                returns_df, symbol_returns, on="timestamp", how="left"
            )

        # 添加日期列（基于时间戳），便于后续处理
        returns_df["date"] = returns_df["timestamp"].dt.strftime("%Y%m%d")

        logger.info(
            f"成功加载 {len(self.train_symbols)} 个品种的收益率数据, {len(returns_df)} 行"
        )

        return returns_df

    def generate_features(
        self, factor_df: pd.DataFrame, windows: List[int] = [5, 10, 20]
    ) -> pd.DataFrame:
        """
        基于原始因子生成额外特征

        Args:
            factor_df: 因子数据框
            windows: 移动窗口大小列表

        Returns:
            增强后的特征数据框
        """
        logger.info("开始生成衍生特征...")

        # 复制原始数据框以避免修改原始数据
        df = factor_df.copy()
        factor_columns = [col for col in df.columns if col not in ["timestamp", "date"]]

        # 按symbol分组生成特征
        for symbol in tqdm(self.train_symbols, desc="生成衍生特征"):
            symbol_cols = [
                col for col in factor_columns if symbol.lower().replace("/", "_") in col
            ]

            if not symbol_cols:
                continue

            # 为每个因子生成移动平均、标准差、变化率等特征
            for col in symbol_cols:
                for window in windows:
                    # 移动平均
                    df[f"{col}_ma_{window}"] = (
                        df[col].rolling(window=window, min_periods=1).mean()
                    )

                    # 移动标准差
                    df[f"{col}_std_{window}"] = (
                        df[col].rolling(window=window, min_periods=1).std()
                    )

                    # Z-Score
                    df[f"{col}_zscore_{window}"] = (
                        df[col] - df[f"{col}_ma_{window}"]
                    ) / df[f"{col}_std_{window}"].replace(0, 1)

                    # 动量（变化率）
                    df[f"{col}_mom_{window}"] = df[col] / df[col].shift(window) - 1

                    # 相对强度
                    df[f"{col}_rs_{window}"] = df[col] / df[f"{col}_ma_{window}"]

        # 填充NaN值
        df = df.fillna(method="bfill").fillna(method="ffill").fillna(0)

        # 移除无穷大值
        df = df.replace([np.inf, -np.inf], 0)

        logger.info(
            f"特征生成完成，从 {len(factor_columns)} 个原始特征生成 {len(df.columns) - len(factor_df.columns)} 个衍生特征"
        )

        return df

    def prepare_model_data(
        self,
        factors_to_use: List[str],
        target_symbol: str,
        generate_features: bool = False,
        force_recache=False,
        prediction_type="regression",
        classification_threshold=0.001,
    ) -> Tuple[dict, List[str]]:
        """
        准备用于模型训练的数据

        Args:
            factors_to_use: 要使用的因子列表
            target_symbol: 目标品种
            generate_features: 是否生成衍生特征

        Returns:
            准备好的数据和实际使用的因子列表
        """

        # 创建缓存目录
        cache_dir = os.path.join(config.cachedir, ".model_data")
        os.makedirs(cache_dir, exist_ok=True)

        # 生成缓存文件名(基于关键参数)
        cache_params = {
            "target": target_symbol,
            "gen_features": generate_features,
            "start": config.train_start_date,
            "end": config.train_end_date,
            "ret_freq": config.ret_frequency,
            "prediction_type": prediction_type,
            "threshold": classification_threshold,
            "train_symbols": self.train_symbols,
            "freq": self.frequency,
            "factors": "_".join(factors_to_use),
        }
        param_str = "_".join(f"{k}={v}" for k, v in cache_params.items())
        cache_key = hashlib.md5(param_str.encode()).hexdigest()
        cache_file = os.path.join(cache_dir, f"training_data_{cache_key}.pkl")

        # 检查缓存是否存在
        if (not force_recache) and os.path.exists(cache_file):
            logger.info(f"从缓存加载训练数据: {cache_file}")
            try:
                with open(cache_file, "rb") as f:
                    cached_result = pickle.load(f)
                    return cached_result["data"], cached_result["used_factors"]
            except Exception as e:
                logger.warning(f"加载缓存失败: {e}，将重新处理数据")
        # 如果没有缓存或缓存加载失败，执行原始数据处理流程
        logger.info("处理数据并创建新缓存...")

        # 获取因子数据
        factor_df, loaded_factors, factor_columns = self.load_factor_data(
            factors_to_use
        )

        # 对因子异常值用0填充，表示因子无效,
        # 编写因子和回测的时候,都应该认为因子偏离0越远越有效,越靠近0效果越差
        # 这样最后填充0值就不会影响模型训练
        factor_df = factor_df.replace([np.inf, -np.inf], 0)  # 处理无穷值
        factor_df = factor_df.fillna(0)  # 填充NaN值为0

        # 获取收益率数据
        returns_df = self.load_target_returns(config.ret_frequency)

        # 合并因子和收益率数据
        merged_df = pd.merge(
            factor_df, returns_df, on=["timestamp", "date"], how="inner"
        )
        logger.info(f"合并后的数据: {len(merged_df)} 行")

        # 去除包含NaN的行,
        # 即收益率为NaN的行，就最开始的几行数据
        nan_count_before = len(merged_df)
        merged_df = merged_df.dropna()
        logger.info(
            f"去除NaN后的数据: {len(merged_df)} 行 (删除了 {nan_count_before - len(merged_df)} 行)"
        )

        # 生成衍生特征（如果需要）
        if generate_features:
            merged_df = self.generate_features(merged_df)

        return_columns = [
            col for col in merged_df.columns if col.endswith("_next_return")
        ]

        acutual_return_colname = f"{target_symbol}_next_return"

        merged_df["target_regression"] = merged_df[acutual_return_colname]

        # load_data时不管你用什么模型，我只定义目标变量

        # 添加分类目标变量,通过对收益率筛选
        merged_df["target_classification"] = 0
        merged_df.loc[
            merged_df[acutual_return_colname] > classification_threshold,
            "target_classification",
        ] = 1
        merged_df.loc[
            merged_df[acutual_return_colname] < -classification_threshold,
            "target_classification",
        ] = -1

        # 根据预测类型选择目标变量
        merged_df["target"] = merged_df[f"target_{prediction_type}"]

        merged_df["actual_return"] = merged_df[acutual_return_colname]

        # 特征列和目标列
        feature_columns = [
            col
            for col in merged_df.columns
            if col
            not in [
                "timestamp",
                "date",
                "target",
                "actual_return",
                "target_regression",
                "target_classification",
            ]
            + return_columns
        ]

        # 为LightGBM模型添加时间特征
        merged_df["hour"] = merged_df["timestamp"].dt.hour
        merged_df["minute"] = merged_df["timestamp"].dt.minute
        merged_df["day_of_week"] = merged_df["timestamp"].dt.dayofweek
        merged_df["day_of_month"] = merged_df["timestamp"].dt.day
        merged_df["week_of_year"] = merged_df["timestamp"].dt.isocalendar().week
        merged_df["month"] = merged_df["timestamp"].dt.month

        # 添加时间特征后，更新特征列
        time_features = [
            "hour",
            "minute",
            "day_of_week",
            "day_of_month",
            "week_of_year",
            "month",
        ]
        feature_columns = feature_columns + time_features

        # 划分训练、验证和测试集（按时间顺序）
        merged_df = merged_df.sort_values("timestamp")

        # 使用最后15%的数据作为测试集
        train_val_size = int(len(merged_df) * 0.85)
        train_size = int(train_val_size * 0.8)

        # 划分数据集
        train_df = merged_df.iloc[:train_size]
        val_df = merged_df.iloc[train_size:train_val_size]
        test_df = merged_df.iloc[train_val_size:]

        logger.info(
            f"训练集: {len(train_df)} 行, 验证集: {len(val_df)} 行, 测试集: {len(test_df)} 行"
        )

        # TODO:模型训练应该用所有数据标准化吗?会不会有未来数据泄露?
        # 这里是用训练数据得到一个标准化器，然后用这个标准化器来转换验证集和测试集
        # 后续预测的时候也要用这个标准化器来转换

        # train_features = train_df[feature_columns]
        # val_features = val_df[feature_columns]
        # test_features = test_df[feature_columns]
        # 标准化特征（使用训练集的均值和标准差）
        scaler = StandardScaler()
        train_features = scaler.fit_transform(train_df[feature_columns])
        val_features = scaler.transform(val_df[feature_columns])
        test_features = scaler.transform(test_df[feature_columns])

        # 准备LGBM数据集
        X_train = train_features
        y_train = train_df["target"].values

        X_val = val_features
        y_val = val_df["target"].values

        X_test = test_features
        y_test = test_df["target"].values
        actrual_return_test = test_df[acutual_return_colname].values

        # 保存数据
        data = {
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val,
            "X_test": X_test,
            "y_test": y_test,
            # 注意这里只保存测试集的实际收益率
            "actual_return": actrual_return_test,
            "feature_names": feature_columns,
            "train_df": train_df,
            "val_df": val_df,
            "test_df": test_df,
            "scaler": scaler,
        }

        # 在返回的数据字典中也保存分类和回归标签
        data["y_train_regression"] = train_df["target_regression"].values
        data["y_val_regression"] = val_df["target_regression"].values
        data["y_test_regression"] = test_df["target_regression"].values

        data["y_train_classification"] = train_df["target_classification"].values
        data["y_val_classification"] = val_df["target_classification"].values
        data["y_test_classification"] = test_df["target_classification"].values

        data["prediction_type"] = prediction_type

        # 在数据处理完成后，保存缓存
        with open(cache_file, "wb") as f:
            pickle.dump(
                {
                    "data": data,
                    "used_factors": loaded_factors,
                    "created_at": datetime.now().isoformat(),
                },
                f,
            )
        logger.info(f"训练数据已缓存: {cache_file}")

        return data, loaded_factors
