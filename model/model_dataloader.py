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

    def generate_features(
        self, factor_df: pd.DataFrame, windows: List[int] = [5, 15, 30]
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

    def load_factor_data(self, factors_to_use: List[str]) -> pd.DataFrame:
        """
        加载指定因子的所有数据,把因子数据按照timestamp为索引合并成一个数据框,
        [timestamp,factor1_symbol1,factor1_symbol2,factor2_symbol1,...]

        Args:
            factors_to_use: 要加载的因子列表

        Returns:
            合并后的因子数据框
        """

        # 导入因子加载器
        from load_data.factor_loader import get_factor_data

        # 调用独立的因子加载函数
        return get_factor_data(
            factors_to_use=factors_to_use,
            symbols=self.train_symbols,
            start_date=self.start_date,
            end_date=self.end_date,
            frequency=self.frequency,
            data_format=self.data_format,
        )

    def load_target_returns(self, ret_frequency: str) -> pd.DataFrame:
        """
        加载目标收益率数据，正确处理跨天K线

        Args:
            ret_frequency: 收益率频率，如"30m"

        Returns:
            收益率数据框
        """
        # 计算收益率的时间步长
        from load_data.kline_loader import get_target_price

        price_df = get_target_price(
            symbols=self.train_symbols,
            start_date=self.start_date,
            end_date=self.end_date,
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

    def prepare_model_data(
        self,
        factors_to_use: List[str],
        target_symbol: str,
        generate_features: bool = False,
        force_recache=False,
        prediction_type="regression",
        classification_threshold=0.01,
        classification_tolerance=0.002,
    ) -> dict:
        """
        准备用于模型训练的数据

        Args:
            factors_to_use: 要使用的因子列表
            target_symbol: 目标品种
            generate_features: 是否生成衍生特征

        Returns:
            准备好的数据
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
            "torlerance": classification_tolerance,
            "train_symbols": self.train_symbols,
            "freq": self.frequency,
            "min_return": config.min_return,
            "max_loss": config.max_loss,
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
                    return cached_result["data"]
            except Exception as e:
                logger.warning(f"加载缓存失败: {e}，将重新处理数据")
        # 如果没有缓存或缓存加载失败，执行原始数据处理流程
        logger.info("处理数据并创建新缓存...")

        # 获取因子数据
        factor_df = self.load_factor_data(factors_to_use)

        # 对因子异常值用0填充，表示因子无效,
        # 编写因子和回测的时候,都应该认为因子偏离0越远越有效,越靠近0效果越差
        # 这样最后填充0值就不会影响模型训练
        factor_df = factor_df.replace([np.inf, -np.inf], 0)  # 处理无穷值
        factor_df = factor_df.fillna(0)  # 填充NaN值为0

        # 获取收益率数据
        returns_df = self.load_target_returns(config.ret_frequency)

        # 合并因子和收益率数据
        merged_df = pd.merge(factor_df, returns_df, on=["timestamp"], how="inner")
        logger.info(f"合并后的数据: {len(merged_df)} 行")

        # 去除包含NaN的行,
        # 即收益率为NaN的行，就最末尾的几行数据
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
        max_return_columns = [
            col for col in merged_df.columns if col.endswith("_max_return")
        ]
        min_return_columns = [
            col for col in merged_df.columns if col.endswith("_min_return")
        ]

        close_columns = [col for col in merged_df.columns if col.endswith("_close")]
        max_columns = [col for col in merged_df.columns if col.endswith("_max_return")]
        min_columns = [col for col in merged_df.columns if col.endswith("_min_return")]

        acutual_return_colname = f"{target_symbol.lower().replace("/","_")}_next_return"

        merged_df["target_regression"] = merged_df[acutual_return_colname]

        # load_data时不管你用什么模型，我只定义目标变量

        # 添加分类目标变量,通过对收益率筛选
        merged_df["target_classification"] = 0
        # 获取最大和最小收益率列名
        symbol_key = target_symbol.lower().replace("/", "_")
        max_return_colname = f"{symbol_key}_max_return"
        min_return_colname = f"{symbol_key}_min_return"
        # 1. 做多信号: 最大收益超过阈值且反向损失在容忍范围内
        merged_df.loc[
            (merged_df[max_return_colname] > classification_threshold)  # 上涨空间足够大
            & (
                merged_df[min_return_colname] >= -classification_tolerance
            ),  # 下跌风险可控
            "target_classification",
        ] = 1

        # 2. 做空信号: 最大下跌超过阈值且反向收益在容忍范围内
        merged_df.loc[
            (
                merged_df[min_return_colname] < -classification_threshold
            )  # 下跌空间足够大
            & (
                merged_df[max_return_colname] <= classification_tolerance
            ),  # 上涨风险可控
            "target_classification",
        ] = -1

        # 根据预测类型选择目标变量
        merged_df["target"] = merged_df[f"target_{prediction_type}"]

        merged_df["actual_return"] = merged_df[acutual_return_colname]

        acutual_close_colname = f"{target_symbol.lower().replace('/','_')}_close"
        merged_df["actual_close"] = merged_df[acutual_close_colname]

        # 特征列和目标列
        feature_columns = [
            col
            for col in merged_df.columns
            if col
            not in [
                "timestamp",
                "target",
                "actual_return",
                "actual_close",
                "target_regression",
                "target_classification",
            ]
            + return_columns
            + close_columns
            + max_return_columns
            + min_return_columns
        ]
        # TODO:转化为循环编码
        # df["hour_sin"] = np.sin(2 * np.pi * df["timestamp"].dt.hour / 24)
        # df["hour_cos"] = np.cos(2 * np.pi * df["timestamp"].dt.hour / 24)
        # df["day_sin"] = np.sin(2 * np.pi * df["timestamp"].dt.dayofweek / 7)
        # df["day_cos"] = np.cos(2 * np.pi * df["timestamp"].dt.dayofweek / 7)

        # 为LightGBM模型添加时间特征
        # merged_df["hour"] = merged_df["timestamp"].dt.hour
        # merged_df["minute"] = merged_df["timestamp"].dt.minute
        # merged_df["day_of_week"] = merged_df["timestamp"].dt.dayofweek
        # merged_df["day_of_month"] = merged_df["timestamp"].dt.day
        # merged_df["week_of_year"] = merged_df["timestamp"].dt.isocalendar().week
        # merged_df["month"] = merged_df["timestamp"].dt.month

        # # 添加时间特征后，更新特征列
        # time_features = [
        #     "hour",
        #     "minute",
        #     "day_of_week",
        #     "day_of_month",
        #     "week_of_year",
        #     "month",
        # ]
        # feature_columns = feature_columns + time_features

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

        # train_features = train_df[feature_columns]
        # val_features = val_df[feature_columns]
        # test_features = test_df[feature_columns]
        # 标准化特征（使用训练集的均值和标准差）
        # 不同数据集单独标准化，防止数据泄露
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
        actrual_close_test = test_df[acutual_close_colname].values
        timestamp = test_df["timestamp"].values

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
            "actual_close": actrual_close_test,
            "timestamp": timestamp,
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
                    "created_at": datetime.now().isoformat(),
                },
                f,
            )
        logger.info(f"训练数据已缓存: {cache_file}")

        return data

    def prepare_eval_data(
        self,
        factors_to_use: List[str],
        target_symbol: str,
        scaler: StandardScaler,
        generate_features: bool = False,
        prediction_type="regression",
        force_recache=False,
        classification_threshold=0.01,
        classification_tolerance=0.002,
    ) -> dict:
        """
        准备用于模型评估的数据（不划分训练集和测试集）

        Args:
            factors_to_use: 要使用的因子列表
            target_symbol: 目标品种
            scaler: 用于标准化特征的标准化器
            generate_features: 是否生成衍生特征
            force_recache: 是否强制重新计算缓存
            prediction_type: 预测类型，"regression"或"classification"
            classification_threshold: 分类阈值

        Returns:
            准备好的评估数据
        """
        if scaler is None:
            raise ValueError("请提供一个标准化器实例")
        # 创建缓存目录
        cache_dir = os.path.join(config.cachedir, ".model_data")
        os.makedirs(cache_dir, exist_ok=True)

        # 生成缓存文件名(基于关键参数)
        cache_params = {
            "target": target_symbol,
            "gen_features": generate_features,
            "start": self.start_date,
            "end": self.end_date,
            "ret_freq": config.ret_frequency,
            "prediction_type": prediction_type,
            "threshold": classification_threshold,
            "train_symbols": "_".join(self.train_symbols),
            "freq": self.frequency,
            "factors": hashlib.md5(
                "_".join(sorted(factors_to_use or [])).encode()
            ).hexdigest()[:8],
        }
        param_str = "_".join(f"{k}={v}" for k, v in cache_params.items())
        cache_key = hashlib.md5(param_str.encode()).hexdigest()
        cache_file = os.path.join(cache_dir, f"eval_data_{cache_key}.pkl")

        # 检查缓存是否存在
        if (not force_recache) and os.path.exists(cache_file):
            logger.info(f"从缓存加载评估数据: {cache_file}")
            try:
                with open(cache_file, "rb") as f:
                    cached_result = pickle.load(f)
                    return cached_result["data"]
            except Exception as e:
                logger.warning(f"加载缓存失败: {e}，将重新处理数据")

        # 如果没有缓存或缓存加载失败，执行原始数据处理流程
        logger.info("处理评估数据并创建新缓存...")

        # 获取因子数据
        factor_df = self.load_factor_data(factors_to_use)

        # 对因子异常值用0填充，表示因子无效,
        # 编写因子和回测的时候,都应该认为因子偏离0越远越有效,越靠近0效果越差
        # 这样最后填充0值就不会影响模型训练
        factor_df = factor_df.replace([np.inf, -np.inf], 0)  # 处理无穷值
        factor_df = factor_df.fillna(0)  # 填充NaN值为0

        # 获取收益率数据
        returns_df = self.load_target_returns(config.ret_frequency)

        # 合并因子和收益率数据
        merged_df = pd.merge(factor_df, returns_df, on=["timestamp"], how="inner")
        logger.info(f"合并后的数据: {len(merged_df)} 行")

        # 去除包含NaN的行,
        # 即收益率为NaN的行，就最末尾的几行数据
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
        max_return_columns = [
            col for col in merged_df.columns if col.endswith("_max_return")
        ]
        min_return_columns = [
            col for col in merged_df.columns if col.endswith("_min_return")
        ]

        close_columns = [col for col in merged_df.columns if col.endswith("_close")]

        acutual_return_colname = f"{target_symbol.lower().replace("/","_")}_next_return"

        merged_df["target_regression"] = merged_df[acutual_return_colname]

        # load_data时不管你用什么模型，我只定义目标变量

        # 添加分类目标变量,通过对收益率筛选
        merged_df["target_classification"] = 0
        # 获取最大和最小收益率列名
        symbol_key = target_symbol.lower().replace("/", "_")
        max_return_colname = f"{symbol_key}_max_return"
        min_return_colname = f"{symbol_key}_min_return"
        # 1. 做多信号: 最大收益超过阈值且反向损失在容忍范围内
        merged_df.loc[
            (merged_df[max_return_colname] > classification_threshold)  # 上涨空间足够大
            & (
                merged_df[min_return_colname] >= -classification_tolerance
            ),  # 下跌风险可控
            "target_classification",
        ] = 1

        # 2. 做空信号: 最大下跌超过阈值且反向收益在容忍范围内
        merged_df.loc[
            (
                merged_df[min_return_colname] < -classification_threshold
            )  # 下跌空间足够大
            & (
                merged_df[max_return_colname] <= classification_tolerance
            ),  # 上涨风险可控
            "target_classification",
        ] = -1

        # 根据预测类型选择目标变量
        merged_df["target"] = merged_df[f"target_{prediction_type}"]

        merged_df["actual_return"] = merged_df[acutual_return_colname]

        acutual_close_colname = f"{target_symbol.lower().replace('/','_')}_close"
        merged_df["actual_close"] = merged_df[acutual_close_colname]

        # 特征列和目标列
        feature_columns = [
            col
            for col in merged_df.columns
            if col
            not in [
                "timestamp",
                "target",
                "actual_return",
                "actual_close",
                "target_regression",
                "target_classification",
            ]
            + return_columns
            + close_columns
            + max_return_columns
            + min_return_columns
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

        # 标准化特征
        X_eval = scaler.transform(merged_df[feature_columns])

        y_eval = merged_df["target"].values

        # 准备返回数据
        data = {
            "X_eval": X_eval,
            "y_eval": y_eval,
            "actual_return": merged_df["actual_return"].values,
            "actual_close": merged_df["actual_close"].values,
            "timestamp": merged_df["timestamp"].values,
        }

        # 在数据处理完成后，保存缓存
        with open(cache_file, "wb") as f:
            pickle.dump(
                {
                    "data": data,
                    "created_at": datetime.now().isoformat(),
                },
                f,
            )
        logger.info(f"评估数据已缓存: {cache_file}")

        return data
