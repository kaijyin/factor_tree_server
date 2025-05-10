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
        # start_date: str,
        # end_date: str,
        start_month: str,
        end_month: str,
        frequency: str,
        train_symbols: List[str],
        data_format: str = "parquet",
    ):
        """
        初始化因子数据加载器

        Args:
            start_date: 开始日期 (YYYYMMDD)
            end_date: 结束日期 (YYYYMMDD)
            start_month: 开始月份 (YYYYMM)
            end_month: 结束月份 (YYYYMM)
            frequency: 数据频率
            train_symbols: 品种列表
            data_format: 数据格式
        """
        # self.start_date = start_date
        # self.end_date = end_date
        self.start_month = start_month
        self.end_month = end_month
        self.frequency = frequency
        self.train_symbols = train_symbols
        self.data_format = data_format

        # 生成日期范围
        # self.date_range = (
        #     pd.date_range(start=start_date, end=end_date, freq="D")
        #     .strftime("%Y%m%d")
        #     .tolist()
        # )

        # 加载映射文件
        self.mapping_file = os.path.join(
            config.datadir, config.market_type, "kline", "expression_mapping.json"
        )

        if not os.path.exists(self.mapping_file):
            raise FileNotFoundError(f"映射文件不存在: {self.mapping_file}")

        with open(self.mapping_file, "r", encoding="utf-8") as f:
            self.expression_mapping = json.load(f)

        # 表达式到索引的反向映射
        self.idx_to_expression = {
            idx: expr for expr, idx in self.expression_mapping.items()
        }

        logger.info(f"总共 {len(self.expression_mapping)} 个因子表达式")

    def generate_features(self, factor_df, windows=[30], inplace=False):
        """生成技术指标特征（并行版本）"""
        logger.info("开始生成技术指标特征...")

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

            expression = "ts_mean(@alpha, 30)"
            for window in windows:
                # 移动平均
                # ts_mean(alpha,window)
                features[f"{col}_ma_{window}"] = df[col].rolling(window=window).mean()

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

        # # 定义计算单个因子的特征函数
        # def compute_features(col):
        #     features = {}
        #     # 获取原始因子数据
        #     alpha_series = df[col].values

        #     # 初始化factor_tree
        #     init_args = ft.InitArgs(1)  # 单个因子，stock_count=1

        #     for window in windows:
        #         # 移动平均
        #         # ts_mean(@alpha,window)
        #         ma_tree = ft.FactorTree(init_args)
        #         ma_tree.create_tree(f"ts_mean(@alpha,{window})")
        #         ma_values = []

        #         # 标准差
        #         # ts_std(@alpha,window)
        #         std_tree = ft.FactorTree(init_args)
        #         std_tree.create_tree(f"ts_std(@alpha,{window})")
        #         std_values = []

        #         # Z-Score
        #         # ts_zscore(@alpha,window)
        #         zscore_tree = ft.FactorTree(init_args)
        #         zscore_tree.create_tree(f"ts_zscore(@alpha,{window})")
        #         zscore_values = []

        #         # 动量（变化率）
        #         # subtract(divide(@alpha,ts_delay(@alpha,window)),#1)
        #         mom_tree = ft.FactorTree(init_args)
        #         mom_tree.create_tree(
        #             f"subtract(divide(@alpha,ts_delay(@alpha,{window})),#1)"
        #         )
        #         mom_values = []

        #         # 相对强度
        #         # divide(@alpha,ts_mean(@alpha,window))
        #         rs_tree = ft.FactorTree(init_args)
        #         rs_tree.create_tree(f"divide(@alpha,ts_mean(@alpha,{window}))")
        #         rs_values = []

        #         # 逐行更新factor_tree
        #         for i in range(len(alpha_series)):
        #             # 准备数据字典
        #             data = {
        #                 "alpha": np.array([alpha_series[i]], dtype=np.float64),
        #             }

        #             # 更新各个factor_tree并获取计算结果
        #             ma_values.append(ma_tree.update(data)[0])
        #             std_values.append(std_tree.update(data)[0])
        #             zscore_values.append(zscore_tree.update(data)[0])
        #             mom_values.append(mom_tree.update(data)[0])
        #             rs_values.append(rs_tree.update(data)[0])

        #         # 将结果存入features字典
        #         features[f"{col}_ma_{window}"] = np.array(ma_values)
        #         features[f"{col}_std_{window}"] = np.array(std_values)
        #         features[f"{col}_zscore_{window}"] = np.array(zscore_values)
        #         features[f"{col}_mom_{window}"] = np.array(mom_values)
        #         features[f"{col}_rs_{window}"] = np.array(rs_values)

        #     return features

        # if col == "727_doge_usdt":
        #     print(f"\n===== 第一个因子 {col} 的特征示例 =====")

        #     # 创建临时DataFrame来显示特征数据（修复部分）
        #     temp_df = pd.DataFrame(
        #         {
        #             "timestamp": (
        #                 df.index
        #                 if df.index.name == "timestamp"
        #                 else df["timestamp"]
        #             ),
        #             f"{col}": df[col],  # 原始因子值
        #         }
        #     )

        #     # 添加衍生特征列
        #     for feat_name, feat_values in features.items():
        #         temp_df[feat_name] = feat_values

        #     # 显示前200行数据
        #     temp_df.head(200).to_csv(
        #         f"{config.logdir}/first_factor_features.csv", index=False
        #     )

        # 并行计算所有因子的特征
        new_features = {}
        with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
            futures = []
            for factor in factor_columns:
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
            result_df = result_df.bfill().ffill().fillna(0)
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
        prediction_type="classification",
        classification_threshold=0.01,
        classification_tolerance=0.002,
    ) -> Tuple[pd.DataFrame, List[str]]:
        # 获取因子数据
        factor_df = self.load_factor_data(factors_to_use)

        # 去除label为NaN的行，就最末尾的几行数据
        nan_count_before = len(factor_df)

        # 生成衍生特征
        if generate_features:
            factor_df = self.generate_features(factor_df=factor_df)

        if config.replace_nan_feature:
            # 对因子异常值用0填充，表示因子无效,
            # 编写因子和回测的时候,都应该认为因子偏离0越远越有效,越靠近0效果越差
            # 这样最后填充0值就不会影响模型训练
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

        actual_return_colname = f"{target_symbol.lower().replace("/","_")}_next_return"

        # # 只对收益率列应用dropna
        merged_df = merged_df.dropna(subset=actual_return_colname)

        logger.info(
            f"去除NaN后的数据: {len(merged_df)} 行 (删除了 {nan_count_before - len(merged_df)} 行)"
        )

        return_columns = [col for col in merged_df.columns if "next_return" in col]
        max_return_columns = [col for col in merged_df.columns if "max_return" in col]
        min_return_columns = [col for col in merged_df.columns if "min_return" in col]
        index_columns = [col for col in merged_df.columns if "index" in col]
        close_columns = [col for col in merged_df.columns if col.endswith("_close")]

        merged_df["target_regression"] = merged_df[actual_return_colname]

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

        merged_df["actual_return"] = merged_df[actual_return_colname]

        actual_close_colname = f"{target_symbol.lower().replace('/','_')}_close"
        merged_df["actual_close"] = merged_df[actual_close_colname]

        # 特征列和目标列
        feature_columns = [
            col
            for col in merged_df.columns
            if col
            not in [
                "index",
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
            + index_columns
        ]
        # TODO:转化为循环编码
        #  NOTE:需要时间特征的原因
        # 是的，LGBM分类交易信号模型通常需要时间特征，因为：

        # 捕捉市场周期性模式（日内效应、周效应、月效应等）
        # 识别特定时间段的交易机会
        # 提高模型对时间相关市场行为的适应性
        # 循环编码的必要性与优势

        # 树模型中，直接使用原始时间特征存在严重问题：
        # 断点问题：23:59和00:01在数值上相差很大，但实际时间接近
        # 错误关系学习：模型可能错误地认为小时23比小时0"大很多"
        # 分裂效率低：树模型需要多次分裂才能学到周期性
        # 循环编码的优势：

        # 保持时间特征的连续性
        # 正确表达周期性关系
        # 允许模型识别相似时间模式
        # 提高特征利用效率

        # 为LightGBM模型添加时间特征
        # 小时循环编码 (24小时周期)
        merged_df["hour_sin"] = np.sin(2 * np.pi * merged_df["timestamp"].dt.hour / 24)
        merged_df["hour_cos"] = np.cos(2 * np.pi * merged_df["timestamp"].dt.hour / 24)

        # 分钟循环编码 (60分钟周期)
        merged_df["minute_sin"] = np.sin(
            2 * np.pi * merged_df["timestamp"].dt.minute / 60
        )
        merged_df["minute_cos"] = np.cos(
            2 * np.pi * merged_df["timestamp"].dt.minute / 60
        )

        # 星期几循环编码 (7天周期)
        merged_df["day_of_week_sin"] = np.sin(
            2 * np.pi * merged_df["timestamp"].dt.dayofweek / 7
        )
        merged_df["day_of_week_cos"] = np.cos(
            2 * np.pi * merged_df["timestamp"].dt.dayofweek / 7
        )

        # 月份循环编码 (12个月周期)
        merged_df["month_sin"] = np.sin(
            2 * np.pi * merged_df["timestamp"].dt.month / 12
        )
        merged_df["month_cos"] = np.cos(
            2 * np.pi * merged_df["timestamp"].dt.month / 12
        )

        # 月中的日期循环编码 (约30天周期)
        merged_df["day_of_month_sin"] = np.sin(
            2 * np.pi * merged_df["timestamp"].dt.day / 31
        )
        merged_df["day_of_month_cos"] = np.cos(
            2 * np.pi * merged_df["timestamp"].dt.day / 31
        )

        # 添加可能有用的组合时间特征
        merged_df["is_weekend"] = (merged_df["timestamp"].dt.dayofweek >= 5).astype(int)
        merged_df["is_night"] = (
            (merged_df["timestamp"].dt.hour >= 22)
            | (merged_df["timestamp"].dt.hour <= 5)
        ).astype(int)

        # 更新时间特征列表
        time_features = [
            "hour_sin",
            "hour_cos",
            "minute_sin",
            "minute_cos",
            "day_of_week_sin",
            "day_of_week_cos",
            "day_of_month_sin",
            "day_of_month_cos",
            "month_sin",
            "month_cos",
            "is_weekend",
            "is_night",
        ]

        feature_columns = feature_columns + time_features

        # 划分训练、验证和测试集（按时间顺序）
        merged_df = merged_df.sort_values("timestamp")
        return merged_df, feature_columns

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
            "start": config.train_start_month,
            "end": config.train_start_month,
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

        merged_df, feature_columns = self.prepare_merged_data(
            factors_to_use=factors_to_use,
            target_symbol=target_symbol,
            generate_features=generate_features,
            prediction_type=prediction_type,
            classification_threshold=classification_threshold,
            classification_tolerance=classification_tolerance,
        )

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

        # NOTE:不要标准化，都应该在因子层面标准化，防止不同时期的因子值本身大小差异
        # NOTE:所有因子都应该是衡量相对强度的指标，不应该包含标的本身的价格和当前时期的特定市场信息

        train_features = train_df[feature_columns]
        val_features = val_df[feature_columns]
        test_features = test_df[feature_columns]

        # 准备LGBM数据集
        X_train = train_features
        y_train = train_df["target"].values

        X_val = val_features
        y_val = val_df["target"].values

        X_test = test_features
        y_test = test_df["target"].values

        # 在模型训练前检查并确保排除index
        if "index" in X_train.columns:
            X_train = X_train.drop(columns=["index"])
        if "index" in X_val.columns:
            X_val = X_val.drop(columns=["index"])
        if "index" in X_test.columns:
            X_test = X_test.drop(columns=["index"])

        actual_return_colname = f"{target_symbol.lower().replace("/","_")}_next_return"
        actual_close_colname = f"{target_symbol.lower().replace('/','_')}_close"
        actrual_return_test = test_df[actual_return_colname].values
        actrual_close_test = test_df[actual_close_colname].values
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
        }

        data["prediction_type"] = prediction_type

        # 在数据处理完成后，保存缓存
        with open(cache_file, "wb") as f:
            pickle.dump(
                {
                    "data": data,
                    "created_at": datetime.now().isoformat(),
                },
                f,
                protocol=4,
            )
        logger.info(f"训练数据已缓存: {cache_file}")

        return data

    def prepare_eval_data(
        self,
        factors_to_use: List[str],
        target_symbol: str,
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
            generate_features: 是否生成衍生特征
            force_recache: 是否强制重新计算缓存
            prediction_type: 预测类型，"regression"或"classification"
            classification_threshold: 分类阈值

        Returns:
            准备好的评估数据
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

        merged_df, feature_columns = self.prepare_merged_data(
            factors_to_use=factors_to_use,
            target_symbol=target_symbol,
            generate_features=generate_features,
            prediction_type=prediction_type,
            classification_threshold=classification_threshold,
            classification_tolerance=classification_tolerance,
        )
        # 标准化特征
        X_eval = merged_df[feature_columns]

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
                protocol=4,
            )
        logger.info(f"评估数据已缓存: {cache_file}")

        return data
