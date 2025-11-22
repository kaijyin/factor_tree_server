"""
LightGBM 截面因子预测模型

与MLP模型的关键区别：
1. 使用LightGBM梯度提升树替代深度神经网络
2. 不需要GPU，CPU训练即可
3. 具有更好的特征重要性解释能力
4. 对数据分布和缺失值更鲁棒

核心思想：
- 对每个标的独立地用LightGBM处理其因子
- 不考虑标的间的关系
- 通过树模型捕获因子间的非线性交互

数据流：
输入: (batch, n_factors, n_vars) = (T, 10, 50)
     ↓ reshape
     (T*50, 10) - 每个样本是一个标的在某个时间点的因子
     ↓ LightGBM
输出: (T*50,) ↓ reshape
     (T, 50) - 每个时间点每个标的的预测收益率
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
import lightgbm as lgb
import json
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from model.util.model_dataloader_upgrade import prepare_cs_model_data
from util.evaluate import CrossSectionEvaluator
from util.helper import get_symbols_listed_before_month_from_file

logger = logging.getLogger(__name__)


# ==================== LightGBM 模型训练函数 ====================


def train_lgbm_model(
    train_factors: np.ndarray,
    train_returns: np.ndarray,
    val_factors: np.ndarray,
    val_returns: np.ndarray,
    lgbm_params: dict = None,
    n_estimators: int = 100,
    early_stopping_rounds: int = 10,
    verbose: int = 50,
) -> lgb.Booster:
    """
    训练 LightGBM 模型

    Args:
        train_factors: 训练集因子数据，shape (T_train, n_factors, n_vars)
        train_returns: 训练集收益率，shape (T_train, n_vars)
        val_factors: 验证集因子数据，shape (T_val, n_factors, n_vars)
        val_returns: 验证集收益率，shape (T_val, n_vars)
        lgbm_params: LightGBM 参数字典
        n_estimators: 最大迭代次数
        early_stopping_rounds: 早停轮数
        verbose: 打印间隔

    Returns:
        trained_model: 训练好的 LightGBM 模型
    """
    # 数据重塑：(T, F, N) -> (T*N, F)
    T_train, n_factors, n_vars = train_factors.shape
    T_val = val_factors.shape[0]

    # 重塑训练数据
    # (T, F, N) -> (T, N, F) -> (T*N, F)
    X_train = train_factors.transpose(0, 2, 1).reshape(-1, n_factors)
    y_train = train_returns.reshape(-1)

    # 重塑验证数据
    X_val = val_factors.transpose(0, 2, 1).reshape(-1, n_factors)
    y_val = val_returns.reshape(-1)

    logger.info(f"训练数据形状: X_train={X_train.shape}, y_train={y_train.shape}")
    logger.info(f"验证数据形状: X_val={X_val.shape}, y_val={y_val.shape}")

    # 默认参数
    if lgbm_params is None:
        lgbm_params = {
            "objective": "regression",
            "metric": "l2",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
            "min_child_samples": 20,
            "reg_alpha": 0.1,
            "reg_lambda": 0.1,
        }

    # 创建数据集
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    # 训练模型
    logger.info("开始训练 LightGBM 模型...")
    callbacks = [lgb.log_evaluation(period=verbose)]
    if early_stopping_rounds:
        callbacks.append(lgb.early_stopping(stopping_rounds=early_stopping_rounds))

    model = lgb.train(
        lgbm_params,
        train_data,
        num_boost_round=n_estimators,
        valid_sets=[train_data, val_data],
        valid_names=["train", "valid"],
        callbacks=callbacks,
    )

    logger.info(f"最佳迭代次数: {model.best_iteration}")
    logger.info(f"最佳验证分数: {model.best_score}")

    return model


# ==================== 预测函数 ====================


def predict_returns(
    model: lgb.Booster,
    factor_data: np.ndarray,
) -> np.ndarray:
    """
    使用训练好的模型预测收益率

    Args:
        model: 训练好的 LightGBM 模型
        factor_data: 因子数据，shape (T, n_factors, n_vars)

    Returns:
        predictions: 预测的收益率，shape (T, n_vars)
    """
    T, n_factors, n_vars = factor_data.shape

    # 重塑数据：(T, F, N) -> (T*N, F)
    X = factor_data.transpose(0, 2, 1).reshape(-1, n_factors)

    # 预测
    predictions_flat = model.predict(X, num_iteration=model.best_iteration)

    # 重塑回 (T, N)
    predictions = predictions_flat.reshape(T, n_vars)

    return predictions


# ==================== 实验运行函数 ====================


def run_lgbm_experiment(
    symbols: list,
    factors: list,
    start_month: str,
    end_month: str,
    frequency: str = "30m",
    ret_frequency: str = "1d",
    lgbm_params: dict = None,
    n_estimators: int = 100,
    early_stopping_rounds: int = 10,
    verbose: int = 50,
    output_dir: str = None,
    parallel: bool = True,
    force_recache: bool = False,
    seg_num: int = 10,
    fee_rate: float = 0.0,
    train_size: float = 0.5,
    val_size: float = 0.1,
    seed: int = 42,
) -> dict:
    """
    运行完整的 LightGBM 实验

    接口与 MLP 完全一致，方便对比

    Args:
        symbols: 标的列表
        factors: 因子表达式列表
        start_month: 开始月份
        end_month: 结束月份
        frequency: 数据频率
        ret_frequency: 收益频率
        lgbm_params: LightGBM 参数字典
        n_estimators: 最大迭代次数
        early_stopping_rounds: 早停轮数
        verbose: 打印间隔
        output_dir: 输出目录
        parallel: 是否并行加载数据
        force_recache: 是否强制重新加载数据
        seg_num: 分组数量
        fee_rate: 手续费率
        train_size: 训练集比例
        val_size: 验证集比例
        seed: 随机种子，用于保证实验的可复现性（默认42）

    Returns:
        实验结果字典
    """
    # ==================== 设置随机种子，保证可复现性 ====================
    import random

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    logger.info(f"随机种子已设置为: {seed}")
    # ================================================================

    if output_dir is None:
        output_dir = os.path.join(config.outputdir, "lgbm_cs")
    os.makedirs(output_dir, exist_ok=True)

    logger.info("开始 LightGBM 截面因子预测实验")
    logger.info(f"标的数量: {len(symbols)}")
    logger.info(f"因子数量: {len(factors)}")
    logger.info(f"时间范围: {start_month} - {end_month}")
    logger.info(f"LightGBM 参数: {lgbm_params}")

    # 1. 加载数据
    logger.info("加载数据...")
    data = prepare_cs_model_data(
        symbols=symbols,
        factors=factors,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        parallel=parallel,
        force_recache=force_recache,
    )
    factor_idx_dict = {factor: i for i, factor in enumerate(factors)}
    symbol_idx_dict = {symbol: i for i, symbol in enumerate(symbols)}

    factor_data = data["factor_data"]  # (T, F, N)
    close_df = data["close_df"]  # (T, N)
    timestamps = data["timestamps"]

    logger.info(f"数据形状: factor_data={factor_data.shape}, close_df={close_df.shape}")

    # 2. 计算收益率
    logger.info("计算收益率...")
    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(frequency).total_seconds()
    )

    # factor_data = np.roll(factor_data, shift=-1, axis=0)

    returns_df = close_df.shift(-ret_step) / close_df - 1
    returns_array = returns_df.values

    returns_array = np.nan_to_num(returns_array, nan=0)
    factor_data = np.nan_to_num(factor_data, nan=0)

    # ========== 随机因子实验：用于检查过拟合 ==========
    # 取消注释下面一行，测试随机因子的表现
    # np.random.shuffle(factor_data)

    # 更强的随机性测试：完全打乱因子和收益率的对应关系
    # np.random.shuffle(returns_array)  # 打乱收益率顺序
    # =================================================

    # nan设置为0
    logger.info("对收益率进行截面标准化...")
    # returns_mean = np.nanmean(returns_array, axis=1, keepdims=True)
    # returns_std = np.nanstd(returns_array, axis=1, keepdims=True)
    # returns_std = np.where(returns_std < 1e-8, 1.0, returns_std)
    # returns_normalized = (returns_array - returns_mean) / returns_std

    # 返回每只股票在该截面的rank, 范围0-1, 忽略nan
    # 1.IC提升了很多，比rankic还高。
    # 2.lgbm的收益并没有明显变化，但是mlp收益明显提升不少.
    def rank_normalize(x, axis=1):
        # x为2d: (time, stock)
        ranks = np.argsort(np.argsort(x, axis=axis), axis=axis)  # 最小的rank为0
        nan_mask = np.isnan(x)
        n_valid = np.sum(~nan_mask, axis=axis, keepdims=True)
        normed_ranks = ranks / (n_valid - 1 + 1e-8)  # 0~1之间
        normed_ranks[nan_mask] = 0  # nan的地方补0
        return normed_ranks

    returns_normalized = rank_normalize(returns_array)

    # 3. 截面标准化因子
    logger.info("对因子进行截面标准化...")
    # factor_mean = np.nanmean(factor_data, axis=2, keepdims=True)
    # factor_std = np.nanstd(factor_data, axis=2, keepdims=True)
    # factor_std = np.where(factor_std < 1e-8, 1.0, factor_std)
    # factor_normalized = (factor_data - factor_mean) / factor_std
    # factor_normalized = np.nan_to_num(factor_normalized, nan=0)

    # 对因子做截面rank标准化
    def rank_normalize_factors(factors, axis=2):
        # factors为3d: (time, stock, factor)
        ranks = np.argsort(np.argsort(factors, axis=axis), axis=axis)
        nan_mask = np.isnan(factors)
        n_valid = np.sum(~nan_mask, axis=axis, keepdims=True)
        normed_ranks = ranks / (n_valid - 1 + 1e-8)
        normed_ranks[nan_mask] = 0
        return normed_ranks

    factor_normalized = rank_normalize_factors(factor_data)

    # 4. 数据拆分
    T = len(factor_normalized)
    train_end = int(T * train_size)
    val_end = int(T * (train_size + val_size))

    train_factors = factor_normalized[:train_end]
    train_returns = returns_normalized[:train_end]

    val_factors = factor_normalized[train_end:val_end]
    val_returns = returns_normalized[train_end:val_end]

    test_factors = factor_normalized[val_end:]
    test_returns = returns_normalized[val_end:]
    test_returns_raw = returns_array[val_end:]  # 保存原始收益率用于计算实际收益
    test_timestamps = timestamps[val_end:]

    logger.info(
        f"数据拆分: 训练集={train_factors.shape[0]},时间范围={timestamps[0]} - {timestamps[train_end]}, "
        f"验证集={val_factors.shape[0]},时间范围={timestamps[train_end]} - {timestamps[val_end]}, "
        f"测试集={test_factors.shape[0]},时间范围={timestamps[val_end]} - {timestamps[-1]}"
    )

    # 5. 训练模型
    logger.info("开始训练...")
    model = train_lgbm_model(
        train_factors=train_factors,
        train_returns=train_returns,
        val_factors=val_factors,
        val_returns=val_returns,
        lgbm_params=lgbm_params,
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        verbose=verbose,
    )

    # 6. 测试集预测
    logger.info("在测试集上预测...")
    test_predictions = predict_returns(
        model=model,
        factor_data=test_factors,
    )

    # 7. 评估预测结果
    logger.info("计算评估指标...")

    # 创建evaluator并计算指标
    evaluator = CrossSectionEvaluator(
        factor_values=test_predictions,  # 模型预测作为因子值
        returns=test_returns,  # 标准化后的收益率（用于计算IC）
        timestamps=test_timestamps,
        returns_raw=test_returns_raw,
        ret_step=ret_step,
        seg_num=seg_num,
        fee_rate=fee_rate,
        symbol_idx_dict=symbol_idx_dict,  # 传入symbol与idx的对应关系
    )

    # 计算所有指标
    evaluator.calculate_metrics()

    # 提取结果
    ic_series = evaluator.series_data["ic_values"]
    rankic_series = evaluator.series_data["rankic_values"]
    long_short_series = evaluator.series_data["long_short_returns"]

    results = {
        "ic": evaluator.metrics["ic"],
        "ic_std": evaluator.metrics["ic_std"],
        "ic_ir": evaluator.metrics["icir"],
        "rankic": evaluator.metrics["rankic"],
        "rankic_std": evaluator.metrics["rankic_std"],
        "rankic_ir": evaluator.metrics["rankicir"],
        "sharpe_ratio": evaluator.metrics["sharpe_ratio"],
        "annual_return": evaluator.metrics["annual_return"],
        "max_drawdown": evaluator.metrics["max_drawdown"],
        "calmar_ratio": evaluator.metrics["calmar_ratio"],
        "evaluator": evaluator,  # 保存evaluator用于后续绘图
    }

    # 保存结果
    results_to_save = {k: v for k, v in results.items() if k != "evaluator"}
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results_to_save, f, indent=2, default=str)

    # 保存预测
    pred_df = pd.DataFrame(test_predictions, index=test_timestamps, columns=symbols)
    pred_df.to_csv(os.path.join(output_dir, "predictions.csv"))

    # 保存IC序列
    ic_series.to_csv(os.path.join(output_dir, "ic_series.csv"))
    rankic_series.to_csv(os.path.join(output_dir, "rankic_series.csv"))
    long_short_series.to_csv(os.path.join(output_dir, "long_short_returns.csv"))

    # 保存模型
    model.save_model(os.path.join(output_dir, "model.txt"))
    logger.info(f"模型已保存到 {output_dir}/model.txt")

    # 保存因子字典
    with open(os.path.join(output_dir, "factor_idx_dict.json"), "w") as f:
        json.dump(factor_idx_dict, f, indent=2)
    logger.info(f"因子字典已保存到 {output_dir}/factor_idx_dict.json")

    # 保存symbol字典
    with open(os.path.join(output_dir, "symbol_idx_dict.json"), "w") as f:
        json.dump(symbol_idx_dict, f, indent=2)
    logger.info(f"Symbol字典已保存到 {output_dir}/symbol_idx_dict.json")

    # 保存模型配置（用于未来加载模型）
    model_config = {
        "n_factors": len(factors),
        "lgbm_params": lgbm_params,
        "n_estimators": n_estimators,
        "early_stopping_rounds": early_stopping_rounds,
        "frequency": frequency,
        "ret_frequency": ret_frequency,
        "seg_num": seg_num,
        "fee_rate": fee_rate,
        "train_size": train_size,
        "val_size": val_size,
        "seed": seed,
    }
    with open(os.path.join(output_dir, "model_config.json"), "w") as f:
        json.dump(model_config, f, indent=2)
    logger.info(f"模型配置已保存到 {output_dir}/model_config.json")

    # 保存特征重要性（包含实际的表达式列）
    try:
        feature_importance = pd.DataFrame(
            {
                "feature_idx": [i for i in range(len(factors))],
                "feature_name": [f"factor_{i}" for i in range(len(factors))],
                "expression": factors,  # 添加实际的表达式列
                "importance": model.feature_importance(importance_type="gain"),
            }
        ).sort_values("importance", ascending=False)
        feature_importance.to_csv(
            os.path.join(output_dir, "feature_importance.csv"), index=False
        )
        logger.info(f"特征重要性已保存到 {output_dir}/feature_importance.csv")
    except Exception as e:
        logger.warning(f"特征重要性保存失败: {e}")

    # 保存币种选中频率统计
    try:
        if hasattr(evaluator, "symbol_selection_stats"):
            # 保存每个分组的选中频率统计
            symbol_stats_dir = os.path.join(output_dir, "symbol_selection_stats")
            os.makedirs(symbol_stats_dir, exist_ok=True)

            # 1. 保存各分组的选中频率
            for seg_id, selection_counts in evaluator.symbol_selection_stats.items():
                seg_df = pd.DataFrame(
                    list(selection_counts.items()),
                    columns=["symbol", "selection_count"],
                ).sort_values("selection_count", ascending=False)
                seg_df["selection_probability"] = seg_df["selection_count"] / len(
                    test_timestamps
                )
                seg_df.to_csv(
                    os.path.join(symbol_stats_dir, f"segment_{seg_id}_selection.csv"),
                    index=False,
                )

            # 2. 保存汇总统计：每个币种在所有分组中的选中概率
            summary_stats = {}
            for symbol in symbols:
                symbol_stat = {"symbol": symbol}
                for seg_id in range(seg_num):
                    count = evaluator.symbol_selection_stats.get(seg_id, {}).get(
                        symbol, 0
                    )
                    prob = (
                        count / len(test_timestamps) if len(test_timestamps) > 0 else 0
                    )
                    symbol_stat[f"seg_{seg_id}_count"] = count
                    symbol_stat[f"seg_{seg_id}_prob"] = prob
                summary_stats[symbol] = symbol_stat

            summary_df = pd.DataFrame(summary_stats.values())
            summary_df.to_csv(
                os.path.join(symbol_stats_dir, "all_symbols_selection_summary.csv"),
                index=False,
            )

            logger.info(f"币种选中频率统计已保存到 {symbol_stats_dir}/")
    except Exception as e:
        logger.warning(f"币种选中频率统计保存失败: {e}")

    # 使用新的绘图接口绘制综合分析图
    try:
        evaluator.plot_analysis(
            output_path=os.path.join(output_dir, "comprehensive_analysis.png"),
            title=f"LightGBM Model Prediction Analysis\nFactors: {len(factors)}, Symbols: {len(symbols)}",
            test_evaluator=None,
            frequency=frequency,
            start_month=start_month,
            end_month=end_month,
        )
        logger.info(f"综合分析图表已保存到 {output_dir}/comprehensive_analysis.png")
    except Exception as e:
        logger.warning(f"综合分析图绘制失败: {e}")

    # 绘制训练曲线
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 训练历史（从模型记录中提取）
        if hasattr(model, "best_iteration"):
            axes[0, 0].text(
                0.5,
                0.5,
                f"Best Iteration: {model.best_iteration}\nBest Score: {model.best_score}",
                ha="center",
                va="center",
                fontsize=12,
            )
        axes[0, 0].set_title("Training Info")
        axes[0, 0].axis("off")

        # IC时间序列
        axes[0, 1].plot(ic_series.index, ic_series.values, alpha=0.7)
        axes[0, 1].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        axes[0, 1].axhline(
            y=results["ic"],
            color="red",
            linestyle="--",
            label=f"Mean: {results['ic']:.4f}",
        )
        axes[0, 1].set_xlabel("Time")
        axes[0, 1].set_ylabel("IC")
        axes[0, 1].set_title("IC Time Series")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 累计收益
        cumsum_returns = long_short_series.cumsum()
        axes[1, 0].plot(cumsum_returns.index, cumsum_returns.values)
        axes[1, 0].set_xlabel("Time")
        axes[1, 0].set_ylabel("Cumulative Return")
        axes[1, 0].set_title("Long-Short Cumulative Returns")
        axes[1, 0].grid(True, alpha=0.3)

        # IC分布
        axes[1, 1].hist(
            ic_series.dropna().values, bins=50, alpha=0.7, edgecolor="black"
        )
        axes[1, 1].axvline(
            x=results["ic"],
            color="red",
            linestyle="--",
            label=f"Mean: {results['ic']:.4f}",
        )
        axes[1, 1].set_xlabel("IC")
        axes[1, 1].set_ylabel("Frequency")
        axes[1, 1].set_title("IC Distribution")
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "training_analysis.png"), dpi=150)
        plt.close()
        logger.info(f"训练分析图表已保存到 {output_dir}/training_analysis.png")
    except Exception as e:
        logger.warning(f"训练分析图绘制失败: {e}")

    logger.info("=" * 80)
    logger.info("实验完成!")
    logger.info(f"IC: {results['ic']:.4f} (±{results['ic_std']:.4f})")
    logger.info(f"RankIC: {results['rankic']:.4f} (±{results['rankic_std']:.4f})")
    logger.info(f"Sharpe: {results['sharpe_ratio']:.4f}")
    logger.info(f"Annual Return: {results['annual_return']:.4f}")
    logger.info(f"Max Drawdown: {results['max_drawdown']:.4f}")
    logger.info(f"Calmar Ratio: {results['calmar_ratio']:.4f}")
    logger.info(f"结果已保存到: {output_dir}")
    logger.info("=" * 80)

    return results


if __name__ == "__main__":
    """
    ========== LightGBM 模型测试 ==========

    LightGBM 的优势：
    1. 梯度提升树：捕获因子间的非线性交互
    2. 特征重要性：可解释性强
    3. 训练快速：不需要GPU
    4. 鲁棒性强：对缺失值和异常值不敏感

    与 MLP 对比：
    - MLP: 线性或浅层非线性，参数少，快速
    - LightGBM: 非线性树模型，特征重要性，鲁棒

    预期：
    - 如果因子间存在复杂非线性交互 → LightGBM 应该更好
    - 如果因子关系简单线性 → MLP 可能更好

    =====================================
    """
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    factor_df = pd.read_csv(config.all_llm_factors_cs)
    test_factors = factor_df["expression"].tolist()
    # 这个因子最有用，但是单独用却不挣钱
    # test_factors = ["divide(subtract(@high,@close),subtract(@high,@low))"]
    start_month = "202401"
    end_month = "202510"
    frequency = "30m"
    ret_frequency = "30m"
    n_estimators = 1500
    early_stopping_rounds = 100
    seg_num = 20
    seed = 42
    fee_rate = 0.0002
    force_recache = False
    parallel = True
    train_size = 0.7
    val_size = 0.1
    model_name = f"baseline_30m"
    # NOTE:试试lambdarank和ndcg
    # 改成训练集所有symbol的数据都拿来训练，反正是mse，每个标的是单独的

    test_symbols = get_symbols_listed_before_month_from_file(
        config.binance_symbols_file_path, start_month, 0
    )
    test_symbols = test_symbols[:100]

    # LightGBM 参数
    lgbm_params = {
        "objective": "regression",
        "metric": "mse",
        "boosting_type": "gbdt",
        "num_leaves": 63,
        "max_depth": 8,
        "learning_rate": 0.015,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "min_child_samples": 20,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
    }

    result = run_lgbm_experiment(
        symbols=test_symbols,
        factors=test_factors,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        ret_frequency=ret_frequency,
        lgbm_params=lgbm_params,
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        seg_num=seg_num,
        fee_rate=fee_rate,
        output_dir=config.outputdir + f"/model/lgbm_cs/{model_name}",
        seed=seed,
        parallel=parallel,
        force_recache=force_recache,
        train_size=train_size,
        val_size=val_size,
    )

    print(
        f"{result.get('ic', 0):>8.4f} "
        f"{result.get('rankic', 0):>8.4f} "
        f"{result.get('sharpe_ratio', 0):>8.2f} "
        f"{result.get('annual_return', 0):>10.2%} "
        f"{result.get('max_drawdown', 0):>10.2%}"
    )
