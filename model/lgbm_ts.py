"""
LightGBM 时序因子预测模型

与截面模型（lgbm_cs）的关键区别：
1. 针对单个标的进行时序预测
2. 因子进行时序标准化（滚动窗口zscore）而非截面标准化
3. 收益率不做标准化，使用原始值

核心思想：
- 使用单个标的的历史因子预测未来收益
- 通过滚动窗口对因子进行标准化，保持时序稳定性
- LightGBM捕获因子间的非线性交互关系

数据流：
输入: (T, F) - T个时间点，F个因子
     ↓ 滚动标准化
     (T, F) - 标准化后的因子
     ↓ LightGBM
输出: (T,) - 每个时间点的预测收益率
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
from util.helper import filter_top_bottom_signals
from model.util.model_dataloader_upgrade import prepare_ts_model_data
from util.evaluate import PortfolioMetrics

logger = logging.getLogger(__name__)


# ==================== 时序标准化函数 ====================


def rolling_zscore_normalize(
    factor_data: np.ndarray,
    window: int = 1440 * 7,
    min_periods: int = None,
) -> np.ndarray:
    """
    对因子数据进行滚动窗口 zscore 标准化

    Args:
        factor_data: 因子数据，shape (T, F)
        window: 滚动窗口大小（默认一周，1440*7个30分钟周期）
        min_periods: 最小观测数，默认为 window

    Returns:
        normalized_data: 标准化后的因子数据，shape (T, F)
    """
    if min_periods is None:
        min_periods = window

    T, F = factor_data.shape
    normalized_data = np.zeros_like(factor_data)

    logger.info(f"开始滚动窗口标准化: window={window}, min_periods={min_periods}")

    # 对每个因子单独做滚动标准化
    for f in range(F):
        factor_series = pd.Series(factor_data[:, f])

        # 计算滚动均值和标准差
        rolling_mean = factor_series.rolling(
            window=window, min_periods=min_periods
        ).mean()
        rolling_std = factor_series.rolling(
            window=window, min_periods=min_periods
        ).std()

        # 避免除零
        rolling_std = rolling_std.fillna(1.0)
        rolling_std = np.where(rolling_std < 1e-8, 1.0, rolling_std)

        # zscore 标准化
        normalized = (factor_series - rolling_mean) / rolling_std
        normalized_data[:, f] = normalized.fillna(0).values

    logger.info(f"滚动窗口标准化完成")

    return normalized_data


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
        train_factors: 训练集因子数据，shape (T_train, F)
        train_returns: 训练集收益率，shape (T_train,)
        val_factors: 验证集因子数据，shape (T_val, F)
        val_returns: 验证集收益率，shape (T_val,)
        lgbm_params: LightGBM 参数字典
        n_estimators: 最大迭代次数
        early_stopping_rounds: 早停轮数
        verbose: 打印间隔

    Returns:
        trained_model: 训练好的 LightGBM 模型
    """
    logger.info(
        f"训练数据形状: X_train={train_factors.shape}, y_train={train_returns.shape}"
    )
    logger.info(f"验证数据形状: X_val={val_factors.shape}, y_val={val_returns.shape}")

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
    train_data = lgb.Dataset(train_factors, label=train_returns)
    val_data = lgb.Dataset(val_factors, label=val_returns, reference=train_data)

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
        factor_data: 因子数据，shape (T, F)

    Returns:
        predictions: 预测的收益率，shape (T,)
    """
    predictions = model.predict(factor_data, num_iteration=model.best_iteration)
    return predictions


# ==================== 实验运行函数 ====================


def run_lgbm_ts_experiment(
    symbol: str,
    factors: list,
    start_month: str,
    end_month: str,
    frequency: str = "30m",
    ret_frequency: str = "1d",
    rolling_window: int = 1440 * 7,
    lgbm_params: dict = None,
    n_estimators: int = 100,
    early_stopping_rounds: int = 10,
    verbose: int = 50,
    output_dir: str = None,
    parallel: bool = True,
    force_recache: bool = False,
    fee_rate: float = 0.0,
    seed: int = 42,
) -> dict:
    """
    运行完整的 LightGBM 时序预测实验

    Args:
        symbol: 标的符号
        factors: 因子表达式列表
        start_month: 开始月份
        end_month: 结束月份
        frequency: 数据频率
        ret_frequency: 收益频率
        rolling_window: 滚动窗口大小（默认一周）
        lgbm_params: LightGBM 参数字典
        n_estimators: 最大迭代次数
        early_stopping_rounds: 早停轮数
        verbose: 打印间隔
        output_dir: 输出目录
        parallel: 是否并行加载数据
        force_recache: 是否强制重新加载数据
        fee_rate: 手续费率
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
        output_dir = os.path.join(config.outputdir, "lgbm_ts", symbol)
    os.makedirs(output_dir, exist_ok=True)

    logger.info("开始 LightGBM 时序因子预测实验")
    logger.info(f"标的: {symbol}")
    logger.info(f"因子数量: {len(factors)}")
    logger.info(f"时间范围: {start_month} - {end_month}")
    logger.info(f"滚动窗口: {rolling_window}")
    logger.info(f"LightGBM 参数: {lgbm_params}")

    # 1. 加载数据
    logger.info("加载数据...")
    data = prepare_ts_model_data(
        symbol=symbol,
        factors=factors,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        parallel=parallel,
        force_recache=force_recache,
    )
    # # 打印data的前10行，包括timestamp和因子值和close
    # factor_data_sample = data["factor_data"][:10]
    # close_df_sample = data["close_df"][:10]
    # timestamps_sample = data["timestamps"][:10]
    # logger.info("前10行因子数据与收盘价：")
    # for i in range(10):
    #     ts = timestamps_sample[i]
    #     factors_vals = factor_data_sample[i]
    #     close_val = close_df_sample[i]
    #     logger.info(f"{i+1}: timestamp={ts}, factors={factors_vals}, close={close_val}")

    factor_data = data["factor_data"]  # (T, F)
    close_df = data["close_df"]  # (T,)
    timestamps = data["timestamps"]

    logger.info(f"数据形状: factor_data={factor_data.shape}, close_df={close_df.shape}")

    # 2. 计算收益率（不做标准化）
    logger.info("计算收益率...")
    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(frequency).total_seconds()
    )

    returns_series = close_df.shift(-ret_step) / close_df - 1
    returns_series = returns_series.fillna(0)
    returns_array = returns_series.values

    # 填充因子缺失值
    factor_data = np.nan_to_num(factor_data, nan=0)

    # 3. 对因子进行滚动窗口标准化
    logger.info("对因子进行滚动窗口标准化...")
    factor_normalized = rolling_zscore_normalize(
        factor_data=factor_data,
        window=rolling_window,
        min_periods=rolling_window,
    )

    # 4. 数据拆分
    T = len(factor_normalized)
    train_end = int(T * 0.7)
    val_end = int(T * 0.8)

    train_factors = factor_normalized[1440 * 7 : train_end]
    train_returns = returns_array[1440 * 7 : train_end]

    val_factors = factor_normalized[train_end:val_end]
    val_returns = returns_array[train_end:val_end]

    test_factors = factor_normalized[val_end:]
    test_returns = returns_array[val_end:]
    test_timestamps = timestamps[val_end:]

    logger.info(
        f"数据拆分: 训练集={train_factors.shape[0]},时间范围={timestamps[0]} - {timestamps[train_end-1]}, "
        f"验证集={val_factors.shape[0]},时间范围={timestamps[train_end]} - {timestamps[val_end-1]}, "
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

    # 7. 评估预测结果 - 使用封装的回测函数
    logger.info("计算评估指标...")

    # 对预测值进行标准化和平滑处理（类似feature_bt_ts的处理）
    from util.helper import norm_signals, backtest_ts_signal

    # 将预测值转换为信号
    pred_series = pd.Series(test_predictions, index=test_timestamps, name=symbol)
    close_series = close_df.loc[test_timestamps]

    # 标准化预测信号
    rolling_window = 1440 * 7  # 一周
    signal_df = pd.DataFrame({symbol: pred_series})
    signal_normalized = norm_signals(
        signals=signal_df, window=rolling_window, norm_func="zscore"
    )
    # sig_df = filter_top_bottom_signals(
    #     signal_series=signal_normalized[symbol],
    #     window=rolling_window,
    #     top_ratio=0.001,
    #     bottom_ratio=0.001,
    # )
    # # EWM平滑
    signal_smoothed = (
        signal_normalized.ewm(span=ret_step, adjust=False).mean().fillna(0)
    )
    signal_final = signal_smoothed[symbol]
    print(signal_final.head())

    # 调用封装的回测函数
    backtest_result = backtest_ts_signal(
        signal=signal_final,
        close=close_series,
        ret_step=ret_step,
        factor_name=f"LGBM_TS_{symbol}",
        output_dir=output_dir,
        if_draw=True,
    )

    ic_metrics = backtest_result.get("ic_metrics", {})

    results = {
        "ic": ic_metrics.get("ic", 0.0),
        "rankic": ic_metrics.get("rankic", 0.0),
        "ic_std": ic_metrics.get("ic_std", 0.0),
        "rankic_std": ic_metrics.get("rankic_std", 0.0),
        "icir": ic_metrics.get("icir", 0.0),
        "rankicir": ic_metrics.get("rankicir", 0.0),
    }

    # 保存结果
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    # 保存预测值和信号
    pred_df = pd.DataFrame(
        {
            "timestamp": test_timestamps,
            "raw_prediction": test_predictions,
            "normalized_signal": signal_final.values,
            "actual_return": test_returns,
        }
    )
    pred_df.to_csv(os.path.join(output_dir, "predictions.csv"), index=False)

    # 保存模型
    model.save_model(os.path.join(output_dir, "model.txt"))
    logger.info(f"模型已保存到 {output_dir}/model.txt")

    # 保存特征重要性
    try:
        feature_importance = pd.DataFrame(
            {
                "feature": [f"factor_{i}" for i in range(len(factors))],
                "importance": model.feature_importance(importance_type="gain"),
            }
        ).sort_values("importance", ascending=False)
        feature_importance.to_csv(
            os.path.join(output_dir, "feature_importance.csv"), index=False
        )
        logger.info(f"特征重要性已保存到 {output_dir}/feature_importance.csv")
    except Exception as e:
        logger.warning(f"特征重要性保存失败: {e}")

    # 绘制模型诊断图
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        # 训练信息
        if hasattr(model, "best_iteration"):
            axes[0, 0].text(
                0.5,
                0.5,
                f"Best Iteration: {model.best_iteration}\nBest Score: {model.best_score:.6f}",
                ha="center",
                va="center",
                fontsize=12,
            )
        axes[0, 0].set_title("Training Info")
        axes[0, 0].axis("off")

        # 预测 vs 实际
        axes[0, 1].scatter(test_predictions, test_returns, alpha=0.5, s=1)
        axes[0, 1].plot(
            [test_returns.min(), test_returns.max()],
            [test_returns.min(), test_returns.max()],
            "r--",
            alpha=0.5,
        )
        axes[0, 1].set_xlabel("Predicted Return")
        axes[0, 1].set_ylabel("Actual Return")
        axes[0, 1].set_title(f"Prediction vs Actual (IC={results['ic']:.4f})")
        axes[0, 1].grid(True, alpha=0.3)

        # 预测分布
        axes[0, 2].hist(test_predictions, bins=50, alpha=0.7, edgecolor="black")
        axes[0, 2].axvline(
            x=test_predictions.mean(),
            color="red",
            linestyle="--",
            label=f"Mean: {test_predictions.mean():.6f}",
        )
        axes[0, 2].set_xlabel("Predicted Return")
        axes[0, 2].set_ylabel("Frequency")
        axes[0, 2].set_title("Prediction Distribution")
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3, axis="y")

        # 滚动IC（使用norm window长度）
        pred_series_full = pd.Series(test_predictions, index=test_timestamps)
        ret_series_full = pd.Series(test_returns, index=test_timestamps)

        # 计算滚动IC
        rolling_ic = pred_series_full.rolling(window=rolling_window).corr(
            ret_series_full
        )

        axes[1, 0].plot(rolling_ic.index, rolling_ic.values, alpha=0.7, linewidth=1)
        axes[1, 0].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        axes[1, 0].axhline(
            y=rolling_ic.mean(),
            color="red",
            linestyle="--",
            label=f"Mean: {rolling_ic.mean():.4f}",
        )
        axes[1, 0].set_xlabel("Time")
        axes[1, 0].set_ylabel("Rolling IC")
        axes[1, 0].set_title(f"Rolling IC (window={rolling_window})")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 累积IC
        cumulative_ic = rolling_ic.cumsum()

        axes[1, 1].plot(cumulative_ic.index, cumulative_ic.values, linewidth=1.5)
        axes[1, 1].set_xlabel("Time")
        axes[1, 1].set_ylabel("Cumulative IC")
        axes[1, 1].set_title(f"Cumulative IC (Final: {cumulative_ic.iloc[-1]:.4f})")
        axes[1, 1].grid(True, alpha=0.3)

        # IC分布（滚动IC的直方图）
        axes[1, 2].hist(
            rolling_ic.dropna().values, bins=50, alpha=0.7, edgecolor="black"
        )
        axes[1, 2].axvline(
            x=rolling_ic.mean(),
            color="red",
            linestyle="--",
            label=f"Mean: {rolling_ic.mean():.4f}",
        )
        axes[1, 2].set_xlabel("Rolling IC")
        axes[1, 2].set_ylabel("Frequency")
        axes[1, 2].set_title("Rolling IC Distribution")
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "model_diagnostic.png"), dpi=150)
        plt.close()
        logger.info(f"模型诊断图已保存到 {output_dir}/model_diagnostic.png")

        # 保存rolling IC数据
        rolling_ic.to_csv(os.path.join(output_dir, "rolling_ic.csv"))
        logger.info(f"滚动IC数据已保存到 {output_dir}/rolling_ic.csv")

    except Exception as e:
        logger.warning(f"模型诊断图绘制失败: {e}")

    logger.info("=" * 80)
    logger.info("实验完成!")
    logger.info(
        f"IC: {results['ic']:.4f} (±{results['ic_std']:.4f}), ICIR: {results['icir']:.4f}"
    )
    logger.info(
        f"RankIC: {results['rankic']:.4f} (±{results['rankic_std']:.4f}), RankICIR: {results['rankicir']:.4f}"
    )
    logger.info(f"结果已保存到: {output_dir}")
    logger.info(f"回测图表: pnl_curve, seg_return, pnl_pos_neg_curve 已保存")
    logger.info("=" * 80)

    return results


if __name__ == "__main__":
    """
    ========== LightGBM 时序模型测试 ==========

    与截面模型的区别：
    1. 针对单个标的进行预测
    2. 使用滚动窗口对因子进行时序标准化
    3. 收益率不做标准化
    4. 根据预测方向做多/做空

    预期：
    - 捕获单个标的的时序规律
    - 通过滚动标准化保持因子稳定性
    - 评估标的级别的预测能力

    ========================================
    """
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    # NOTE:Lgbm搞时序就是垃圾

    # 测试参数
    test_symbol = "1000SHIBUSDT"

    factor_df = pd.read_csv(config.saved_factors)
    test_factors = factor_df["expression"].tolist()

    start_month = config.start_month
    end_month = config.end_month
    frequency = "1m"
    ret_frequency = "30m"
    rolling_window = 1440 * 7  # 一周
    n_estimators = 800
    early_stopping_rounds = 50
    seed = 42
    fee_rate = 0.0002
    force_recache = True

    # LightGBM 参数
    lgbm_params = {
        "objective": "regression",
        "metric": "mse",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.01,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "min_child_samples": 20,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
    }

    result = run_lgbm_ts_experiment(
        symbol=test_symbol,
        factors=test_factors,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        ret_frequency=ret_frequency,
        rolling_window=rolling_window,
        lgbm_params=lgbm_params,
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        fee_rate=fee_rate,
        force_recache=force_recache,
        output_dir=config.outputdir + "/model/lgbm_ts/baseline",
        seed=seed,
    )

    print(
        f"{result.get('ic', 0):>8.4f} "
        f"{result.get('rankic', 0):>8.4f} "
        f"{result.get('sharpe_ratio', 0):>8.2f} "
        f"{result.get('annual_return', 0):>10.2%} "
        f"{result.get('max_drawdown', 0):>10.2%} "
        f"{result.get('win_rate', 0):>8.2%}"
    )
