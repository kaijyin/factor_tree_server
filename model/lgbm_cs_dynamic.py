"""
LightGBM 截面因子预测模型 V2 (支持动态标的池)

与 lgbm_cs.py 的区别：
1. 支持每个月不同的标的数量（动态上市）
2. 使用 symbols_file_path 而不是固定的 symbols 列表
3. 添加 top_symbols_by_amount 参数，按成交额筛选头部标的
4. 每个月的数据维度可变，N 不固定

核心思想：
- 对每个标的独立地用LightGBM处理其因子
- 不考虑标的间的关系
- 通过树模型捕获因子间的非线性交互

数据流：
输入: 按月分组，每月 (T_month, F, N_month)，N_month 每月可能不同
     ↓ 拼接所有月份
     (T_total, F) - 所有月份的数据拼接
     ↓ LightGBM
输出: (T_total,) ↓ reshape回月份结构
     每个月 (T_month, N_month) - 预测的收益率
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
from model.util.model_dataloader_upgrade import prepare_cs_model_data_dynamic
from util.evaluate import CrossSectionEvaluatorUpgrade
from util.helper import get_month_range
from util.helper import get_symbols_listed_before_month_from_file

logger = logging.getLogger(__name__)


# ==================== LightGBM 模型训练函数 ====================


def train_lgbm_model_v2(
    train_factors_list: list,
    train_returns_list: list,
    val_factors_list: list,
    val_returns_list: list,
    lgbm_params: dict = None,
    n_estimators: int = 100,
    early_stopping_rounds: int = 10,
    verbose: int = 50,
) -> lgb.Booster:
    """
    训练 LightGBM 模型 (V2 - 支持动态标的池)

    Args:
        train_factors_list: list of (T_month, F, N_month)，N_month 每月可能不同
        train_returns_list: list of (T_month, N_month)
        val_factors_list: list of (T_month, F, N_month)
        val_returns_list: list of (T_month, N_month)
        lgbm_params: LightGBM 参数字典
        n_estimators: 最大迭代次数
        early_stopping_rounds: 早停轮数
        verbose: 打印间隔

    Returns:
        trained_model: 训练好的 LightGBM 模型
    """

    # 拼接所有月份的数据
    def flatten(factors_list, returns_list):
        """将按月分组的数据展平"""
        all_X = []
        all_y = []

        for factors_month, returns_month in zip(factors_list, returns_list):
            T, F, N = factors_month.shape
            # 转换为 (T, N, F) 再 reshape 为 (T*N, F)
            factors_reshaped = factors_month.transpose(0, 2, 1)  # (T, N, F)
            X_month = factors_reshaped.reshape(-1, F)  # (T*N, F)
            y_month = returns_month.flatten()  # (T*N,)

            all_X.append(X_month)
            all_y.append(y_month)

        if not all_X:
            raise ValueError("没有有效的训练样本")

        X = np.concatenate(all_X, axis=0)  # (total_samples, F)
        y = np.concatenate(all_y, axis=0)  # (total_samples,)
        return X, y

    logger.info("展平训练数据...")
    X_train, y_train = flatten(train_factors_list, train_returns_list)

    logger.info("展平验证数据...")
    X_val, y_val = flatten(val_factors_list, val_returns_list)

    n_factors = X_train.shape[1]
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


def predict_returns_v2(
    model: lgb.Booster,
    factor_data_list: list,
) -> list:
    """
    使用训练好的模型预测收益率 (V2 - 支持动态标的池)

    Args:
        model: 训练好的 LightGBM 模型
        factor_data_list: list of (T_month, F, N_month)，N_month 每月可能不同

    Returns:
        predictions_list: list of (T_month, N_month)
    """
    predictions_list = []

    for factors_month in factor_data_list:
        T, F, N = factors_month.shape
        # 转换为 (T, N, F) 再 reshape 为 (T*N, F)
        factors_reshaped = factors_month.transpose(0, 2, 1)  # (T, N, F)
        X_month = factors_reshaped.reshape(-1, F)  # (T*N, F)

        # 预测
        pred_month = model.predict(X_month, num_iteration=model.best_iteration)
        # reshape 回 (T, N)
        predictions_month = pred_month.reshape(T, N)

        predictions_list.append(predictions_month)

    return predictions_list


# ==================== 实验运行函数 ====================


def run_lgbm_experiment_v2(
    factors: list,
    start_month: str,
    end_month: str,
    frequency: str = "30m",
    ret_frequency: str = "1d",
    symbols_file_path: str = None,
    delay_month: int = 0,
    top_symbols_by_amount: int = None,
    fixed_symbols: list = None,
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
    运行完整的 LightGBM V2 实验（支持动态标的池）

    Args:
        factors: 因子表达式列表
        start_month: 开始月份
        end_month: 结束月份
        frequency: 数据频率
        ret_frequency: 收益频率
        symbols_file_path: symbols文件路径（包含symbol和listing_date），如果fixed_symbols不为None则可忽略
        delay_month: 上市延迟月数
        top_symbols_by_amount: 每月按成交额筛选的标的数量上限
        fixed_symbols: 固定的标的列表（如果不为None，则每月都使用相同的标的列表）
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
        seed: 随机种子

    Returns:
        实验结果字典
    """
    # ==================== 设置随机种子 ====================
    import random

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    logger.info(f"随机种子已设置为: {seed}")

    if output_dir is None:
        output_dir = os.path.join(config.outputdir, "lgbm_cs_v2")
    os.makedirs(output_dir, exist_ok=True)

    logger.info("开始 LightGBM V2 截面因子预测实验（动态标的池）")
    logger.info(f"因子数量: {len(factors)}")
    logger.info(f"时间范围: {start_month} - {end_month}")
    if fixed_symbols is not None:
        logger.info(f"使用固定标的: {len(fixed_symbols)} 个")
    else:
        logger.info(f"上市延迟: {delay_month} 个月")
        logger.info(
            f"成交额筛选: {top_symbols_by_amount if top_symbols_by_amount else '不限制'}"
        )

    # 1. 加载数据
    logger.info("加载动态数据...")
    data = prepare_cs_model_data_dynamic(
        factors=factors,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        symbols_file_path=symbols_file_path,
        delay_month=delay_month,
        top_symbols_by_amount=top_symbols_by_amount,
        fixed_symbols=fixed_symbols,
        parallel=parallel,
        force_recache=force_recache,
    )

    factor_data_by_month = data["factor_data_by_month"]  # list of (T, F, N_month)
    close_data_by_month = data["close_data_by_month"]  # list of (T, N_month)
    timestamps_by_month = data["timestamps_by_month"]  # list of DatetimeIndex
    symbols_by_month = data["symbols_by_month"]  # dict, month -> list of symbols

    logger.info(f"加载了 {len(factor_data_by_month)} 个月的数据")
    months = sorted(symbols_by_month.keys())
    logger.info(f"每月标的数: {[len(symbols_by_month[m]) for m in months]}")

    # 2. 计算收益率
    logger.info("计算收益率...")
    ret_step = int(
        pd.Timedelta(ret_frequency).total_seconds()
        / pd.Timedelta(frequency).total_seconds()
    )

    returns_by_month = []
    for close_month in close_data_by_month:
        # 计算收益率: shift(-ret_step) / current - 1
        returns_month = np.full_like(close_month, np.nan)
        if close_month.shape[0] > ret_step:
            returns_month[:-ret_step, :] = (
                close_month[ret_step:, :] / close_month[:-ret_step, :] - 1
            )
        returns_month = np.nan_to_num(returns_month, nan=0.0)
        returns_by_month.append(returns_month)

    # 将因子数据中的NaN也替换为0
    factor_data_by_month = [np.nan_to_num(f, nan=0.0) for f in factor_data_by_month]

    # 3. 截面标准化
    logger.info("对收益率和因子进行截面rank标准化...")

    def rank_normalize_cs(arr):
        """
        对数组进行截面rank标准化

        参数:
            arr: (..., N) 数组，最后一维为截面维度

        返回:
            normalized: 标准化后的数组，范围 [0, 1]
        """
        shape = arr.shape
        arr_flat = arr.reshape(-1, shape[-1])  # (batch, N)
        normalized_flat = np.zeros_like(arr_flat)

        for i in range(arr_flat.shape[0]):
            row = arr_flat[i, :]
            if len(row) > 1:
                ranks = np.argsort(np.argsort(row))
                normalized_flat[i, :] = ranks / (len(row) - 1)
            else:
                normalized_flat[i, :] = 0.5

        return normalized_flat.reshape(shape)

    # 对每个月分别进行标准化
    returns_normalized_by_month = []
    factors_normalized_by_month = []

    for returns_month, factors_month in zip(returns_by_month, factor_data_by_month):
        # returns_month: (T, N), factors_month: (T, F, N)
        returns_normalized = rank_normalize_cs(returns_month)  # (T, N)

        # 对因子进行标准化：需要对每个 (T, N) 切片分别处理
        T, F, N = factors_month.shape
        factors_normalized = np.zeros_like(factors_month)
        for f in range(F):
            factors_normalized[:, f, :] = rank_normalize_cs(factors_month[:, f, :])

        returns_normalized_by_month.append(returns_normalized)
        factors_normalized_by_month.append(factors_normalized)

    # 4. 按月数拆分数据
    n_months = len(factor_data_by_month)
    train_end_month = int(n_months * train_size)
    val_end_month = int(n_months * (train_size + val_size))

    train_factors_list = factors_normalized_by_month[:train_end_month]
    train_returns_list = returns_normalized_by_month[:train_end_month]

    val_factors_list = factors_normalized_by_month[train_end_month:val_end_month]
    val_returns_list = returns_normalized_by_month[train_end_month:val_end_month]

    test_factors_list = factors_normalized_by_month[val_end_month:]
    test_returns_list = returns_normalized_by_month[val_end_month:]
    test_returns_raw_list = [
        returns_by_month[i] for i in range(val_end_month, n_months)
    ]
    test_timestamps_list = timestamps_by_month[val_end_month:]

    logger.info(
        f"数据拆分: 训练={len(train_factors_list)}月, "
        f"验证={len(val_factors_list)}月, "
        f"测试={len(test_factors_list)}月"
    )

    # 5. 训练模型
    logger.info("开始训练...")
    model = train_lgbm_model_v2(
        train_factors_list=train_factors_list,
        train_returns_list=train_returns_list,
        val_factors_list=val_factors_list,
        val_returns_list=val_returns_list,
        lgbm_params=lgbm_params,
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        verbose=verbose,
    )

    # 6. 测试集预测
    logger.info("在测试集上预测...")
    test_predictions_list = predict_returns_v2(
        model=model,
        factor_data_list=test_factors_list,
    )

    # 7. 评估预测结果（使用 CrossSectionEvaluatorUpgrade，逐月计算）
    logger.info("计算评估指标（逐月处理）...")

    evaluator = CrossSectionEvaluatorUpgrade(
        factor_values_list=test_predictions_list,
        returns_list=test_returns_list,
        timestamps_list=test_timestamps_list,
        returns_raw_list=test_returns_raw_list,
        ret_step=ret_step,
        seg_num=seg_num,
        fee_rate=fee_rate,
    )

    evaluator.calculate_metrics()

    logger.info(
        f"测试集时间范围: {evaluator.timestamps.min()} ~ {evaluator.timestamps.max()}"
    )
    logger.info(f"测试集时间点数: {len(evaluator.timestamps)}")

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
        "evaluator": evaluator,
    }

    # 保存结果
    results_to_save = {k: v for k, v in results.items() if k != "evaluator"}
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results_to_save, f, indent=2, default=str)

    # 保存预测（按月保存）
    logger.info("保存预测结果...")
    test_months = sorted(symbols_by_month.keys())[val_end_month:]

    # 拼接所有月份的预测
    pred_dfs = []
    for month_idx, month in enumerate(test_months):
        month_predictions = test_predictions_list[month_idx]  # (T, N)
        month_timestamps = test_timestamps_list[month_idx]
        month_symbols = symbols_by_month[month]

        pred_df_month = pd.DataFrame(
            month_predictions, index=month_timestamps, columns=month_symbols
        )
        pred_dfs.append(pred_df_month)

    # 拼接所有月份（不同月份的列可能不同）
    pred_df_all = pd.concat(pred_dfs, axis=0)
    pred_df_all.to_csv(os.path.join(output_dir, "predictions.csv"))

    # 保存IC序列等
    ic_series = evaluator.series_data["ic_values"]
    rankic_series = evaluator.series_data["rankic_values"]
    long_short_series = evaluator.series_data["long_short_returns"]

    ic_series.to_csv(os.path.join(output_dir, "ic_series.csv"))
    rankic_series.to_csv(os.path.join(output_dir, "rankic_series.csv"))
    long_short_series.to_csv(os.path.join(output_dir, "long_short_returns.csv"))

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
        logger.info(f"特征重要性已保存")
    except Exception as e:
        logger.warning(f"特征重要性保存失败: {e}")

    # 使用新的绘图接口
    try:
        test_months = sorted(symbols_by_month.keys())[val_end_month:]
        avg_test_symbols = int(np.mean([len(symbols_by_month[m]) for m in test_months]))

        evaluator.plot_analysis(
            output_path=os.path.join(output_dir, "comprehensive_analysis.png"),
            title=f"LightGBM V2 Model (Dynamic Pool)\nFactors: {len(factors)}, Avg Test Symbols: {avg_test_symbols}",
            test_evaluator=None,
            frequency=frequency,
            start_month=start_month,
            end_month=end_month,
        )
        logger.info(f"综合分析图表已保存")
    except Exception as e:
        logger.warning(f"综合分析图绘制失败: {e}")

    # 绘制训练曲线
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 训练信息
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
        logger.info(f"训练分析图表已保存")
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
    ========== LightGBM V2 模型测试（动态标的池）==========

    与 lgbm_cs.py 的区别：
    1. 支持每个月不同的标的数量（动态上市）
    2. 使用 symbols_file_path 而不是固定的 symbols 列表
    3. 添加 top_symbols_by_amount 参数
    4. 训练时只使用有效样本

    =====================================
    """
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # 测试参数
    factor_df = pd.read_csv(config.all_llm_factors_cs_full)
    test_factors = factor_df["expression"].tolist()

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
    delay_month = 3
    top_symbols_by_amount = 100
    model_name = f"binance_dynamic_top_{top_symbols_by_amount}_30m"

    symbols_file_path = config.binance_symbols_file_path
    fixed_symbols = get_symbols_listed_before_month_from_file(
        config.binance_symbols_file_path, start_month, 3
    )
    # print(fixed_symbols[-10:])
    # fixed_symbols = fixed_symbols[:50]
    # print(fixed_symbols[-10:])
    # LightGBM 参数
    lgbm_params = {
        "objective": "regression",
        "metric": "mse",
        "boosting_type": "gbdt",
        "num_leaves": 63,
        "max_depth": 8,
        "learning_rate": 0.01,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "min_child_samples": 20,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
    }

    # 使用方式1: 动态标的池（按上市时间和成交额筛选）
    result = run_lgbm_experiment_v2(
        factors=test_factors,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        ret_frequency=ret_frequency,
        symbols_file_path=symbols_file_path,
        delay_month=delay_month,
        top_symbols_by_amount=top_symbols_by_amount,
        fixed_symbols=fixed_symbols,
        lgbm_params=lgbm_params,
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        seg_num=seg_num,
        fee_rate=fee_rate,
        output_dir=config.outputdir + f"/model/lgbm_cs_v2/{model_name}",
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
