import os
import config
import pandas as pd
from typing import List, Dict
from tqdm import tqdm
from load_data.factor_loader import (
    load_factor_mapping,
    get_factor_data_by_month,
    get_factor_data_by_day,
)
from factor_helper import calculate_new_factor_corr
from dump_data.factors import sync_factors_by_month
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),  # 输出到终端
        logging.FileHandler(
            os.path.join(config.logdir, "feature_bt.log")
        ),  # 输出到日志文件
    ],
)
logger = logging.getLogger(__name__)


def filter_new_feature(
    new_expression: str, input_csv_path: str, correlation_threshold: float = 0.8
) -> str:
    """
    检查新因子与现有因子的相关性是否低于阈值。

    参数:
        new_expression: 新因子表达式。
        input_csv_path: 包含现有因子表达式的 CSV 文件路径。
        correlation_threshold: 相关性阈值，低于该值则认为相关性较低。

    返回:
      str:success 表示通过,否则返回和那个表达式的相关性
    """
    # 读取现有因子表达式
    df = pd.read_csv(input_csv_path)
    existing_expressions = df["expression"].tolist()

    # 配置参数
    symbols = config.symbols
    start_date = config.factor_start_month
    end_date = config.factor_end_month
    frequency = config.frequency
    base_path = os.path.join(
        config.datadir, config.market_type, "kline"
    )  # 因子文件路径

    msg = "success"
    # 调用 calculate_new_factor_corr 计算新因子与现有因子的相关性
    correlation_results = calculate_new_factor_corr(
        new_expression,
        symbols,
        existing_expressions,
        start_date,
        end_date,
        frequency,
        base_path,
    )

    if not correlation_results:
        msg = f"无法计算新因子 {new_expression} 的相关性，可能是数据不足。"
        logger.warning(msg)
        return msg

    # 检查相关性是否低于阈值
    for expression, corr in correlation_results.items():
        # 排除本身的相关性,只计算和其他因子的相关性
        if expression != new_expression and abs(corr) >= correlation_threshold:
            msg = f"新因子 {new_expression} 与因子 {expression} 的相关性为 {corr}，高于阈值 {correlation_threshold}。"
            logger.info(msg)
            return msg

    logger.info(
        f"新因子 {new_expression} 与所有现有因子的相关性均低于阈值 {correlation_threshold}。"
    )
    return msg


def remove_feature(
    expression: str,
    input_csv_path: str,
) -> bool:
    """
    从CSV文件中删除指定表达式的特征

    Args:
        expression: 要删除的因子表达式
        input_csv_path: CSV文件路径

    Returns:
        bool: 是否成功删除
    """
    # 检查CSV文件是否存在
    if not os.path.exists(input_csv_path):
        logger.error(f"CSV文件未找到: {input_csv_path}")
        return False

    try:
        # 读取现有CSV文件
        df = pd.read_csv(input_csv_path)

        # 检查表达式是否存在
        if expression not in df["expression"].values:
            logger.warning(f"指定的表达式不存在于CSV文件中: {expression}")
            return False

        # 记录删除前的行数
        rows_before = len(df)

        # 删除匹配的行
        df = df[df["expression"] != expression]

        # 记录删除后的行数
        rows_after = len(df)
        rows_removed = rows_before - rows_after

        # 保存更新后的DataFrame
        df.to_csv(input_csv_path, index=False)

        logger.info(f"已从文件 {input_csv_path} 中删除表达式 '{expression}'")
        logger.info(f"删除了 {rows_removed} 行数据")

        return True

    except Exception as e:
        logger.error(f"删除特征时发生错误: {e}")
        return False


def add_new_feature_seg_sharpe(
    new_expression: str, seg_sharpe: list, input_csv_path: str
):
    """
    将新因子表达式添加到 CSV 文件中，如果表达式已存在则更新其分层收益。

    Args:
        new_expression: 因子表达式
        seg_sharpe: 分层收益列表
        input_csv_path: CSV文件路径

    """
    import pandas as pd
    import os

    # 检查文件是否存在
    if os.path.exists(input_csv_path):
        # 读取现有CSV文件
        try:
            df = pd.read_csv(input_csv_path)
        except Exception as e:
            print(f"读取CSV文件出错: {e}")
            # 如果读取失败，创建新的DataFrame
            df = pd.DataFrame(columns=["expression"])
    else:
        # 文件不存在，创建新的DataFrame
        df = pd.DataFrame(columns=["expression"])

    # 创建新行数据
    new_row = {"expression": new_expression}

    # 添加分层收益
    for i, sharpe in enumerate(seg_sharpe):
        group_name = f"group_{i+1}_sharpe"
        new_row[group_name] = sharpe

    # 检查表达式是否已存在
    expression_exists = False
    if "expression" in df.columns:
        expression_exists = (df["expression"] == new_expression).any()

    if expression_exists:
        # 更新已存在的行
        idx = df.index[df["expression"] == new_expression].tolist()[0]
        for col, value in new_row.items():
            df.at[idx, col] = value
        print(f"更新表达式: {new_expression} 的分层收益")
    else:
        # 添加新行
        df_new_row = pd.DataFrame([new_row])
        df = pd.concat([df, df_new_row], ignore_index=True)
        print(f"添加新表达式: {new_expression}")

    # 保存到CSV文件
    try:
        df.to_csv(input_csv_path, index=False)
    except Exception as e:
        print(f"保存CSV文件失败: {e}")


def add_new_feature(
    new_expression: str,
    input_csv_path: str,
    reason: str,
    ic: float,
    ir: float,
    seg_sharpe: list,
    nan_ratio: float,
    start_date: str,
    end_date: str,
    frequency: str,
    ret_frequency: str,
    interval_days: int,
    delete: bool,
    timestamp: str,
):
    """
    将新因子表达式添加到 CSV 文件中。

    参数:
        new_expression: 新因子表达式。
        input_csv_path: CSV 文件路径。
        reason: 新因子设计的原因或描述。
        ic: 因子 IC 值。
        ir: 因子 IR 值。
        seg_sharpe: 因子分层夏普比率列表，包含 bot_sharpe 和 top_sharpe。
        nan_ratio: 因子缺失值比例。
        start_date: 因子起始日期（格式：YYYYMMDD）。
        end_date: 因子结束日期（格式：YYYYMMDD）。
        frequency: 因子频率，例如 "1m"。
        ret_frequency: 收益频率，例如 "30m"。
        interval_days: 因子间隔天数。
        delete: 是否标记为删除，默认为 False。
        timestamp: 添加因子的时间戳。
    """
    # 检查 CSV 文件是否存在
    if not os.path.exists(input_csv_path):
        raise FileNotFoundError(f"CSV 文件未找到: {input_csv_path}")

    # 读取现有 CSV 文件
    df = pd.read_csv(input_csv_path)

    bot_sharpe = seg_sharpe[0]
    top_sharpe = seg_sharpe[-1]
    # 创建新因子记录
    new_feature = {
        "expression": new_expression,
        "reason": reason,
        "ic": round(float(ic), 4),
        "ir": round(float(ir), 4),
        "bot_sharpe": round(float(bot_sharpe), 4),
        "top_sharpe": round(float(top_sharpe), 4),
        "nan_ratio": round(float(nan_ratio), 4),
        "start_date": start_date,
        "end_date": end_date,
        "frequency": frequency,
        "ret_frequency": ret_frequency,
        "interval_days": interval_days,
        "delete": delete,
        "timestamp": timestamp,
    }
    # 检查新表达式是否已存在
    if new_expression in df["expression"].values:
        logger.warning(f"新因子表达式已存在于 {input_csv_path} 文件中")
        row_idx = df[df["expression"] == new_expression].index[0]
        # 注意:还是使用最初的原因
        new_feature["reason"] = df.at[row_idx, "reason"]
        # 更新除expression和reason之外的所有列
        for col, value in new_feature.items():
            # 根据列的数据类型进行转换
            column_dtype = df[col].dtype
            if column_dtype == "int64":
                # 确保整数类型列接收整数值
                df.at[row_idx, col] = int(value)
            elif column_dtype == "float64":
                # 确保浮点类型列接收浮点值并保留4位小数
                df.at[row_idx, col] = round(float(value), 4)
            else:
                # 其他类型不做特殊处理
                df.at[row_idx, col] = value

        df.to_csv(input_csv_path, index=False)
        logger.info(
            f"已更新因子 {new_expression} 的性能指标数据 ic: {ic}, ir: {ir}, ,bot_sharpe: {bot_sharpe}, top_sharpe: {top_sharpe} nan_ratio: {nan_ratio}"
        )
        return

    new_feature_df = pd.DataFrame([new_feature])
    # 使用 pd.concat 添加新因子
    df = pd.concat([df, new_feature_df], ignore_index=True)

    # 保存更新后的 CSV 文件
    df.to_csv(input_csv_path, index=False, encoding="utf-8")
    logger.info(f"新因子已添加到 CSV 文件: {input_csv_path} ")
    logger.info(
        f"新因子表达式: {new_expression} ic: {ic} ir: {ir}, bot_sharpe: {bot_sharpe}, top_sharpe: {top_sharpe}, nan_ratio: {nan_ratio}"
    )


def calculate_factors_corr_by_month(
    symbols: List[str],
    expressions: List[str],
    start_month: str,
    end_month: str,
    frequency: str,
    data_format: str = "parquet",
) -> pd.DataFrame:
    """
    按月获取因子数据并计算各因子之间的相关性矩阵（使用矩阵计算优化性能）

    Args:
        symbols: 交易标的列表
        expressions: 因子表达式列表
        start_month: 开始月份 (格式: YYYYMM)
        end_month: 结束月份 (格式: YYYYMM)
        frequency: 数据频率 (如 "1m")
        data_format: 数据格式 ("parquet" 或 "csv")

    Returns:
        pd.DataFrame: 平均相关性矩阵，索引和列都是因子表达式
    """
    logger.info(f"开始加载因子数据，因子表达式数量: {len(expressions)}")

    # 直接调用加载函数获取数据
    df = get_factor_data_by_month(
        expressions, symbols, start_month, end_month, frequency, data_format
    )

    if df.empty:
        logger.warning("未加载到任何因子数据")
        return pd.DataFrame()

    logger.info(f"成功加载因子数据，共 {len(df)} 行")

    # 获取因子映射，用于将列名映射回表达式
    expression_mapping = load_factor_mapping()
    # 创建反向映射：从索引映射到表达式
    idx_to_expr = {
        str(idx): expr
        for expr, idx in expression_mapping.items()
        if expr in expressions
    }

    # 存储每个symbol的相关性矩阵
    symbol_corr_matrices = []

    # 为每个symbol计算相关性矩阵
    for symbol in symbols:
        logger.info(f"正在计算symbol {symbol} 的因子相关性矩阵...")

        # 获取当前symbol的列名格式
        symbol_col_suffix = symbol.lower().replace("/", "_")

        # 提取当前symbol的所有因子列
        symbol_factor_cols = []
        symbol_factor_mapping = {}  # 列名到表达式的映射

        for col in df.columns:
            if col != "timestamp" and col.endswith(f"_{symbol_col_suffix}"):
                # 提取因子索引
                factor_idx = col.split("_")[0]
                if factor_idx in idx_to_expr:
                    symbol_factor_cols.append(col)
                    symbol_factor_mapping[col] = idx_to_expr[factor_idx]

        if len(symbol_factor_cols) < 2:
            logger.warning(
                f"Symbol {symbol} 的有效因子数量不足（{len(symbol_factor_cols)}），跳过"
            )
            continue

        # 提取当前symbol的因子数据
        symbol_data = df[symbol_factor_cols].copy()

        # 删除包含NaN的行
        symbol_data = symbol_data.dropna()

        if len(symbol_data) == 0:
            logger.warning(f"Symbol {symbol} 删除NaN后数据为空，跳过")
            continue

        logger.info(
            f"Symbol {symbol} 有效数据行数: {len(symbol_data)}, 因子数量: {len(symbol_factor_cols)}"
        )

        # 计算相关性矩阵
        corr_matrix = symbol_data.corr()

        # 将列名映射回表达式名称
        expr_corr_matrix = corr_matrix.copy()
        expr_corr_matrix.index = [
            symbol_factor_mapping[col] for col in corr_matrix.index
        ]
        expr_corr_matrix.columns = [
            symbol_factor_mapping[col] for col in corr_matrix.columns
        ]

        symbol_corr_matrices.append(expr_corr_matrix)
        logger.info(f"Symbol {symbol} 相关性矩阵计算完成")

    if not symbol_corr_matrices:
        logger.warning("没有计算出任何有效的相关性矩阵")
        return pd.DataFrame()

    # 确保所有矩阵具有相同的索引和列（处理不同symbol可能有不同因子的情况）
    all_expressions = set()
    for matrix in symbol_corr_matrices:
        all_expressions.update(matrix.index)
        all_expressions.update(matrix.columns)

    all_expressions = sorted(list(all_expressions))
    logger.info(f"所有symbol共包含 {len(all_expressions)} 个唯一因子表达式")

    # 重新索引所有矩阵，确保维度一致
    aligned_matrices = []
    for i, matrix in enumerate(symbol_corr_matrices):
        aligned_matrix = matrix.reindex(index=all_expressions, columns=all_expressions)
        aligned_matrices.append(aligned_matrix)
        logger.info(f"矩阵 {i+1} 重新索引完成，维度: {aligned_matrix.shape}")

    # 计算平均相关性矩阵
    logger.info("开始计算平均相关性矩阵...")

    # 使用numpy进行高效的矩阵平均计算
    import numpy as np

    # 将所有矩阵转换为numpy数组
    matrix_arrays = [matrix.values for matrix in aligned_matrices]

    # 计算平均值，忽略NaN值
    avg_corr_array = np.nanmean(matrix_arrays, axis=0)

    # 创建最终的相关性矩阵DataFrame
    final_corr_matrix = pd.DataFrame(
        avg_corr_array, index=all_expressions, columns=all_expressions
    )

    logger.info(f"平均相关性矩阵计算完成，维度: {final_corr_matrix.shape}")
    logger.info(f"相关性矩阵统计信息:")
    logger.info(f"  - 最大相关性: {final_corr_matrix.max().max():.4f}")
    logger.info(f"  - 最小相关性: {final_corr_matrix.min().min():.4f}")
    logger.info(f"  - 平均相关性: {final_corr_matrix.mean().mean():.4f}")

    return final_corr_matrix


def filter_corr_features(input_csv_path: str, correlation_threshold: float, force=True):
    """
    读取因子表达式文件，调用 factor_helper.py 的接口计算因子相关性，
    如果相关性矩阵文件已存在，则直接读取矩阵并输出，否则重新计算。

    参数:
        input_csv_path: 输入的 CSV 文件路径，包含因子表达式。
        correlation_threshold: 相关性阈值，超过该值的因子视为相关性强。

    返回:
        to_remove: 需要剔除的因子列表。
    """

    # 读取输入文件
    df = pd.read_csv(input_csv_path)
    logger.info(f"从 {input_csv_path} 读取了 {len(df)} 行数据")

    # 过滤掉已经标记为删除的特征
    if not force and "delete" in df.columns:
        active_df = df[df["delete"] == False].copy()
        logger.info(f"过滤后剩余 {len(active_df)} 个有效特征")
    else:
        active_df = df.copy()

    # 提取所有有效的表达式
    expressions = active_df["expression"].dropna().unique().tolist()
    logger.info(f"提取了 {len(expressions)} 个唯一表达式")

    # 读取 CSV 文件
    df = pd.read_csv(input_csv_path)
    expressions = df["expression"].tolist()
    symbols = ["DOGE/USDT"]
    start_month = config.start_month
    end_month = config.end_month
    frequency = config.frequency

    final_corr_matrices = calculate_factors_corr_by_month(
        symbols=symbols,
        expressions=expressions,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
    )

    # 找出相关性强的因子对
    to_remove = set()
    df = pd.read_csv(input_csv_path)  # 重新读取因子表达式文件
    expressions = df["expression"].tolist()
    for i, expr_i in enumerate(expressions):
        for j, expr_j in enumerate(expressions):
            if i >= j:
                continue  # 只检查上三角矩阵
            # print(abs(final_corr_matrix.loc[expr_i, expr_j]))
            if abs(
                final_corr_matrices.loc[expr_i, expr_j]
            ) > correlation_threshold and (
                (not to_remove.__contains__(expr_i))
                and (not to_remove.__contains__(expr_j))
            ):
                # 如果两个因子相关性强，剔除 IC 值较低的因子
                ic_i = df.loc[df["expression"] == expr_i, "ic"].values[0]
                ic_j = df.loc[df["expression"] == expr_j, "ic"].values[0]

                if abs(ic_i) < abs(ic_j):
                    to_remove.add(expr_i)
                else:
                    to_remove.add(expr_j)

    return list(to_remove)


# 示例调用
if __name__ == "__main__":

    input_csv_path = config.normalized_features_file_path
    correlation_threshold = config.correlation_threshold  # 相关性阈值

    to_remove = filter_corr_features(input_csv_path, correlation_threshold, force=False)

    df = pd.read_csv(input_csv_path)
    logger.info(
        f"需要剔除因子个数:{len(to_remove)} 剩余因子个数:{len(df) - len(to_remove)}"
    )
    # 打印需要剔除的因子
    logger.info("需要剔除的因子:")
    for factor in to_remove:
        logger.info(factor)
    # 增加 delete 列：标记需要剔除的因子为 True，其它为 False
    df["delete"] = df["expression"].apply(lambda x: x in to_remove)

    df.sort_values(
        by=["delete", "ic", "ir"],
        ascending=[True, False, False],
        inplace=True,
        key=lambda x: abs(x),
    )  # 按照 delete 列、ic 列和 ir 列排序

    # 保存更新后的 CSV 文件
    df.to_csv(input_csv_path, index=False, encoding="utf-8")
    logger.info(
        f"需要剔除因子个数:{len(to_remove)} 剩余因子个数:{len(df) - len(to_remove)}"
    )
    logger.info(f"原 CSV 文件已更新，修改 'delete' 列：{input_csv_path}")
