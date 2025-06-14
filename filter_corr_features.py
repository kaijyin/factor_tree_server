import os
import config
import pandas as pd
from factor_helper import calculate_new_factor_corr, calculate_factors_corr_by_month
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

    # 相关性矩阵文件路径
    corr_matrix_path = f"{config.featuresdir}/final_factor_correlation_matrix.csv"
    need_recalculate = True
    # 如果相关性矩阵文件已存在，检查是否包含所有最新的因子表达式
    if os.path.exists(corr_matrix_path):
        # 读取现有的相关性矩阵
        existing_corr_matrix = pd.read_csv(corr_matrix_path, index_col=0)
        # 检查矩阵是否包含所有表达式
        existing_expressions = existing_corr_matrix.index.tolist()
        missing_expressions = [
            expr for expr in expressions if expr not in existing_expressions
        ]

        if not missing_expressions:
            logger.info("现有相关性矩阵包含所有最新因子表达式，直接使用")
            final_corr_matrix = existing_corr_matrix
            need_recalculate = False

    if need_recalculate:
        # 读取 CSV 文件
        df = pd.read_csv(input_csv_path)
        expressions = df["expression"].tolist()
        symbols = config.symbols
        start_month = config.start_month
        end_month = config.end_month
        frequency = config.frequency

        # 调用 calculate_factors_corr 接口计算相关性
        symbol_corr_matrices = calculate_factors_corr_by_month(
            symbols=symbols,
            expressions=expressions,
            start_month=start_month,
            end_month=end_month,
            frequency=frequency,
        )

        if not symbol_corr_matrices:
            logger.warning("未能计算出相关性矩阵，可能是数据不足。")
            return []

        # 初始化最终相关性矩阵
        final_corr_matrix = pd.DataFrame(0, index=expressions, columns=expressions)

        # 遍历每个 symbol 的相关性矩阵，累加到最终矩阵
        valid_symbols = 0
        for symbol, corr_matrix in symbol_corr_matrices.items():
            if not corr_matrix.empty:
                final_corr_matrix += corr_matrix
                valid_symbols += 1
            else:
                logger.warning(f"Symbol {symbol} 的相关性矩阵为空，跳过。")

        # 取平均值
        if valid_symbols > 0:
            final_corr_matrix /= valid_symbols
        else:
            logger.warning("没有有效的相关性矩阵，无法计算最终结果。")
            return []

        # 保存最终相关性矩阵到 CSV 文件
        final_corr_matrix.to_csv(corr_matrix_path, encoding="utf-8")
        logger.info(f"最终相关性矩阵已保存到: {corr_matrix_path}")

    # 找出相关性强的因子对
    to_remove = set()
    df = pd.read_csv(input_csv_path)  # 重新读取因子表达式文件
    expressions = df["expression"].tolist()
    for i, expr_i in enumerate(expressions):
        for j, expr_j in enumerate(expressions):
            if i >= j:
                continue  # 只检查上三角矩阵
            if abs(final_corr_matrix.loc[expr_i, expr_j]) > correlation_threshold and (
                (not to_remove.__contains__(expr_i))
                and (not to_remove.__contains__(expr_j))
            ):
                # 如果两个因子相关性强，剔除 IC 值较低的因子
                ic_i = df.loc[df["expression"] == expr_i, "ic"].values[0]
                ic_j = df.loc[df["expression"] == expr_j, "ic"].values[0]
                bot_sharpe_j = df.loc[df["expression"] == expr_j, "bot_sharpe"].values[
                    0
                ]
                top_sharpe_j = df.loc[df["expression"] == expr_j, "top_sharpe"].values[
                    0
                ]
                sharpe_j = max(abs(bot_sharpe_j), abs(top_sharpe_j))
                ir_i = df.loc[df["expression"] == expr_i, "ir"].values[0]
                ir_j = df.loc[df["expression"] == expr_j, "ir"].values[0]
                bot_sharpe_i = df.loc[df["expression"] == expr_i, "bot_sharpe"].values[
                    0
                ]
                top_sharpe_i = df.loc[df["expression"] == expr_i, "top_sharpe"].values[
                    0
                ]
                if abs(ic_i * ir_i) < abs(ic_j * ir_j):
                    to_remove.add(expr_i)
                else:
                    to_remove.add(expr_j)

    return list(to_remove)


# 示例调用
if __name__ == "__main__":

    input_csv_path = config.normalized_features_file_path
    correlation_threshold = config.correlation_threshold  # 相关性阈值

    to_remove = filter_corr_features(input_csv_path, correlation_threshold,force=False)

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
