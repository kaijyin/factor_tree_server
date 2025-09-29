import os
import sys
import pandas as pd
import zipfile
import io
from datetime import datetime, timedelta
import logging
from tqdm import tqdm
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import functools

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from util.helper import trades_loss_ratio

logger = logging.getLogger(__name__)

def process_single_file(args):
    """
    处理单个文件的函数

    Args:
        args: (symbol, date_str, source_dir, target_base_path) 元组

    Returns:
        tuple: (success, skipped, error, message)
    """
    symbol, date_str, source_dir, target_base_path = args

    try:
        # 解析日期
        date_obj = datetime.strptime(date_str, "%Y%m%d")
        year = date_obj.year
        month = date_obj.month
        day = date_obj.day

        # 跳过未来日期
        if date_obj > datetime.now():
            return (0, 1, 0, f"跳过未来日期: {date_str}")

        # 构建源文件名模式
        source_pattern = f"{symbol}-trades-{year}-{month:02d}-{day:02d}.zip"
        source_file = os.path.join(source_dir, source_pattern)
        if not os.path.exists(source_file):
            return (0, 1, 1, f"源文件不存在: {source_file}")

        # 创建目标目录结构
        month_str = f"{year}{month:02d}"
        target_month_dir = os.path.join(target_base_path, month_str)
        os.makedirs(target_month_dir, exist_ok=True)

        # 目标文件路径
        target_file = os.path.join(target_month_dir, f"{symbol}_{date_str}.parquet")
        not_finished_file = target_file + ".not_finished"

        # 检查目标文件是否已存在
        if os.path.exists(target_file) and (not os.path.exists(not_finished_file)):
            return (0, 1, 0, f"文件已存在: {target_file}")

        # 创建处理标记文件
        with open(not_finished_file, 'w') as f:
            f.write("copying...\n")

        try:
            # 处理zip文件
            with zipfile.ZipFile(source_file, 'r') as zip_ref:
                # 查找CSV文件
                csv_filename = f"{symbol}-trades-{year}-{month:02d}-{day:02d}.csv"

                if csv_filename not in zip_ref.namelist():
                    if os.path.exists(not_finished_file):
                        os.remove(not_finished_file)
                    return (0, 0, 1, f"ZIP文件中未找到CSV: {csv_filename}")

                # 定义CSV列名
                column_names = ["id", "price", "qty", "quote_qty", "time", "is_buyer_maker"]
                # 先读取前几行检测是否有header
                with zip_ref.open(csv_filename) as csv_file:
                    first_line = csv_file.readline().decode('utf-8').strip()

                # 检查第一行是否是header
                has_header = (
                    'id' in first_line and
                    'price' in first_line and
                    'time' in first_line and
                    'is_buyer_maker' in first_line
                )

                # 读取CSV数据
                with zip_ref.open(csv_filename) as csv_file:
                    if has_header:
                        # 有header，跳过第一行
                        df = pd.read_csv(csv_file, names=column_names, skiprows=1, dtype={                        "id": int,
                        "price": float,
                        "qty": float,
                        "quote_qty": float,
                        "time": int,
                        "is_buyer_maker": bool})
                    else:
                        # 无header
                        df = pd.read_csv(csv_file, header=None, names=column_names, dtype={
                                                    "id": int,
                        "price": float,
                        "qty": float,
                        "quote_qty": float,
                        "time": int,
                        "is_buyer_maker": bool
                        })



                # 检查数据是否为空
                if len(df) == 0:
                    if os.path.exists(not_finished_file):
                        os.remove(not_finished_file)
                    return (0, 0, 1, f"空数据文件: {source_file}")

                # 数据预处理
                if 'time' in df.columns:
                    df["timestamp"] = pd.to_datetime(df["time"], unit="ms", utc=True)
                    df = df.drop("time", axis=1)
                else:
                    if os.path.exists(not_finished_file):
                        os.remove(not_finished_file)
                    return (0, 0, 1, f"数据缺少time列: {source_file}")

                # 重新排序列
                expected_columns = ["timestamp", "id", "price", "qty", "quote_qty", "is_buyer_maker"]
                available_columns = [col for col in expected_columns if col in df.columns]

                if len(available_columns) < 4:
                    if os.path.exists(not_finished_file):
                        os.remove(not_finished_file)
                    return (0, 0, 1, f"数据列不完整: {source_file}")

                df = df[available_columns]
                df = df.set_index("timestamp")

                # 检查时间戳排序
                if not df.index.is_monotonic_increasing:
                    df = df.sort_index()

                # 计算数据质量
                try:
                    loss_ratio = trades_loss_ratio(df)
                except Exception:
                    loss_ratio = 0.0

                # 保存为parquet格式
                df.to_parquet(target_file, compression="zstd", index=True)

                # 删除标记文件
                if os.path.exists(not_finished_file):
                    os.remove(not_finished_file)

                logger.debug(f"成功处理文件: {target_file}, 数据量: {len(df)}, 丢失率: {loss_ratio:.6f}")

                return (1, 0, 0, f"成功处理: {symbol}_{date_str}, 数据量: {len(df)}, 丢失率: {loss_ratio:.6f}")

        except zipfile.BadZipFile:
            if os.path.exists(not_finished_file):
                os.remove(not_finished_file)
            return (0, 0, 1,source_file)
        except Exception as e:
            if os.path.exists(not_finished_file):
                os.remove(not_finished_file)
            return (0, 0, 1,source_file)

    except Exception as e:
        return (0, 0, 1, f"处理日期 {date_str} 失败: {e}")


def convert_existing_trades_data_parallel(
    source_dir: str = "/shared_folder/umargin",
    target_base_path: str = None,
    start_date: str = "20220101",
    end_date: str = "20250701",
    symbols: list = None,
    max_workers: int = None,
):
    """
    多进程并发转换现有的日级别trades数据到目标目录结构

    Args:
        source_dir: 源数据目录
        target_base_path: 目标基础路径
        start_date: 开始日期 YYYYMMDD
        end_date: 结束日期 YYYYMMDD
        symbols: 要处理的交易对列表
        max_workers: 最大并发进程数，None表示使用CPU核心数
    """
    if target_base_path is None:
        target_base_path = os.path.join(config.datadir, config.market_type, "trades", "origin")

    if symbols is None:
        symbols = config.symbols

    if max_workers is None:
        max_workers = min(mp.cpu_count(), 4)  # 限制最大进程数为8

    logger.info(f"开始多进程转换trades数据...")
    logger.info(f"源目录: {source_dir}")
    logger.info(f"目标目录: {target_base_path}")
    logger.info(f"日期范围: {start_date} - {end_date}")
    logger.info(f"交易对数量: {len(symbols)}")
    logger.info(f"最大并发进程数: {max_workers}")

    # 生成日期范围
    start_dt = datetime.strptime(start_date, "%Y%m%d")
    end_dt = datetime.strptime(end_date, "%Y%m%d")

    date_list = []
    current_dt = start_dt
    while current_dt <= end_dt:
        date_list.append(current_dt.strftime("%Y%m%d"))
        current_dt += timedelta(days=1)

    logger.info(f"需要处理的日期数量: {len(date_list)}")

    # 检查源目录
    if not os.path.exists(source_dir):
        raise FileNotFoundError(f"源目录不存在: {source_dir}")

    # 创建任务列表
    tasks = []
    for symbol in symbols:
        for date_str in date_list:
            tasks.append((symbol, date_str, source_dir, target_base_path))

    logger.info(f"总任务数: {len(tasks)}")

    # 统计计数器
    total_success = 0
    total_skipped = 0
    total_errors = 0

    # 按symbol分组统计
    symbol_stats = {symbol: {'success': 0, 'skipped': 0, 'errors': 0} for symbol in symbols}

    # 使用进程池并发处理
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_task = {executor.submit(process_single_file, task): task for task in tasks}

        # 使用tqdm显示进度
        with tqdm(total=len(tasks), desc="处理文件") as pbar:
            for future in as_completed(future_to_task):
                task = future_to_task[future]
                symbol = task[0]

                try:
                    success, skipped, error, message = future.result()

                    # 更新统计
                    total_success += success
                    total_skipped += skipped
                    total_errors += error

                    symbol_stats[symbol]['success'] += success
                    symbol_stats[symbol]['skipped'] += skipped
                    symbol_stats[symbol]['errors'] += error

                    # 只有错误时才打印详细信息
                    if error > 0:
                        logger.error(message)
                    elif success > 0:
                        logger.debug(message)

                except Exception as e:
                    logger.error(f"任务执行异常 {task}: {e}")
                    total_errors += 1
                    symbol_stats[symbol]['errors'] += 1

                pbar.update(1)

    # 打印各symbol的统计信息
    logger.info("=" * 80)
    logger.info("各交易对处理统计:")
    logger.info("-" * 80)
    logger.info(f"{'交易对':<15} {'成功':<8} {'跳过':<8} {'错误':<8} {'成功率':<10}")
    logger.info("-" * 80)

    for symbol in symbols:
        stats = symbol_stats[symbol]
        total_tasks = stats['success'] + stats['skipped'] + stats['errors']
        success_rate = (stats['success'] / total_tasks * 100) if total_tasks > 0 else 0

        logger.info(
            f"{symbol:<15} {stats['success']:<8} {stats['skipped']:<8} "
            f"{stats['errors']:<8} {success_rate:<10.2f}%"
        )

    # 总体统计
    logger.info("=" * 80)
    logger.info("总体处理统计:")
    logger.info(f"总成功: {total_success}")
    logger.info(f"总跳过: {total_skipped}")
    logger.info(f"总错误: {total_errors}")
    logger.info(f"总任务: {len(tasks)}")
    logger.info(f"成功率: {(total_success / len(tasks) * 100):.2f}%")
    logger.info(f"目标目录: {target_base_path}")


if __name__ == "__main__":
    # 执行转换（使用多进程）
    convert_existing_trades_data_parallel(
        source_dir="/data/shared_folder/umargin",
        start_date="20250101",
        end_date="20250629",
        symbols=config.symbols,
        max_workers=30  # 可以根据机器配置调整
    )


    logger.info("脚本执行完成!")