"""
OKX 历史交易数据下载脚本

使用 OKX 公开 API /api/v5/public/market-data-history 下载历史逐笔交易数据
支持:
- module=1: Tick-by-tick trade history (逐笔交易)
- instType=SWAP: 永续合约
- dateAggrType: daily/monthly

API 限制:
- 频率限制: 5 requests per 2 seconds
- 最大时间跨度: daily 模式 20 天, monthly 模式 20 个月
- 数据可用性: T+2

时区说明:
- module 1, 2, 3: UTC+8
- module 4, 5, 6 (orderbook): UTC+0
"""

import os
import sys
import time
import requests
import zipfile
import io
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import polars as pl
from tqdm import tqdm

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.helper import (
    trades_loss_ratio_pl,
    load_symbols_with_listing_date,
    get_symbols_listed_before_month,
    get_symbols_listed_before_month_from_file,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


# ============================================================================
# 数据处理工具函数
# ============================================================================


def normalize_columns(df: pl.DataFrame) -> pl.DataFrame:
    """标准化列名（处理中文表头等问题）"""
    # 可能的列名映射
    column_mapping = {
        # 英文
        "instrument_name": "instrument_name",
        "trade_id": "trade_id",
        "side": "side",
        "price": "price",
        "size": "size",
        "created_time": "created_time",
        # 可能的中文
        "交易对": "instrument_name",
        "成交ID": "trade_id",
        "方向": "side",
        "价格": "price",
        "数量": "size",
        "时间": "created_time",
    }

    # 重命名列
    rename_dict = {}
    for col in df.columns:
        col_lower = col.lower().strip()
        for key, value in column_mapping.items():
            if key.lower() in col_lower or col_lower in key.lower():
                rename_dict[col] = value
                break

    if rename_dict:
        df = df.rename(rename_dict)

    return df


def process_trades_df(df: pl.DataFrame) -> pl.DataFrame:
    """
    处理交易数据 DataFrame，转换为标准格式

    标准格式列:
    - timestamp: datetime (UTC)
    - id: int64
    - price: float64
    - qty: float64
    - quote_qty: float64
    - is_buyer_maker: bool
    """
    # 标准化列名
    df = normalize_columns(df)

    # 转换时间戳
    if "created_time" in df.columns:
        df = df.with_columns(
            pl.from_epoch("created_time", time_unit="ms")
            .dt.replace_time_zone("UTC")
            .alias("timestamp")
        )
        df = df.drop("created_time")

    # 重命名列
    if "trade_id" in df.columns:
        df = df.rename({"trade_id": "id"})
    if "size" in df.columns:
        df = df.rename({"size": "qty"})

    # 转换 side 为 is_buyer_maker
    if "side" in df.columns:
        df = df.with_columns(
            pl.when(pl.col("side").str.to_lowercase() == "sell")
            .then(True)
            .otherwise(False)
            .alias("is_buyer_maker")
        )
        df = df.drop("side")

    # 删除 instrument_name 列（如果存在）
    if "instrument_name" in df.columns:
        df = df.drop("instrument_name")

    # 确保数值类型正确
    if "price" in df.columns:
        df = df.with_columns(pl.col("price").cast(pl.Float64))
    if "qty" in df.columns:
        df = df.with_columns(pl.col("qty").cast(pl.Float64))

    # 计算 quote_qty
    if "price" in df.columns and "qty" in df.columns:
        df = df.with_columns((pl.col("price") * pl.col("qty")).alias("quote_qty"))

    # 选择并排序列
    required_columns = [
        "timestamp",
        "id",
        "price",
        "qty",
        "quote_qty",
        "is_buyer_maker",
    ]
    available_columns = [c for c in required_columns if c in df.columns]
    df = df.select(available_columns)

    # 按 id 排序
    if "id" in df.columns:
        df = df.sort("id")

    return df


def convert_symbol_to_inst_family(symbol: str) -> str:
    """
    将通用 symbol 格式转换为 OKX inst_family 格式

    Args:
        symbol: 如 'BTCUSDT' 或 'BTC-USDT'

    Returns:
        OKX inst_family 格式，如 'BTC-USDT'
    """
    # 已经是 OKX 格式
    if "-" in symbol:
        # 移除 -SWAP 后缀（如果有）
        return symbol.replace("-SWAP", "")

    # Binance 格式转换
    if symbol.endswith("USDT"):
        base = symbol[:-4]
        return f"{base}-USDT"
    elif symbol.endswith("USDC"):
        base = symbol[:-4]
        return f"{base}-USDC"
    else:
        return symbol


# ============================================================================
# API 请求函数
# ============================================================================

BASE_URL = "https://www.okx.com/api/v5/public/market-data-history"
RATE_LIMIT_DELAY = 0.5  # 5 requests per 2 seconds


def get_download_urls_for_month(
    symbols: list[str],
    month: str,
    module: int = 1,
) -> list[dict]:
    """
    获取某月所有交易对的下载链接

    Args:
        symbols: 交易对列表，如 ['BTCUSDT', 'ETHUSDT']
        month: 月份字符串，格式 'YYYYMM'
        module: 数据模块类型，1=逐笔交易

    Returns:
        下载信息列表，每个元素包含 url, filename, inst_family, date_ts, size_mb, symbol
    """
    # 解析月份
    year = int(month[:4])
    month_num = int(month[4:6])

    # 计算月份的开始和结束时间
    begin = datetime(year, month_num, 1)
    if month_num == 12:
        end = datetime(year + 1, 1, 1) - timedelta(days=1)
    else:
        end = datetime(year, month_num + 1, 1) - timedelta(days=1)

    # 转换 symbol 格式
    inst_families = [convert_symbol_to_inst_family(s) for s in symbols]
    inst_family_list = ",".join(inst_families)

    # 转换时间戳 (毫秒)
    begin_ts = int(begin.timestamp() * 1000)
    end_ts = int(end.timestamp() * 1000)

    params = {
        "module": str(module),
        "instType": "SWAP",
        "instFamilyList": inst_family_list,
        "dateAggrType": "monthly",
        "begin": str(begin_ts),
        "end": str(end_ts),
    }

    # 设置代理
    proxies = None
    if config.proxy_url:
        proxies = {"http": config.proxy_url, "https": config.proxy_url}

    logger.info(f"请求月份 {month} 的下载链接，交易对: {inst_family_list}")

    try:
        resp = requests.get(
            BASE_URL,
            params=params,
            proxies=proxies,
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()

        if data["code"] != "0":
            logger.error(f"API 返回错误: {data}")
            return []

        # 解析响应
        download_list = []
        for item in data.get("data", []):
            for detail in item.get("details", []):
                inst_family = detail.get("instFamily", "")
                # 找到对应的原始 symbol
                original_symbol = None
                for s in symbols:
                    if convert_symbol_to_inst_family(s) == inst_family:
                        original_symbol = s
                        break

                for group_detail in detail.get("groupDetails", []):
                    download_list.append(
                        {
                            "url": group_detail["url"],
                            "filename": group_detail["filename"],
                            "inst_family": inst_family,
                            "symbol": original_symbol or inst_family.replace("-", ""),
                            "date_ts": group_detail["dateTs"],
                            "size_mb": float(group_detail["sizeMB"]),
                        }
                    )

        logger.info(f"获取到 {len(download_list)} 个下载链接")
        return download_list

    except requests.RequestException as e:
        logger.error(f"请求失败: {e}")
        return []


# ============================================================================
# 下载和转换函数 (与 trades_pl.py 接口对齐)
# ============================================================================


def download_and_convert_trades_for_month(
    base_path: str,
    month: str,
    symbol: str,
    force_download: bool = False,
) -> bool:
    """
    通过 OKX API 下载某一个月的 trades 数据并转换为 parquet 格式

    Args:
        base_path: 保存数据的基础路径
        month: 月份 (格式: YYYYMM)
        symbol: 交易对名称 (如 'BTCUSDT')
        force_download: 是否强制重新下载

    Returns:
        bool: 下载是否成功
    """
    # 创建目录结构: base_path/{month}/{symbol}.parquet
    trades_path = os.path.join(base_path, month)
    os.makedirs(trades_path, exist_ok=True)

    # 检查文件是否存在
    file_path = os.path.join(trades_path, f"{symbol}.parquet")
    not_finish_flag_file = file_path + ".not_finish"

    if (
        (not force_download)
        and (not os.path.exists(not_finish_flag_file))
        and os.path.exists(file_path)
    ):
        # 使用 schema 检查所有需要的列是否存在
        required_columns = {
            "id",
            "price",
            "qty",
            "quote_qty",
            "is_buyer_maker",
            "timestamp",
        }
        try:
            schema = pl.read_parquet_schema(file_path)
            existing_columns = set(schema.keys())
            missing_cols = required_columns - existing_columns
            if missing_cols:
                logger.warning(f"文件 {file_path} 缺少列: {missing_cols}，将重新下载。")
            else:
                logger.info(f"Trades文件已存在且所有列齐全: {file_path}")
                return True
        except Exception as e:
            logger.warning(
                f"读取已有Parquet文件schema失败({file_path}): {e}，将重新下载。"
            )

    # 创建标记文件，表示正在下载
    with open(not_finish_flag_file, "w") as f:
        f.write(f"正在下载 {symbol} {month} 的trades数据...")

    try:
        # 获取下载链接
        download_list = get_download_urls_for_month([symbol], month)

        if not download_list:
            logger.warning(f"未找到 {symbol} {month} 的下载链接")
            os.remove(not_finish_flag_file)
            return False

        # 找到对应 symbol 的下载链接
        target_item = None
        for item in download_list:
            if item["symbol"] == symbol:
                target_item = item
                break

        if not target_item:
            logger.warning(f"下载列表中未找到 {symbol} 的数据")
            os.remove(not_finish_flag_file)
            return False

        url = target_item["url"]
        logger.info(f"开始下载 {symbol} {month} 的trades数据: {url}")

        # 设置代理
        proxies = None
        if config.proxy_url:
            proxies = {"http": config.proxy_url, "https": config.proxy_url}

        # 下载文件
        response = requests.get(url, proxies=proxies, timeout=600)
        response.raise_for_status()

        # 解压并读取 CSV 数据
        with zipfile.ZipFile(io.BytesIO(response.content)) as zip_file:
            csv_files = [f for f in zip_file.namelist() if f.endswith(".csv")]
            if not csv_files:
                raise FileNotFoundError(f"ZIP 文件中没有 CSV 文件")

            csv_filename = csv_files[0]
            with zip_file.open(csv_filename) as csv_file:
                # 读取 CSV 内容
                csv_content = csv_file.read()

                # 处理可能的中文表头问题
                try:
                    df = pl.read_csv(io.BytesIO(csv_content))
                except Exception as e:
                    logger.warning(f"读取 CSV 失败，尝试跳过表头: {e}")
                    lines = csv_content.decode("utf-8", errors="ignore").split("\n")
                    header_idx = 0
                    for i, line in enumerate(lines[:5]):
                        if "trade_id" in line.lower() or "instrument" in line.lower():
                            header_idx = i
                            break
                    clean_content = "\n".join(lines[header_idx:])
                    df = pl.read_csv(io.StringIO(clean_content))

        # 数据预处理
        df = process_trades_df(df)

        # 检查时间戳是否递增
        if "timestamp" in df.columns and not df["timestamp"].is_sorted():
            logger.warning("时间戳列不是递增的，正在按id排序...")
            df = df.sort("id")

        # 计算数据丢失率
        loss_ratio = trades_loss_ratio_pl(df)

        # 保存为 parquet 格式
        df.write_parquet(file_path, compression="zstd")

        # 删除标记文件
        os.remove(not_finish_flag_file)

        logger.info(
            f"成功保存trades数据到 {file_path}, "
            f"数据量: {len(df)} 条, 数据丢失比例: {loss_ratio:.8f}"
        )
        return True

    except requests.exceptions.RequestException as e:
        logger.error(f"网络下载 {symbol} {month} trades数据失败: {e}")
        return False
    except Exception as e:
        logger.error(f"处理 {symbol} {month} trades数据失败: {e}")
        return False


# ============================================================================
# 批量下载函数 (与 trades_pl.py 接口对齐)
# ============================================================================


def download_trades_by_month(
    base_path: str,
    start_month: str,
    end_month: str,
    symbols: list[str],
    force_download: bool = False,
):
    """
    按月并行下载多个 symbols 的 trades 数据 (通过 OKX API)

    Args:
        base_path: 保存数据的基础路径
        start_month: 起始月份 (格式: YYYYMM)
        end_month: 结束月份 (格式: YYYYMM)
        symbols: 交易对列表
        force_download: 是否强制重新下载
    """
    # 解析起始月份和结束月份
    start_year = int(start_month[:4])
    start_month_num = int(start_month[4:6])
    end_year = int(end_month[:4])
    end_month_num = int(end_month[4:6])

    # 生成所有需要下载的月份
    months = []
    current_year = start_year
    current_month = start_month_num

    while current_year < end_year or (
        current_year == end_year and current_month <= end_month_num
    ):
        months.append(f"{current_year}{current_month:02d}")
        if current_month == 12:
            current_year += 1
            current_month = 1
        else:
            current_month += 1

    logger.info(f"准备下载 {len(symbols)} 个交易对，{len(months)} 个月的trades数据")
    logger.info(f"月份范围: {months}")
    logger.info(f"交易对: {symbols}")

    # 构建任务列表
    tasks = [(month, symbol) for month in months for symbol in symbols]

    failed_tasks = 0
    completed_tasks = 0

    with ThreadPoolExecutor(max_workers=1) as executor:
        futures = {
            executor.submit(
                download_and_convert_trades_for_month,
                base_path,
                month,
                symbol,
                force_download,
            ): (month, symbol)
            for month, symbol in tasks
        }

        for future in tqdm(as_completed(futures), total=len(futures), desc="下载进度"):
            month, symbol = futures[future]
            try:
                success = future.result()
                if success:
                    completed_tasks += 1
                else:
                    failed_tasks += 1
            except Exception as e:
                logger.error(f"任务失败 {symbol} {month}: {e}")
                failed_tasks += 1

    logger.info(f"下载完成: 成功 {completed_tasks} 个，失败 {failed_tasks} 个")


def download_trades_by_month_with_listing_filter(
    base_path: str,
    start_month: str,
    end_month: str,
    symbols_file_path: str,
    force_download: bool = False,
    delay_month: int = 0,
):
    """
    按月下载 trades 数据，每个月只下载在该月1号之前上市的币的数据

    Args:
        base_path: 保存数据的基础路径
        start_month: 起始月份 (格式: YYYYMM)
        end_month: 结束月份 (格式: YYYYMM)
        symbols_file_path: symbols.csv 文件路径
        force_download: 是否强制重新下载
        delay_month: 上市延迟月数，只聚合上市超过 delay_month 之后的数据
    """
    # 加载 symbols 及其上市日期
    logger.info(f"正在从 {symbols_file_path} 加载symbols及上市日期信息...")
    symbols_df = load_symbols_with_listing_date(symbols_file_path)
    logger.info(f"成功加载 {len(symbols_df)} 个交易对信息")

    # 解析起始月份和结束月份
    start_year = int(start_month[:4])
    start_month_num = int(start_month[4:6])
    end_year = int(end_month[:4])
    end_month_num = int(end_month[4:6])

    # 生成所有需要下载的月份
    months = []
    current_year = start_year
    current_month = start_month_num

    while current_year < end_year or (
        current_year == end_year and current_month <= end_month_num
    ):
        months.append(f"{current_year}{current_month:02d}")
        if current_month == 12:
            current_year += 1
            current_month = 1
        else:
            current_month += 1

    logger.info(f"准备处理 {len(months)} 个月的数据")
    logger.info(f"月份范围: {months}")

    # 对每个月份，获取符合条件的 symbols 并下载
    for month in months:
        # 获取在该月1号之前上市的 symbols
        month_symbols = get_symbols_listed_before_month(symbols_df, month, delay_month)

        logger.info(f"\n处理月份 {month}:")
        logger.info(f"  符合条件的交易对数量: {len(month_symbols)}")
        logger.info(f"  交易对列表: {month_symbols}")

        if not month_symbols:
            logger.warning(f"月份 {month} 没有符合条件的交易对，跳过")
            continue

        failed_tasks = 0
        completed_tasks = 0

        with ThreadPoolExecutor(max_workers=1) as executor:
            futures = {
                executor.submit(
                    download_and_convert_trades_for_month,
                    base_path,
                    month,
                    symbol,
                    force_download,
                ): symbol
                for symbol in month_symbols
            }

            for future in tqdm(
                as_completed(futures), total=len(futures), desc=f"下载 {month} 进度"
            ):
                symbol = futures[future]
                try:
                    success = future.result()
                    if success:
                        completed_tasks += 1
                    else:
                        failed_tasks += 1
                except Exception as e:
                    logger.error(f"任务失败 {symbol}: {e}")
                    failed_tasks += 1

        logger.info(
            f"月份 {month} 下载完成: 成功 {completed_tasks} 个，失败 {failed_tasks} 个"
        )

    logger.info(f"\n所有月份下载完成！")


# ============================================================================
# 主入口
# ============================================================================

if __name__ == "__main__":
    # 构建保存路径: {datadir}/okx/futures/trades/origin/
    base_path = os.path.join(config.datadir, "okx", "futures", "trades", "origin")

    # 获取 symbols.csv 文件路径
    symbols_file_path = config.okx_symbols_file_path
    start_month = "202406"
    end_month = "202411"
    force_download = False
    delay_month = 0

    # 方法一：使用上市日期过滤下载（推荐）
    # download_trades_by_month_with_listing_filter(
    #     base_path=base_path,
    #     start_month=start_month,
    #     end_month=end_month,
    #     symbols_file_path=symbols_file_path,
    #     delay_month=delay_month,
    #     force_download=force_download,
    # )

    # 方法二：传统方式，固定 symbols 列表下载
    symbols = get_symbols_listed_before_month_from_file(
        symbols_file_path, start_month, 0
    )
    print(f"符合条件的交易对: {len(symbols)} 个")
    symbols = symbols[:50]  # 测试时只下载交易量前50的币

    download_trades_by_month(
        base_path=base_path,
        start_month=start_month,
        end_month=end_month,
        symbols=symbols,
        force_download=force_download,
    )
