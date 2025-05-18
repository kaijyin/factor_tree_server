import os
import sys
import logging
import argparse
from datetime import datetime

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 导入K线下载和因子生成功能
from kline import download_by_month
from factors import sync_factors_by_month

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.logdir}/sync.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


def sync_all(
    sync_factor_file,
    start_month,
    end_month,
    factor_start_month,
    factor_end_month,
    symbols,
    frequency,
    data_format: str = "parquet",
    filter_deleted=True,
    force_download=False,
):
    """
    同步下载K线数据并生成因子数据

    Args:
        sync_factor_file: 因子数据文件路径
        start_month: K线数据起始日期
        end_month: K线数据结束日期
        symbols: 交易对列表
        frequency: 数据频率
        data_format: 数据格式 (parquet或csv)
        filter_deleted: 是否过滤已删除的因子
        force_download: 是否强制重新下载
    """

    logger.info(f"开始同步K线数据 ({start_month} 到 {end_month})...")
    base_path = os.path.join(config.datadir, config.market_type, "kline")
    download_by_month(
        base_path=base_path,
        start_month=start_month,
        end_month=end_month,
        symbols=symbols,
        timeframe=frequency,
        data_format=data_format,
        force_download=force_download,
    )
    logger.info("K线数据下载完成")

    # 步骤2：生成因子数据
    logger.info("开始生成因子数据...")
    sync_factors_by_month(
        csv_file=sync_factor_file,
        symbols=symbols,
        start_month=factor_start_month,
        end_month=factor_end_month,
        frequency=frequency,
        data_format=data_format,
        filter_deleted=filter_deleted,
        force_download=force_download,
        remove_others=False,  # 默认删除不在CSV中的因子
    )
    logger.info("因子数据生成完成")

    logger.info(f"全部同步任务完成 (K线 + 因子数据)")


def main():

    start_time = datetime.now()
    logger.info(f"开始同步任务 - {start_time}")

    try:
        sync_all(
            sync_factor_file=config.normalized_features_file_path,
            start_month=config.start_month,
            end_month=config.end_month,
            factor_start_month=config.factor_start_month,
            factor_end_month=config.factor_end_month,
            symbols=config.symbols,
            frequency=config.frequency,
            data_format=config.data_format,
            filter_deleted=config.filter_deleted,
            force_download=config.force_download,
        )

        end_time = datetime.now()
        duration = end_time - start_time
        logger.info(f"同步任务成功完成 - 耗时: {duration}")
    except Exception as e:
        logger.error(f"同步任务失败: {e}")
        import traceback

        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
