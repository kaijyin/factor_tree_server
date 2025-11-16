import os
import sys
import logging
import pandas as pd
import numpy as np
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.helper import get_month_range, create_complete_time_index

logger = logging.getLogger(__name__)

# 全局忽略 divide / invalid 的 RuntimeWarning
np.seterr(divide="ignore", invalid="ignore")


#     """自定义聚合函数，处理单个period的所有数据"""
#     result = {}
#     # TWAP计算（基于订单序号权重）
#     if len(prices) > 0:
#         weights = np.arange(1, len(prices) + 1, dtype=float)
#         result["trades_twap"] = np.dot(prices.to_numpy(dtype=float), weights) / (
#             len(prices) * (len(prices) + 1) / 2.0
#         )
#     else:
#         result["trades_twap"] = np.nan
#     # 只返回一行数据
#     return pd.Series(result)

# 支持的频率映射
FREQUENCY_MAP = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1H",
    "4h": "4H",
    "1d": "1D",
}

# 尺寸分桶配置
SIZE_BUCKET_LABELS = ["tiny", "small", "mid", "large", "huge"]
SIZE_BUCKET_QUANTILES = [0.10, 0.30, 0.80, 0.95]  # 分位阈值


def _base_output_columns() -> list[str]:
    # 1) 基础 OHLCV 与计数
    base = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "count",
        "buy_cnt",
        "sell_cnt",
        "buy_vol",
        "sell_vol",
        "buy_amt",
        "sell_amt",
    ]
    # 2) 期内描述统计
    stats = [
        "vwap",  # 成交量加权平均价
        "twap",  # 按成交顺序(1..n)加权的TWAP
        "vol_mean",
        "vol_std",
        "vol_skew",
        "vol_kurt",
        "vol_cv",  # vol_std / vol_mean 变异系数(Coefficient of variation)，越小越平稳，越大越集中
        "ret_cvwap",  # (close-1)/vwap
    ]
    # 3) 相关性
    corrs = [
        "pv_corr",  # 价格-成交量相关
        "p_acorr",  # 价格与时间顺序(1..n)相关,如果相关性强，说明趋势强,相关性弱，说明在震荡
        "ret_acorr",  # 收益的自相关
        "sign_acorr",  # 价格方向的自相关
    ]
    # 4) 均价/占比/不平衡
    mix = [
        "amt_imb",  # (买-卖)/(买+卖)
        "vol_imb",  # (买量-卖量)/(买量+卖量)
        "cnt_imb",  # (买笔-卖笔)/(买笔+卖笔)
        "upt_rt",  # 价格上涨比例, count of price increase / count
        "dir_swt_rt",  # 价格方向切换比例, count of price direction switch / (count-1)
        # 信息相关
        "pin",  # PIN (知情交易概率), (vol_imb/(1+trades_persecond))
    ]
    # 5) 波动/价差
    vola = [
        "ret_oc",  # close/open - 1
        "ret_rv",  # 已实现波动率
        "ret_skew",  # 成交价格变化偏度
        "ret_kurt",  # 成交价格变化峰度
        "hl_spread_pct",  # (high-low)/close
        "trend_strength",  # abs(close-open)/(high-low)趋势强度，接近1表示单边，接近0表示震荡
    ]
    # 6) 速度/流动性/离散度
    micro = [
        # 交易间隔相关
        "itv_mean",  # 平均交易间隔
        "itv_std",  # 交易间隔标准差,越大表示交易越集中，越小表示市场越平稳
        "itv_skew",  # 交易间隔偏度
        "itv_kurt",  # 交易间隔峰度
        # 交易速度相关
        "tps",  # count / period_seconds
        "amihud_illq",  # |ret_oc| / amount
        "p_impact",  # 价格冲击 = |ret| / sqrt(volume)
    ]

    return base + stats + corrs + mix + vola + micro


def _extend_output_columns_for_buckets() -> list[str]:
    cols: list[str] = []
    for b in SIZE_BUCKET_LABELS:
        cols += [
            # 汇总 - 桶名前置
            f"{b}_cnt",
            f"{b}_vol",
            f"{b}_amt",
            f"{b}_buy_cnt",
            f"{b}_sell_cnt",
            f"{b}_buy_vol",
            f"{b}_sell_vol",
            f"{b}_buy_amt",
            f"{b}_sell_amt",
            # 派生(分桶内或相对全体的比率/不平衡) - 桶名前置
            f"{b}_vwap",
            f"{b}_vol_rt",
            f"{b}_amt_rt",
            f"{b}_cnt_rt",
            f"{b}_vol_imb",
            f"{b}_amt_imb",
            f"{b}_cnt_imb",
        ]
    return cols


# 最终输出列（顺序即为输出文件列顺序）
OUTPUT_COLUMNS: list[str] = (
    _base_output_columns()
    + _extend_output_columns_for_buckets()
    + [
        # 跨桶集中度：对各桶成交量占比做熵
        "bkt_vol_entropy",
        "small_cluster_rt",  # 小单集中度，tiny+small占比
        "large_cluster_rt",  # 大单集中度，large+huge占比
    ]
)


def _load_trades_df(month: str, symbol: str) -> pd.DataFrame:
    origin_trades_base = os.path.join(
        config.datadir, config.market_type, "trades", "origin"
    )
    file_path = os.path.join(origin_trades_base, month, f"{symbol}.parquet")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到 trades 源文件: {file_path}")
    df = pd.read_parquet(file_path)

    # 确保timestamp列存在
    if "timestamp" not in df.columns:
        raise ValueError(f"{file_path} 缺少 timestamp 列")

    # 将timestamp列转换为datetime并设置为索引(仅用于处理)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.set_index("timestamp")

    if not df.index.is_monotonic_increasing:
        logger.error(f"{symbol} {month} 时间索引不连续，已排序")
        raise ValueError(f"{file_path} 时间索引不连续")

    # 数量
    vol_col = "qty"
    # 金额
    amt_col = "quote_qty"
    # 方向标签（isBuyerMaker: True => 卖方为taker，认为是"主动卖出"；False => 买方为taker，认为是"主动买入"）
    maker_col = "is_buyer_maker"

    # 最终标准化列
    df = df.copy()
    df["volume"] = df[vol_col].astype(float)
    df["amount"] = df[amt_col].astype(float)
    df["is_buyer_maker"] = df[maker_col].astype(bool)
    # 衍生列

    df["buy_cnt"] = np.where(df["is_buyer_maker"] == False, 1, 0)
    df["sell_cnt"] = np.where(df["is_buyer_maker"] == True, 1, 0)
    df["buy_vol"] = np.where(df["is_buyer_maker"] == False, df["volume"], 0.0)
    df["sell_vol"] = np.where(df["is_buyer_maker"] == True, df["volume"], 0.0)
    df["buy_amt"] = np.where(df["is_buyer_maker"] == False, df["amount"], 0.0)
    df["sell_amt"] = np.where(df["is_buyer_maker"] == True, df["amount"], 0.0)

    return df


# 如果我不知道这个字段有什么用，就不要加入进去
# 编写的字段不能只在这个k线或者下根有用，是可以求和，求平均,可以被聚合的
def _aggregate_to_frequency(month: str, symbol: str, frequency: str) -> pd.DataFrame:
    """按指定频率聚合trades数据"""
    if frequency not in FREQUENCY_MAP:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {list(FREQUENCY_MAP.keys())}"
        )

    df = _load_trades_df(month, symbol)
    pandas_freq = FREQUENCY_MAP[frequency]
    # 计算该频率对应的秒数，用于速度类指标
    period_seconds = int(pd.Timedelta(pandas_freq).total_seconds())

    df["ret"] = df["price"].pct_change()
    df["price_diff_sign"] = np.sign(df["price"].diff())
    # 计算交易间隔时间 (秒)
    df["interarrival"] = df.index.to_series().diff().dt.total_seconds()

    # 对齐到指定频率
    period = df.index.floor(pandas_freq)
    df["period"] = period

    # 计算对数成交额并基于分位数打桶
    amt = df["amount"]

    # 分位阈值（当前样本期，直接使用该月分位数),实盘就用上一个月的分位数
    qs = amt.quantile(SIZE_BUCKET_QUANTILES).to_numpy()
    edges = np.concatenate(([-np.inf], qs, [np.inf]))
    df["size_bucket"] = pd.cut(
        amt, bins=edges, labels=SIZE_BUCKET_LABELS, include_lowest=True
    )
    # 为聚合准备各桶的衍生列（含二阶矩，便于std/cv）
    for b in SIZE_BUCKET_LABELS:
        mask = (df["size_bucket"] == b).astype(int)
        df[f"is_{b}"] = mask
        df[f"vol_{b}"] = df["volume"] * mask
        df[f"amt_{b}"] = df["amount"] * mask

        df[f"buy_cnt_{b}"] = df["buy_cnt"] * mask
        df[f"sell_cnt_{b}"] = df["sell_cnt"] * mask
        df[f"buy_vol_{b}"] = df["buy_vol"] * mask
        df[f"sell_vol_{b}"] = df["sell_vol"] * mask
        df[f"buy_amt_{b}"] = df["buy_amt"] * mask
        df[f"sell_amt_{b}"] = df["sell_amt"] * mask

    grp = df.groupby("period", sort=False)
    # 只扫描一遍，计算metadata
    # 基础聚合 + 分布统计
    agg_base = grp.agg(
        open=("price", "first"),
        high=("price", "max"),
        low=("price", "min"),
        close=("price", "last"),
        volume=("volume", "sum"),
        amount=("amount", "sum"),
        count=("price", "size"),
        buy_cnt=("buy_cnt", "sum"),
        sell_cnt=("sell_cnt", "sum"),
        buy_vol=("buy_vol", "sum"),
        sell_vol=("sell_vol", "sum"),
        buy_amt=("buy_amt", "sum"),
        sell_amt=("sell_amt", "sum"),
        vol_mean=("volume", "mean"),
        vol_std=("volume", "std"),
        upt_cnt=("price_diff_sign", lambda s: (s > 0).sum()),
        twap=(
            "price",
            lambda s: (
                np.dot(s.to_numpy(dtype=float), np.arange(1, s.size + 1, dtype=float))
                / (s.size * (s.size + 1) / 2.0)
                if s.size > 0
                else np.nan
            ),
        ),
        # 各桶聚合
        **{f"{b}_cnt": (f"is_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"{b}_vol": (f"vol_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"{b}_amt": (f"amt_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        # 买卖
        **{f"{b}_buy_vol": (f"buy_vol_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"{b}_sell_vol": (f"sell_vol_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"{b}_buy_amt": (f"buy_amt_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"{b}_sell_amt": (f"sell_amt_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"{b}_buy_cnt": (f"buy_cnt_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"{b}_sell_cnt": (f"sell_cnt_{b}", "sum") for b in SIZE_BUCKET_LABELS},
    )

    # 量价相关系数
    agg_base["pv_corr"] = grp.apply(
        lambda g: g["price"].corr(g["volume"]) if len(g) > 2 else np.nan,
        include_groups=False,
    )
    agg_base["p_acorr"] = grp.apply(
        lambda g: (
            g["price"].corr(pd.Series(np.arange(1, len(g) + 1), index=g.index))
            if len(g) > 2
            else np.nan
        ),
        include_groups=False,
    )
    agg_base["ret_acorr"] = grp["ret"].apply(
        lambda s: s.autocorr() if len(s) > 2 else np.nan
    )
    # 交易方向自相关
    agg_base["sign_acorr"] = grp.apply(
        lambda g: (
            pd.Series(np.where(g["buy_cnt"] == 1, 1, -1), index=g.index).autocorr(lag=1)
            if len(g) > 1
            else np.nan
        ),
        include_groups=False,
    )
    # 慢一倍
    # 使用apply进行自定义聚合
    # agg_base = df.groupby("period", sort=False).apply(_custom_agg_func).reset_index()
    # agg_base.set_index("period", inplace=True)

    # 价格加权平均价（VWAP）
    agg_base["vwap"] = agg_base["amount"] / agg_base["volume"].replace(0.0, np.nan)
    agg_base["vol_skew"] = grp["volume"].apply(
        lambda s: s.skew() if s.count() > 3 else np.nan
    )
    agg_base["vol_kurt"] = grp["volume"].apply(
        lambda s: s.kurt() if s.count() > 4 else np.nan
    )
    # 派生指标（向量化安全除法）
    # 量/额/数占比与订单流不平衡度 - 直接计算
    buy_amt = agg_base["buy_amt"].fillna(0.0)
    sell_amt = agg_base["sell_amt"].fillna(0.0)
    buy_vol = agg_base["buy_vol"].fillna(0.0)
    sell_vol = agg_base["sell_vol"].fillna(0.0)
    buy_cnt = agg_base["buy_cnt"].fillna(0.0)
    sell_cnt = agg_base["sell_cnt"].fillna(0.0)

    agg_base["amt_imb"] = (buy_amt - sell_amt) / (buy_amt + sell_amt).replace(
        0.0, np.nan
    )
    agg_base["vol_imb"] = (buy_vol - sell_vol) / (buy_vol + sell_vol).replace(
        0.0, np.nan
    )
    agg_base["cnt_imb"] = (buy_cnt - sell_cnt) / (buy_cnt + sell_cnt).replace(0, np.nan)
    agg_base["upt_rt"] = agg_base["upt_cnt"] / agg_base["count"].replace(0, np.nan)
    agg_base["dir_swt_rt"] = grp["price_diff_sign"].apply(
        lambda s: ((s.diff() != 0).sum() / (len(s) - 1) if len(s) > 1 else np.nan)
    )
    # 价差与波动相关
    agg_base["hl_spread_pct"] = (agg_base["high"] - agg_base["low"]) / agg_base[
        "close"
    ].replace(0.0, np.nan)

    agg_base["trend_strength"] = (agg_base["close"] - agg_base["open"]).abs() / (
        agg_base["high"] - agg_base["low"]
    ).replace(0.0, np.nan)

    agg_base["ret_oc"] = (
        agg_base["close"] / agg_base["open"].replace(0.0, np.nan)
    ) - 1.0

    # 速度/流动性/冲击
    agg_base["ret_rv"] = grp.apply(
        lambda g: np.sqrt((g["ret"] ** 2).sum()) if len(g) > 1 else np.nan,
        include_groups=False,
    )
    agg_base["p_impact"] = grp.apply(
        lambda g: (
            (g["ret"].abs() / np.sqrt(g["volume"])).mean() if len(g) > 0 else np.nan
        ),
        include_groups=False,
    )
    agg_base["tps"] = agg_base["count"] / float(period_seconds)
    agg_base["itv_mean"] = grp["interarrival"].mean()
    agg_base["itv_std"] = grp["interarrival"].std()
    agg_base["itv_skew"] = grp["interarrival"].apply(
        lambda s: s.skew() if s.count() > 3 else np.nan
    )
    agg_base["itv_kurt"] = grp["interarrival"].apply(
        lambda s: s.kurt() if s.count() > 4 else np.nan
    )
    agg_base["amihud_illq"] = agg_base["ret_oc"].abs() / agg_base["amount"].replace(
        0.0, np.nan
    )

    # 交易体量离散度相对化
    agg_base["vol_cv"] = agg_base["vol_std"] / agg_base["vol_mean"].replace(0.0, np.nan)

    # 6. 信息因子 PIN:知情交易概率
    agg_base["pin"] = agg_base["vol_imb"].abs() / (1 + agg_base["tps"])

    agg_base["ret_cvwap"] = (
        agg_base["close"] / agg_base["vwap"].replace(0.0, np.nan) - 1.0
    )
    # 逐笔收益分布偏度与峰度
    agg_base["ret_skew"] = grp["ret"].apply(
        lambda s: s.skew() if s.count() > 3 else np.nan
    )
    agg_base["ret_kurt"] = grp["ret"].apply(
        lambda s: s.kurt() if s.count() > 4 else np.nan
    )

    # 各桶的字段 - 优化版本，避免DataFrame碎片化
    bucket_columns = {}

    for b in SIZE_BUCKET_LABELS:
        # vwap
        bucket_columns[f"{b}_vwap"] = (
            agg_base[f"{b}_amt"] / agg_base[f"{b}_vol"].replace(0.0, np.nan)
        ).replace([np.inf, -np.inf], np.nan)

        # 占比
        bucket_columns[f"{b}_vol_rt"] = agg_base[f"{b}_vol"] / agg_base[
            "volume"
        ].replace(0.0, np.nan)
        bucket_columns[f"{b}_amt_rt"] = agg_base[f"{b}_amt"] / agg_base[
            "amount"
        ].replace(0.0, np.nan)
        bucket_columns[f"{b}_cnt_rt"] = agg_base[f"{b}_cnt"] / agg_base[
            "count"
        ].replace(0, np.nan)

        # 方向不平衡
        bucket_columns[f"{b}_vol_imb"] = (
            agg_base[f"{b}_buy_vol"] - agg_base[f"{b}_sell_vol"]
        ) / (agg_base[f"{b}_buy_vol"] + agg_base[f"{b}_sell_vol"]).replace(0.0, np.nan)
        bucket_columns[f"{b}_amt_imb"] = (
            agg_base[f"{b}_buy_amt"] - agg_base[f"{b}_sell_amt"]
        ) / (agg_base[f"{b}_buy_amt"] + agg_base[f"{b}_sell_amt"]).replace(0.0, np.nan)
        bucket_columns[f"{b}_cnt_imb"] = (
            agg_base[f"{b}_buy_cnt"] - agg_base[f"{b}_sell_cnt"]
        ) / (agg_base[f"{b}_buy_cnt"] + agg_base[f"{b}_sell_cnt"]).replace(0.0, np.nan)

    # 一次性添加所有桶字段
    bucket_df = pd.DataFrame(bucket_columns, index=agg_base.index)
    agg_base = pd.concat([agg_base, bucket_df], axis=1)

    # 跨桶的熵，衡量成交在不同桶下的集中度,越小越集中
    vol_rt_cols = [f"{b}_vol_rt" for b in SIZE_BUCKET_LABELS]
    S_a = agg_base[vol_rt_cols].fillna(0.0)
    S_a_pos = S_a.replace(0.0, np.nan)

    # 计算剩余字段，避免直接赋值造成碎片化
    final_columns = {
        "bkt_vol_entropy": -(S_a_pos * np.log(S_a_pos)).sum(axis=1),
        "small_cluster_rt": (agg_base["tiny_cnt"] + agg_base["small_cnt"])
        / agg_base["count"].replace(0, np.nan),
        "large_cluster_rt": (agg_base["large_cnt"] + agg_base["huge_cnt"])
        / agg_base["count"].replace(0, np.nan),
    }

    # 一次性添加最终字段
    final_df = pd.DataFrame(final_columns, index=agg_base.index)
    agg_base = pd.concat([agg_base, final_df], axis=1)

    # 选定输出列并排序
    agg_base = agg_base[OUTPUT_COLUMNS]

    if not isinstance(agg_base.index, pd.DatetimeIndex):
        agg_base.index = pd.to_datetime(agg_base.index, unit="ms")

    # 用完整的时间索引重新对齐
    full_index = create_complete_time_index(
        start_month=month,
        end_month=month,
        frequency=frequency,
    )
    agg_base = agg_base.reindex(full_index)

    # reindex会丢失索引名称，需要重新设置
    agg_base.index.name = "timestamp"

    # 将timestamp从索引转换为普通列
    agg_base = agg_base.reset_index()

    return agg_base


def aggregate_and_save_trades_field_for_month(
    month: str,
    symbol: str,
    frequency: str = "1m",
    force: bool = False,
):
    """聚合并保存指定月份、品种、频率的trades字段数据"""
    if frequency not in FREQUENCY_MAP:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {list(FREQUENCY_MAP.keys())}"
        )

    month_dir = os.path.join(
        config.datadir, config.market_type, "trades", "field", frequency, month
    )
    os.makedirs(month_dir, exist_ok=True)

    out_path = os.path.join(month_dir, f"{symbol}.parquet")
    not_finish_flag = out_path + ".not_finish"

    if os.path.exists(out_path) and not os.path.exists(not_finish_flag):
        if force:
            logger.info(f"强制重新计算: {out_path}")
        else:
            # 读取现有文件检查列
            try:
                import pyarrow.parquet as pq

                parquet_file = pq.ParquetFile(out_path)
                existing_columns = set(parquet_file.schema.names)
                missing_columns = set(OUTPUT_COLUMNS) - existing_columns

                if not missing_columns:
                    logger.info(f"所有字段已存在，跳过: {out_path}")
                    return
                else:
                    logger.info(
                        f"发现 {len(missing_columns)} 个新字段需要计算: {sorted(missing_columns)}"
                    )
            except Exception as e:
                logger.warning(f"读取现有文件失败，将重新计算: {e}")
                missing_columns = set(OUTPUT_COLUMNS)

    with open(not_finish_flag, "w") as f:
        f.write("aggregating...")

    logger.info(f"开始聚合 {symbol} {month} {frequency} 到 {out_path}")
    start_ts = time.perf_counter()
    try:
        agg = _aggregate_to_frequency(month=month, symbol=symbol, frequency=frequency)

        # timestamp作为普通列保存，不作为索引
        agg.to_parquet(out_path, compression="zstd", index=False)

        elapse = time.perf_counter() - start_ts
        logger.info(
            f"保存完成: {out_path}, 行数: {len(agg)}, 频率: {frequency}, 耗时: {elapse:.2f}秒"
        )
    except Exception as e:
        logger.error(f"聚合失败 {symbol} {month} {frequency}: {e}")
        raise

    os.remove(not_finish_flag)


def process_trades_fields_by_month(
    start_month: str,
    end_month: str,
    symbols: list[str],
    frequency: str = "1m",
    force: bool = False,
):
    """批量处理trades字段聚合"""
    if frequency not in FREQUENCY_MAP:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {list(FREQUENCY_MAP.keys())}"
        )

    months = get_month_range(start_month, end_month)
    logger.info(
        f"开始聚合 trades->fields: months={months}, symbols={symbols}, freq={frequency}"
    )

    futures = []
    with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
        for symbol in symbols:
            for month in months:
                futures.append(
                    executor.submit(
                        aggregate_and_save_trades_field_for_month,
                        month,
                        symbol,
                        frequency,
                        force,
                    )
                )

        completed = 0
        failed = 0
        for future in tqdm(as_completed(futures), total=len(futures), desc="聚合进度"):
            try:
                future.result()
                completed += 1
            except Exception as e:
                logger.error(f"任务失败: {e}")
                failed += 1

        logger.info(f"聚合完成: 成功 {completed} 个，失败 {failed} 个")


if __name__ == "__main__":

    process_trades_fields_by_month(
        start_month=config.start_month,
        end_month=config.end_month,
        symbols=config.cs_symbols,
        frequency=config.frequency,
        force=config.force_download,
    )

    logger.info(
        f"trades字段聚合完成: {config.start_month} - {config.end_month}, symbols: {config.symbols}, frequency: {config.frequency}"
    )
