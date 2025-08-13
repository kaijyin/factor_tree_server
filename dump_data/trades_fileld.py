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

from util.helper import get_month_range

logger = logging.getLogger(__name__)


#     """自定义聚合函数，处理单个period的所有数据"""
#     result = {}
#     # 价格相关
#     result["price_q25"] = prices.quantile(0.25)
#     result["price_q75"] = prices.quantile(0.75)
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
    "1m": "1T",
    "5m": "5T",
    "15m": "15T",
    "30m": "30T",
    "1h": "1H",
    "4h": "4H",
    "1d": "1D",
}

# 尺寸分桶配置
SIZE_BUCKET_LABELS = ["tiny", "small", "mid", "large", "huge"]
SIZE_BUCKET_QUANTILES = [0.20, 0.50, 0.80, 0.95]  # 分位阈值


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
        "price_mean",
        "price_std",
        "vol_mean",
        "vol_std",
        "amt_mean",
        "amt_std",
        "twap",  # 按成交顺序(1..n)加权的TWAP
        "vwap",  # 成交量加权平均价
    ]
    # 3) 相关性
    corrs = [
        "price_vol_corr",  # 价格-成交量相关
        "price_autocorr",  # 价格与时间顺序(1..n)相关
        "vol_autocorr",  # 成交量与时间顺序(1..n)相关
    ]
    # 4) 均价/占比/不平衡
    mix = [
        "buy_vol_ratio",  # 主买量 / 总量
        "buy_amt_ratio",  # 主买额 / 总额
        "buy_cnt_ratio",  # 主买笔数 / 总笔数
        "vol_imb",
        "amt_imb",  # (买-卖)/(买+卖)
        "cnt_imb",  # (买笔-卖笔)/(买笔+卖笔)
        "buy_vol_mean",  # 主买平均单笔量
        "sell_vol_mean",  # 主卖平均单笔量
    ]
    # 5) 波动/收益/价差
    vola = [
        "hl_spread_pct",  # (high-low)/close
        "ret_oc",  # close/open - 1
        "close_to_vwap_pct",  # (close - vwap)/vwap
    ]
    # 6) 速度/流动性/离散度
    micro = [
        "trades_per_sec",  # count / period_seconds
        "amihud_illiquidity",  # |ret_oc| / amount
        "vol_cv",  # vol_std / vol_mean
    ]
    return base + stats + corrs + mix + vola + micro


def _extend_output_columns_for_buckets() -> list[str]:
    cols: list[str] = []
    for b in SIZE_BUCKET_LABELS:
        cols += [
            # 汇总
            f"cnt_{b}",
            f"vol_{b}",
            f"amt_{b}",
            f"buy_cnt_{b}",
            f"sell_cnt_{b}",
            f"buy_vol_{b}",
            f"sell_vol_{b}",
            f"buy_amt_{b}",
            f"sell_amt_{b}",
            # 派生(分桶内或相对全体的比率/不平衡)
            f"vwap_{b}",
            f"vol_ratio_{b}",
            f"amt_ratio_{b}",
            f"cnt_ratio_{b}",
            f"buy_vol_ratio_{b}",
            f"buy_amt_ratio_{b}",
            f"buy_cnt_ratio_{b}",
            f"vol_imb_{b}",
            f"amt_imb_{b}",
            f"cnt_imb_{b}",
        ]
    return cols


# 最终输出列（顺序即为输出文件列顺序）
OUTPUT_COLUMNS: list[str] = (
    _base_output_columns()
    + _extend_output_columns_for_buckets()
    + [
        # 跨桶集中度：对各桶成交量占比做熵
        "bucket_vol_entropy",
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

    # 统一索引 timestamp 为 datetime（UTC/naive 均可，按原始文件）
    if df.index.name != "timestamp":
        raise ValueError(f"{file_path} 缺少 timestamp 索引或列")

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

    df["buy_price"] = np.where(df["is_buyer_maker"] == False, df["price"], 0.0)
    df["sell_price"] = np.where(df["is_buyer_maker"] == True, df["price"], 0.0)
    df["buy_cnt"] = np.where(df["is_buyer_maker"] == False, 1, 0)
    df["sell_cnt"] = np.where(df["is_buyer_maker"] == True, 1, 0)
    df["buy_vol"] = np.where(df["is_buyer_maker"] == False, df["volume"], 0.0)
    df["sell_vol"] = np.where(df["is_buyer_maker"] == True, df["volume"], 0.0)
    df["buy_amt"] = np.where(df["is_buyer_maker"] == False, df["amount"], 0.0)
    df["sell_amt"] = np.where(df["is_buyer_maker"] == True, df["amount"], 0.0)

    df["buy_price_vol"] = df["buy_price"] * df["volume"]
    df["sell_price_vol"] = df["sell_price"] * df["volume"]

    return df


# 如果我不知道这个字段有什么用，就不要加入进去
# 等我未来知道其他的再加，而不是一股脑把AI认为有用的都加进去，徒增计算
def _aggregate_to_frequency(df: pd.DataFrame, frequency: str) -> pd.DataFrame:
    """按指定频率聚合trades数据"""
    if frequency not in FREQUENCY_MAP:
        raise ValueError(
            f"不支持的频率: {frequency}，支持的频率: {list(FREQUENCY_MAP.keys())}"
        )

    pandas_freq = FREQUENCY_MAP[frequency]
    # 计算该频率对应的秒数，用于速度类指标
    period_seconds = int(
        pd.tseries.frequencies.to_offset(pandas_freq).delta.total_seconds()
    )

    # 对齐到指定频率
    period = df.index.floor(pandas_freq)
    df = df.copy()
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
        df[f"buy_price_{b}"] = df["buy_price"] * mask
        df[f"sell_price_{b}"] = df["sell_price"] * mask
        df[f"buy_vol_{b}"] = df["buy_vol"] * mask
        df[f"sell_vol_{b}"] = df["sell_vol"] * mask
        df[f"buy_amt_{b}"] = df["buy_amt"] * mask
        df[f"sell_amt_{b}"] = df["sell_amt"] * mask

        df[f"price_{b}"] = df["price"] * mask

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
        price_mean=("price", "mean"),
        price_std=("price", "std"),
        vol_mean=("volume", "mean"),
        vol_std=("volume", "std"),
        amt_mean=("amount", "mean"),
        amt_std=("amount", "std"),
        # price_skew=("price", "skew"),
        # price_kurt=("price", lambda s: s.kurt() if s.size > 1 else np.nan),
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
        **{f"cnt_{b}": (f"is_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"vol_{b}": (f"vol_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"amt_{b}": (f"amt_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        # 买卖
        **{f"buy_vol_{b}": (f"buy_vol_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"sell_vol_{b}": (f"sell_vol_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"buy_amt_{b}": (f"buy_amt_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"sell_amt_{b}": (f"sell_amt_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"buy_cnt_{b}": (f"buy_cnt_{b}", "sum") for b in SIZE_BUCKET_LABELS},
        **{f"sell_cnt_{b}": (f"sell_cnt_{b}", "sum") for b in SIZE_BUCKET_LABELS},
    )

    # 慢一倍
    # 使用apply进行自定义聚合
    # agg_base = df.groupby("period", sort=False).apply(_custom_agg_func).reset_index()
    # agg_base.set_index("period", inplace=True)

    # 量价相关系数
    agg_base["price_vol_corr"] = grp.apply(lambda g: g["price"].corr(g["volume"]))
    agg_base["price_autocorr"] = grp.apply(
        lambda g: g["price"].corr(pd.Series(np.arange(1, len(g) + 1), index=g.index))
    )
    agg_base["vol_autocorr"] = grp.apply(
        lambda g: g["volume"].corr(pd.Series(np.arange(1, len(g) + 1), index=g.index))
    )

    # 价格加权平均价（VWAP）
    agg_base["vwap"] = agg_base["amount"] / agg_base["volume"].replace(0.0, np.nan)

    # 派生指标（向量化安全除法）
    vt = agg_base["volume"].replace(0.0, np.nan)
    va = agg_base["amount"].replace(0.0, np.nan)
    cnt = agg_base["count"].replace(0, np.nan)
    vb = agg_base["buy_vol"].fillna(0.0)
    vs = agg_base["sell_vol"].fillna(0.0)
    ab = agg_base["buy_amt"].fillna(0.0)
    as_ = agg_base["sell_amt"].fillna(0.0)
    cb = agg_base["buy_cnt"].fillna(0.0)
    cs = agg_base["sell_cnt"].fillna(0.0)

    # 量/额/数占比与不平衡度
    agg_base["buy_vol_ratio"] = vb / vt
    agg_base["buy_amt_ratio"] = ab / va
    agg_base["buy_cnt_ratio"] = cb / cnt
    agg_base["vol_imb"] = (vb - vs) / (vb + vs).replace(0.0, np.nan)
    agg_base["amt_imb"] = (ab - as_) / (ab + as_).replace(0.0, np.nan)
    agg_base["cnt_imb"] = (cb - cs) / (cb + cs).replace(0, np.nan)

    # 主买/主卖平均单笔
    agg_base["buy_vol_mean"] = vb / agg_base["buy_cnt"].replace(0, np.nan)
    agg_base["sell_vol_mean"] = vs / agg_base["sell_cnt"].replace(0, np.nan)

    # 价差与波动相关
    agg_base["hl_spread_pct"] = (agg_base["high"] - agg_base["low"]) / agg_base[
        "close"
    ].replace(0.0, np.nan)

    agg_base["ret_oc"] = (
        agg_base["close"] / agg_base["open"].replace(0.0, np.nan)
    ) - 1.0

    # 收盘相对VWAP偏离
    agg_base["close_to_vwap_pct"] = (agg_base["close"] - agg_base["vwap"]) / agg_base[
        "vwap"
    ].replace(0.0, np.nan)

    # 速度/流动性/冲击
    agg_base["trades_per_sec"] = agg_base["count"] / float(period_seconds)
    agg_base["amihud_illiquidity"] = agg_base["ret_oc"].abs() / va

    # 交易体量离散度相对化
    agg_base["vol_cv"] = agg_base["vol_std"] / agg_base["vol_mean"].replace(0.0, np.nan)

    # 各桶的字段
    for b in SIZE_BUCKET_LABELS:
        vb = agg_base[f"vol_{b}"].replace(0.0, np.nan)
        ab = agg_base[f"amt_{b}"].replace(0.0, np.nan)
        cb = agg_base[f"cnt_{b}"].replace(0, np.nan)
        # vwap
        agg_base[f"vwap_{b}"] = (agg_base[f"amt_{b}"] / vb).replace(
            [np.inf, -np.inf], np.nan
        )
        # 占比
        agg_base[f"vol_ratio_{b}"] = agg_base[f"vol_{b}"] / agg_base["volume"].replace(
            0.0, np.nan
        )
        agg_base[f"amt_ratio_{b}"] = agg_base[f"amt_{b}"] / agg_base["amount"].replace(
            0.0, np.nan
        )
        agg_base[f"cnt_ratio_{b}"] = agg_base[f"cnt_{b}"] / agg_base["count"].replace(
            0, np.nan
        )

        agg_base[f"buy_vol_ratio_{b}"] = agg_base[f"buy_vol_{b}"] / vb
        agg_base[f"buy_amt_ratio_{b}"] = agg_base[f"buy_amt_{b}"] / ab
        agg_base[f"buy_cnt_ratio_{b}"] = agg_base[f"buy_cnt_{b}"] / cb

        # 方向不平衡
        agg_base[f"vol_imb_{b}"] = (
            agg_base[f"buy_vol_{b}"] - agg_base[f"sell_vol_{b}"]
        ) / (agg_base[f"buy_vol_{b}"] + agg_base[f"sell_vol_{b}"]).replace(0.0, np.nan)
        agg_base[f"amt_imb_{b}"] = (
            agg_base[f"buy_amt_{b}"] - agg_base[f"sell_amt_{b}"]
        ) / (agg_base[f"buy_amt_{b}"] + agg_base[f"sell_amt_{b}"]).replace(0.0, np.nan)
        agg_base[f"cnt_imb_{b}"] = (
            agg_base[f"buy_cnt_{b}"] - agg_base[f"sell_cnt_{b}"]
        ) / (agg_base[f"buy_cnt_{b}"] + agg_base[f"sell_cnt_{b}"]).replace(0.0, np.nan)

    # 跨桶的熵，衡量成交在不同桶下的集中度,越小越集中
    vol_ratio_cols = [f"vol_ratio_{b}" for b in SIZE_BUCKET_LABELS]
    S_a = agg_base[vol_ratio_cols].fillna(0.0)
    S_a_pos = S_a.replace(0.0, np.nan)
    agg_base["bucket_vol_entropy"] = -(S_a_pos * np.log(S_a_pos)).sum(axis=1)

    # 选定输出列并排序
    agg_base = agg_base[OUTPUT_COLUMNS]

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

    if (
        (not force)
        and os.path.exists(out_path)
        and (not os.path.exists(not_finish_flag))
    ):
        logger.info(f"已存在: {out_path}")
        return

    with open(not_finish_flag, "w") as f:
        f.write("aggregating...")

    logger.info(f"开始聚合 {symbol} {month} {frequency} 到 {out_path}")
    start_ts = time.perf_counter()
    try:
        df = _load_trades_df(month, symbol)
        agg = _aggregate_to_frequency(df, frequency)

        agg.to_parquet(out_path, compression="zstd", index=True)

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
        start_month="202401",
        end_month="202401",
        symbols=config.symbols,
        frequency=config.frequency,
        force=config.force_download,
    )
