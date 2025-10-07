#!/usr/bin/env python3
"""
比较同一个market中两个token的订单铺差别随时间变化的情况
画出他们的best_bid和best_ask，以及他们的best_bid和best_ask的差
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import os
import numpy as np
import pytz
import argparse
import sys


def load_orderbook_data(data_dir, token_ids):
    """
    加载订单簿数据

    Args:
        data_dir: 数据目录路径
        token_ids: token ID列表

    Returns:
        dict: {token_id: DataFrame}
    """
    data = {}

    for token_id in token_ids:
        file_path = os.path.join(data_dir, f"{token_id}.parquet")
        if not os.path.exists(file_path):
            print(f"❌ 文件不存在: {file_path}")
            continue

        try:
            df = pd.read_parquet(file_path)

            # 转换时间戳为北京时间
            utc_timezone = pytz.UTC
            beijing_timezone = pytz.timezone("Asia/Shanghai")

            df["datetime"] = pd.to_datetime(
                df["timestamp"], unit="ms", utc=True
            ).dt.tz_convert(beijing_timezone)

            # 计算价差
            df["spread_abs"] = df["ask_1_price"] - df["bid_1_price"]
            df["spread_pct"] = (df["spread_abs"] / df["bid_1_price"]) * 100
            df["mid_price"] = (df["ask_1_price"] + df["bid_1_price"]) / 2

            data[token_id] = df
            print(f"✅ 成功加载 {token_id[:20]}... 数据: {len(df)} 条记录")

        except Exception as e:
            print(f"❌ 加载 {token_id[:20]}... 失败: {e}")

    return data


def find_common_time_range(data):
    """
    找到所有token的共同时间范围

    Args:
        data: {token_id: DataFrame}

    Returns:
        tuple: (start_time, end_time)
    """
    if not data:
        return None, None

    start_times = [df["datetime"].min() for df in data.values()]
    end_times = [df["datetime"].max() for df in data.values()]

    common_start = max(start_times)
    common_end = min(end_times)

    return common_start, common_end


def interpolate_data(data, common_start, common_end, freq="1min"):
    """
    将数据插值到相同的时间网格上

    Args:
        data: {token_id: DataFrame}
        common_start: 共同开始时间
        common_end: 共同结束时间
        freq: 插值频率

    Returns:
        dict: {token_id: interpolated_DataFrame}
    """
    interpolated_data = {}

    # 创建共同的时间索引
    time_index = pd.date_range(start=common_start, end=common_end, freq=freq)

    for token_id, df in data.items():
        # 去重：如果有重复的时间戳，保留最后一个
        df_dedup = df.drop_duplicates(subset=["datetime"], keep="last")

        # 设置时间索引
        df_indexed = df_dedup.set_index("datetime")

        # 重新索引到共同时间网格
        df_reindexed = df_indexed.reindex(time_index)

        # 对数值列进行线性插值
        numeric_columns = [
            "bid_1_price",
            "ask_1_price",
            "spread_abs",
            "spread_pct",
            "mid_price",
        ]
        for col in numeric_columns:
            if col in df_reindexed.columns:
                df_reindexed[col] = df_reindexed[col].interpolate(method="linear")

        # 重置索引，将datetime作为列
        df_reindexed = df_reindexed.reset_index()
        df_reindexed = df_reindexed.rename(columns={"index": "datetime"})

        interpolated_data[token_id] = df_reindexed

    return interpolated_data


def plot_comparison(data, token_ids, output_file=None):
    """
    绘制比较图表

    Args:
        data: {token_id: DataFrame}
        token_ids: token ID列表
        output_file: 输出文件名
    """
    if len(token_ids) != 2:
        print("❌ 目前只支持比较两个token")
        return

    token1, token2 = token_ids
    df1 = data[token1]
    df2 = data[token2]

    # 创建图表
    fig, axes = plt.subplots(3, 3, figsize=(24, 16))
    fig.suptitle(
        f"Token Orderbook Comparison Analysis\n{token1[:20]}... vs {token2[:20]}...",
        fontsize=16,
        fontweight="bold",
    )

    # 1. 价格比较 (左上)
    ax1 = axes[0, 0]
    ax1.plot(
        df1["datetime"],
        df1["bid_1_price"],
        label=f"Token1 Best Bid",
        color="green",
        alpha=0.8,
        linewidth=1,
    )
    ax1.plot(
        df1["datetime"],
        df1["ask_1_price"],
        label=f"Token1 Best Ask",
        color="red",
        alpha=0.8,
        linewidth=1,
    )
    ax1.plot(
        df2["datetime"],
        df2["bid_1_price"],
        label=f"Token2 Best Bid",
        color="blue",
        alpha=0.8,
        linewidth=1,
        linestyle="--",
    )
    ax1.plot(
        df2["datetime"],
        df2["ask_1_price"],
        label=f"Token2 Best Ask",
        color="orange",
        alpha=0.8,
        linewidth=1,
        linestyle="--",
    )

    ax1.set_ylabel("Price ($)")
    ax1.set_title("Best Bid/Ask Price Comparison")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. 价差比较 (中上)
    ax2 = axes[0, 1]
    ax2.plot(
        df1["datetime"],
        df1["spread_abs"],
        label=f"Token1 Spread",
        color="purple",
        linewidth=1,
    )
    ax2.plot(
        df2["datetime"],
        df2["spread_abs"],
        label=f"Token2 Spread",
        color="brown",
        linewidth=1,
    )

    ax2.set_ylabel("Spread ($)")
    ax2.set_title("Absolute Spread Comparison")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. 价差百分比比较 (右上)
    ax3 = axes[0, 2]
    ax3.plot(
        df1["datetime"],
        df1["spread_pct"],
        label=f"Token1 Spread%",
        color="purple",
        linewidth=1,
    )
    ax3.plot(
        df2["datetime"],
        df2["spread_pct"],
        label=f"Token2 Spread%",
        color="brown",
        linewidth=1,
    )

    ax3.set_ylabel("Spread Percentage (%)")
    ax3.set_title("Spread Percentage Comparison")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. 价差差异 (左中)
    ax4 = axes[1, 0]
    spread_diff = df1["spread_abs"] - df2["spread_abs"]
    ax4.plot(df1["datetime"], spread_diff, color="red", linewidth=1)
    ax4.axhline(y=0, color="black", linestyle="-", alpha=0.3)
    ax4.fill_between(
        df1["datetime"],
        0,
        spread_diff,
        where=(spread_diff >= 0),
        color="red",
        alpha=0.3,
        label="Token1 Spread Larger",
    )
    ax4.fill_between(
        df1["datetime"],
        0,
        spread_diff,
        where=(spread_diff < 0),
        color="blue",
        alpha=0.3,
        label="Token2 Spread Larger",
    )

    ax4.set_ylabel("Spread Difference ($)")
    ax4.set_title("Spread Difference (Token1 - Token2)")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 5. Best Ask vs 对方 Best Bid 比较 (中中)
    ax5 = axes[1, 1]

    # 计算Token1的ask与Token2的bid的比率
    ask1_bid2_sum = df1["ask_1_price"] + df2["bid_1_price"]
    # 计算Token2的ask与Token1的bid的比率
    ask2_bid1_sum = df2["ask_1_price"] + df1["bid_1_price"]

    ax5.plot(
        df1["datetime"],
        ask1_bid2_sum,
        label="Token1 Ask + Token2 Bid",
        color="red",
        linewidth=1,
    )
    ax5.plot(
        df1["datetime"],
        ask2_bid1_sum,
        label="Token2 Ask + Token1 Bid",
        color="blue",
        linewidth=1,
    )
    ax5.axhline(
        y=1, color="black", linestyle="--", alpha=0.7, label="Arbitrage Threshold"
    )

    # 标记超过1的区域
    ax5.fill_between(
        df1["datetime"],
        1,
        ask1_bid2_sum,
        where=(ask1_bid2_sum < 1),
        color="red",
        alpha=0.3,
        label="Token1 Ask + Token2 Bid > 1",
    )
    ax5.fill_between(
        df1["datetime"],
        1,
        ask2_bid1_sum,
        where=(ask2_bid1_sum < 1),
        color="blue",
        alpha=0.3,
        label="Token2 Ask + Token1 Bid > 1",
    )

    ax5.set_ylabel("Price Ratio")
    ax5.set_xlabel("Time")
    ax5.set_title("Best Ask vs Opponent Best Bid Ratio")
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # 6. 套利机会统计 (右中)
    ax6 = axes[1, 2]

    # 计算套利机会
    arbitrage_opportunities = (ask1_bid2_sum < 1) | (ask2_bid1_sum < 1)
    arbitrage_pct = arbitrage_opportunities.mean() * 100

    # 创建柱状图显示套利机会统计
    categories = ["No Arbitrage", "Arbitrage Available"]
    counts = [100 - arbitrage_pct, arbitrage_pct]
    colors = ["green", "red"]

    bars = ax6.bar(categories, counts, color=colors, alpha=0.7)
    ax6.set_ylabel("Percentage of Time (%)")
    ax6.set_title(f"Arbitrage Opportunities\n{arbitrage_pct:.1f}% of time")
    ax6.set_ylim(0, 100)

    # 在柱状图上添加数值标签
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax6.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 1,
            f"{count:.1f}%",
            ha="center",
            va="bottom",
        )

    ax6.grid(True, alpha=0.3)

    # 7. Best Ask + 对方 Best Bid 和值比较 (左下)
    ax7 = axes[2, 0]

    # 计算两组和值
    sum1 = df1["ask_1_price"] + df2["bid_1_price"]  # Token1 Ask + Token2 Bid
    sum2 = df2["ask_1_price"] + df1["bid_1_price"]  # Token2 Ask + Token1 Bid

    # 计算两组和值的差值
    sum_diff = sum1 - sum2

    ax7.plot(
        df1["datetime"],
        sum1,
        label="Token1 Ask + Token2 Bid",
        color="red",
        linewidth=1,
    )
    ax7.plot(
        df1["datetime"],
        sum2,
        label="Token2 Ask + Token1 Bid",
        color="blue",
        linewidth=1,
    )
    ax7.plot(
        df1["datetime"],
        sum_diff,
        label="Difference (Sum1 - Sum2)",
        color="green",
        linewidth=2,
        linestyle="--",
    )
    ax7.axhline(y=0, color="black", linestyle="--", alpha=0.7, label="Zero Line")

    # 标记差值区域
    ax7.fill_between(
        df1["datetime"],
        0,
        sum_diff,
        where=(sum_diff > 0),
        color="green",
        alpha=0.3,
        label="Sum1 > Sum2",
    )
    ax7.fill_between(
        df1["datetime"],
        0,
        sum_diff,
        where=(sum_diff < 0),
        color="orange",
        alpha=0.3,
        label="Sum1 < Sum2",
    )

    ax7.set_ylabel("Price Sum ($)")
    ax7.set_xlabel("Time")
    ax7.set_title("Best Ask + Opponent Best Bid Sum Comparison")
    ax7.legend()
    ax7.grid(True, alpha=0.3)

    # 8. 和值差值波动统计 (中下)
    ax8 = axes[2, 1]

    # 创建箱线图显示和值分布
    data_for_box = [sum1.dropna(), sum2.dropna(), sum_diff.dropna()]
    labels = [
        "Sum1\n(Token1 Ask + Token2 Bid)",
        "Sum2\n(Token2 Ask + Token1 Bid)",
        "Difference\n(Sum1 - Sum2)",
    ]

    bp = ax8.boxplot(data_for_box, labels=labels, patch_artist=True)
    bp["boxes"][0].set_facecolor("red")
    bp["boxes"][1].set_facecolor("blue")
    bp["boxes"][2].set_facecolor("green")

    ax8.axhline(y=0, color="black", linestyle="--", alpha=0.7)
    ax8.set_ylabel("Price Sum ($)")
    ax8.set_title("Sum Value Distribution")
    ax8.grid(True, alpha=0.3)
    ax8.tick_params(axis="x", rotation=45)

    # 9. 和值相关性分析 (右下)
    ax9 = axes[2, 2]

    # 计算两个和值的相关性
    correlation = sum1.corr(sum2)

    # 创建散点图
    ax9.scatter(sum1, sum2, alpha=0.6, s=10)

    # 添加对角线（理想情况下应该接近这条线）
    min_val = min(sum1.min(), sum2.min())
    max_val = max(sum1.max(), sum2.max())
    ax9.plot(
        [min_val, max_val],
        [min_val, max_val],
        "k--",
        alpha=0.5,
        label="Perfect Correlation",
    )

    # 添加趋势线
    z = np.polyfit(sum1.dropna(), sum2.dropna(), 1)
    p = np.poly1d(z)
    ax9.plot(sum1, p(sum1), "r--", alpha=0.8, label="Trend Line")

    ax9.set_xlabel("Sum1: Token1 Ask + Token2 Bid ($)")
    ax9.set_ylabel("Sum2: Token2 Ask + Token1 Bid ($)")
    ax9.set_title(f"Sum Value Correlation\nCorrelation: {correlation:.3f}")
    ax9.legend()
    ax9.grid(True, alpha=0.3)

    # 格式化x轴
    for ax in axes.flat:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M"))
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    plt.tight_layout()

    # 保存图表
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"📊 图表已保存为: {output_file}")

    plt.show()


def main():
    data_dir = "/home/yinqiang/code/factor_tree_server/onchain/polymarket_arbitrage/logs/orderbook_data"
    token_ids = [
        "17787898615945523893776653810057373334098686515613177580132863982007299835402",
        "7411363018045433213933430722609660984039709672589871156586147729351626667053",
    ]
    # 加载数据
    print("📊 加载订单簿数据...")
    data = load_orderbook_data(data_dir=data_dir, token_ids=token_ids)

    # 找到共同时间范围
    print("⏰ 寻找共同时间范围...")
    common_start, common_end = find_common_time_range(data)
    if common_start is None:
        print("❌ 无法找到共同时间范围")
        sys.exit(1)

    print(
        f"共同时间范围: {common_start.strftime('%Y-%m-%d %H:%M:%S')} 至 {common_end.strftime('%Y-%m-%d %H:%M:%S')}"
    )

    interpolated_data = interpolate_data(data, common_start, common_end, "100ms")

    # 绘制图表
    print("📈 绘制比较图表...")
    output_file = f"token_comparison_{token_ids[0][:10]}_{token_ids[1][:10]}.png"
    plot_comparison(interpolated_data, [token_ids[0], token_ids[1]], output_file)

    print("✅ 分析完成!")


if __name__ == "__main__":
    main()
