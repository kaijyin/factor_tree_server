import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import os
import numpy as np
import pytz


def plot_trade_focus_analysis():
    """
    为每次交易绘制前后15分钟的订单簿走势图
    """
    # 数据路径和token ID
    dir_path = "/home/yinqiang/code/factor_tree_server/onchain/polymarket_arbitrage/logs/orderbook_data"
    token_id = (
        "37941357739769460609493997767765829741909450693334356844815642832557154008751"
    )

    # 读取数据
    df = pd.read_parquet(os.path.join(dir_path, f"{token_id}.parquet"))
    trade_history_df = pd.read_parquet(os.path.join(dir_path, "trades.parquet"))
    trade_history_df = trade_history_df[trade_history_df["token_id"] == token_id]
    trade_history_df["timestamp"] = (trade_history_df["timestamp"]).astype(int)

    # 转换时间为北京时间
    beijing_timezone = pytz.timezone("Asia/Shanghai")
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.tz_convert(
        beijing_timezone
    )
    trade_history_df["datetime"] = pd.to_datetime(
        trade_history_df["timestamp"], unit="ms", utc=True
    ).dt.tz_convert(beijing_timezone)

    # 计算价差
    df["spread_abs"] = df["ask_1_price"] - df["bid_1_price"]
    df["spread_pct"] = (df["spread_abs"] / df["bid_1_price"]) * 100
    df["mid_price"] = (df["ask_1_price"] + df["bid_1_price"]) / 2

    print(f"总交易数: {len(trade_history_df)}")

    # 为每次交易创建子图
    n_trades = len(trade_history_df)
    if n_trades == 0:
        print("没有交易数据")
        return

    # 计算子图布局 (尽量接近正方形)
    cols = int(np.ceil(np.sqrt(n_trades)))
    rows = int(np.ceil(n_trades / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    if n_trades == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes if isinstance(axes, np.ndarray) else [axes]
    else:
        axes = axes.flatten()

    for i, (_, trade) in enumerate(trade_history_df.iterrows()):
        ax = axes[i]

        # 计算时间窗口：交易前后15分钟
        trade_time = trade["datetime"]
        start_time = trade_time - timedelta(minutes=1)
        end_time = trade_time + timedelta(minutes=1)

        # 过滤数据
        mask = (df["datetime"] >= start_time) & (df["datetime"] <= end_time)
        df_window = df[mask].copy()

        if df_window.empty:
            ax.text(
                0.5,
                0.5,
                "此时间段无数据",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title(
                f"{trade['action']} Trade #{i+1}\n{trade_time.strftime('%m/%d %H:%M:%S')}"
            )
            continue

        # 绘制价格线
        ax.plot(
            df_window["datetime"],
            df_window["bid_1_price"],
            label="Best Bid",
            color="green",
            alpha=0.8,
            linewidth=1.5,
        )
        ax.plot(
            df_window["datetime"],
            df_window["ask_1_price"],
            label="Best Ask",
            color="red",
            alpha=0.8,
            linewidth=1.5,
        )
        ax.plot(
            df_window["datetime"],
            df_window["mid_price"],
            label="Mid Price",
            color="blue",
            alpha=0.6,
            linewidth=1,
            linestyle="--",
        )

        # 填充价差区域
        ax.fill_between(
            df_window["datetime"],
            df_window["bid_1_price"],
            df_window["ask_1_price"],
            alpha=0.2,
            color="gray",
            label="Spread",
        )

        # 标记交易点
        color = "blue" if trade["action"] == "BUY" else "orange"
        marker = "^" if trade["action"] == "BUY" else "v"
        ax.scatter(
            [trade_time],
            [trade["price"]],
            color=color,
            marker=marker,
            s=200,
            zorder=5,
            edgecolors="black",
            linewidth=2,
            label=f"{trade['action']} Trade",
        )

        # 添加交易价格标注
        ax.annotate(
            f'${trade["price"]:.3f}',
            xy=(trade_time, trade["price"]),
            xytext=(10, 10),
            textcoords="offset points",
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="lightblue" if trade["action"] == "BUY" else "lightyellow",
                alpha=0.8,
            ),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0"),
            fontsize=10,
            fontweight="bold",
        )

        # 添加垂直线标记交易时间
        ax.axvline(x=trade_time, color="red", linestyle="--", alpha=0.7, linewidth=2)

        # 设置标题和标签
        trade_time_str = trade_time.strftime("%m/%d %H:%M:%S")
        ax.set_title(
            f"{trade['action']} Trade #{i+1}\n{trade_time_str} (${trade['price']:.3f})",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_ylabel("Price ($)")
        ax.set_xlabel("Time")

        # 格式化x轴
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=5))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, fontsize=8)

        # 添加网格
        ax.grid(True, alpha=0.3)

        # 只在第一个子图显示图例
        if i == 0:
            ax.legend(loc="upper left", fontsize=8)

        # 打印该交易窗口的统计信息
        print(
            f"\n{trade['action']} 交易 #{i+1} ({trade_time.strftime('%Y-%m-%d %H:%M:%S')}):"
        )
        print(f"  交易价格: ${trade['price']:.4f}")
        print(f"  窗口数据点: {len(df_window)}")
        if not df_window.empty:
            print(
                f"  窗口价格范围: ${df_window['bid_1_price'].min():.4f} - ${df_window['ask_1_price'].max():.4f}"
            )
            print(
                f"  窗口平均价差: ${df_window['spread_abs'].mean():.4f} ({df_window['spread_pct'].mean():.2f}%)"
            )

    # 隐藏多余的子图
    for j in range(n_trades, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()

    # 保存图表
    output_file = f"trade_focus_analysis_{token_id[:20]}.png"
    plt.savefig(output_file, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"\n交易聚焦图表已保存为: {output_file}")

    plt.show()

    return df, trade_history_df


def analyze_trade_windows(df, trade_history_df, window_minutes=15):
    """
    分析每次交易前后的价格变化和市场状况
    """
    print("\n" + "=" * 60)
    print("交易窗口详细分析")
    print("=" * 60)

    for i, (_, trade) in enumerate(trade_history_df.iterrows()):
        trade_time = trade["datetime"]

        # 前15分钟、后15分钟的数据
        pre_start = trade_time - timedelta(minutes=window_minutes)
        post_end = trade_time + timedelta(minutes=window_minutes)

        pre_mask = (df["datetime"] >= pre_start) & (df["datetime"] < trade_time)
        post_mask = (df["datetime"] > trade_time) & (df["datetime"] <= post_end)

        pre_data = df[pre_mask]
        post_data = df[post_mask]

        print(
            f"\n{trade['action']} 交易 #{i+1} - {trade_time.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        print(f"交易价格: ${trade['price']:.4f}")

        if not pre_data.empty:
            pre_mid_avg = pre_data["mid_price"].mean()
            pre_spread_avg = pre_data["spread_pct"].mean()
            print(f"交易前15分钟:")
            print(f"  平均中间价: ${pre_mid_avg:.4f}")
            print(f"  平均价差: {pre_spread_avg:.2f}%")
            print(
                f"  价格趋势: {((pre_data['mid_price'].iloc[-1] - pre_data['mid_price'].iloc[0]) / pre_data['mid_price'].iloc[0] * 100):+.2f}%"
            )

        if not post_data.empty:
            post_mid_avg = post_data["mid_price"].mean()
            post_spread_avg = post_data["spread_pct"].mean()
            print(f"交易后15分钟:")
            print(f"  平均中间价: ${post_mid_avg:.4f}")
            print(f"  平均价差: {post_spread_avg:.2f}%")
            print(
                f"  价格趋势: {((post_data['mid_price'].iloc[-1] - post_data['mid_price'].iloc[0]) / post_data['mid_price'].iloc[0] * 100):+.2f}%"
            )

        # 交易相对于前期平均价格的分析
        if not pre_data.empty:
            price_vs_pre_mid = ((trade["price"] - pre_mid_avg) / pre_mid_avg) * 100
            print(f"交易价格相对前期中间价: {price_vs_pre_mid:+.2f}%")


if __name__ == "__main__":
    df, trades = plot_trade_focus_analysis()
    if df is not None and trades is not None:
        analyze_trade_windows(df, trades)
