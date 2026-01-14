import pandas as pd
import numpy as np
import logging
from matplotlib import pyplot as plt
import matplotlib.dates as mdates

logger = logging.getLogger(__name__)


class PortfolioMetrics:
    def __init__(self, sig: pd.DataFrame, pnl: pd.DataFrame):
        self.sig = sig

        self.pnl = pnl.resample("1d").sum().iloc[:, 0]

        self.metrics = {}
        self.start_from_non_zero_sig()

    def start_from_non_zero_sig(self):
        b = self.sig.fillna(0).abs().sum(axis=1)
        b = b[b > 0]
        bdt = b.index.min()
        self.sig = self.sig[self.sig.index >= bdt]
        self.pnl = self.pnl[self.pnl.index >= bdt]
        self.metrics["begin_dt"] = bdt
        self.metrics["end_dt"] = self.sig.index.max()
        self.metrics["run_days"] = (
            self.metrics["end_dt"] - self.metrics["begin_dt"]
        ).days

    def calculate_pnl_metrics(self):
        self.calculate_annualized_return()
        self.calculate_sharpe_ratio()
        self.calculate_sortino_ratio()
        self.calculate_return_statas()
        self.calculate_max_drawdown()
        self.calculate_max_drawdown_duration()
        self.calculate_calmar()
        self.calculate_not_empty_days()

    def calculate_all_metrics(self):
        self.calculate_annualized_return()
        self.calculate_sharpe_ratio()
        self.calculate_sortino_ratio()
        self.calculate_return_statas()
        self.calculate_max_drawdown()
        self.calculate_max_drawdown_duration()
        self.calculate_calmar()
        self.calculate_not_empty_days()
        self.calculate_daily_turnover()
        self.calculate_BPs_return()
        self.calculate_leverage()
        self.calculate_exposure()
        self.calculate_trade_coins()

    def calculate_sharpe_ratio(self):
        avg_return = self.pnl.mean()
        std_dev = self.pnl.std()
        sharpe_ratio = avg_return / std_dev * np.sqrt(365)
        self.metrics["Sharpe Ratio"] = sharpe_ratio

    def calculate_sortino_ratio(self):
        avg_return = self.pnl.mean()
        neg_returns = self.pnl[self.pnl < 0]
        std_dev_neg = neg_returns.std()
        sortino_ratio = avg_return / std_dev_neg * np.sqrt(365)
        self.metrics["Sortino Ratio"] = sortino_ratio

    def calculate_annualized_return(self):
        num_trading_days = len(self.pnl)
        total_return = self.pnl.sum()
        annualized_return = total_return / num_trading_days * 365
        self.metrics["Annualized Return"] = annualized_return

    def calculate_return_statas(self):
        std = self.pnl.std()
        skew = self.pnl.skew()
        kurt = self.pnl.kurt()
        self.metrics["Std"] = std
        self.metrics["Skew"] = skew
        self.metrics["Kurt"] = kurt

    def calculate_max_drawdown(self):
        cumulative_return = (1 + self.pnl).cumprod()
        rolling_max = cumulative_return.cummax()
        drawdown = (rolling_max - cumulative_return) / rolling_max
        max_drawdown = drawdown.max()
        self.metrics["Max Drawdown"] = -1 * max_drawdown

    def calculate_max_drawdown_duration(self):
        cumulative_return = (1 + self.pnl).cumprod()
        drawdown = cumulative_return / cumulative_return.cummax() - 1

        # 找到回撤为0的位置
        zero_indices = np.where(drawdown == 0)[0]

        # 计算相邻的两个0之间的最大天数
        if len(zero_indices) >= 2:
            max_recovery_duration = np.max(np.diff(zero_indices))
        else:
            max_recovery_duration = 0

        # 将结果保存到对象的metrics属性中
        self.metrics["Max Drawdown Days"] = -1 * max_recovery_duration

    def calculate_calmar(self):
        self.metrics["Calmar Ratio"] = (
            -1 * self.metrics["Annualized Return"] / self.metrics["Max Drawdown"]
        )

    def calculate_not_empty_days(self):
        not_empty_days = len(self.pnl[self.pnl != 0])
        self.metrics["Not Empty Days"] = not_empty_days

    def calculate_daily_turnover(self):
        daily_turnover = self.sig.diff().abs().sum(axis=1)
        self.metrics["Daily Turnover"] = daily_turnover.sum() / self.metrics["run_days"]
        self.metrics["Total Turnover"] = daily_turnover.sum()

    def calculate_BPs_return(self):
        BPs_return = self.pnl.sum() * 10000 / self.sig.diff().abs().sum(axis=1).sum()
        self.metrics["BPs Return"] = BPs_return

    def calculate_leverage(self):
        leverage = self.sig.abs().sum(axis=1).mean()
        self.metrics["Leverage"] = leverage

    def calculate_exposure(self):
        exposure = self.sig.sum(axis=1).mean()
        self.metrics["Exposure"] = exposure

    def calculate_trade_coins(self):
        mean_trade_coins = self.sig.copy()
        mean_trade_coins[mean_trade_coins.abs() < 1e-8] = np.nan
        mean_trade_coins = mean_trade_coins.count(axis=1).mean()
        self.metrics["Mean Traded Coins"] = mean_trade_coins

    def draw_curve(self):
        plt.figure(figsize=(16, 12))

        # 完整曲线和完整的 Sharpe 比率
        plt.subplot(2, 1, 1)
        pnl = self.pnl[
            (self.pnl.index > "2021-01-01") & (self.pnl.index < "2050-01-10")
        ]
        sp = round(pnl.mean() / pnl.std() * np.sqrt(365), 2)
        plt.plot(pnl.cumsum(), label=f"Complete pnl, sp={sp}")
        plt.legend()

        # 近90天的曲线和近90天的 Sharpe 比率
        plt.subplot(2, 1, 2)
        sp_90_days = round(self.pnl[-90:].mean() / pnl[-90:].std() * np.sqrt(365), 2)
        plt.plot(pnl[-90:].cumsum(), label=f"Last 90 days pnl, sp={sp_90_days}")
        plt.legend()

        plt.show()

        return pd.DataFrame(pnl)


def draw_rolling_ic(
    df_close: pd.DataFrame,
    sig: pd.DataFrame,
    plot_path="rolling_ic.png",
    factor_name="none",
    rolling_window=60 * 24 * 30,
):
    """
    Plot rolling IC (Information Coefficient) between signals and returns over time

    Parameters:
    -----------
    df_close : pd.DataFrame
        Close price data
    sig : pd.DataFrame
        Strategy signal data
    plot_path : str
        Path to save the plot
    factor_name : str
        Factor name
    rolling_window : int
        Rolling window size (minutes), default 30 days

    Returns:
    --------
    dict : Dictionary containing IC statistics
    """

    logger.info(
        f"Starting rolling IC calculation, factor: {factor_name}, window: {rolling_window} minutes"
    )

    # Data preprocessing: find first non-zero signal timestamp
    df_sig = sig.copy()
    d = df_sig.copy()
    d.fillna(0, inplace=True)
    d = d.abs().sum(axis=1)
    d = d[d > 0]

    if len(d) == 0:
        raise ValueError("Signal data is empty, cannot calculate IC.")

    first_not_zero_dt = d.index.min()
    df_sig = df_sig[df_sig.index >= first_not_zero_dt]
    df_close = df_close[df_close.index >= first_not_zero_dt]

    # Calculate future returns
    df_return = df_close.shift(-1) / df_close - 1

    # Align signal and return data
    common_index = df_sig.index.intersection(df_return.index)
    df_sig_aligned = df_sig.loc[common_index]
    df_return_aligned = df_return.loc[common_index]

    # If multiple columns, take mean
    if len(df_sig_aligned.columns) > 1:
        sig_series = df_sig_aligned.mean(axis=1)
        return_series = df_return_aligned.mean(axis=1)
    else:
        sig_series = df_sig_aligned.iloc[:, 0]
        return_series = df_return_aligned.iloc[:, 0]

    # Calculate rolling IC using pandas rolling correlation
    rolling_ic = sig_series.rolling(
        window=rolling_window, min_periods=rolling_window // 4
    ).corr(return_series)

    # Remove NaN values
    rolling_ic = rolling_ic.dropna()

    if len(rolling_ic) == 0:
        raise ValueError("Cannot calculate valid rolling IC values")

    # Calculate cumulative IC
    cumulative_ic = rolling_ic.cumsum()

    # Calculate statistics
    ic_mean = rolling_ic.mean()
    ic_std = rolling_ic.std()
    ic_ir = ic_mean / ic_std if ic_std > 0 else 0
    ic_win_rate = (rolling_ic > 0).sum() / len(rolling_ic)

    # Plotting
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 10))

    # Top-left: Rolling IC time series
    ax1.plot(
        rolling_ic.index,
        rolling_ic,
        color="blue",
        alpha=0.7,
        linewidth=1,
        label="Rolling IC",
    )
    ax1.axhline(y=0, color="red", linestyle="--", alpha=0.7)
    ax1.axhline(
        y=ic_mean, color="green", linestyle="-", alpha=0.7, label=f"Mean: {ic_mean:.4f}"
    )
    ax1.fill_between(
        rolling_ic.index,
        ic_mean - ic_std,
        ic_mean + ic_std,
        color="green",
        alpha=0.1,
        label=f"±1 Std Dev",
    )
    ax1.set_title(
        f"Rolling IC Time Series - {factor_name}", fontsize=12, fontweight="bold"
    )
    ax1.set_ylabel("IC Value")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Top-right: Cumulative IC
    ax2.plot(
        cumulative_ic.index,
        cumulative_ic,
        color="orange",
        linewidth=2,
        label="Cumulative IC",
    )
    ax2.axhline(y=0, color="red", linestyle="--", alpha=0.7)
    ax2.set_title("Cumulative IC", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Cumulative IC")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Bottom-left: IC distribution histogram
    ax3.hist(rolling_ic, bins=30, alpha=0.7, color="skyblue", edgecolor="black")
    ax3.axvline(
        x=ic_mean, color="red", linestyle="-", linewidth=2, label=f"Mean: {ic_mean:.4f}"
    )
    ax3.axvline(x=0, color="gray", linestyle="--", alpha=0.7)
    ax3.set_title("IC Distribution Histogram", fontsize=12, fontweight="bold")
    ax3.set_xlabel("IC Value")
    ax3.set_ylabel("Frequency")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Bottom-right: Statistics text
    stats_text = f"""Rolling IC Statistics:

IC Mean: {ic_mean:.6f}
IC Std Dev: {ic_std:.6f}
IC Information Ratio: {ic_ir:.6f}
IC Win Rate: {ic_win_rate:.2%}
Observations: {len(rolling_ic)}
Rolling Window: {rolling_window} minutes

Data Range:
Start Time: {rolling_ic.index.min()}
End Time: {rolling_ic.index.max()}"""

    ax4.text(
        0.05,
        0.95,
        stats_text,
        transform=ax4.transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8),
    )
    ax4.axis("off")  # Hide axes

    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Return statistical results
    result = {
        "factor_name": factor_name,
        "rolling_ic": rolling_ic,
        "cumulative_ic": cumulative_ic,
        "statistics": {
            "ic_mean": ic_mean,
            "ic_std": ic_std,
            "ic_ir": ic_ir,
            "ic_win_rate": ic_win_rate,
            "observation_count": len(rolling_ic),
            "rolling_window": rolling_window,
        },
    }

    return result


def draw_seg_return(
    df_close: pd.DataFrame,
    sig: pd.DataFrame,
    plot_path="seg_return.png",
    factor_name="none",
    seg_num=5,
):
    """
    Calculate segmented returns and plot bar charts with factor and return distributions

    Parameters:
    -----------
    df_close : pd.DataFrame
        Close price data
    sig : pd.DataFrame
        Strategy signal data
    plot_path : str
        Path to save the plot
    factor_name : str
        Factor name
    seg_num : int
        Number of segments

    Returns:
    --------
    dict : Dictionary containing long and short group mean returns
    """

    logger.info(
        f"Starting segmented return analysis, factor: {factor_name}, segments: {seg_num}"
    )

    # Data preprocessing: find first non-zero signal timestamp
    df_sig = sig.copy()
    d = df_sig.copy()
    d.fillna(0, inplace=True)
    d = d.abs().sum(axis=1)
    d = d[d > 0]

    if len(d) == 0:
        raise ValueError("Signal data is empty, cannot calculate returns.")

    first_not_zero_dt = d.index.min()
    df_sig = df_sig[df_sig.index >= first_not_zero_dt]
    df_close = df_close[df_close.index >= first_not_zero_dt]

    # Calculate returns
    df_rtn = df_close.shift(-1) / df_close - 1

    # Align data and get factor values and returns for distribution analysis
    common_index = df_sig.index.intersection(df_rtn.index)
    df_sig_aligned = df_sig.loc[common_index]
    df_rtn_aligned = df_rtn.loc[common_index]

    # Get factor and return values for distribution (flatten all values)
    factor_values = df_sig_aligned.values.flatten()
    return_values = df_rtn_aligned.values.flatten()

    # Remove NaN values
    valid_mask = ~(pd.isna(factor_values) | pd.isna(return_values))
    factor_values = factor_values[valid_mask]
    return_values = return_values[valid_mask]

    # Calculate statistics for factor and returns
    factor_stats = {
        "mean": np.mean(factor_values),
        "std": np.std(factor_values),
        "skew": pd.Series(factor_values).skew(),
        "kurt": pd.Series(factor_values).kurt(),
    }

    return_stats = {
        "mean": np.mean(return_values),
        "std": np.std(return_values),
        "skew": pd.Series(return_values).skew(),
        "kurt": pd.Series(return_values).kurt(),
    }

    # Separate long and short signals
    long_sig = df_sig.copy()
    short_sig = df_sig.copy()
    long_sig[long_sig <= 0] = 0  # Keep positive signals (long)
    short_sig[short_sig >= 0] = 0  # Keep negative signals (short)

    def calculate_segmented_returns(signal_df, signal_type):
        """Calculate segmented mean returns"""
        if signal_df.abs().sum().sum() == 0:
            return {}

        # Get valid signals (non-zero)
        valid_signals = signal_df[signal_df.abs() > 1e-8].stack()
        if len(valid_signals) == 0:
            return {}

        # Calculate quantile thresholds for signal strength
        signal_abs = valid_signals.abs()
        quantiles = np.linspace(0, 1, seg_num + 1)
        thresholds = [signal_abs.quantile(q) for q in quantiles]

        group_results = {}

        # Group by quantiles
        for i in range(seg_num):
            group_name = f"Group_{i+1}"

            # Determine threshold range for current group
            if i == 0:
                mask = (signal_df.abs() >= thresholds[i]) & (
                    signal_df.abs() <= thresholds[i + 1]
                )
            else:
                mask = (signal_df.abs() > thresholds[i]) & (
                    signal_df.abs() <= thresholds[i + 1]
                )

            # Create signal for current group
            group_signal = signal_df.copy()
            group_signal[~mask] = 0

            if group_signal.abs().sum().sum() == 0:
                continue

            # Calculate returns for current group
            group_returns = []
            for col in group_signal.columns:
                col_signal = group_signal[col]
                col_return = df_rtn[col] * col_signal.shift(1)  # Use previous signal
                group_returns.append(col_return)

            # Combine returns from all assets
            total_group_return = pd.concat(group_returns, axis=1).sum(axis=1)
            total_group_return.fillna(0, inplace=True)

            # Calculate mean return
            if len(total_group_return[total_group_return != 0]) > 0:
                mean_return = total_group_return.mean()
                signal_count = (group_signal.abs() > 1e-8).sum().sum()

                group_results[group_name] = {
                    "mean_return": mean_return,
                    "signal_count": signal_count,
                }

        return group_results

    # Calculate long and short group returns
    long_results = calculate_segmented_returns(long_sig, "Long")
    short_results = calculate_segmented_returns(short_sig, "Short")

    # Create plots
    if long_results or short_results:
        # Create 2x2 subplot layout
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 12))

        # Top-left: Factor distribution histogram
        ax1.hist(
            factor_values, bins=10, alpha=0.7, color="lightblue", edgecolor="black"
        )
        ax1.axvline(
            x=factor_stats["mean"],
            color="red",
            linestyle="-",
            linewidth=2,
            label=f"Mean: {factor_stats['mean']:.5f}",
        )
        ax1.set_title(
            f"Factor Distribution - {factor_name}", fontsize=12, fontweight="bold"
        )
        ax1.set_xlabel("Factor Value")
        ax1.set_ylabel("Frequency")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Add factor statistics text
        factor_stats_text = f"""Factor Statistics:
Mean: {factor_stats['mean']:.6f}
Std: {factor_stats['std']:.6f}
Skew: {factor_stats['skew']:.4f}
Kurt: {factor_stats['kurt']:.4f}"""

        ax1.text(
            0.02,
            0.98,
            factor_stats_text,
            transform=ax1.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
        )

        # Top-right: Return distribution histogram
        ax2.hist(
            return_values, bins=10, alpha=0.7, color="lightgreen", edgecolor="black"
        )
        ax2.axvline(
            x=return_stats["mean"],
            color="red",
            linestyle="-",
            linewidth=2,
            label=f"Mean: {return_stats['mean']:.5f}",
        )
        ax2.set_title("Return Distribution", fontsize=12, fontweight="bold")
        ax2.set_xlabel("Return Value")
        ax2.set_ylabel("Frequency")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # Add return statistics text
        return_stats_text = f"""Return Statistics:
Mean: {return_stats['mean']:.6f}
Std: {return_stats['std']:.6f}
Skew: {return_stats['skew']:.4f}
Kurt: {return_stats['kurt']:.4f}"""

        ax2.text(
            0.02,
            0.98,
            return_stats_text,
            transform=ax2.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcyan", alpha=0.8),
        )

        # Bottom-left: Long groups mean return bar chart
        if long_results:
            groups = list(long_results.keys())
            mean_returns = [long_results[g]["mean_return"] for g in groups]

            bars1 = ax3.bar(groups, mean_returns, color="skyblue", alpha=0.8)
            ax3.set_title("Long Groups - Mean Return", fontsize=12, fontweight="bold")
            ax3.set_ylabel("Mean Return")
            ax3.set_xlabel("Groups")
            ax3.grid(True, alpha=0.3)

            # Add value labels on bars
            for bar, value in zip(bars1, mean_returns):
                height = bar.get_height()
                ax3.text(
                    bar.get_x() + bar.get_width() / 2,
                    (
                        height + max(mean_returns) * 0.01
                        if height >= 0
                        else height - max(mean_returns) * 0.01
                    ),
                    f"{value:.5f}",
                    ha="center",
                    va="bottom" if height >= 0 else "top",
                    fontsize=10,
                )
        else:
            ax3.text(
                0.5,
                0.5,
                "No Long Signals",
                transform=ax3.transAxes,
                ha="center",
                va="center",
                fontsize=16,
                color="gray",
            )
            ax3.set_title("Long Groups - Mean Return", fontsize=12, fontweight="bold")

        # Bottom-right: Short groups mean return bar chart
        if short_results:
            groups = list(short_results.keys())
            mean_returns = [short_results[g]["mean_return"] for g in groups]

            bars2 = ax4.bar(groups, mean_returns, color="lightcoral", alpha=0.8)
            ax4.set_title("Short Groups - Mean Return", fontsize=12, fontweight="bold")
            ax4.set_ylabel("Mean Return")
            ax4.set_xlabel("Groups")
            ax4.grid(True, alpha=0.3)

            # Add value labels on bars
            for bar, value in zip(bars2, mean_returns):
                height = bar.get_height()
                ax4.text(
                    bar.get_x() + bar.get_width() / 2,
                    (
                        height + max(mean_returns) * 0.01
                        if height >= 0
                        else height - max(mean_returns) * 0.01
                    ),
                    f"{value:.5f}",
                    ha="center",
                    va="bottom" if height >= 0 else "top",
                    fontsize=10,
                )
        else:
            ax4.text(
                0.5,
                0.5,
                "No Short Signals",
                transform=ax4.transAxes,
                ha="center",
                va="center",
                fontsize=16,
                color="gray",
            )
            ax4.set_title("Short Groups - Mean Return", fontsize=12, fontweight="bold")

        plt.tight_layout()
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        plt.close()

    # Organize return results
    result = {
        "factor_name": factor_name,
        "factor_statistics": factor_stats,
        "return_statistics": return_stats,
        "long_groups": long_results,
        "short_groups": short_results,
        "total_long_signals": long_sig[long_sig > 0].count().sum(),
        "total_short_signals": short_sig[short_sig < 0].count().sum(),
        "summary": {
            "long_group_count": len(long_results),
            "short_group_count": len(short_results),
            "best_long_return": (
                max([stats["mean_return"] for stats in long_results.values()])
                if long_results
                else 0
            ),
            "best_short_return": (
                max([stats["mean_return"] for stats in short_results.values()])
                if short_results
                else 0
            ),
        },
    }
    return result


def draw_pos_neg_curve(
    df_close: pd.DataFrame,
    sig: pd.DataFrame,
    fee=0.0,
    from_dt="2021-01-01",
    end_dt="2050-01-10",
    default_shift=1,
    plot_path="pnl_pos_neg_curve.png",
    factor_name="none",
):
    """
    绘制正负信号收益曲线

    图片上方是只多头的pnl图像，图片下方是只空头的pnl图像
    上方图像右侧展示多头pnl指标，下方展示空头pnl指标

    Args:
        df_close: 收盘价数据
        sig: 策略信号数据
        fee: 交易手续费
        from_dt: 开始日期
        end_dt: 结束日期
        default_shift: 信号滞后期数
        plot_path: 图片保存路径
        factor_name: 因子名称

    Returns:
        dict: 包含多头和空头的pnl和metrics
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import os

    # 数据预处理
    df_sig = sig.copy()
    d = df_sig.copy()
    d.fillna(0, inplace=True)
    d = d.abs().sum(axis=1)
    d = d[d > 0]

    if len(d) == 0:
        logger.warning("信号数据为空，无法计算收益。")
        return {
            "long_pnl": pd.Series(dtype=float, index=df_sig.index).fillna(0),
            "short_pnl": pd.Series(dtype=float, index=df_sig.index).fillna(0),
            "long_metrics": {},
            "short_metrics": {},
        }

    first_not_zero_dt = d.index.min()

    # 筛选有效数据
    df_sig = df_sig[df_sig.index >= first_not_zero_dt]
    df_close = df_close[df_close.index >= first_not_zero_dt]
    df_rtn_1h = df_close.shift(-1) / df_close - 1
    df_sig_delta = df_sig - df_sig.shift(1)
    df_sig_delta = df_sig_delta.abs()

    # 分离多头和空头信号
    long_sig = df_sig.copy()
    long_sig[long_sig <= 0] = 0  # 只保留正信号（多头）

    short_sig = df_sig.copy()
    short_sig[short_sig >= 0] = 0  # 只保留负信号（空头）

    # 计算多头和空头的收益
    long_sig_delta = long_sig - long_sig.shift(1)
    long_sig_delta = long_sig_delta.abs()
    short_sig_delta = short_sig - short_sig.shift(1)
    short_sig_delta = short_sig_delta.abs()

    # 计算多头收益
    df_rtn_long = (
        df_rtn_1h[long_sig.columns] * long_sig.shift(default_shift)
        - long_sig_delta * fee
    )

    # 计算空头收益
    df_rtn_short = (
        df_rtn_1h[short_sig.columns] * short_sig.shift(default_shift)
        - short_sig_delta * fee
    )

    # 时间过滤
    from_dt_parsed = pd.to_datetime(from_dt, utc=True)
    end_dt_parsed = pd.to_datetime(end_dt, utc=True)

    long_pnl = df_rtn_long[
        (df_rtn_long.index > from_dt_parsed) & (df_rtn_long.index < end_dt_parsed)
    ].sum(axis=1)
    long_pnl.fillna(0, inplace=True)

    short_pnl = df_rtn_short[
        (df_rtn_short.index > from_dt_parsed) & (df_rtn_short.index < end_dt_parsed)
    ].sum(axis=1)
    short_pnl.fillna(0, inplace=True)

    # 计算累计收益和最大回撤
    long_cum_pnl = long_pnl.cumsum()
    long_cumulative_max = long_cum_pnl.cummax()
    long_drawdown = long_cumulative_max - long_cum_pnl

    short_cum_pnl = short_pnl.cumsum()
    short_cumulative_max = short_cum_pnl.cummax()
    short_drawdown = short_cumulative_max - short_cum_pnl

    # 计算metrics
    long_port = PortfolioMetrics(sig=long_sig, pnl=pd.DataFrame(long_pnl))
    long_port.calculate_all_metrics()
    long_metrics = long_port.metrics

    short_port = PortfolioMetrics(sig=short_sig, pnl=pd.DataFrame(short_pnl))
    short_port.calculate_all_metrics()
    short_metrics = short_port.metrics

    # 绘图
    plt.figure(figsize=(18, 12))

    # 上方图：多头PnL
    ax1 = plt.subplot(2, 1, 1)
    ax1_twin = ax1.twinx()

    # 多头累计收益
    long_sp = (
        round(long_pnl.mean() / long_pnl.std() * np.sqrt(365 * 24), 2)
        if long_pnl.std() > 0
        else 0
    )
    ax1.plot(
        long_cum_pnl, color="green", label=f"Long PnL, Sharpe={long_sp}", linewidth=2
    )
    ax1.set_ylabel("Long Cumulative PnL", color="green", fontsize=12)
    ax1.tick_params(axis="y", labelcolor="green")
    ax1.grid(True, alpha=0.3)

    # 多头最大回撤（右轴）
    ax1_twin.plot(
        -long_drawdown, color="lightgreen", label="Long Max Drawdown", alpha=0.7
    )
    ax1_twin.fill_between(
        long_pnl.index, -long_drawdown, 0, color="lightgreen", alpha=0.2
    )
    ax1_twin.tick_params(axis="y", labelcolor="lightgreen")
    ax1_twin.set_ylabel("Long Max Drawdown", color="lightgreen", fontsize=12)

    ax1.legend(loc="upper left")
    ax1.set_title(
        f"Long Position PnL - Factor: {factor_name} - Fee: {fee}",
        fontsize=14,
        fontweight="bold",
    )

    # 多头指标文本（右侧）
    long_metrics_text = "\n".join(
        [
            (
                f"{key}: {value:.5f}"
                if isinstance(value, (int, float))
                else f"{key}: {value}"
            )
            for key, value in long_metrics.items()
        ]
    )
    ax1.text(
        1.15,
        0.5,
        long_metrics_text,
        transform=ax1.transAxes,
        fontsize=10,
        verticalalignment="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgreen", alpha=0.8),
    )

    # 下方图：空头PnL
    ax2 = plt.subplot(2, 1, 2)
    ax2_twin = ax2.twinx()

    # 空头累计收益
    short_sp = (
        round(short_pnl.mean() / short_pnl.std() * np.sqrt(365 * 24), 2)
        if short_pnl.std() > 0
        else 0
    )
    ax2.plot(
        short_cum_pnl, color="red", label=f"Short PnL, Sharpe={short_sp}", linewidth=2
    )
    ax2.set_ylabel("Short Cumulative PnL", color="red", fontsize=12)
    ax2.tick_params(axis="y", labelcolor="red")
    ax2.grid(True, alpha=0.3)

    # 空头最大回撤（右轴）
    ax2_twin.plot(
        -short_drawdown, color="lightcoral", label="Short Max Drawdown", alpha=0.7
    )
    ax2_twin.fill_between(
        short_pnl.index, -short_drawdown, 0, color="lightcoral", alpha=0.2
    )
    ax2_twin.tick_params(axis="y", labelcolor="lightcoral")
    ax2_twin.set_ylabel("Short Max Drawdown", color="lightcoral", fontsize=12)

    ax2.legend(loc="upper left")
    ax2.set_title(
        f"Short Position PnL - Factor: {factor_name} - Fee: {fee}",
        fontsize=14,
        fontweight="bold",
    )
    ax2.set_xlabel("Time", fontsize=12)

    # 空头指标文本（右侧）
    short_metrics_text = "\n".join(
        [
            (
                f"{key}: {value:.5f}"
                if isinstance(value, (int, float))
                else f"{key}: {value}"
            )
            for key, value in short_metrics.items()
        ]
    )
    ax2.text(
        1.15,
        0.5,
        short_metrics_text,
        transform=ax2.transAxes,
        fontsize=10,
        verticalalignment="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightcoral", alpha=0.8),
    )

    # 保存图片
    dir_path = os.path.dirname(plot_path)
    if dir_path and not os.path.exists(dir_path):
        os.makedirs(dir_path, exist_ok=True)

    plt.tight_layout()
    plt.subplots_adjust(right=0.85)  # 为右侧指标文本留出空间
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 返回结果
    result = {
        "long_pnl": long_pnl,
        "short_pnl": short_pnl,
        "long_metrics": long_metrics,
        "short_metrics": short_metrics,
        "combined_metrics": {
            "long_total_signals": (long_sig > 0).sum().sum(),
            "short_total_signals": (short_sig < 0).sum().sum(),
            "long_sharpe": long_sp,
            "short_sharpe": short_sp,
        },
    }

    return result


def draw_seg_curve(
    df_close: pd.DataFrame,
    sig: pd.DataFrame,
    fee=0.0,
    from_dt="2021-01-01",
    end_dt="2050-01-10",
    default_shift=1,
    plot_path="pnl_sel_curve.png",
    factor_name="none",
    seg_num=5,
    quantile_window=60 * 24 * 7,
):
    """
    绘制分组收益曲线，正负信号分别按分位数分组展示。
    每一列（标的）单独计算分位数，然后汇总每组的PnL。
    """
    # 筛选有效数据
    df_sig = sig.copy()
    d = df_sig.copy()
    d.fillna(0, inplace=True)
    d = d.abs().sum(axis=1)
    d = d[d > 0]
    if len(d) == 0:
        raise ValueError("信号数据为空，无法计算收益。")

    first_not_zero_dt = d.index.min()
    df_sig = df_sig[df_sig.index >= first_not_zero_dt]
    df_close = df_close[df_close.index >= first_not_zero_dt]

    # 分离正负信号
    pos_sig = df_sig.copy()
    neg_sig = df_sig.copy()
    pos_sig[pos_sig <= 0] = 0
    neg_sig[neg_sig >= 0] = 0
    print(f"正向信号数量: {pos_sig[pos_sig > 0].count().sum()}")
    print(f"负向信号数量: {neg_sig[neg_sig < 0].count().sum()}")
    # 计算收益率
    df_rtn_1h = df_close.shift(-1) / df_close - 1
    df_sig_delta = df_sig - df_sig.shift(1)
    df_sig_delta = df_sig_delta.abs()

    from_dt_parsed = pd.to_datetime(from_dt, utc=True)
    end_dt_parsed = pd.to_datetime(end_dt, utc=True)

    def calculate_group_pnl(signal_df, signal_name):
        """为每一列单独计算分位数，然后汇总每组的PnL，使用PortfolioMetrics计算指标"""
        if signal_df.abs().sum().sum() == 0:
            return {}, {}

        group_pnls = {}
        group_metrics = {}

        # 初始化每组的PnL累积
        for i in range(seg_num):
            group_pnls[f"{signal_name}_Group_{i+1}"] = pd.Series(
                0.0, index=signal_df.index
            )

        # 存储每组的信号用于计算指标
        group_signals = {}
        for i in range(seg_num):
            group_signals[f"{signal_name}_Group_{i+1}"] = pd.DataFrame(
                0.0, index=signal_df.index, columns=signal_df.columns
            )

        # 计算分位数阈值
        quantiles = np.linspace(0, 1, seg_num + 1)

        # 为每一列（标的）单独处理
        for col in signal_df.columns:
            col_signal = signal_df[col].copy()

            # 创建有效信号DataFrame（只保留非0值）
            valid_signal_df = col_signal[col_signal.abs() > 1e-8]
            if len(valid_signal_df) == 0:
                continue

            # 对有效信号的绝对值进行分位数计算
            abs_valid_signal = valid_signal_df.abs()

            for i in range(seg_num):
                q_low = quantiles[i]
                q_high = quantiles[i + 1]

                # 计算有效信号的滚动分位数阈值
                threshold_low = abs_valid_signal.rolling(
                    window=quantile_window, min_periods=quantile_window // 4
                ).quantile(q_low)
                threshold_high = abs_valid_signal.rolling(
                    window=quantile_window, min_periods=quantile_window // 4
                ).quantile(q_high)

                # 将阈值扩展到原始信号的时间索引上
                threshold_low_full = threshold_low.reindex(
                    col_signal.index, method="ffill"
                )
                threshold_high_full = threshold_high.reindex(
                    col_signal.index, method="ffill"
                )

                # 创建该分组的信号掩码（只针对有效信号进行分组）
                abs_signal = col_signal.abs()
                if i == 0:  # 第一组包含下边界
                    mask = (
                        (abs_signal >= threshold_low_full)
                        & (abs_signal <= threshold_high_full)
                        & (abs_signal > 1e-8)
                    )
                else:
                    mask = (
                        (abs_signal > threshold_low_full)
                        & (abs_signal <= threshold_high_full)
                        & (abs_signal > 1e-8)
                    )

                # 创建该列在该组的信号
                group_col_signal = col_signal.copy()
                group_col_signal[~mask] = 0
                # 标准化处理，每个分组权重统一平均，避免组间信号强度差异过大
                group_col_signal /= i + 1

                if group_col_signal.abs().sum() == 0:
                    continue

                # 存储该组的信号
                group_signals[f"{signal_name}_Group_{i+1}"][col] = group_col_signal

                # 计算该列在该组的PnL
                col_rtn = df_rtn_1h[col] * group_col_signal.shift(default_shift)
                col_turnover = (
                    group_col_signal - group_col_signal.shift(1)
                ).abs() * fee
                col_pnl = col_rtn - col_turnover

                # 筛选时间范围
                col_pnl_filtered = col_pnl[
                    (col_pnl.index > from_dt_parsed) & (col_pnl.index < end_dt_parsed)
                ]
                col_pnl_filtered.fillna(0, inplace=True)

                # 累加到该组的总PnL中
                group_pnls[f"{signal_name}_Group_{i+1}"] = group_pnls[
                    f"{signal_name}_Group_{i+1}"
                ].add(col_pnl_filtered, fill_value=0)

        # 使用PortfolioMetrics计算每组的指标
        for i in range(seg_num):
            group_name = f"{signal_name}_Group_{i+1}"
            pnl = group_pnls[group_name]
            group_sig = group_signals[group_name]

            # 筛选时间范围的信号
            group_sig_filtered = group_sig[
                (group_sig.index > from_dt_parsed) & (group_sig.index < end_dt_parsed)
            ]

            try:
                # 使用PortfolioMetrics计算指标
                port = PortfolioMetrics(sig=group_sig_filtered, pnl=pd.DataFrame(pnl))
                port.calculate_sharpe_ratio()
                port.calculate_BPs_return()
                # 获取计算的指标
                sharpe = port.metrics.get("Sharpe Ratio", 0)
                bps_return = port.metrics.get("BPs Return", 0)
                # 转换为累计PnL用于绘图
                group_pnls[group_name] = pnl.cumsum()
                group_metrics[group_name] = {
                    "sharpe": sharpe,
                    "bps_return": bps_return,
                }
            except Exception as e:
                print(f"Error calculating metrics for {group_name}: {e}")
                # 如果PortfolioMetrics计算失败，从结果中移除该组
                del group_pnls[group_name]

        return group_pnls, group_metrics

    # 计算正向信号各组的PnL
    pos_pnls, pos_metrics = calculate_group_pnl(pos_sig, "Positive")

    # 计算负向信号各组的PnL
    neg_pnls, neg_metrics = calculate_group_pnl(neg_sig, "Negative")

    if pos_pnls or neg_pnls:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12))

        # 颜色映射
        colors = plt.cm.Set1(np.linspace(0, 1, seg_num))

        # 上图：正向信号分组收益
        if pos_pnls:
            for i, (group_name, cum_pnl) in enumerate(pos_pnls.items()):
                metrics = pos_metrics[group_name]
                label = f"{group_name} (Sharpe: {metrics['sharpe']:.2f}, BPs: {metrics['bps_return']:.2f})"
                ax1.plot(
                    cum_pnl, color=colors[i % len(colors)], label=label, linewidth=2
                )

            ax1.set_title(
                f"Positive Signals Grouped PnL - Factor: {factor_name}",
                fontsize=14,
              � fontweight="bold",
            )
            ax1.set_ylabel("Cumulative PnL", fontsize=12)
            ax1.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
            ax1.grid(True, alpha=0.3)
        else:
            ax1.text(
                0.5,
                0.5,
                "No Positive Signals",
                transform=ax1.transAxes,
                ha="center",
                va="center",
                fontsize=16,
                color="gray",
            )
            ax1.set_title(
                f"Positive Signals Grouped PnL - Factor: {factor_name}",
                fontsize=14,
                fontweight="bold",
            )

        # 下图：负向信号分组收益
        if neg_pnls:
            for i, (group_name, cum_pnl) in enumerate(neg_pnls.items()):
                metrics = neg_metrics[group_name]
                label = f"{group_name} (Sharpe: {metrics['sharpe']:.2f}, BPs: {metrics['bps_return']:.2f})"
                ax2.plot(
                    cum_pnl,
                    color=colors[i % len(colors)],
                    label=label,
                    linewidth=2,
                    linestyle="--",
                )

            ax2.set_title(
                "Negative Signals Grouped PnL", fontsize=14, fontweight="bold"
            )
            ax2.set_ylabel("Cumulative PnL", fontsize=12)
            ax2.set_xlabel("Time", fontsize=12)
            ax2.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
            ax2.grid(True, alpha=0.3)
        else:
            ax2.text(
                0.5,
                0.5,
                "No Negative Signals",
                transform=ax2.transAxes,
                ha="center",
                va="center",
                fontsize=16,
                color="gray",
            )
            ax2.set_title(
                "Negative Signals Grouped PnL", fontsize=14, fontweight="bold"
            )
            ax2.set_xlabel("Time", fontsize=12)

        plt.tight_layout()
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")

    # 返回结果
    result = {
        "positive_groups": pos_metrics,
        "negative_groups": neg_metrics,
        "positive_pnls": pos_pnls,
        "negative_pnls": neg_pnls,
        "total_positive_signals": pos_sig[pos_sig > 0].count().sum(),
        "total_negative_signals": neg_sig[neg_sig < 0].count().sum(),
    }

    return result


def plot_signal(signal: pd.DataFrame, target_symbol: str, output_path: str):
    """
    绘制信号分析图表，包含时间序列和分布直方图

    Args:
        signal: 信号数据，DataFrame格式
        target_symbol: 目标交易对名称

    Returns:
        tuple: (图片保存路径, 数据保存路径)
    """
    # 创建包含两个子图的图表
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 6))

    # 第一个子图：signal随时间变化
    ax1.plot(signal.index, signal[target_symbol], linewidth=1.5, color="blue")
    ax1.set_title(f"{target_symbol} Signal Over Time", fontsize=14)
    ax1.set_xlabel("Time", fontsize=12)
    ax1.set_ylabel("Signal Value", fontsize=12)
    ax1.grid(True, alpha=0.3)

    # 格式化X轴日期显示
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))  # 每2个月显示一次
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

    # 添加零线参考
    ax1.axhline(y=0, color="red", linestyle="--", alpha=0.5)

    # 第二个子图：signal分布直方图
    signal_values = signal[target_symbol].dropna()
    n_bins = min(50, len(signal_values) // 100 + 10)  # 动态确定bins数量

    ax2.hist(signal_values, bins=n_bins, alpha=0.7, color="skyblue", edgecolor="black")
    ax2.set_title(f"{target_symbol} Signal Distribution", fontsize=14)
    ax2.set_xlabel("Signal Value", fontsize=12)
    ax2.set_ylabel("Frequency", fontsize=12)
    ax2.grid(True, alpha=0.3)

    # 添加统计信息到分布图
    mean_val = signal_values.mean()
    std_val = signal_values.std()
    median_val = signal_values.median()

    ax2.axvline(
        mean_val, color="red", linestyle="-", alpha=0.8, label=f"Mean: {mean_val:.2f}"
    )
    ax2.axvline(
        median_val,
        color="green",
        linestyle="-",
        alpha=0.8,
        label=f"Median: {median_val:.2f}",
    )
    ax2.axvline(
        mean_val + std_val,
        color="orange",
        linestyle="--",
        alpha=0.6,
        label=f"+1σ: {mean_val + std_val:.2f}",
    )
    ax2.axvline(
        mean_val - std_val,
        color="orange",
        linestyle="--",
        alpha=0.6,
        label=f"-1σ: {mean_val - std_val:.2f}",
    )

    ax2.legend(fontsize=10)

    # 添加统计信息文本框，增加偏度(skew)和峰度(kurt)
    skew_val = signal_values.skew()
    kurt_val = signal_values.kurt()
    stats_text = (
        f"Count: {len(signal_values)}\n"
        f"Mean: {mean_val:.4f}\n"
        f"Std: {std_val:.4f}\n"
        f"Min: {signal_values.min():.4f}\n"
        f"Max: {signal_values.max():.4f}\n"
        f"Skew: {skew_val:.4f}\n"
        f"Kurt: {kurt_val:.4f}"
    )
    ax2.text(
        0.02,
        0.98,
        stats_text,
        transform=ax2.transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
        fontsize=9,
    )

    plt.tight_layout()

    # 保存图片
    signal_plot_path = output_path
    plt.savefig(signal_plot_path, dpi=300, bbox_inches="tight")


def draw_curve(
    df_close: pd.DataFrame,
    sig: pd.DataFrame,
    fee=0.0,
    if_draw=True,
    from_dt="2021-01-01",
    end_dt="2050-01-10",
    default_shift=1,
    plot_path="pnl_curve.png",
    factor_name="",
):
    """
    绘制收益曲线，并在第一张图中显示最大回撤，右侧Y轴显示最大回撤的刻度。
    :param df_close: 收盘价数据
    :param sig: 策略信号数据
    :param fee: 交易手续费
    :param if_draw: 是否绘制图形
    :param from_dt: 开始日期
    :return: pnl 数据的 DataFrame
    """
    # 完整曲线和完整的 Sharpe 比率
    df_sig = sig.copy()
    d = df_sig.copy()
    d.fillna(0, inplace=True)
    d = d.abs().sum(axis=1)
    d = d[d > 0]
    if len(d) == 0:
        logger.warning("信号数据为空，无法计算收益。")
        return {
            "pnl": pd.Series(dtype=float, index=df_sig.index).fillna(0),
            "metrics": {},
        }

    first_not_zero_dt = d.index.min()

    # 筛选有效数据
    df_sig = df_sig[df_sig.index >= first_not_zero_dt]
    df_close = df_close[df_close.index >= first_not_zero_dt]
    df_rtn_1h = df_close.shift(-1) / df_close - 1
    df_sig_delta = df_sig - df_sig.shift(1)
    df_sig_delta = df_sig_delta.abs()
    # 计算上一根k线的收益率,上一信号* 收益率 - 下一轮新的交易的手续费
    df_rtn_sig = (
        df_rtn_1h[df_sig.columns] * df_sig.shift(default_shift) - df_sig_delta * fee
    )
    from_dt_parsed = pd.to_datetime(from_dt, utc=True)
    end_dt_parsed = pd.to_datetime(end_dt, utc=True)
    pnl = df_rtn_sig[
        (df_rtn_sig.index > from_dt_parsed) & (df_rtn_sig.index < end_dt_parsed)
    ].sum(axis=1)
    pnl.fillna(0, inplace=True)
    # 计算累计收益和最大回撤
    cum_pnl = pnl.cumsum()
    cumulative_max = cum_pnl.cummax()
    drawdown = cumulative_max - cum_pnl

    port = PortfolioMetrics(sig=df_sig, pnl=pd.DataFrame(pnl))
    port.calculate_all_metrics()
    metrics = port.metrics
    result = {"pnl": pnl, "metrics": metrics}
    if if_draw:
        plt.figure(figsize=(16, 12))

        # 第一张图：累计收益 + 最大回撤（右轴）
        plt.subplot(2, 1, 1)
        ax1 = plt.gca()  # 左侧Y轴
        ax2 = ax1.twinx()  # 右侧Y轴

        # 左侧Y轴：累计收益
        sp = round(pnl.mean() / pnl.std() * np.sqrt(365 * 24), 2)
        ax1.plot(cum_pnl, color="blue", label=f"Complete pnl, sp={sp}")
        ax1.set_ylabel("Cumulative PnL", color="blue")
        ax1.tick_params(axis="y", labelcolor="blue")

        # 右侧Y轴：最大回撤
        ax2.plot(
            -drawdown, color="gray", label="Max Drawdown", alpha=0.5
        )  # 显示最大回撤的负值
        ax2.fill_between(pnl.index, -drawdown, 0, color="gray", alpha=0.2)
        ax2.tick_params(axis="y", labelcolor="gray")

        # 图例
        ax1.legend(loc="upper left")

        plt.title(
            f"Complete PnL Curve with Max Drawdown - Factor: {factor_name} - Fee: {fee}",
            fontsize=12,
        )

        # 第二张图：收盘价格随时间变化的曲线
        plt.subplot(2, 1, 2)
        ax3 = plt.gca()  # 获取第二个子图的轴对象

        # 获取对应时间段的价格数据
        price_data = df_close[
            (df_close.index > from_dt) & (df_close.index < "2050-01-10")
        ]

        # 归一化价格数据到起始点为1
        normalized_price = price_data / price_data.iloc[0]

        if len(price_data.columns) == 1:
            # 单个币种
            coin_name = price_data.columns[0]
            plt.plot(
                normalized_price.index,
                normalized_price[coin_name],
                color="green",
                label=f"{coin_name} Normalized Price",
                linewidth=2,
            )
        else:
            for i, coin in enumerate(price_data.columns):
                plt.plot(
                    normalized_price.index,
                    normalized_price[coin],
                    label=f"{coin} Normalized Price",
                    alpha=0.7,
                )
        # 在图的右侧添加指标文本框
        metrics_text = "\n".join(
            [
                (
                    f"{key}: {value:.5f}"
                    if isinstance(value, (int, float))
                    else f"{key}: {value}"
                )
                for key, value in metrics.items()
            ]
        )
        # 在第二个子图的右侧添加指标文本框
        ax3.text(
            1.02,
            0.5,
            metrics_text,
            transform=ax3.transAxes,
            fontsize=12,
            verticalalignment="center",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8),
        )

        plt.ylabel("Normalized Price (Base = 1)")
        plt.xlabel("Time")
        plt.title("Price Curves (Normalized)")
        plt.legend()
        plt.grid(True, alpha=0.3)

        import os

        dir_path = os.path.dirname(plot_path)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)
        plt.tight_layout()
        plt.savefig(plot_path)

    return result


class CrossSectionEvaluator:
    """
    截面因子/模型预测值评估器

    用于计算截面指标（IC、多空收益、分组收益、换手率等）和绘制分析图表
    可以用于评估因子值或模型预测值的效果

    参数:
        factor_values: shape (T, N) - 因子值或模型预测值
        returns: shape (T, N) - 收益率（用于计算IC）
        timestamps: shape (T,) - 时间戳
        returns_raw: shape (T, N) - 原始收益率（用于计算实际收益，可选）
        ret_step: int - 收益率步长（默认: 1）
        seg_num: int - 分组数量（默认: 10）
        fee_rate: float - 手续费率（默认: 0.0005，即0.05%）
        liquidity: shape (T, N) - 流动性矩阵（可选），表示每个时间点每个标的的可交易金额上限
            如果提供，则使用流动性约束计算实际收益；否则使用等权方式
        money: float - 总资金量（默认: None），配合liquidity使用
            如果提供liquidity但未提供money，则使用等权方式
        trade_num_limit: int - 每轮头/尾部信号最大买入的标的数量（默认: None）
            如果为None，则默认为分组头部的标的数量(N // seg_num)
            用于限制单边最多持有的标的数量，与流动性约束一起使用
    """

    def __init__(
        self,
        factor_values: np.ndarray,
        returns: np.ndarray,
        timestamps: pd.DatetimeIndex,
        returns_raw: np.ndarray = None,
        ret_step: int = 1,
        seg_num: int = 10,
        fee_rate: float = 0.0005,
        symbol_idx_dict: dict = None,
        liquidity: np.ndarray = None,
        money: float = None,
        trade_num_limit: int = None,
    ):
        self.factor_values = factor_values  # (T, N)
        self.returns = returns  # (T, N) 用于计算IC
        self.returns_raw = (
            returns_raw if returns_raw is not None else returns
        )  # (T, N) 用于计算实际收益
        self.timestamps = timestamps  # (T,)
        self.ret_step = ret_step
        self.seg_num = seg_num
        self.fee_rate = fee_rate
        self.symbol_idx_dict = symbol_idx_dict  # symbol与idx的对应关系
        self.liquidity = liquidity  # (T, N) 流动性矩阵
        self.money = money  # 总资金量
        self.trade_num_limit = trade_num_limit  # 单边最大持有标的数量

        # 验证流动性参数
        if liquidity is not None:
            assert (
                liquidity.shape == factor_values.shape
            ), f"liquidity must have same shape as factor_values: {liquidity.shape} != {factor_values.shape}"
            if money is None:
                logger.warning("提供了liquidity但未提供money，将使用等权方式计算收益")
                self.use_liquidity = False
            else:
                self.use_liquidity = True
        else:
            self.use_liquidity = False

        # 验证 trade_num_limit 参数
        if trade_num_limit is not None and trade_num_limit <= 0:
            raise ValueError(
                f"trade_num_limit必须是正整数，当前值为: {trade_num_limit}"
            )

        # 验证输入shape
        assert (
            factor_values.shape == returns.shape
        ), f"factor_values and returns must have the same shape: {factor_values.shape} != {returns.shape}"
        assert factor_values.shape[0] == len(
            timestamps
        ), f"Time dimension mismatch: {factor_values.shape[0]} != {len(timestamps)}"

        self.T, self.N = factor_values.shape
        self.metrics = {}
        self.series_data = {}  # 存储时间序列数据

        # 初始化币种选中频率统计
        if symbol_idx_dict is not None:
            # 创建反向字典：idx -> symbol
            self.idx_to_symbol = {
                idx: symbol for symbol, idx in symbol_idx_dict.items()
            }
            # 为每个分组初始化选中计数器
            self.symbol_selection_stats = {seg_id: {} for seg_id in range(seg_num)}
        else:
            self.idx_to_symbol = None
            self.symbol_selection_stats = None

    def calculate_metrics(self) -> dict:
        """
        计算所有截面指标

        返回:
            dict: 包含所有指标的字典
        """
        import scipy.stats

        ic_values = []
        rankic_values = []
        long_short_returns = []
        seg_returns_dict = {i: [] for i in range(self.seg_num)}
        turnover_rates = []

        # 计算每组的大小
        seg_size = max(1, self.N // self.seg_num)

        # 维护头尾两组的持仓历史（用于计算换手率和手续费）
        position_history_bottom = [None] * self.ret_step
        position_history_top = [None] * self.ret_step

        for t in range(self.T):
            factor_vals = self.factor_values[t]  # (N,)
            return_vals = self.returns[t]  # (N,)
            return_vals_raw = self.returns_raw[t]  # (N,)

            # 计算 IC 和 Rank IC
            valid_mask = ~(np.isnan(factor_vals) | np.isnan(return_vals))
            if valid_mask.sum() < 10:  # 至少需要10个有效样本
                rank_ic = np.nan
                ic = np.nan
            else:
                valid_factor = factor_vals[valid_mask]
                valid_return = return_vals[valid_mask]
                if np.std(valid_factor) < 1e-8 or np.std(valid_return) < 1e-8:
                    rank_ic = np.nan
                    ic = np.nan
                else:
                    rank_ic = scipy.stats.spearmanr(valid_factor, valid_return)[0]
                    ic = np.corrcoef(valid_factor, valid_return)[0, 1]

            rankic_values.append(rank_ic)
            ic_values.append(ic)

            # 计算各分组收益
            if np.all(np.isnan(factor_vals)) or np.all(np.isnan(return_vals_raw)):
                long_short_returns.append(np.nan)
                for seg_id in range(self.seg_num):
                    seg_returns_dict[seg_id].append(np.nan)
                turnover_rates.append(np.nan)
                position_history_bottom[t % self.ret_step] = None
                position_history_top[t % self.ret_step] = None
            else:
                # 按因子值从小到大排序
                sorted_idx = np.argsort(factor_vals)

                # 获取当前时间点的流动性数据（如果有）
                liquidity_vals = None
                if self.use_liquidity and self.liquidity is not None:
                    liquidity_vals = self.liquidity[t]  # (N,)

                # 分组计算简单平均收益（用于seg_returns展示）
                seg_positions = {}
                seg_mean_returns = {}

                for seg_id in range(self.seg_num):
                    start_idx = seg_id * seg_size
                    end_idx = (
                        start_idx + seg_size if seg_id < self.seg_num - 1 else self.N
                    )
                    seg_idx = sorted_idx[start_idx:end_idx]
                    seg_positions[seg_id] = set(seg_idx)

                    # 计算该组的简单平均收益
                    seg_ret_values = return_vals_raw[seg_idx]
                    seg_mean = (
                        np.nanmean(seg_ret_values) if len(seg_ret_values) > 0 else 0.0
                    )
                    seg_mean_returns[seg_id] = seg_mean

                    # 记录该分组中选中的币种（如果提供了symbol_idx_dict）
                    if (
                        self.symbol_selection_stats is not None
                        and self.idx_to_symbol is not None
                    ):
                        for idx in seg_idx:
                            symbol = self.idx_to_symbol.get(idx)
                            if symbol is not None:
                                if symbol not in self.symbol_selection_stats[seg_id]:
                                    self.symbol_selection_stats[seg_id][symbol] = 0
                                self.symbol_selection_stats[seg_id][symbol] += 1

                # 计算头尾组合收益（考虑流动性约束和trade_num_limit限制）
                # 头部：按因子值从大到小选择（做多）
                # 尾部：按因子值从小到大选择（做空）
                long_weighted_return = 0.0
                short_weighted_return = 0.0
                actual_long_positions = set()
                actual_short_positions = set()

                # 确定单边最大标的数量：如果未指定则默认为分组头部的标的数量
                effective_num_limit = (
                    self.trade_num_limit
                    if self.trade_num_limit is not None
                    else seg_size
                )

                if self.use_liquidity and liquidity_vals is not None:
                    # 使用流动性约束计算加权收益（多空各一半资金）
                    money_per_side = self.money / 2

                    # 计算头部收益（因子值从大到小，即 sorted_idx 从尾到头）
                    total_hold = 0.0
                    total_earned = 0.0
                    count = 0
                    for idx in reversed(sorted_idx):  # 从大到小
                        if total_hold >= money_per_side - 1:
                            break
                        if count >= effective_num_limit:
                            break
                        liq = (
                            liquidity_vals[idx]
                            if not np.isnan(liquidity_vals[idx])
                            else 0.0
                        )
                        ret = (
                            return_vals_raw[idx]
                            if not np.isnan(return_vals_raw[idx])
                            else 0.0
                        )
                        # logger.info(
                        #     f"top idx: {idx}, liq: {liq}, ret: {ret}, total_hold: {total_hold}"
                        # )
                        if liq <= 0:
                            continue
                        hold_money = min(money_per_side - total_hold, liq)
                        total_hold += hold_money
                        total_earned += ret * hold_money
                        actual_long_positions.add(idx)
                        count += 1
                    if total_hold > 0:
                        long_weighted_return = total_earned / total_hold
                    else:
                        long_weighted_return = 0.0

                    # 计算尾部收益（因子值从小到大，即 sorted_idx 从头到尾）
                    total_hold = 0.0
                    total_earned = 0.0
                    count = 0
                    for idx in sorted_idx:  # 从小到大
                        if total_hold >= money_per_side - 1:
                            break
                        if count >= effective_num_limit:
                            break
                        liq = (
                            liquidity_vals[idx]
                            if not np.isnan(liquidity_vals[idx])
                            else 0.0
                        )
                        ret = (
                            return_vals_raw[idx]
                            if not np.isnan(return_vals_raw[idx])
                            else 0.0
                        )
                        if liq <= 0:
                            continue
                        # logger.info(
                        #     f"bottom idx: {idx}, liq: {liq}, ret: {ret}, total_hold: {total_hold}"
                        # )
                        hold_money = min(money_per_side - total_hold, liq)
                        total_hold += hold_money
                        total_earned += ret * hold_money
                        actual_short_positions.add(idx)
                        count += 1
                    if total_hold > 0:
                        short_weighted_return = total_earned / total_hold
                    else:
                        short_weighted_return = 0.0
                else:
                    # 等权收益（使用分组最头/尾组的平均收益）
                    long_weighted_return = seg_mean_returns[self.seg_num - 1]
                    actual_long_positions = seg_positions[self.seg_num - 1]
                    short_weighted_return = seg_mean_returns[0]
                    actual_short_positions = seg_positions[0]

                # 计算换手率（基于实际持仓）
                bottom_positions = (
                    actual_short_positions
                    if actual_short_positions
                    else seg_positions[0]
                )
                top_positions = (
                    actual_long_positions
                    if actual_long_positions
                    else seg_positions[self.seg_num - 1]
                )

                prev_bottom = position_history_bottom[t % self.ret_step]
                prev_top = position_history_top[t % self.ret_step]

                # 计算换手率（多空同时）
                if prev_bottom is not None and prev_top is not None:
                    # 计算bottom组的换手
                    bottom_to_close = prev_bottom - bottom_positions
                    bottom_to_open = bottom_positions - prev_bottom
                    # 计算top组的换手
                    top_to_close = prev_top - top_positions
                    top_to_open = top_positions - prev_top

                    total_to_close = len(bottom_to_close) + len(top_to_close)
                    total_to_open = len(bottom_to_open) + len(top_to_open)
                    total_positions = len(bottom_positions) + len(top_positions)

                    turnover = (
                        (total_to_close + total_to_open) / (2 * total_positions)
                        if total_positions > 0
                        else 0.0
                    )
                else:
                    turnover = 1.0

                turnover_rates.append(turnover)

                transaction_cost_per_side = turnover * self.fee_rate

                # 记录当前持仓（总是记录，以便后续计算换手）
                position_history_bottom[t % self.ret_step] = bottom_positions
                position_history_top[t % self.ret_step] = top_positions

                # 计算每个分组的收益（不扣手续费，用于展示）
                for seg_id in range(self.seg_num):
                    seg_return_per_period = seg_mean_returns[seg_id] / self.ret_step
                    seg_returns_dict[seg_id].append(seg_return_per_period)

                # 计算策略收益（多空同时，扣除手续费后取平均）
                # long_weighted_return 和 short_weighted_return 已在前面计算
                long_return_per_period = (
                    long_weighted_return - transaction_cost_per_side
                ) / self.ret_step
                short_return_per_period = (
                    -short_weighted_return - transaction_cost_per_side
                ) / self.ret_step
                strategy_return = (
                    long_return_per_period + short_return_per_period
                ) / 2.0
                # logger.info(
                #     f"Time {self.timestamps[t]}: Long ret: {long_weighted_return:.6f}, Short ret: {short_weighted_return:.6f}, Strategy ret: {strategy_return:.6f}, Turnover: {turnover:.4f}"
                # )

                long_short_returns.append(strategy_return)

        # 转换为 Series
        ic_series = pd.Series(ic_values, index=self.timestamps)
        rankic_series = pd.Series(rankic_values, index=self.timestamps)
        long_short_series = pd.Series(long_short_returns, index=self.timestamps)
        seg_returns_df = pd.DataFrame(seg_returns_dict, index=self.timestamps)
        turnover_series = pd.Series(turnover_rates, index=self.timestamps)

        # 保存时间序列数据
        self.series_data = {
            "ic_values": ic_series,
            "rankic_values": rankic_series,
            "long_short_returns": long_short_series,
            "seg_returns": seg_returns_df,
            "turnover_rates": turnover_series,
        }

        # 计算汇总指标
        # IC指标
        ic_nan_ratio = np.isnan(ic_series).sum() / len(ic_series)
        if ic_nan_ratio > 0.5:
            ic_mean = np.nan
            ic_std = np.nan
            ic_ir = np.nan
        else:
            ic_mean = np.nanmean(ic_series)
            ic_std = np.nanstd(ic_series)
            ic_ir = ic_mean / ic_std if ic_std > 1e-8 else np.nan

        # Rank IC指标
        rankic_nan_ratio = np.isnan(rankic_series).sum() / len(rankic_series)
        if rankic_nan_ratio > 0.5:
            rankic_mean = np.nan
            rankic_std = np.nan
            rankic_ir = np.nan
        else:
            rankic_mean = np.nanmean(rankic_series)
            rankic_std = np.nanstd(rankic_series)
            rankic_ir = rankic_mean / rankic_std if rankic_std > 1e-8 else np.nan

        # 换手率
        turnover_rate = np.nanmean(turnover_series) if len(turnover_series) > 0 else 0.0

        # 使用 PortfolioMetrics 计算收益指标
        portfolio_metrics = PortfolioMetrics(
            sig=pd.DataFrame(long_short_series),
            pnl=pd.DataFrame(long_short_series),
        )
        portfolio_metrics.calculate_pnl_metrics()

        # 每个分组的平均收益
        seg_mean_returns = [
            np.nanmean(seg_returns_df[seg_id]) for seg_id in range(self.seg_num)
        ]

        # 汇总所有指标
        self.metrics = {
            "ic": ic_mean,
            "ic_std": ic_std,
            "icir": ic_ir,
            "rankic": rankic_mean,
            "rankic_std": rankic_std,
            "rankicir": rankic_ir,
            "annual_return": portfolio_metrics.metrics["Annualized Return"],
            "sharpe_ratio": portfolio_metrics.metrics["Sharpe Ratio"],
            "sortino_ratio": portfolio_metrics.metrics["Sortino Ratio"],
            "max_drawdown": portfolio_metrics.metrics["Max Drawdown"],
            "max_drawdown_duration": portfolio_metrics.metrics["Max Drawdown Days"],
            "calmar_ratio": portfolio_metrics.metrics["Calmar Ratio"],
            "return_std": portfolio_metrics.metrics["Std"],
            "return_skew": portfolio_metrics.metrics["Skew"],
            "return_kurt": portfolio_metrics.metrics["Kurt"],
            "long_short_mean": np.nanmean(long_short_series),
            "seg_returns": seg_mean_returns,
            "turnover_rate": turnover_rate,
            "begin_dt": self.timestamps.min().strftime("%Y-%m-%d %H:%M:%S"),
            "end_dt": self.timestamps.max().strftime("%Y-%m-%d %H:%M:%S"),
        }

        return self.metrics

    def plot_analysis(
        self,
        output_path: str,
        title: str = "Cross-Section Analysis",
        test_evaluator: "CrossSectionEvaluator" = None,
        frequency: str = "30m",
        start_month: str = "",
        end_month: str = "",
    ) -> None:
        """
        绘制综合分析图表

        参数:
            output_path: 输出文件路径
            title: 图表标题
            test_evaluator: 测试集评估器（可选），如果提供则绘制测试集结果
            frequency: 时间频率
            start_month: 开始月份
            end_month: 结束月份
        """
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        from matplotlib.gridspec import GridSpec
        from matplotlib.colors import LinearSegmentedColormap
        import os

        # 确保已计算指标
        if not self.metrics:
            self.calculate_metrics()

        # 判断是否有测试集
        has_test_set = test_evaluator is not None and test_evaluator.metrics

        # 创建图表布局
        if has_test_set:
            fig = plt.figure(figsize=(20, 12))
            gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)
        else:
            fig = plt.figure(figsize=(24, 8))
            gs = GridSpec(1, 3, figure=fig, hspace=0.35, wspace=0.3)

        # 尝试加载BTC收益用于对比（使用实际的时间范围）
        btc_returns = pd.Series(dtype=float)
        if frequency and len(self.timestamps) > 0:
            try:
                from load_data.trades_field_loader import get_trade_field_by_month

                # 从实际的 timestamps 中提取月份范围
                actual_start_month = self.timestamps.min().strftime("%Y%m")
                actual_end_month = self.timestamps.max().strftime("%Y%m")

                btc_df = get_trade_field_by_month(
                    symbol="BTCUSDT",
                    start_month=actual_start_month,
                    end_month=actual_end_month,
                    frequency=frequency,
                    columns=["close"],
                    print_info=False,
                )
                btc_df["return"] = btc_df["close"].shift(-1) / btc_df["close"] - 1
                btc_returns = btc_df["return"].fillna(0)
                logger.info(
                    f"加载BTC数据用于对比: {actual_start_month} - {actual_end_month}"
                )
            except Exception as e:
                logger.warning(f"Failed to load BTC returns: {e}")

        # 1. Long-Short Cumulative Returns
        ax1 = fig.add_subplot(gs[0, 0])
        long_short_pnl = self.series_data["long_short_returns"].cumsum()
        ax1.plot(
            long_short_pnl.index,
            long_short_pnl.values,
            label="Long-Short",
            color="#2E86AB",
            linewidth=2,
        )
        ax1.set_xlabel("Date", fontsize=10)
        ax1.set_ylabel("Cumulative Return", fontsize=10)
        ax1.set_title("Long-Short Cumulative Returns", fontsize=12, fontweight="bold")
        ax1.legend(loc="best", fontsize=9)
        ax1.grid(True, alpha=0.3)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha="right")

        # 2. All Segments Cumulative Returns
        ax2 = fig.add_subplot(gs[0, 1])

        # 自定义颜色映射
        custom_colors = [
            "#8B0000",
            "#B22222",
            "#DC143C",
            "#E34234",
            "#8B008B",
            "#4B0082",
            "#0000CD",
            "#1E90FF",
            "#00CED1",
            "#20B2AA",
            "#3CB371",
            "#2E8B57",
            "#006400",
        ]
        cmap = LinearSegmentedColormap.from_list(
            "custom_red_green", custom_colors, N=256
        )
        colors = cmap(np.linspace(0, 1, self.seg_num))

        # 绘制每个分组
        for seg_id in range(self.seg_num):
            seg_pnl = self.series_data["seg_returns"][seg_id].cumsum()
            ax2.plot(
                seg_pnl.index,
                seg_pnl.values,
                label=f"Seg {seg_id+1}",
                color=colors[seg_id],
                linewidth=2.0,
                alpha=0.95,
            )

        # 添加BTC收益
        if len(btc_returns) > 0:
            btc_pnl = btc_returns.cumsum()
            ax2.plot(
                btc_pnl.index,
                btc_pnl.values,
                label="BTC",
                color="#F7931A",
                linewidth=2.5,
                alpha=0.9,
                linestyle="--",
            )

        ax2.set_xlabel("Date", fontsize=10)
        ax2.set_ylabel("Cumulative Return", fontsize=10)
        ax2.set_title("All Segments Cumulative Returns", fontsize=12, fontweight="bold")
        ax2.legend(loc="best", fontsize=7, ncol=2)
        ax2.grid(True, alpha=0.3)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha="right")

        # 3. Segment Mean Returns Bar Chart
        if has_test_set:
            ax4 = fig.add_subplot(gs[1, 1])
        else:
            ax4 = fig.add_subplot(gs[0, 2])

        seg_ids = list(range(self.seg_num))
        ax4.bar(
            seg_ids,
            self.metrics["seg_returns"],
            color=colors,
            alpha=0.9,
            edgecolor="black",
            linewidth=0.8,
        )
        ax4.axhline(y=0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
        ax4.set_xlabel("Segment", fontsize=10)
        ax4.set_ylabel("Mean Return", fontsize=10)
        ax4.set_title("Segment Mean Returns", fontsize=12, fontweight="bold")
        ax4.set_xticks(seg_ids)
        ax4.set_xticklabels([f"S{i+1}" for i in seg_ids], fontsize=8)
        ax4.grid(True, alpha=0.3, axis="y")

        # 4. Test Set Long-Short Cumulative Returns (if exists)
        if has_test_set:
            ax5 = fig.add_subplot(gs[1, 0])
            test_long_short_pnl = test_evaluator.series_data[
                "long_short_returns"
            ].cumsum()
            ax5.plot(
                test_long_short_pnl.index,
                test_long_short_pnl.values,
                label="Test Set Long-Short",
                color="#E63946",
                linewidth=2,
            )
            ax5.set_xlabel("Date", fontsize=10)
            ax5.set_ylabel("Cumulative Return", fontsize=10)
            ax5.set_title("Test Set Cumulative Returns", fontsize=12, fontweight="bold")
            ax5.legend(loc="best", fontsize=9)
            ax5.grid(True, alpha=0.3)
            ax5.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            plt.setp(ax5.xaxis.get_majorticklabels(), rotation=45, ha="right")

        # 添加主标题
        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.985)

        # 添加统计信息
        if has_test_set:
            test_metrics = test_evaluator.metrics
            test_dd_days = abs(test_metrics.get("max_drawdown_duration", 0))
            stats_text = (
                f"Train - Sharpe: {self.metrics['sharpe_ratio']:.4f} | "
                f"Annual Ret: {self.metrics['annual_return']:.4f} | "
                f"RankIC: {self.metrics['rankic']:.4f} | "
                f"Max DD: {self.metrics['max_drawdown']:.4f} | "
                f"DD Days: {abs(self.metrics['max_drawdown_duration']):.0f} | "
                f"Calmar: {self.metrics['calmar_ratio']:.4f} | "
                f"Turnover: {self.metrics['turnover_rate']:.4f}\n"
                f"Test - Sharpe: {test_metrics['sharpe_ratio']:.4f} | "
                f"Annual Ret: {test_metrics['annual_return']:.4f} | "
                f"RankIC: {test_metrics['rankic']:.4f} | "
                f"Max DD: {test_metrics['max_drawdown']:.4f} | "
                f"DD Days: {test_dd_days:.0f} | "
                f"Calmar: {test_metrics['calmar_ratio']:.4f} | "
                f"Turnover: {test_metrics['turnover_rate']:.4f}"
            )
        else:
            stats_text = (
                f"Sharpe: {self.metrics['sharpe_ratio']:.4f} | "
                f"Sortino: {self.metrics['sortino_ratio']:.4f} | "
                f"Annual Ret: {self.metrics['annual_return']:.4f} | "
                f"ICIR: {self.metrics['icir']:.4f} | "
                f"RankIC: {self.metrics['rankic']:.4f} | "
                f"RankICIR: {self.metrics['rankicir']:.4f} | "
                f"Max DD: {self.metrics['max_drawdown']:.4f} | "
                f"DD Days: {abs(self.metrics['max_drawdown_duration']):.0f}\n"
                f"Calmar: {self.metrics['calmar_ratio']:.4f} | "
                f"Std: {self.metrics['return_std']:.6f} | "
                f"Skew: {self.metrics['return_skew']:.4f} | "
                f"Kurt: {self.metrics['return_kurt']:.4f} | "
                f"Turnover: {self.metrics['turnover_rate']:.4f}"
            )

        stats_text = f"{stats_text}\n" f"Fee: {self.fee_rate:.4f}"

        fig.text(
            0.5,
            0.935,
            stats_text,
            ha="center",
            va="top",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8),
        )

        # 保存图表
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Analysis chart saved to {output_path}")


class CrossSectionEvaluatorUpgrade:
    """
    截面因子/模型预测值评估器（升级版 - 支持动态标的池）

    与 CrossSectionEvaluator 的区别：
    1. 输入是列表形式的月度数据，而不是拼接后的单个数组
    2. 逐月计算指标，避免 padding 引入的噪音
    3. 各月的标的数量可以不同

    参数:
        factor_values_list: list of (T_month, N_month) - 各月因子值
        returns_list: list of (T_month, N_month) - 各月收益率（用于计算IC）
        timestamps_list: list of DatetimeIndex - 各月时间戳
        returns_raw_list: list of (T_month, N_month) - 各月原始收益率（用于计算实际收益，可选）
        ret_step: int - 收益率步长（默认: 1）
        seg_num: int - 分组数量（默认: 10）
        fee_rate: float - 手续费率（默认: 0.0005，即0.05%）
        liquidity_list: list of (T_month, N_month) - 各月流动性矩阵（可选）
        money: float - 总资金量（默认: None），配合liquidity_list使用
        trade_num_limit: int - 每轮头/尾部信号最大买入的标的数量（默认: None）
            如果为None，则默认为分组头部的标的数量(N // seg_num)
    """

    def __init__(
        self,
        factor_values_list: list,
        returns_list: list,
        timestamps_list: list,
        returns_raw_list: list = None,
        ret_step: int = 1,
        seg_num: int = 10,
        fee_rate: float = 0.0005,
        liquidity_list: list = None,
        money: float = None,
        trade_num_limit: int = None,
    ):
        self.factor_values_list = factor_values_list
        self.returns_list = returns_list
        self.timestamps_list = timestamps_list
        self.returns_raw_list = (
            returns_raw_list if returns_raw_list is not None else returns_list
        )
        self.ret_step = ret_step
        self.seg_num = seg_num
        self.fee_rate = fee_rate
        self.liquidity_list = liquidity_list
        self.money = money
        self.trade_num_limit = trade_num_limit

        # 验证输入
        assert len(factor_values_list) == len(returns_list) == len(timestamps_list), (
            f"List lengths must match: factor={len(factor_values_list)}, "
            f"returns={len(returns_list)}, timestamps={len(timestamps_list)}"
        )

        # 验证 trade_num_limit 参数
        if trade_num_limit is not None and trade_num_limit <= 0:
            raise ValueError(
                f"trade_num_limit必须是正整数，当前值为: {trade_num_limit}"
            )

        # 验证流动性参数
        if liquidity_list is not None:
            assert len(liquidity_list) == len(factor_values_list), (
                f"liquidity_list length must match factor_values_list: "
                f"{len(liquidity_list)} != {len(factor_values_list)}"
            )
            if money is None:
                logger.warning(
                    "提供了liquidity_list但未提供money，将使用等权方式计算收益"
                )
                self.use_liquidity = False
            else:
                self.use_liquidity = True
                limit_info = (
                    f", 单边最大标的数: {trade_num_limit}" if trade_num_limit else ""
                )
                logger.info(
                    f"使用流动性约束计算收益，总资金量: {money:,.0f}{limit_info}"
                )
        else:
            self.use_liquidity = False

        self.n_months = len(factor_values_list)
        self.metrics = {}
        self.series_data = {}

    def calculate_metrics(self) -> dict:
        """
        计算所有截面指标（逐月处理）

        返回:
            dict: 包含所有指标的字典
        """
        import scipy.stats

        # 全局累积的序列数据
        all_ic_values = []
        all_rankic_values = []
        all_long_short_returns = []
        all_seg_returns_dict = {i: [] for i in range(self.seg_num)}
        all_turnover_rates = []
        all_timestamps = []

        # 维护全局的持仓历史（用于计算换手率和手续费）
        global_position_history_bottom = [None] * self.ret_step
        global_position_history_top = [None] * self.ret_step

        # 逐月处理
        for month_idx in range(self.n_months):
            factor_values_month = self.factor_values_list[month_idx]  # (T, N)
            returns_month = self.returns_list[month_idx]  # (T, N)
            returns_raw_month = self.returns_raw_list[month_idx]  # (T, N)
            timestamps_month = self.timestamps_list[month_idx]  # (T,)

            T_month, N_month = factor_values_month.shape

            # 验证shape
            assert (
                returns_month.shape == factor_values_month.shape
            ), f"Month {month_idx}: shape mismatch"
            assert (
                len(timestamps_month) == T_month
            ), f"Month {month_idx}: timestamp length mismatch"

            # 该月的分组大小
            seg_size = max(1, N_month // self.seg_num)

            # 逐时间点计算（该月内）
            for t in range(T_month):
                factor_vals = factor_values_month[t]  # (N,)
                return_vals = returns_month[t]  # (N,)
                return_vals_raw = returns_raw_month[t]  # (N,)

                # 计算 IC 和 Rank IC
                valid_mask = ~(np.isnan(factor_vals) | np.isnan(return_vals))
                if valid_mask.sum() < 10:  # 至少需要10个有效样本
                    rank_ic = np.nan
                    ic = np.nan
                else:
                    valid_factor = factor_vals[valid_mask]
                    valid_return = return_vals[valid_mask]
                    if np.std(valid_factor) < 1e-8 or np.std(valid_return) < 1e-8:
                        rank_ic = np.nan
                        ic = np.nan
                    else:
                        rank_ic = scipy.stats.spearmanr(valid_factor, valid_return)[0]
                        ic = np.corrcoef(valid_factor, valid_return)[0, 1]

                all_rankic_values.append(rank_ic)
                all_ic_values.append(ic)

                # 计算各分组收益
                if np.all(np.isnan(factor_vals)) or np.all(np.isnan(return_vals_raw)):
                    all_long_short_returns.append(np.nan)
                    for seg_id in range(self.seg_num):
                        all_seg_returns_dict[seg_id].append(np.nan)
                    all_turnover_rates.append(np.nan)

                    # 更新持仓历史（使用全局时间点索引）
                    global_t = len(all_timestamps)
                    global_position_history_bottom[global_t % self.ret_step] = None
                    global_position_history_top[global_t % self.ret_step] = None
                else:
                    # 按因子值从小到大排序
                    sorted_idx = np.argsort(factor_vals)

                    # 获取当前时间点的流动性数据（如果有）
                    liquidity_vals = None
                    if self.use_liquidity and self.liquidity_list is not None:
                        liquidity_month = self.liquidity_list[month_idx]
                        liquidity_vals = liquidity_month[t]  # (N,)

                    # 分组计算简单平均收益（用于seg_returns展示）
                    seg_positions = {}
                    seg_mean_returns = {}

                    for seg_id in range(self.seg_num):
                        start_idx = seg_id * seg_size
                        end_idx = (
                            start_idx + seg_size
                            if seg_id < self.seg_num - 1
                            else N_month
                        )
                        seg_idx = sorted_idx[start_idx:end_idx]
                        seg_positions[seg_id] = set(seg_idx)

                        # 计算该组的简单平均收益
                        seg_ret_values = return_vals_raw[seg_idx]
                        seg_mean = (
                            np.nanmean(seg_ret_values)
                            if len(seg_ret_values) > 0
                            else 0.0
                        )
                        seg_mean_returns[seg_id] = seg_mean

                    # 计算头尾组合收益（考虑流动性约束和trade_num_limit限制）
                    # 头部：按因子值从大到小选择（做多）
                    # 尾部：按因子值从小到大选择（做空）
                    long_weighted_return = 0.0
                    short_weighted_return = 0.0
                    actual_long_positions = set()
                    actual_short_positions = set()

                    # 确定单边最大标的数量：如果未指定则默认为分组头部的标的数量
                    effective_num_limit = (
                        self.trade_num_limit
                        if self.trade_num_limit is not None
                        else seg_size
                    )

                    if self.use_liquidity and liquidity_vals is not None:
                        # 使用流动性约束计算加权收益（多空各一半资金）
                        money_per_side = self.money / 2

                        # 计算头部收益（因子值从大到小，即 sorted_idx 从尾到头）
                        total_hold = 0.0
                        total_earned = 0.0
                        count = 0
                        for idx in reversed(sorted_idx):  # 从大到小
                            if total_hold >= money_per_side - 1:
                                break
                            if count >= effective_num_limit:
                                break
                            liq = (
                                liquidity_vals[idx]
                                if not np.isnan(liquidity_vals[idx])
                                else 0.0
                            )
                            ret = (
                                return_vals_raw[idx]
                                if not np.isnan(return_vals_raw[idx])
                                else 0.0
                            )
                            if liq <= 0:
                                continue
                            hold_money = min(money_per_side - total_hold, liq)
                            total_hold += hold_money
                            total_earned += ret * hold_money
                            actual_long_positions.add(idx)
                            count += 1
                        if money_per_side > 0:
                            long_weighted_return = total_earned / money_per_side

                        # 计算尾部收益（因子值从小到大，即 sorted_idx 从头到尾）
                        total_hold = 0.0
                        total_earned = 0.0
                        count = 0
                        for idx in sorted_idx:  # 从小到大
                            if total_hold >= money_per_side - 1:
                                break
                            if count >= effective_num_limit:
                                break
                            liq = (
                                liquidity_vals[idx]
                                if not np.isnan(liquidity_vals[idx])
                                else 0.0
                            )
                            ret = (
                                return_vals_raw[idx]
                                if not np.isnan(return_vals_raw[idx])
                                else 0.0
                            )
                            if liq <= 0:
                                continue
                            hold_money = min(money_per_side - total_hold, liq)
                            total_hold += hold_money
                            total_earned += ret * hold_money
                            actual_short_positions.add(idx)
                            count += 1
                        if money_per_side > 0:
                            short_weighted_return = total_earned / money_per_side
                    else:
                        # 等权收益（使用分组最头/尾组的平均收益）
                        long_weighted_return = seg_mean_returns[self.seg_num - 1]
                        actual_long_positions = seg_positions[self.seg_num - 1]
                        short_weighted_return = seg_mean_returns[0]
                        actual_short_positions = seg_positions[0]

                    # 计算换手率（基于实际持仓）
                    bottom_positions = (
                        actual_short_positions
                        if actual_short_positions
                        else seg_positions[0]
                    )
                    top_positions = (
                        actual_long_positions
                        if actual_long_positions
                        else seg_positions[self.seg_num - 1]
                    )

                    # 使用全局时间点索引
                    global_t = len(all_timestamps)
                    prev_bottom = global_position_history_bottom[
                        global_t % self.ret_step
                    ]
                    prev_top = global_position_history_top[global_t % self.ret_step]

                    # 计算换手率（多空同时）
                    if prev_bottom is not None and prev_top is not None:
                        bottom_to_close = prev_bottom - bottom_positions
                        bottom_to_open = bottom_positions - prev_bottom
                        top_to_close = prev_top - top_positions
                        top_to_open = top_positions - prev_top

                        total_to_close = len(bottom_to_close) + len(top_to_close)
                        total_to_open = len(bottom_to_open) + len(top_to_open)
                        total_positions = len(bottom_positions) + len(top_positions)

                        turnover = (
                            (total_to_close + total_to_open) / (2 * total_positions)
                            if total_positions > 0
                            else 0.0
                        )
                    else:
                        turnover = 1.0

                    all_turnover_rates.append(turnover)

                    transaction_cost_per_side = turnover * self.fee_rate

                    # 记录当前持仓
                    global_position_history_bottom[global_t % self.ret_step] = (
                        bottom_positions
                    )
                    global_position_history_top[global_t % self.ret_step] = (
                        top_positions
                    )

                    # 计算每个分组的收益（不扣手续费，用于展示）
                    for seg_id in range(self.seg_num):
                        seg_return_per_period = seg_mean_returns[seg_id] / self.ret_step
                        all_seg_returns_dict[seg_id].append(seg_return_per_period)

                    # 计算策略收益（多空同时，扣除手续费后取平均）
                    long_return_per_period = (
                        long_weighted_return - transaction_cost_per_side
                    ) / self.ret_step
                    short_return_per_period = (
                        -short_weighted_return - transaction_cost_per_side
                    ) / self.ret_step
                    strategy_return = (
                        long_return_per_period + short_return_per_period
                    ) / 2.0
                    all_long_short_returns.append(strategy_return)

                # 记录时间戳
                all_timestamps.append(timestamps_month[t])

        # 拼接所有月份的时间戳
        self.timestamps = pd.DatetimeIndex(all_timestamps)

        # 转换为 Series
        ic_series = pd.Series(all_ic_values, index=self.timestamps)
        rankic_series = pd.Series(all_rankic_values, index=self.timestamps)
        long_short_series = pd.Series(all_long_short_returns, index=self.timestamps)
        seg_returns_df = pd.DataFrame(all_seg_returns_dict, index=self.timestamps)
        turnover_series = pd.Series(all_turnover_rates, index=self.timestamps)

        # 保存时间序列数据
        self.series_data = {
            "ic_values": ic_series,
            "rankic_values": rankic_series,
            "long_short_returns": long_short_series,
            "seg_returns": seg_returns_df,
            "turnover_rates": turnover_series,
        }

        # 计算汇总指标
        # IC指标
        ic_nan_ratio = np.isnan(ic_series).sum() / len(ic_series)
        if ic_nan_ratio > 0.5:
            ic_mean = np.nan
            ic_std = np.nan
            ic_ir = np.nan
        else:
            ic_mean = np.nanmean(ic_series)
            ic_std = np.nanstd(ic_series)
            ic_ir = ic_mean / ic_std if ic_std > 1e-8 else np.nan

        # Rank IC指标
        rankic_nan_ratio = np.isnan(rankic_series).sum() / len(rankic_series)
        if rankic_nan_ratio > 0.5:
            rankic_mean = np.nan
            rankic_std = np.nan
            rankic_ir = np.nan
        else:
            rankic_mean = np.nanmean(rankic_series)
            rankic_std = np.nanstd(rankic_series)
            rankic_ir = rankic_mean / rankic_std if rankic_std > 1e-8 else np.nan

        # 换手率
        turnover_rate = np.nanmean(turnover_series) if len(turnover_series) > 0 else 0.0

        # 使用 PortfolioMetrics 计算收益指标
        portfolio_metrics = PortfolioMetrics(
            sig=pd.DataFrame(long_short_series),
            pnl=pd.DataFrame(long_short_series),
        )
        portfolio_metrics.calculate_pnl_metrics()

        # 每个分组的平均收益
        seg_mean_returns = [
            np.nanmean(seg_returns_df[seg_id]) for seg_id in range(self.seg_num)
        ]

        # 汇总所有指标
        self.metrics = {
            "ic": ic_mean,
            "ic_std": ic_std,
            "icir": ic_ir,
            "rankic": rankic_mean,
            "rankic_std": rankic_std,
            "rankicir": rankic_ir,
            "annual_return": portfolio_metrics.metrics["Annualized Return"],
            "sharpe_ratio": portfolio_metrics.metrics["Sharpe Ratio"],
            "sortino_ratio": portfolio_metrics.metrics["Sortino Ratio"],
            "max_drawdown": portfolio_metrics.metrics["Max Drawdown"],
            "max_drawdown_duration": portfolio_metrics.metrics["Max Drawdown Days"],
            "calmar_ratio": portfolio_metrics.metrics["Calmar Ratio"],
            "return_std": portfolio_metrics.metrics["Std"],
            "return_skew": portfolio_metrics.metrics["Skew"],
            "return_kurt": portfolio_metrics.metrics["Kurt"],
            "long_short_mean": np.nanmean(long_short_series),
            "seg_returns": seg_mean_returns,
            "turnover_rate": turnover_rate,
            "begin_dt": self.timestamps.min().strftime("%Y-%m-%d %H:%M:%S"),
            "end_dt": self.timestamps.max().strftime("%Y-%m-%d %H:%M:%S"),
        }

        return self.metrics

    def plot_analysis(
        self,
        output_path: str,
        title: str = "Cross-Section Analysis (Upgrade)",
        test_evaluator: "CrossSectionEvaluatorUpgrade" = None,
        frequency: str = "30m",
        start_month: str = "",
        end_month: str = "",
    ) -> None:
        """
        绘制综合分析图表（复用 CrossSectionEvaluator 的绘图逻辑）

        参数:
            output_path: 输出文件路径
            title: 图表标题
            test_evaluator: 测试集评估器（可选）
            frequency: 时间频率
            start_month: 开始月份
            end_month: 结束月份
        """
        # 确保已计算指标
        if not self.metrics:
            self.calculate_metrics()

        # 创建一个临时的 CrossSectionEvaluator 对象用于绘图
        # 使用拼接后的数据（仅用于绘图，不影响指标计算）
        temp_evaluator = CrossSectionEvaluator(
            factor_values=np.zeros((len(self.timestamps), 1)),  # dummy data
            returns=np.zeros((len(self.timestamps), 1)),
            timestamps=self.timestamps,
            seg_num=self.seg_num,  # 传递正确的 seg_num
            fee_rate=self.fee_rate,  # 传递正确的 fee_rate
        )

        # 复制指标和序列数据
        temp_evaluator.metrics = self.metrics
        temp_evaluator.series_data = self.series_data

        # 如果有测试集评估器，也创建临时对象
        temp_test_evaluator = None
        if test_evaluator is not None and test_evaluator.metrics:
            temp_test_evaluator = CrossSectionEvaluator(
                factor_values=np.zeros((len(test_evaluator.timestamps), 1)),
                returns=np.zeros((len(test_evaluator.timestamps), 1)),
                timestamps=test_evaluator.timestamps,
                seg_num=test_evaluator.seg_num,  # 传递正确的 seg_num
                fee_rate=test_evaluator.fee_rate,  # 传递正确的 fee_rate
            )
            temp_test_evaluator.metrics = test_evaluator.metrics
            temp_test_evaluator.series_data = test_evaluator.series_data

        # 调用原有的绘图方法
        temp_evaluator.plot_analysis(
            output_path=output_path,
            title=title,
            test_evaluator=temp_test_evaluator,
            frequency=frequency,
            start_month=start_month,
            end_month=end_month,
        )
