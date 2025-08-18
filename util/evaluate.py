import pandas as pd
import numpy as np
from matplotlib import pyplot as plt


class PortfolioMetrics:
    def __init__(self, sig: pd.DataFrame, pnl: pd.DataFrame):
        self.sig = sig
        self.pnl = pnl.resample("1d").sum()[0]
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


def draw_seg_curve(
    df_close: pd.DataFrame,
    sig: pd.DataFrame,
    fee=0.001,
    if_draw=True,
    from_dt="2021-01-01",
    end_dt="2050-01-10",
    default_shift=1,
    plot_path="pnl_curve.png",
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

    if if_draw and (pos_pnls or neg_pnls):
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
                fontweight="bold",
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


def draw_curve(
    df_close: pd.DataFrame,
    sig: pd.DataFrame,
    fee=0.001,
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
        raise ValueError("信号数据为空，无法计算收益。")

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
            f"Complete PnL Curve with Max Drawdown - Factor: {factor_name}",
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

        plt.tight_layout()
        plt.savefig(plot_path)

    return result
