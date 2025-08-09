import pandas as pd
import numpy as np
from tqdm import tqdm
from matplotlib import pyplot as plt
import os
from scipy import stats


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


def draw_curve(
    df_close,
    sig,
    fee=0.001,
    if_draw=True,
    from_dt="2021-01-01",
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
    first_not_zero_dt = d.index.min()

    # 筛选有效数据
    df_sig = df_sig[df_sig.index >= first_not_zero_dt]
    df_close = df_close[df_close.index >= first_not_zero_dt]
    df_rtn_1h = df_close.shift(-1) / df_close - 1
    df_sig_delta = df_sig - df_sig.shift(1)
    df_sig_delta = df_sig_delta.abs()
    df_rtn_sig = (
        df_rtn_1h[df_sig.columns] * df_sig.shift(default_shift) - df_sig_delta * fee
    )
    pnl = df_rtn_sig[
        (df_rtn_sig.index > from_dt) & (df_rtn_sig.index < "2050-01-10")
    ].sum(axis=1)
    pnl.fillna(0, inplace=True)
    # 计算累计收益和最大回撤
    cum_pnl = pnl.cumsum()
    cumulative_max = cum_pnl.cummax()
    drawdown = cumulative_max - cum_pnl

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

        port = PortfolioMetrics(sig=df_sig, pnl=pd.DataFrame(pnl))
        port.calculate_all_metrics()
        metrics = port.metrics
        # 在图的右侧添加指标文本框
        metrics_text = "\n".join(
            [
                (
                    f"{key}: {value:.3f}"
                    if isinstance(value, (int, float))
                    else f"{key}: {value}"
                )
                for key, value in metrics.items()
            ]
        )

        plt.title(
            f"Complete PnL Curve with Max Drawdown - Factor: {factor_name}",
            fontsize=12,
        )

        # 第二张图：近90天的收益曲线
        # sp_90_days = round(
        #     pnl[-90 * 24 :].mean() / pnl[-90 * 24 :].std() * np.sqrt(365 * 24), 2
        # )
        # plt.subplot(2, 1, 2)
        # plt.plot(
        #     pnl[-90 * 24 :].cumsum(),
        #     color="orange",
        #     label=f"Last 90 days pnl, sp={sp_90_days}",
        # )
        # plt.title("Last 90 Days PnL Curve")
        # plt.legend()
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

        # plt.show()

    return pd.DataFrame(pnl)
