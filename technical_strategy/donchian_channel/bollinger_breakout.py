import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging

# 添加模块路径
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from load_data.trades_field_loader import get_trade_field_by_month
import config

from util.evaluate import draw_curve, draw_pos_neg_curve

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BollingerBandStrategy:
    """布林带突破策略"""

    def __init__(
        self,
        entry_window=20,  # 布林带均线周期
        exit_window=10,  # 退出通道周期
        bollinger_std_multiplier=3.0,  # 布林带标准差倍数
        stop_loss_pct=0.03,  # 止损百分比
        take_profit_pct=0.06,  # 止盈百分比
        trailing_stop_pct=0.02,  # 追踪止损百分比
        max_hold_periods=100,  # 最大持仓周期
        use_volatility_filter=False,  # 是否使用波动率过滤
        volatility_window=20,  # 波动率计算窗口
        volatility_threshold=0.02,  # 波动率阈值
        use_ma_filter=False,  # 是否使用均线过滤
        ma_window=50,  # 均线窗口
        output_dir=config.outputdir,
        id="bollinger_breakout",
    ):
        """
        初始化策略参数

        参数:
            entry_window: 布林带均线周期
            exit_window: 退出通道周期
            bollinger_std_multiplier: 布林带标准差倍数
            stop_loss_pct: 止损百分比
            take_profit_pct: 止盈百分比
            trailing_stop_pct: 追踪止损百分比
            max_hold_periods: 最大持仓周期
            use_volatility_filter: 是否使用波动率过滤
            volatility_window: 波动率计算窗口
            volatility_threshold: 波动率阈值
            use_ma_filter: 是否使用均线过滤
            ma_window: 均线窗口
        """
        self.entry_window = entry_window
        self.exit_window = exit_window
        self.bollinger_std_multiplier = bollinger_std_multiplier
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.trailing_stop_pct = trailing_stop_pct
        self.max_hold_periods = max_hold_periods

        self.use_volatility_filter = use_volatility_filter
        self.volatility_window = volatility_window
        self.volatility_threshold = volatility_threshold
        self.use_ma_filter = use_ma_filter
        self.ma_window = ma_window

        self.output_dir = output_dir
        self.id = id

        self.df_close = pd.DataFrame()
        self.df_open = pd.DataFrame()
        self.df_high = pd.DataFrame()
        self.df_low = pd.DataFrame()
        self.df_positions = pd.DataFrame()
        self.symbols = []
        self.trades = []  # list of dicts
        self.signal_counts = {  # 记录突破信号出现次数与正常开仓次数
            "upper_breakout": {"signal": 0, "opened": 0},
            "lower_breakout": {"signal": 0, "opened": 0},
        }

    def load_data(self, symbols, start_month, end_month, frequency):
        """
        加载价格数据

        参数:
            symbols: 交易对列表
            start_month: 开始月份
            end_month: 结束月份
            frequency: 数据频率
        """
        try:
            # 获取OHLC价格数据
            df_close_data = {}
            df_open_data = {}
            df_high_data = {}
            df_low_data = {}

            for symbol in symbols:
                df = get_trade_field_by_month(
                    symbol=symbol,
                    start_month=start_month,
                    end_month=end_month,
                    frequency=frequency,
                    columns=["close", "open", "high", "low"],
                )
                df_close_data[symbol] = df["close"].rename(symbol)
                df_open_data[symbol] = df["open"].rename(symbol)
                df_high_data[symbol] = df["high"].rename(symbol)
                df_low_data[symbol] = df["low"].rename(symbol)

            self.symbols = symbols
            self.df_close = pd.concat(df_close_data.values(), axis=1, join="outer")
            self.df_open = pd.concat(df_open_data.values(), axis=1, join="outer")
            self.df_high = pd.concat(df_high_data.values(), axis=1, join="outer")
            self.df_low = pd.concat(df_low_data.values(), axis=1, join="outer")

            logger.info(f"成功加载 {symbols} 数据，共 {len(self.df_close)} 行")

        except Exception as e:
            logger.error(f"数据加载失败: {e}")
            raise

    def generate_positions(self, positions: pd.DataFrame, direction: str = "both"):
        """
        生成交易信号（含止盈止损和追踪止损），根据positions参数调整仓位大小

        参数:
            positions: pd.DataFrame，表示每根K线的目标仓位，可以为任意实数（正为多，负为空，0为无仓位）
            direction: 方向，both, buy, sell
        """

        # 追踪止损参数（可根据需要调整或作为类参数）
        trailing_stop_pct = getattr(self, "trailing_stop_pct", 0.02)  # 2% 追踪止损

        signals = {}
        for symbol in self.symbols:
            close_price = self.df_close[symbol].copy()
            open_price = self.df_open[symbol].copy()
            high_price = self.df_high[symbol].copy()
            low_price = self.df_low[symbol].copy()

            open_price = open_price.shift(-1).ffill()
            data = pd.DataFrame(
                {"close": close_price, "high": high_price, "low": low_price}
            )

            # 计算布林带
            data["middle_band"] = data["close"].rolling(window=self.entry_window).mean()
            data["std"] = data["close"].rolling(window=self.entry_window).std()
            data["upper_channel"] = data["middle_band"] + (
                self.bollinger_std_multiplier * data["std"]
            )
            data["lower_channel"] = data["middle_band"] - (
                self.bollinger_std_multiplier * data["std"]
            )

            # 退出通道使用较小的标准差倍数（通常为1-2倍）
            exit_std_multiplier = max(1.0, self.bollinger_std_multiplier - 1.0)
            data["exit_upper"] = data["middle_band"] + (
                exit_std_multiplier * data["std"]
            )
            data["exit_lower"] = data["middle_band"] - (
                exit_std_multiplier * data["std"]
            )

            # 计算过滤器指标
            if self.use_volatility_filter:
                # 计算波动率 (ATR),加密市场24小时交易，简化为高低价差
                data["tr"] = data["high"] - data["low"]
                data["atr"] = data["tr"].rolling(window=self.volatility_window).mean()
                data["volatility"] = data["atr"] / data["close"]

            if self.use_ma_filter:
                # 计算移动平均线
                data["ma"] = data["close"].rolling(window=self.ma_window).mean()

            # 初始化信号列
            data["exit_reason"] = ""

            position = positions[symbol]

            # 布林带突破信号
            upper_breakout = data["close"] > data["upper_channel"].shift(2)
            lower_breakout = data["close"] < data["lower_channel"].shift(2)

            current_position = 0.0
            entry_price = 0.0
            highest_price = 0.0
            lowest_price = float("inf")
            entry_index = None
            entry_type = None  # 'upper_breakout' or 'lower_breakout'

            signal = []

            for i in range(len(data)):
                current_price = data["close"].iloc[i]
                pos_size = position.iloc[i]
                highest_price = max(highest_price, current_price)
                lowest_price = min(lowest_price, current_price)

                # 平仓逻辑
                if current_position != 0:
                    exit_price = None
                    exit_reason = None

                    # 多头平仓条件
                    if current_position > 0:
                        # 止损
                        if current_price <= entry_price * (1 - self.stop_loss_pct):
                            exit_price = open_price.iloc[i]
                            exit_reason = "stop_loss"
                        # 止盈
                        elif current_price >= entry_price * (1 + self.take_profit_pct):
                            exit_price = open_price.iloc[i]
                            exit_reason = "take_profit"
                        # 布林带退出信号
                        elif current_price < data["exit_lower"].iloc[i - 1]:
                            exit_price = open_price.iloc[i]
                            exit_reason = "channel_exit"
                        # 追踪止损
                        elif current_price <= highest_price * (1 - trailing_stop_pct):
                            exit_price = open_price.iloc[i]
                            exit_reason = "trailing_stop"

                    # 空头平仓条件
                    elif current_position < 0:
                        # 止损
                        if current_price >= entry_price * (1 + self.stop_loss_pct):
                            exit_price = open_price.iloc[i]
                            exit_reason = "stop_loss"
                        # 止盈
                        elif current_price <= entry_price * (1 - self.take_profit_pct):
                            exit_price = open_price.iloc[i]
                            exit_reason = "take_profit"
                        # 布林带退出信号
                        elif current_price > data["exit_upper"].iloc[i - 1]:
                            exit_price = open_price.iloc[i]
                            exit_reason = "channel_exit"
                        # 追踪止损
                        elif current_price >= lowest_price * (1 + trailing_stop_pct):
                            exit_price = open_price.iloc[i]
                            exit_reason = "trailing_stop"

                    # 执行平仓
                    if exit_price is not None:
                        self.trades.append(
                            {
                                "symbol": symbol,
                                "side": "long" if current_position > 0 else "short",
                                "entry_time": (
                                    data.index[entry_index]
                                    if entry_index is not None
                                    else data.index[i]
                                ),
                                "exit_time": data.index[i],
                                "entry_price": entry_price,
                                "exit_price": exit_price,
                                "entry_type": entry_type,
                                "exit_type": exit_reason,
                                "position_size": (
                                    abs(position.iloc[entry_index])
                                    if entry_index is not None
                                    else abs(pos_size)
                                ),
                            }
                        )
                        current_position = 0.0
                        entry_index = None
                        entry_type = None
                        highest_price = 0.0
                        lowest_price = float("inf")

                # 开仓逻辑
                if current_position == 0 and pos_size != 0:
                    should_open = False

                    # 上轨突破做多
                    if upper_breakout.iloc[i]:
                        # 应用过滤器
                        should_open = True
                        if self.use_volatility_filter:
                            if (
                                pd.isna(data["volatility"].iloc[i])
                                or data["volatility"].iloc[i]
                                < self.volatility_threshold
                            ):
                                should_open = False
                        if self.use_ma_filter and should_open:
                            if (
                                pd.isna(data["ma"].iloc[i])
                                or current_price < data["ma"].iloc[i]
                            ):
                                should_open = False
                        if should_open:
                            current_position = abs(pos_size)
                            entry_price = open_price.iloc[i]
                            entry_index = i
                            entry_type = "upper_breakout"
                            highest_price = current_price
                            lowest_price = float("inf")
                            self.signal_counts["upper_breakout"]["opened"] += 1
                        self.signal_counts["upper_breakout"]["signal"] += 1

                    # 下轨突破做空
                    elif lower_breakout.iloc[i]:
                        # 应用过滤器
                        should_open = True
                        if self.use_volatility_filter:
                            if (
                                pd.isna(data["volatility"].iloc[i])
                                or data["volatility"].iloc[i]
                                < self.volatility_threshold
                            ):
                                should_open = False
                        if self.use_ma_filter and should_open:
                            if (
                                pd.isna(data["ma"].iloc[i])
                                or current_price > data["ma"].iloc[i]
                            ):
                                should_open = False
                        if should_open:
                            current_position = -abs(pos_size)
                            entry_price = open_price.iloc[i]
                            entry_index = i
                            entry_type = "lower_breakout"
                            highest_price = 0.0
                            lowest_price = current_price
                            self.signal_counts["lower_breakout"]["opened"] += 1

                        self.signal_counts["lower_breakout"]["signal"] += 1

                signal.append(current_position)

            signals[symbol] = pd.Series(signal, index=data.index)

        self.df_positions = pd.DataFrame(signals)
        return self.df_positions

    def calculate_returns(self, draw=config.draw):
        """计算策略收益"""
        fee = 0.0003
        res = draw_curve(
            df_close=self.df_close,
            sig=self.df_positions,
            fee=fee,
            if_draw=draw,
            plot_path=f"{self.output_dir}/{self.id}_all_full.png",  # 保存所有品种的图表
            factor_name="bollinger_breakout",
        )
        # pnl = res["pnl"]
        # pnl.to_csv(f"{self.output_dir}/{self.id}_pnl.csv", index=True)
        if draw:
            draw_pos_neg_curve(
                df_close=self.df_close,
                sig=self.df_positions,
                fee=fee,
                plot_path=f"{self.output_dir}/{self.id}_pos_neg_full.png",
                factor_name="bollinger_breakout",
            )
            self.plot_trades_one_day(
                day="20240604",
                symbol="BTCUSDT",
                save_path=f"{self.output_dir}/{self.id}_signal_20240604.png",
            )
        return res["metrics"]

    def get_trade_statistics(self) -> dict:
        """计算交易统计：胜率、赔率、各类开/平仓概率、正常开仓概率等"""
        if not self.trades:
            return {
                "win_rate": 0.0,
                "payoff_ratio": 0.0,
                "entry_probs": {},
                "exit_probs": {},
                "normal_open_prob": {},
            }

        df = pd.DataFrame(self.trades)
        # 计算每笔收益与收益率（不含费用微调，已在上层曲线中考虑费率，这里简化）
        pnl = np.where(
            df["side"] == "long",
            (df["exit_price"] - df["entry_price"]),
            (df["entry_price"] - df["exit_price"]),
        )
        df["pnl"] = pnl
        ret = np.where(
            df["side"] == "long",
            (df["exit_price"] / df["entry_price"]) - 1.0,
            (df["entry_price"] / df["exit_price"]) - 1.0,
        )
        df["ret"] = ret

        total_trades = len(df)
        wins = (df["pnl"] > 0).sum()
        losses = (df["pnl"] < 0).sum()
        win_rate = wins / total_trades if total_trades > 0 else 0.0
        avg_win = df.loc[df["pnl"] > 0, "pnl"].mean() if wins > 0 else 0.0
        avg_loss = df.loc[df["pnl"] < 0, "pnl"].abs().mean() if losses > 0 else 0.0
        payoff_ratio = (avg_win / avg_loss) if avg_loss > 0 else 0.0

        # 基于收益率的统计
        avg_win_ret = (
            df.loc[df["ret"] > 0, "ret"].mean() if (df["ret"] > 0).any() else 0.0
        )
        avg_loss_ret = (
            df.loc[df["ret"] < 0, "ret"].abs().mean() if (df["ret"] < 0).any() else 0.0
        )
        win_loss_ratio_ret = (avg_win_ret / avg_loss_ret) if avg_loss_ret > 0 else 0.0

        # 开仓类型概率（在所有开仓中占比）
        entry_counts = df["entry_type"].value_counts(dropna=False).to_dict()
        entry_probs = {
            k: (v / total_trades)
            for k, v in entry_counts.items()
            if k in ["upper_breakout", "lower_breakout"]
        }

        # 平仓类型概率（在所有平仓中占比）
        exit_counts = df["exit_type"].value_counts(dropna=False).to_dict()
        exit_probs = {k: v / total_trades for k, v in exit_counts.items()}

        # 正常开仓概率：在出现突破信号的次数中，被过滤器过滤后真正开仓的比例
        normal_open_prob = {}
        for k in ["upper_breakout", "lower_breakout"]:
            sig_cnt = self.signal_counts[k]["signal"]
            open_cnt = self.signal_counts[k]["opened"]
            normal_open_prob[k] = (open_cnt / sig_cnt) if sig_cnt > 0 else 0.0

        return {
            "win_rate": float(win_rate),
            "payoff_ratio": float(payoff_ratio),
            "avg_win_ret": float(avg_win_ret),
            "avg_loss_ret": float(avg_loss_ret),
            "win_loss_ratio_ret": float(win_loss_ratio_ret),
            "entry_probs": entry_probs,
            "exit_probs": exit_probs,
            "normal_open_prob": normal_open_prob,
        }

    def plot_trades_one_day(self, day: str, symbol: str, save_path: str | None = None):
        """Mark all entry and exit points on the price chart for a single day.

        Args:
            day: Date string, e.g. "2024-05-20" or "20240520"
            symbol: Instrument name, must be in the loaded data columns
            save_path: Path to save the image, if None, only display
        """
        if symbol not in self.df_close.columns:
            raise ValueError(f"Symbol {symbol} not loaded.")

        if len(self.trades) == 0:
            logger.warning("No trades recorded. Generate positions first.")
            return

        # Parse date and construct the day interval (keep timezone consistent)
        day_ts = pd.to_datetime(day)
        tzinfo = self.df_close.index.tz
        start_ts = pd.Timestamp(day_ts.date(), tz=tzinfo)
        end_ts = start_ts + pd.Timedelta(days=14)

        # Get price for the day
        px = self.df_close[symbol]
        day_mask = (px.index >= start_ts) & (px.index < end_ts)
        px_day = px.loc[day_mask]
        if px_day.empty:
            logger.warning("No price data for the specified day.")
            return

        # Calculate Bollinger Bands and slice to the day
        close_px = self.df_close[symbol]
        middle_band_full = close_px.rolling(window=self.entry_window).mean()
        std_full = close_px.rolling(window=self.entry_window).std()
        upper_channel_full = middle_band_full + (
            self.bollinger_std_multiplier * std_full
        )
        lower_channel_full = middle_band_full - (
            self.bollinger_std_multiplier * std_full
        )

        exit_std_multiplier = max(1.0, self.bollinger_std_multiplier - 1.0)
        exit_upper_full = middle_band_full + (exit_std_multiplier * std_full)
        exit_lower_full = middle_band_full - (exit_std_multiplier * std_full)

        middle_band_day = middle_band_full.loc[px_day.index]
        upper_channel_day = upper_channel_full.loc[px_day.index]
        lower_channel_day = lower_channel_full.loc[px_day.index]
        exit_upper_day = exit_upper_full.loc[px_day.index]
        exit_lower_day = exit_lower_full.loc[px_day.index]

        # If MA filter is enabled, also show MA
        ma_day = None
        if self.use_ma_filter:
            ma_full = px.rolling(window=self.ma_window).mean()
            ma_day = ma_full.loc[px_day.index]

        # Prepare trade details
        df_trades = pd.DataFrame(self.trades)
        df_trades = df_trades[df_trades["symbol"] == symbol].copy()
        if df_trades.empty:
            logger.warning("No trades for the specified symbol.")
            return

        # Unify timezone
        df_trades["entry_time"] = pd.to_datetime(df_trades["entry_time"]).dt.tz_convert(
            tzinfo
        )
        df_trades["exit_time"] = pd.to_datetime(df_trades["exit_time"]).dt.tz_convert(
            tzinfo
        )

        # Only keep trades that opened or closed during the day
        tr_mask = (
            (df_trades["entry_time"] >= start_ts) & (df_trades["entry_time"] < end_ts)
        ) | ((df_trades["exit_time"] >= start_ts) & (df_trades["exit_time"] < end_ts))
        df_trades = df_trades.loc[tr_mask]
        if df_trades.empty:
            logger.warning("No trades within the specified day.")
            return

        # Plotting
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.plot(
            px_day.index,
            px_day.values,
            label=f"{symbol} Close",
            color="#1f77b4",
            linewidth=1.5,
        )

        # Plot Bollinger Bands
        ax.plot(
            middle_band_day.index,
            middle_band_day.values,
            label=f"Middle Band ({self.entry_window})",
            color="#666666",
            linewidth=1.2,
            alpha=0.8,
            linestyle="-",
        )
        ax.plot(
            upper_channel_day.index,
            upper_channel_day.values,
            label=f"Upper Band ({self.bollinger_std_multiplier}σ)",
            color="#ff7f0e",
            linewidth=1.2,
            alpha=0.8,
            linestyle="--",
        )
        ax.plot(
            lower_channel_day.index,
            lower_channel_day.values,
            label=f"Lower Band ({self.bollinger_std_multiplier}σ)",
            color="#ff7f0e",
            linewidth=1.2,
            alpha=0.8,
            linestyle="--",
        )

        # Plot exit bands
        exit_std_multiplier = max(1.0, self.bollinger_std_multiplier - 1.0)
        ax.plot(
            exit_upper_day.index,
            exit_upper_day.values,
            label=f"Exit Upper ({exit_std_multiplier}σ)",
            color="#2ca02c",
            linewidth=1,
            alpha=0.6,
            linestyle=":",
        )
        ax.plot(
            exit_lower_day.index,
            exit_lower_day.values,
            label=f"Exit Lower ({exit_std_multiplier}σ)",
            color="#2ca02c",
            linewidth=1,
            alpha=0.6,
            linestyle=":",
        )

        # If MA filter, plot MA
        if ma_day is not None:
            ax.plot(
                ma_day.index,
                ma_day.values,
                label=f"MA Filter ({self.ma_window})",
                color="#9467bd",
                linewidth=1.2,
                alpha=0.7,
            )

        def _scatter_points(times, prices, color, marker, label):
            if len(times) > 0:
                ax.scatter(
                    times,
                    prices,
                    color=color,
                    marker=marker,
                    s=80,
                    label=label,
                    zorder=3,
                    edgecolors="white",
                    linewidth=1,
                )

        # Entry points: by side and trigger type
        for side, color in [("long", "#2ca02c"), ("short", "#d62728")]:
            for etype, marker in [("upper_breakout", "^"), ("lower_breakout", "v")]:
                sub = df_trades[
                    (df_trades["side"] == side) & (df_trades["entry_type"] == etype)
                ]
                sub = sub[
                    (sub["entry_time"] >= start_ts) & (sub["entry_time"] < end_ts)
                ]
                _scatter_points(
                    sub["entry_time"],
                    sub["entry_price"],
                    color,
                    marker,
                    f"Entry {side}-{etype}",
                )

        # Exit points: by reason
        for exit_type, marker in [
            ("take_profit", "P"),
            ("stop_loss", "X"),
            ("channel_exit", "o"),
        ]:
            sub = df_trades[df_trades["exit_type"] == exit_type]
            sub = sub[(sub["exit_time"] >= start_ts) & (sub["exit_time"] < end_ts)]
            _scatter_points(
                sub["exit_time"],
                sub["exit_price"],
                "#ff7f0e",
                marker,
                f"Exit {exit_type}",
            )

        ax.set_title(
            f"Bollinger Band Breakout Strategy Signals - {symbol} - {start_ts.date()}"
        )
        ax.set_xlabel("Time")
        ax.set_ylabel("Price")
        ax.legend(loc="best", fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=160)
            logger.info(f"Trade signal chart saved: {save_path}")
            plt.close(fig)
        else:
            plt.show()

    def print_summary(self, trade_stats):
        """打印策略摘要"""
        print(f"\n=== 布林带突破策略摘要 (ID: {self.id}) ===")
        print(f"参数设置:")
        print(f"  - 布林带周期: {self.entry_window}")
        print(f"  - 标准差倍数: {self.bollinger_std_multiplier}")
        print(f"  - 退出通道周期: {self.exit_window}")
        print(f"  - 止损比例: {self.stop_loss_pct:.1%}")
        print(f"  - 止盈比例: {self.take_profit_pct:.1%}")
        print(f"  - 波动率过滤: {'开启' if self.use_volatility_filter else '关闭'}")
        if self.use_volatility_filter:
            print(f"    * 波动率阈值: {self.volatility_threshold:.2%}")
            print(f"    * 波动率窗口: {self.volatility_window}")
        print(f"  - 均线过滤: {'开启' if self.use_ma_filter else '关闭'}")
        if self.use_ma_filter:
            print(f"    * 均线窗口: {self.ma_window}")

        print(f"\n信号统计:")
        for signal_type, counts in self.signal_counts.items():
            signal_count = counts["signal"]
            opened_count = counts["opened"]
            open_rate = (opened_count / signal_count * 100) if signal_count > 0 else 0
            print(
                f"  {signal_type}: 信号{signal_count}次, 开仓{opened_count}次, 开仓率{open_rate:.1f}%"
            )

        print(f"\n交易统计:")
        print(f"  总交易次数: {len(self.trades)}")
        print(f"  胜率: {trade_stats['win_rate']:.2%}")
        print(f"  盈亏比: {trade_stats['payoff_ratio']:.2f}")
        print(f"  平均盈利率: {trade_stats['avg_win_ret']:.2%}")
        print(f"  平均亏损率: {trade_stats['avg_loss_ret']:.2%}")
        print(f"  收益率盈亏比: {trade_stats['win_loss_ratio_ret']:.2f}")

        print(f"\n开仓类型分布:")
        for entry_type, prob in trade_stats["entry_probs"].items():
            print(f"  {entry_type}: {prob:.2%}")

        print(f"\n平仓类型分布:")
        for exit_type, prob in trade_stats["exit_probs"].items():
            print(f"  {exit_type}: {prob:.2%}")

        print(f"\n正常开仓概率:")
        for signal_type, prob in trade_stats["normal_open_prob"].items():
            print(f"  {signal_type}: {prob:.2%}")

    def run_backtest(
        self,
        symbols,
        start_month,
        end_month,
        frequency,
        draw=config.draw,
    ):
        """
        运行完整的回测流程
        """
        logger.info(f"开始运行布林带突破策略回测...")
        logger.info(f"品种: {symbols}")
        logger.info(f"时间范围: {start_month} - {end_month}")
        logger.info(f"频率: {frequency}")

        # 1. 加载数据
        self.load_data(symbols, start_month, end_month, frequency)

        # 2. 生成基础仓位信号（这里简单设置为1，实际应用中可以根据需要调整）
        positions = pd.DataFrame(1, index=self.df_close.index, columns=self.symbols)

        # 3. 生成交易信号
        self.generate_positions(positions)

        # 4. 计算收益
        metrics = self.calculate_returns(draw=draw)

        # 5. 计算交易统计
        trade_stats = self.get_trade_statistics()

        # 6. 打印统计信息
        self.print_summary(trade_stats)

        return {"metrics": metrics, "trade_stats": trade_stats}


def run_strategy_comparison():
    """运行不同配置的策略对比"""

    symbols = ["BTCUSDT"]
    start_month = "202405"
    end_month = "202507"
    frequency = "1m"

    strategy_config = {
        "entry_window": 1440,  # 布林带均线周期
        "exit_window": 10000,  # 退出通道周期
        "bollinger_std_multiplier": 3.0,  # 布林带标准差倍数
        "stop_loss_pct": 0.003,  # 止损百分比
        "take_profit_pct": 0.06,  # 止盈百分比
        "trailing_stop_pct": 0.01,  # 追踪止损百分比
        "max_hold_periods": 10000,  # 最大持仓周期
        "use_volatility_filter": False,  # 是否使用波动率过滤
        "volatility_window": 3,  # 波动率计算窗口
        "volatility_threshold": 0.01,  # 波动率阈值
        "use_ma_filter": False,  # 是否使用均线过滤
        "ma_window": 24,  # 均线窗口
        "output_dir": config.outputdir,
        "id": "bollinger_breakout",
    }

    draw = True

    strategy = BollingerBandStrategy(**strategy_config)
    result = strategy.run_backtest(
        symbols=symbols,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        draw=draw,
    )

    return result


if __name__ == "__main__":
    # 运行策略对比
    result = run_strategy_comparison()
    print(result)
