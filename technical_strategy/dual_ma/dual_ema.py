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


class DualMovingAverageStrategy:
    """双均线突破策略"""

    def __init__(
        self,
        fast_window=5,
        slow_window=20,
        stop_loss_pct=0.03,  # 止损百分比
        take_profit_pct=0.06,  # 止盈百分比
        trailing_stop_pct=0.02,  # 追踪止损百分比
        max_hold_periods=100,  # 最大持仓周期
        output_dir=config.outputdir,
        id="dual_ema",
    ):
        """
        初始化策略参数

        参数:
            fast_window: 快速均线周期
            slow_window: 慢速均线周期
            stop_loss_pct: 止损百分比
            take_profit_pct: 止盈百分比
            trailing_stop_pct: 追踪止损百分比
            max_hold_periods: 最大持仓周期
        """
        self.fast_window = fast_window
        self.slow_window = slow_window
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.trailing_stop_pct = trailing_stop_pct
        self.max_hold_periods = max_hold_periods
        self.output_dir = output_dir
        self.id = id

        self.df_close = pd.DataFrame()
        self.df_open = pd.DataFrame()
        self.df_positions = pd.DataFrame()
        self.symbols = []
        # 交易明细与统计
        self.trades = []  # list of dicts
        self.signal_counts = {  # 记录金叉/死叉出现次数与正常开仓次数
            "golden": {"signal": 0, "opened": 0},
            "death": {"signal": 0, "opened": 0},
        }

    def load_data(self, symbols, start_month, end_month, frequency):
        """
        加载价格数据

        参数:
            symbol: 交易对
            start_month: 开始月份
            end_month: 结束月份
            frequency: 数据频率
        """
        try:
            # 只获取close价格列
            df_close_data = {}
            df_open_data = {}
            for symbol in symbols:
                df = get_trade_field_by_month(
                    symbol=symbol,
                    start_month=start_month,
                    end_month=end_month,
                    frequency=frequency,
                    columns=["close", "open"],
                )
                df_close_data[symbol] = df["close"]
                df_close_data[symbol] = df_close_data[symbol].rename(symbol)
                df_open_data[symbol] = df["open"]
                df_open_data[symbol] = df_open_data[symbol].rename(symbol)
            self.symbols = symbols
            self.df_close = pd.concat(df_close_data.values(), axis=1, join="outer")
            self.df_open = pd.concat(df_open_data.values(), axis=1, join="outer")
            logger.info(f"成功加载 {symbols} 数据，共 {len(self.df_close)} 行")

        except Exception as e:
            logger.error(f"数据加载失败: {e}")
            raise

    def generate_positions(self, positions: pd.DataFrame, direction: str = "both"):
        """
        生成交易信号（含止盈止损），根据positions参数调整仓位大小

        参数:
            positions: pd.DataFrame，表示每根K线的目标仓位，可以为任意实数（正为多，负为空，0为无仓位）
            direction: 方向，both, buy, sell
        """

        signals = {}
        for symbol in self.symbols:
            close_price = self.df_close[symbol].copy()
            open_price = self.df_open[symbol].copy()
            open_price = open_price.shift(-1).ffill()
            data = pd.DataFrame({"close": close_price})
            data["fast_ma"] = (
                data["close"].ewm(span=self.fast_window, adjust=False).mean()
            )
            data["slow_ma"] = (
                data["close"].ewm(span=self.slow_window, adjust=False).mean()
            )

            # 初始化信号列
            data["exit_reason"] = ""

            position = positions[symbol]

            # 生成基础均线信号
            fast_ma_prev = data["fast_ma"].shift(1)
            slow_ma_prev = data["slow_ma"].shift(1)
            fast_ma_curr = data["fast_ma"]
            slow_ma_curr = data["slow_ma"]

            # 金叉：快线从下方穿越慢线
            golden_cross = (fast_ma_prev <= slow_ma_prev) & (
                fast_ma_curr > slow_ma_curr
            )
            # 死叉：快线从上方穿越慢线
            death_cross = (fast_ma_prev >= slow_ma_prev) & (fast_ma_curr < slow_ma_curr)

            current_position = 0.0
            entry_price = 0.0
            highest_price = 0.0
            lowest_price = float("inf")
            entry_index = None
            entry_type = None  # 'golden' or 'death'

            signal = []

            for i in range(len(data)):
                current_price = data.iloc[i]["close"]
                pos_size = position.iloc[i] if i < len(position) else 0.0

                # 检查止盈止损条件
                if current_position > 0:  # 多头持仓
                    # 更新最高价
                    if current_price > highest_price:
                        highest_price = current_price

                    # 检查止损
                    if current_price <= entry_price * (1 - self.stop_loss_pct):
                        # 在下一根开盘价执行
                        exit_price = open_price.iloc[i]
                        exit_reason = "stop_loss"
                        # 记录交易
                        self.trades.append(
                            {
                                "symbol": symbol,
                                "side": "long",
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
                    # 检查止盈
                    elif current_price >= entry_price * (1 + self.take_profit_pct):
                        exit_price = open_price.iloc[i]
                        exit_reason = "take_profit"
                        self.trades.append(
                            {
                                "symbol": symbol,
                                "side": "long",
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
                    # 检查追踪止损
                    # elif current_price <= highest_price * (1 - self.trailing_stop_pct):
                    #     current_position = 0.0
                    #     data.iloc[i, data.columns.get_loc("exit_reason")] = (
                    #         "追踪止损"
                    #     )
                    # 检查时间止损
                    # elif i - entry_index >= self.max_hold_periods:
                    #     current_position = 0.0
                    #     data.iloc[i, data.columns.get_loc("exit_reason")] = (
                    #         "时间止损"
                    #     )
                    # 检查死叉
                    elif death_cross.iloc[i]:
                        exit_price = open_price.iloc[i]
                        exit_reason = "ma_close"  # 均线闭合/反向
                        self.trades.append(
                            {
                                "symbol": symbol,
                                "side": "long",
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

                elif current_position < 0:  # 空头持仓
                    # 更新最低价
                    if current_price < lowest_price:
                        lowest_price = current_price

                    # 检查止损
                    if current_price >= entry_price * (1 + self.stop_loss_pct):
                        exit_price = open_price.iloc[i]
                        exit_reason = "stop_loss"
                        self.trades.append(
                            {
                                "symbol": symbol,
                                "side": "short",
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
                    # 检查止盈
                    elif current_price <= entry_price * (1 - self.take_profit_pct):
                        exit_price = open_price.iloc[i]
                        exit_reason = "take_profit"
                        self.trades.append(
                            {
                                "symbol": symbol,
                                "side": "short",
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
                    # 检查追踪止损
                    # elif current_price >= lowest_price * (1 + self.trailing_stop_pct):
                    #     current_position = 0.0
                    #     data.iloc[i, data.columns.get_loc("exit_reason")] = (
                    #         "追踪止损"
                    #     )
                    # # 检查时间止损
                    # elif i - entry_index >= self.max_hold_periods:
                    #     current_position = 0.0
                    #     data.iloc[i, data.columns.get_loc("exit_reason")] = (
                    #         "时间止损"
                    #     )
                    # 检查金叉
                    elif golden_cross.iloc[i]:
                        exit_price = open_price.iloc[i]
                        exit_reason = "ma_close"
                        self.trades.append(
                            {
                                "symbol": symbol,
                                "side": "short",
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
                    # elif pos_size == 0.0:
                    #     current_position = 0.0

                # 开仓信号
                if current_position == 0.0:
                    # 多头开仓
                    if golden_cross.iloc[i]:
                        # 记录金叉信号出现
                        self.signal_counts["golden"]["signal"] += 1
                        if direction == "both" or direction == "buy":
                            if abs(pos_size) > 0:
                                self.signal_counts["golden"]["opened"] += 1
                                current_position = abs(pos_size)
                                entry_price = open_price.iloc[i]
                                highest_price = entry_price
                                lowest_price = float("inf")
                                entry_index = i
                                entry_type = "golden"

                    # 空头开仓
                    elif death_cross.iloc[i]:
                        # 记录死叉信号出现
                        self.signal_counts["death"]["signal"] += 1
                        if direction == "both" or direction == "sell":
                            if abs(pos_size) > 0:
                                self.signal_counts["death"]["opened"] += 1
                                current_position = -abs(pos_size)
                                entry_price = open_price.iloc[i]
                                lowest_price = entry_price
                                highest_price = 0.0
                                entry_index = i
                                entry_type = "death"

                # 记录当前状态
                signal.append(current_position)
            signals[symbol] = pd.Series(signal, index=data.index, dtype=float)

        self.df_positions = pd.DataFrame(signals, index=data.index)
        self.df_positions /= len(self.symbols)

    def calculate_returns(self):
        """计算策略收益"""
        fee = 0.0003
        res = draw_curve(
            df_close=self.df_close,
            sig=self.df_positions,
            fee=fee,
            if_draw=True,
            plot_path=f"{self.output_dir}/{self.id}_all_full.png",  # 保存所有品种的图表
            factor_name="dual_ema",
        )
        pnl = res["pnl"]
        pnl.to_csv(f"{self.output_dir}/{self.id}_pnl.csv", index=True)
        draw_pos_neg_curve(
            df_close=self.df_close,
            sig=self.df_positions,
            fee=fee,
            plot_path=f"{self.output_dir}/{self.id}_pos_neg_full.png",
            factor_name="dual_ema",
        )
        # self.plot_trades_one_day(
        #     day="20240604",
        #     symbol="BTCUSDT",
        #     save_path=f"{self.output_dir}/{self.id}_signal_20240604.png",
        # )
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
            if k in ["golden", "death"]
        }

        # 平仓类型概率（在所有平仓中占比）
        exit_counts = df["exit_type"].value_counts(dropna=False).to_dict()
        exit_probs = {k: v / total_trades for k, v in exit_counts.items()}

        # 正常开仓概率：在出现金叉/死叉的次数中，被因子过滤后真正开仓的比例
        normal_open_prob = {}
        for k in ["golden", "death"]:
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
            # "trades": df,
        }

    def plot_trades_one_day(self, day: str, symbol: str, save_path: str | None = None):
        """在单日价格图上标注所有开仓与平仓点。

        参数:
            day: 日期字符串，如 "2024-05-20" 或 "20240520"
            symbol: 品种名称，需在已加载的数据列中
            save_path: 图片保存路径，若为None则不保存仅展示
        """
        if symbol not in self.df_close.columns:
            raise ValueError(f"Symbol {symbol} not loaded.")

        if len(self.trades) == 0:
            logger.warning("No trades recorded. Generate positions first.")
            return

        # 解析日期并构造当日区间（保持时区一致）
        day_ts = pd.to_datetime(day)
        tzinfo = self.df_close.index.tz
        start_ts = pd.Timestamp(day_ts.date(), tz=tzinfo)
        end_ts = start_ts + pd.Timedelta(days=7)

        # 取当日价格
        px = self.df_close[symbol]
        day_mask = (px.index >= start_ts) & (px.index < end_ts)
        px_day = px.loc[day_mask]
        if px_day.empty:
            logger.warning("No price data for the specified day.")
            return

        # 计算全量均线并切片至当日，避免边界初始化偏差
        fast_ma_full = px.ewm(span=self.fast_window, adjust=False).mean()
        slow_ma_full = px.ewm(span=self.slow_window, adjust=False).mean()
        fast_ma_day = fast_ma_full.loc[px_day.index]
        slow_ma_day = slow_ma_full.loc[px_day.index]

        # 准备交易明细
        df_trades = pd.DataFrame(self.trades)
        df_trades = df_trades[df_trades["symbol"] == symbol].copy()
        if df_trades.empty:
            logger.warning("No trades for the specified symbol.")
            return

        # 统一时区
        df_trades["entry_time"] = pd.to_datetime(df_trades["entry_time"]).dt.tz_convert(
            tzinfo
        )
        df_trades["exit_time"] = pd.to_datetime(df_trades["exit_time"]).dt.tz_convert(
            tzinfo
        )

        # 仅保留当日发生开仓或平仓的交易
        tr_mask = (
            (df_trades["entry_time"] >= start_ts) & (df_trades["entry_time"] < end_ts)
        ) | ((df_trades["exit_time"] >= start_ts) & (df_trades["exit_time"] < end_ts))
        df_trades = df_trades.loc[tr_mask]
        if df_trades.empty:
            logger.warning("No trades within the specified day.")
            return

        # 绘图
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(px_day.index, px_day.values, label=f"{symbol} close", color="#1f77b4")
        ax.plot(
            fast_ma_day.index,
            fast_ma_day.values,
            label=f"fast_ema({self.fast_window})",
            color="#2ca02c",
            linewidth=1.2,
            alpha=0.9,
        )
        ax.plot(
            slow_ma_day.index,
            slow_ma_day.values,
            label=f"slow_ema({self.slow_window})",
            color="#9467bd",
            linewidth=1.2,
            alpha=0.9,
        )

        def _scatter_points(times, prices, color, marker, label):
            if len(times) > 0:
                ax.scatter(
                    times,
                    prices,
                    color=color,
                    marker=marker,
                    s=60,
                    label=label,
                    zorder=3,
                )

        # 开仓点：按方向与触发类型区分
        for side, color in [("long", "#2ca02c"), ("short", "#d62728")]:
            for etype, marker in [("golden", "^"), ("death", "v")]:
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
                    f"entry {side}-{etype}",
                )

        # 平仓点：按原因区分
        for exit_type, marker in [
            ("take_profit", "P"),
            ("stop_loss", "X"),
            ("ma_close", "o"),
        ]:
            sub = df_trades[df_trades["exit_type"] == exit_type]
            sub = sub[(sub["exit_time"] >= start_ts) & (sub["exit_time"] < end_ts)]
            _scatter_points(
                sub["exit_time"],
                sub["exit_price"],
                "#ff7f0e",
                marker,
                f"exit {exit_type}",
            )

        ax.set_title(f"Trades on {symbol} - {start_ts.date()}")
        ax.set_xlabel("time")
        ax.set_ylabel("price")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=160)
            logger.info(f"Saved trade plot: {save_path}")
            plt.close(fig)
        else:
            plt.show()


def run_strategy_example():
    """运行策略示例"""
    # 创建策略实例 - 添加止盈止损参数

    params = {
        "fast_window": 180,
        "slow_window": 720,
        "stop_loss_pct": 0.02,
        "take_profit_pct": 0.02,
        "trailing_stop_pct": 1,
        "max_hold_periods": 1000000,
    }
    strategy = DualMovingAverageStrategy(
        **params,
    )

    # 加载数据
    strategy.load_data(
        symbols=config.symbols,
        start_month="202301",
        end_month="202507",
        frequency="1m",
    )

    positions = pd.DataFrame(
        index=strategy.df_close.index,
        data=np.ones((len(strategy.df_close), len(config.symbols))),
        columns=config.symbols,
        dtype=float,
    )

    # 生成信号
    strategy.generate_positions(positions)

    # 计算收益
    metrics = strategy.calculate_returns()

    return strategy, metrics


if __name__ == "__main__":
    # 运行策略示例
    strategy, metrics = run_strategy_example()
