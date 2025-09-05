import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging
from util.evaluate import draw_curve

# 添加模块路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from load_data.trades_field_loader import get_trade_field_by_month
import config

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

        self.data = None
        self.signals = None
        self.symbol = None

    def load_data(
        self, symbol, start_month, end_month, frequency
    ):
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
            df = get_trade_field_by_month(
                symbol=symbol,
                start_month=start_month,
                end_month=end_month,
                frequency=frequency,
                columns=["close"],
            )
            self.symbol = symbol
            self.data = df.copy()
            logger.info(f"成功加载 {symbol} 数据，共 {len(df)} 行")
            return df

        except Exception as e:
            logger.error(f"数据加载失败: {e}")
            raise

    def calculate_indicators(self):
        """计算技术指标"""
        if self.data is None:
            raise ValueError("请先加载数据")

        # 计算快速和慢速移动平均线
        # self.data["fast_ma"] = (
        #     self.data["close"].rolling(window=self.fast_window).mean()
        # )
        # self.data["slow_ma"] = (
        #     self.data["close"].rolling(window=self.slow_window).mean()
        # )

        self.data["fast_ma"] = (
            self.data["close"].ewm(span=self.fast_window, adjust=False).mean()
        )
        self.data["slow_ma"] = (
            self.data["close"].ewm(span=self.slow_window, adjust=False).mean()
        )

        logger.info("技术指标计算完成")

    def generate_signals(self, positions: pd.Series, both_dir: bool = False):
        """
        生成交易信号（含止盈止损），根据positions参数调整仓位大小

        参数:
            positions: pd.Series，表示每根K线的目标仓位，可以为任意实数（正为多，负为空，0为无仓位）
            both_dir: bool，是否为双向模式。为True时，只有positions方向与金叉/死叉一致才允许开仓
        """
        if "fast_ma" not in self.data.columns:
            self.calculate_indicators()

        # 初始化信号列
        self.data["signal"] = 0.0
        self.data["position"] = 0.0
        self.data["entry_price"] = np.nan
        self.data["stop_loss_price"] = np.nan
        self.data["take_profit_price"] = np.nan
        self.data["trailing_stop_price"] = np.nan
        self.data["exit_reason"] = ""
        self.data["hold_periods"] = 0

        # 生成基础均线信号
        fast_ma_prev = self.data["fast_ma"].shift(1)
        slow_ma_prev = self.data["slow_ma"].shift(1)
        fast_ma_curr = self.data["fast_ma"]
        slow_ma_curr = self.data["slow_ma"]

        # 金叉：快线从下方穿越慢线
        golden_cross = (fast_ma_prev <= slow_ma_prev) & (fast_ma_curr > slow_ma_curr)
        # 死叉：快线从上方穿越慢线
        death_cross = (fast_ma_prev >= slow_ma_prev) & (fast_ma_curr < slow_ma_curr)

        current_position = 0.0
        entry_price = 0.0
        entry_index = 0
        highest_price = 0.0
        lowest_price = float("inf")
        entry_size = 0.0  # 仓位大小

        for i in range(len(self.data)):
            current_price = self.data.iloc[i]["close"]
            pos_size = positions.iloc[i] if i < len(positions) else 0.0

            # 更新持仓周期
            if current_position != 0.0:
                self.data.iloc[i, self.data.columns.get_loc("hold_periods")] = (
                    i - entry_index
                )

            # 检查止盈止损条件
            if current_position > 0:  # 多头持仓
                # 更新最高价
                if current_price > highest_price:
                    highest_price = current_price
                    # 更新追踪止损
                    new_trailing_stop = highest_price * (1 - self.trailing_stop_pct)
                    self.data.iloc[
                        i, self.data.columns.get_loc("trailing_stop_price")
                    ] = new_trailing_stop

                # 检查止损
                if current_price <= entry_price * (1 - self.stop_loss_pct):
                    current_position = 0.0
                    self.data.iloc[i, self.data.columns.get_loc("signal")] = -entry_size
                    self.data.iloc[i, self.data.columns.get_loc("exit_reason")] = "止损"
                # 检查止盈
                elif current_price >= entry_price * (1 + self.take_profit_pct):
                    current_position = 0.0
                    self.data.iloc[i, self.data.columns.get_loc("signal")] = -entry_size
                    self.data.iloc[i, self.data.columns.get_loc("exit_reason")] = "止盈"
                # 检查追踪止损
                elif current_price <= highest_price * (1 - self.trailing_stop_pct):
                    current_position = 0.0
                    self.data.iloc[i, self.data.columns.get_loc("signal")] = -entry_size
                    self.data.iloc[i, self.data.columns.get_loc("exit_reason")] = (
                        "追踪止损"
                    )
                # 检查时间止损
                elif i - entry_index >= self.max_hold_periods:
                    current_position = 0.0
                    self.data.iloc[i, self.data.columns.get_loc("signal")] = -entry_size
                    self.data.iloc[i, self.data.columns.get_loc("exit_reason")] = (
                        "时间止损"
                    )
                # 检查死叉
                elif death_cross.iloc[i]:
                    current_position = 0.0
                    self.data.iloc[i, self.data.columns.get_loc("signal")] = -entry_size
                    self.data.iloc[i, self.data.columns.get_loc("exit_reason")] = "死叉"

            elif current_position < 0:  # 空头持仓
                # 更新最低价
                if current_price < lowest_price:
                    lowest_price = current_price
                    # 更新追踪止损
                    new_trailing_stop = lowest_price * (1 + self.trailing_stop_pct)
                    self.data.iloc[
                        i, self.data.columns.get_loc("trailing_stop_price")
                    ] = new_trailing_stop

                # 检查止损
                if current_price >= entry_price * (1 + self.stop_loss_pct):
                    current_position = 0.0
                    self.data.iloc[i, self.data.columns.get_loc("signal")] = entry_size
                    self.data.iloc[i, self.data.columns.get_loc("exit_reason")] = "止损"
                # 检查止盈
                elif current_price <= entry_price * (1 - self.take_profit_pct):
                    current_position = 0.0
                    self.data.iloc[i, self.data.columns.get_loc("signal")] = entry_size
                    self.data.iloc[i, self.data.columns.get_loc("exit_reason")] = "止盈"
                # 检查追踪止损
                elif current_price >= lowest_price * (1 + self.trailing_stop_pct):
                    current_position = 0.0
                    self.data.iloc[i, self.data.columns.get_loc("signal")] = entry_size
                    self.data.iloc[i, self.data.columns.get_loc("exit_reason")] = (
                        "追踪止损"
                    )
                # 检查时间止损
                elif i - entry_index >= self.max_hold_periods:
                    current_position = 0.0
                    self.data.iloc[i, self.data.columns.get_loc("signal")] = entry_size
                    self.data.iloc[i, self.data.columns.get_loc("exit_reason")] = (
                        "时间止损"
                    )
                # 检查金叉
                elif golden_cross.iloc[i]:
                    current_position = 0.0
                    self.data.iloc[i, self.data.columns.get_loc("signal")] = entry_size
                    self.data.iloc[i, self.data.columns.get_loc("exit_reason")] = "金叉"

            # 开仓信号
            if current_position == 0.0:
                # 多头开仓
                if golden_cross.iloc[i]:
                    if (not both_dir) or (both_dir and pos_size > 0):
                        # 双向模式下，只有pos_size>0才允许金叉开多
                        current_position = abs(pos_size)
                        entry_size = abs(pos_size)
                        entry_price = current_price
                        entry_index = i
                        highest_price = current_price
                        lowest_price = float("inf")
                        self.data.iloc[i, self.data.columns.get_loc("signal")] = abs(
                            pos_size
                        )
                        self.data.iloc[i, self.data.columns.get_loc("entry_price")] = (
                            entry_price
                        )
                        self.data.iloc[
                            i, self.data.columns.get_loc("stop_loss_price")
                        ] = entry_price * (1 - self.stop_loss_pct)
                        self.data.iloc[
                            i, self.data.columns.get_loc("take_profit_price")
                        ] = entry_price * (1 + self.take_profit_pct)
                        self.data.iloc[
                            i, self.data.columns.get_loc("trailing_stop_price")
                        ] = entry_price * (1 - self.trailing_stop_pct)
                # 空头开仓
                elif death_cross.iloc[i]:
                    if (not both_dir) or (both_dir and pos_size < 0):
                        # 双向模式下，只有pos_size<0才允许死叉开空
                        current_position = -abs(pos_size)
                        entry_size = abs(pos_size)
                        entry_price = current_price
                        entry_index = i
                        lowest_price = current_price
                        highest_price = 0.0
                        self.data.iloc[i, self.data.columns.get_loc("signal")] = -abs(
                            pos_size
                        )
                        self.data.iloc[i, self.data.columns.get_loc("entry_price")] = (
                            entry_price
                        )
                        self.data.iloc[
                            i, self.data.columns.get_loc("stop_loss_price")
                        ] = entry_price * (1 + self.stop_loss_pct)
                        self.data.iloc[
                            i, self.data.columns.get_loc("take_profit_price")
                        ] = entry_price * (1 - self.take_profit_pct)
                        self.data.iloc[
                            i, self.data.columns.get_loc("trailing_stop_price")
                        ] = entry_price * (1 + self.trailing_stop_pct)

            # 记录当前状态
            self.data.iloc[i, self.data.columns.get_loc("position")] = current_position

        # 统计信号
        buy_signals = (self.data["signal"] > 0).sum()
        sell_signals = (self.data["signal"] < 0).sum()
        exit_signals = (self.data["signal"] != 0).sum() - buy_signals - sell_signals

        logger.info(
            f"信号生成完成: 买入信号 {buy_signals} 次, 卖出信号 {sell_signals} 次, 平仓信号 {exit_signals} 次"
        )

        # 统计退出原因
        exit_reasons = self.data[self.data["exit_reason"] != ""][
            "exit_reason"
        ].value_counts()
        if len(exit_reasons) > 0:
            logger.info(f"退出原因统计: {exit_reasons.to_dict()}")

        self.signals = self.data[self.data["signal"] != 0].copy()
        return self.signals

    def calculate_returns(self):
        """计算策略收益"""
        if "position" not in self.data.columns:
            logger.error("请先生成信号")
            return

        pos = pd.DataFrame({self.symbol: self.data["position"]})
        close = pd.DataFrame({self.symbol: self.data["close"]})
        fee = 0
        res = draw_curve(
            df_close=close,
            sig=pos,
            fee=fee,
            if_draw=True,
            plot_path=f"{config.outputdir}/pnl_curve_{self.symbol}.png",  # 保存所有品种的图表
            factor_name="dual_ema",
        )
        return res["metrics"]

    def _calculate_win_rate(self):
        """计算胜率"""
        if "strategy_return" not in self.data.columns:
            return 0

        returns = self.data["strategy_return"].dropna()
        if len(returns) == 0:
            return 0

        wins = (returns > 0).sum()
        total_trades = len(returns)
        return wins / total_trades if total_trades > 0 else 0


def run_strategy_example():
    """运行策略示例"""
    # 创建策略实例 - 添加止盈止损参数
    strategy = DualMovingAverageStrategy(
        fast_window=40,
        slow_window=100,
        stop_loss_pct=0.02,  # 止损
        take_profit_pct=0.04,  # 止盈
        trailing_stop_pct=0.02,  # 追踪止损
        max_hold_periods=1000,  # 最大持仓周期
    )

    # 加载数据
    strategy.load_data(
        symbol="BTCUSDT", start_month="202401", end_month="202406", frequency="1m"
    )

    positions = pd.Series(index=strategy.data.index, data=np.ones(len(strategy.data)))

    # 生成信号
    strategy.generate_signals(positions)

    # 计算收益
    metrics = strategy.calculate_returns()

    return strategy, metrics


if __name__ == "__main__":
    # 运行策略示例
    strategy, metrics = run_strategy_example()
