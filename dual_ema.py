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

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DualMovingAverageStrategy:
    """双均线突破策略"""

    def __init__(
        self,
        fast_window=5,
        slow_window=20,
    ):
        """
        初始化策略参数

        参数:
            fast_window: 快速均线周期
            slow_window: 慢速均线周期
        """
        self.fast_window = fast_window
        self.slow_window = slow_window
        self.data = None
        self.signals = None

    def load_data(
        self, symbol="BTCUSDT", start_month="202401", end_month="202402", frequency="5m"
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

    def generate_signals(self):
        """生成交易信号（含止盈止损）"""
        if "fast_ma" not in self.data.columns:
            self.calculate_indicators()

        # 初始化信号列
        self.data["signal"] = 0
        self.data["position"] = 0
        self.data["entry_price"] = np.nan
        self.data["stop_loss_price"] = np.nan
        self.data["take_profit_price"] = np.nan
        self.data["trailing_stop_price"] = np.nan
        self.data["exit_reason"] = ""

        # 生成基础均线信号
        fast_ma_prev = self.data["fast_ma"].shift(1)
        slow_ma_prev = self.data["slow_ma"].shift(1)
        fast_ma_curr = self.data["fast_ma"]
        slow_ma_curr = self.data["slow_ma"]

        # 金叉：快线从下方穿越慢线
        golden_cross = (fast_ma_prev <= slow_ma_prev) & (fast_ma_curr > slow_ma_curr)
        # 死叉：快线从上方穿越慢线
        death_cross = (fast_ma_prev >= slow_ma_prev) & (fast_ma_curr < slow_ma_curr)

        current_position = 0

        for i in range(len(self.data)):
            if golden_cross.iloc[i]:
                current_position = 1
                self.data.iloc[i, self.data.columns.get_loc("signal")] = 1

            elif death_cross.iloc[i]:
                current_position = -1
                self.data.iloc[i, self.data.columns.get_loc("signal")] = -1

            # 记录当前状态
            self.data.iloc[i, self.data.columns.get_loc("position")] = current_position

        # 统计信号
        buy_signals = (self.data["signal"] == 1).sum()
        sell_signals = (self.data["signal"] == -1).sum()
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
            self.generate_signals()

        pos = pd.DataFrame({"BTCUSDT": self.data["position"]})
        close = pd.DataFrame({"BTCUSDT": self.data["close"]})
        fee = 0
        res = draw_curve(
            df_close=close,
            sig=pos,
            fee=fee,
            if_draw=True,
            plot_path="pnl_curve_all.png",  # 保存所有品种的图表
            factor_name="dual_ema",
        )
        return res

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
    )

    # 加载数据
    strategy.load_data(
        symbol="BTCUSDT", start_month="202401", end_month="202412", frequency="1m"
    )

    # 生成信号
    strategy.generate_signals()

    # 计算收益
    metrics = strategy.calculate_returns()

    return strategy, metrics


if __name__ == "__main__":
    # 运行策略示例
    strategy, metrics = run_strategy_example()
