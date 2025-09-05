import os
import sys
import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional
import factor_tree_py as ft

# 添加模块路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from load_data.trades_field_loader import get_trade_field_by_month
from dual_ema import DualMovingAverageStrategy
import config

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TradesFactorStrategy:
    """基于trades数据的因子策略"""

    def __init__(self,
                 factor_quantile: float = 0.5,
                 fast_window: int = 5,
                 slow_window: int = 20,
                 stop_loss_pct: float = 0.02,
                 take_profit_pct: float = 0.04,
                 trailing_stop_pct: float = 0.02,
                 max_hold_periods: int = 1000):
        """
        初始化策略参数

        参数:
            factor_quantile: 因子值分位数，超过此值才开仓
            fast_window: 快速均线周期
            slow_window: 慢速均线周期
            stop_loss_pct: 止损百分比
            take_profit_pct: 止盈百分比
            trailing_stop_pct: 追踪止损百分比
            max_hold_periods: 最大持仓周期
        """
        self.factor_quantile = factor_quantile
        self.dual_ema_strategy = DualMovingAverageStrategy(
            fast_window=fast_window,
            slow_window=slow_window,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
            trailing_stop_pct=trailing_stop_pct,
            max_hold_periods=max_hold_periods
        )

        # 定义因子表达式
        self.factor_expressions = {
            # 买卖不平衡因子
            "order_flow_imbalance_10": "ts_mean(@amt_imb, 10)",
            "order_flow_imbalance_60": "ts_mean(@amt_imb, 60)",
            "order_flow_imbalance_240": "ts_mean(@amt_imb, 240)",

            # 大单集中度因子
            "large_order_concentration_10": "ts_mean(@large_amt_rt, 10)",
            "large_order_concentration_60": "ts_mean(@large_amt_rt, 60)",
            "large_order_concentration_240": "ts_mean(@large_amt_rt, 240)",

            # 量价相关性因子
            "volume_price_correlation_10": "ts_mean(@pv_corr, 10)",
            "volume_price_correlation_60": "ts_mean(@pv_corr, 60)",
            "volume_price_correlation_240": "ts_mean(@pv_corr, 240)",

            # 小单大单不平衡因子
            "size_imbalance_10": "ts_mean(imbalance(@large_cnt,@small_cnt), 10)",
            "size_imbalance_60": "ts_mean(imbalance(@large_cnt,@small_cnt), 60)",
            "size_imbalance_240": "ts_mean(imbalance(@large_cnt,@small_cnt), 240)",

            # 知情交易概率因子
            "informed_trading_10": "ts_mean(@pin, 10)",
            "informed_trading_60": "ts_mean(@pin, 60)",
            "informed_trading_240": "ts_mean(@pin, 240)",

            #波动率因子
            "volatility_10": "ts_mean(@ret_rv, 10)",
            "volatility_60": "ts_mean(@ret_rv, 60)",
            "volatility_240": "ts_mean(@ret_rv, 240)",

        }

    def calculate_factor_values(self,
                                symbol: str,
                                start_month: str,
                                end_month: str,
                                frequency: str,
                               expression: str) -> pd.Series:
        """
        计算因子值

        参数:
            symbol: 交易对
            start_month: 开始月份
            end_month: 结束月份
            frequency: 数据频率
            expression: 因子表达式

        返回:
            因子值序列
        """
        try:
            # 解析表达式获取输入列
            input_columns = ft.FactorTree.get_input_names(expression)
            df = get_trade_field_by_month(
                symbol=symbol,
                start_month=start_month,
                end_month=end_month,
                frequency=frequency,
                columns=input_columns,
            )
            logger.info(f"因子表达式: {expression}")
            logger.info(f"需要的输入列: {input_columns}")

            # 检查数据中是否包含所有需要的列
            missing_columns = [col for col in input_columns if col not in df.columns]
            if missing_columns:
                logger.warning(f"缺少列: {missing_columns}，将用0填充")
                for col in missing_columns:
                    df[col] = 0.0

            # 初始化因子树
            stock_count = 1  # 单品种
            init_args = ft.InitArgs(stock_count)
            factor_tree = ft.FactorTree(init_args)
            factor_tree.create_tree(expression)

            # 计算因子值
            factor_values = []
            for timestamp, row in df.iterrows():
                data = {col: np.array([row[col]], dtype=np.float64) for col in input_columns}
                factor_value = factor_tree.update(data)
                factor_values.append(factor_value[0])

            factor_series = pd.Series(factor_values, index=df.index)

            # 标准化因子值
            # factor_series = self._normalize_factor(factor_series)

            logger.info(f"因子值计算完成，范围: [{factor_series.min():.4f}, {factor_series.max():.4f}]")
            return factor_series

        except Exception as e:
            logger.error(f"因子计算失败: {e}")
            raise

    def _normalize_factor(self, factor_series: pd.Series, window: int = 100) -> pd.Series:
        """
        标准化因子值

        参数:
            factor_series: 原始因子值
            window: 滚动窗口大小

        返回:
            标准化后的因子值
        """
        # 使用滚动Z-score标准化
        rolling_mean = factor_series.rolling(window=window, min_periods=10).mean()
        rolling_std = factor_series.rolling(window=window, min_periods=10).std()

        normalized = (factor_series - rolling_mean) / rolling_std
        normalized = normalized.fillna(0)

        # 限制在[-3, 3]范围内
        normalized = np.clip(normalized, -3, 3)

        return normalized

    def generate_position_signals(self,
                                 symbol: str,
                                 start_month: str,
                                 end_month: str,
                                 frequency: str,
                                 factor_expression: str) -> pd.Series:
        """
        生成仓位信号

        参数:
            df: 包含trades字段的数据
            factor_expression: 因子表达式

        返回:
            仓位信号序列
        """
        # 计算因子值
        factor_values = self.calculate_factor_values(symbol, start_month, end_month, frequency, factor_expression)

        # 根据因子值生成仓位信号
        positions = pd.Series(0.0, index=factor_values.index,dtype=np.float64)
        rolling_window = 24*60*7

        # 当因子值超过阈值时，设置仓位大小
        # 使用滚动一周的分位数阈值筛选
        rolling_high = factor_values.rolling(window=rolling_window).quantile(1 - self.factor_quantile)
        rolling_low = factor_values.rolling(window=rolling_window).quantile(self.factor_quantile)
        strong_buy_mask = factor_values > rolling_high
        strong_sell_mask = factor_values < rolling_low

        # # 仓位大小与因子值强度成正比
        # positions[strong_buy_mask] = factor_values[strong_buy_mask]
        # positions[strong_sell_mask] = factor_values[strong_sell_mask]
        positions[strong_buy_mask] = 1.0
        positions[strong_sell_mask] = -1.0

        logger.info(f"仓位信号生成完成，多头信号: {(positions > 0).sum()}, 空头信号: {(positions < 0).sum()}")

        return positions

    def run_combined_strategy(self,
                             symbol: str ,
                             start_month: str ,
                             end_month: str ,
                             frequency: str ,
                             factor_name: str) -> Dict:
        """
        运行组合策略

        参数:
            symbol: 交易对
            start_month: 开始月份
            end_month: 结束月份
            frequency: 数据频率
            factor_name: 使用的因子名称

        返回:
            策略结果字典
        """
        logger.info(f"开始运行组合策略: {symbol}, {start_month}-{end_month}, 因子: {factor_name}")


        # 生成因子仓位信号
        factor_expression = self.factor_expressions[factor_name]
        positions = self.generate_position_signals(symbol, start_month, end_month, frequency, factor_expression)

        # 加载双均线策略数据
        self.dual_ema_strategy.load_data(symbol, start_month, end_month, frequency)

        # 生成双均线信号（结合因子仓位）
        self.dual_ema_strategy.generate_signals(positions, both_dir=False)

        # 计算策略收益
        metrics = self.dual_ema_strategy.calculate_returns()

        # 6. 整理结果
        result = {
            "symbol": symbol,
            "start_month": start_month,
            "end_month": end_month,
            "frequency": frequency,
            "factor_name": factor_name,
            "factor_expression": factor_expression,
            "factor_quantile": self.factor_quantile,
            "metrics": metrics,
            # "signals": signals,
            # "data": self.dual_ema_strategy.data,
            # "positions": positions
        }

        logger.info("组合策略运行完成")
        return result

    def backtest_multiple_factors(self,
                                 symbol: str = "BTCUSDT",
                                 start_month: str = "202401",
                                 end_month: str = "202402",
                                 frequency: str = "1m") -> Dict:
        """
        回测多个因子

        参数:
            symbol: 交易对
            start_month: 开始月份
            end_month: 结束月份
            frequency: 数据频率

        返回:
            所有因子的回测结果
        """
        results = {}

        for factor_name in self.factor_expressions.keys():
            try:
                logger.info(f"回测因子: {factor_name}")
                result = self.run_combined_strategy(
                    symbol=symbol,
                    start_month=start_month,
                    end_month=end_month,
                    frequency=frequency,
                    factor_name=factor_name
                )
                results[factor_name] = result

            except Exception as e:
                logger.error(f"因子 {factor_name} 回测失败: {e}")
                results[factor_name] = {"error": str(e)}

        return results


def run_trades_factor_strategy_example():
    """运行trades因子策略示例"""

    # 创建策略实例
    strategy = TradesFactorStrategy(
        factor_quantile=0.2,
        fast_window=5*5,
        slow_window=5*30,
        stop_loss_pct=1,
        take_profit_pct=1,
        trailing_stop_pct=1,
        max_hold_periods=5*30*24
    )

    # 运行单个因子策略
    result = strategy.run_combined_strategy(
        symbol="DOGEUSDT",
        start_month="202401",
        end_month="202405",
        frequency="1m",
        factor_name="volatility_10"
    )

    # 打印结果
    if "metrics" in result and result["metrics"]:
        metrics = result["metrics"]["metrics"]
        print("\n=== 策略表现 ===")
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")

    return strategy, result



if __name__ == "__main__":
    # 运行示例
    strategy, result = run_trades_factor_strategy_example()
