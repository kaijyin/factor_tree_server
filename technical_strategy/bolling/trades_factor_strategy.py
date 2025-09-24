import os
import sys
from matplotlib.pyplot import axis
import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional
import factor_tree_py as ft

# 添加模块路径
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from load_data.trades_field_loader import get_trade_field_by_month
from donchian_breakout import DonchianChannelStrategy
import config

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TradesFactorStrategy:
    """基于trades数据的因子策略"""

    def __init__(
        self,
        factor_name: str = "nobody",
        factor_quantile: float = 1,
        factor_wrap_func: str = "ts_mean",
        direction: str = "both",
        factor_window: int = 60,
        entry_window=20,  # 突破通道周期
        exit_window=10,  # 退出通道周期
        stop_loss_pct=0.03,  # 止损百分比
        take_profit_pct=0.06,  # 止盈百分比
        trailing_stop_pct=0.02,  # 追踪止损百分比
        max_hold_periods=100,  # 最大持仓周期
        use_volatility_filter=False,  # 是否使用波动率过滤
        volatility_window=20,  # 波动率计算窗口
        volatility_threshold=0.02,  # 波动率阈值
        use_ma_filter=False,  # 是否使用均线过滤
        ma_window=50,  # 均线窗口
        output_dir: str = config.outputdir,
        id: str = "trades_factor_strategy",
    ):
        """
        初始化策略参数

        参数:
            factor_name: 使用的因子名称
            factor_quantile: 因子值分位数，超过此值才开仓
            factor_wrap_func: 因子包装函数
            direction: 方向，both, buy, sell
            factor_window: 因子窗口
            entry_window: 突破通道周期
            exit_window: 退出通道周期
            stop_loss_pct: 止损百分比
            take_profit_pct: 止盈百分比
            trailing_stop_pct: 追踪止损百分比
            max_hold_periods: 最大持仓周期
        """
        self.factor_quantile = factor_quantile
        self.factor_wrap_func = factor_wrap_func
        self.factor_window = factor_window
        self.direction = direction
        self.donchian_chainel = DonchianChannelStrategy(
            entry_window=entry_window,
            exit_window=exit_window,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
            trailing_stop_pct=trailing_stop_pct,
            max_hold_periods=max_hold_periods,
            use_volatility_filter=use_volatility_filter,
            volatility_window=volatility_window,
            volatility_threshold=volatility_threshold,
            use_ma_filter=use_ma_filter,
            ma_window=ma_window,
            output_dir=output_dir,
            id=id,
        )
        self.factor_name = factor_name
        self.output_dir = output_dir
        self.id = id

        # 定义因子表达式
        self.factor_expressions = {
            # 买卖不平衡因子
            "order_flow_imbalance": "@amt_imb",
            #
            "count_imbalance": "@cnt_imb",
            # std比较小，mean在中间。总结：波动小
            # 大单集中度因子
            "large_order_concentration": "(@large_amt_rt+@huge_amt_rt)",
            # 量价相关性因子
            "volume_price_correlation": "@pv_corr",
            # autocorr,0.9,mean,0.5。平稳的更好
            # 大单买卖不平衡因子
            "large_order_amount_imbalance": "imbalance(@large_buy_amt+@huge_buy_amt,@large_sell_amt+@huge_sell_amt)",
            "large_order_count_imbalance": "imbalance(@large_buy_cnt+@huge_buy_cnt,@large_sell_cnt+@huge_sell_cnt)",
            # 小单大单不平衡因子
            "size_imbalance": "imbalance(@large_cnt+@huge_cnt,@small_cnt)",
            # 知情交易概率因子
            "informed_trading": "@pin",
            # ts_acorr 0.1,高度负相关，std,0.5，波动适中，mean,0.1 较小
            # 波动率因子
            "volatility": "@ret_rv",
            # autocorr,0.9,
            # 价格相关性因子
            "price_correlation": "@p_acorr",
            # 交易速度因子
            "trade_speed": "@tps",
            "itv_mean": "@itv_mean",
            # 成交量因子
            "volume_mean": "@vol_mean",
            # autocorr,0.9(sharpe3),
            "volume_std": "@vol_std",
            # autocorr,0.5(sharpe3),适中,空头牛逼。
            # "volume_skew": "@vol_skew",
            # "volume_kurt": "@vol_kurt",
            # k线形态
            # "trend_strength": "@trend_strength",
            # "high_low_spread": "hl_spread_pct",  # (high-low)/close
        }

    def calculate_factor_values(
        self,
        symbols: list[str],
        start_month: str,
        end_month: str,
        frequency: str,
        expression: str,
    ) -> pd.DataFrame:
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
            factor_values_df = {}
            input_columns = ft.FactorTree.get_input_names(expression)
            for symbol in symbols:
                df = get_trade_field_by_month(
                    symbol=symbol,
                    start_month=start_month,
                    end_month=end_month,
                    frequency=frequency,
                    columns=input_columns,
                )
                logger.info(f"因子表达式: {expression}")
                logger.info(f"需要的输入列: {input_columns}")

                # 初始化因子树
                stock_count = 1  # 单品种
                init_args = ft.InitArgs(stock_count)
                factor_tree = ft.FactorTree(init_args)
                factor_tree.create_tree(expression)

                # 计算因子值
                factor_values = []
                for timestamp, row in df.iterrows():
                    data = {
                        col: np.array([row[col]], dtype=np.float64)
                        for col in input_columns
                    }
                    factor_value = factor_tree.update(data)
                    factor_values.append(factor_value[0])

                factor_series = pd.Series(factor_values, index=df.index)
                factor_values_df[symbol] = factor_series

            # 标准化因子值
            # factor_series = self._normalize_factor(factor_series)

            logger.info(
                f"因子值计算完成，范围: [{factor_values_df[symbol].min():.4f}, {factor_values_df[symbol].max():.4f}]"
            )
            return pd.DataFrame(factor_values_df)

        except Exception as e:
            logger.error(f"因子计算失败: {e}")
            raise

    def _normalize_factor(
        self, factor_series: pd.Series, window: int = 100
    ) -> pd.Series:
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

    def generate_position_signals(
        self,
        symbols: list[str],
        start_month: str,
        end_month: str,
        frequency: str,
        factor_expression: str,
    ) -> pd.Series:
        """
        生成仓位信号

        参数:
            df: 包含trades字段的数据
            factor_expression: 因子表达式

        返回:
            仓位信号序列
        """
        # 计算因子值
        factor_values_df = self.calculate_factor_values(
            symbols, start_month, end_month, frequency, factor_expression
        )

        # 根据因子值生成仓位信号
        positions = {}
        rolling_window = 24 * 60 * 7

        for symbol in factor_values_df.columns:
            factor_values = factor_values_df[symbol]
            position = pd.Series(0.0, index=factor_values.index, dtype=np.float64)

            # 当因子值超过阈值时，设置仓位大小
            # 使用滚动一周的分位数阈值筛选
            rolling_high = factor_values.rolling(window=rolling_window).quantile(
                self.factor_quantile + 0.1
            )
            rolling_low = factor_values.rolling(window=rolling_window).quantile(
                self.factor_quantile - 0.1
            )
            valid_mask = (factor_values <= rolling_high) & (
                factor_values >= rolling_low
            )

            position[valid_mask] = 1.0
            positions[symbol] = position

        positions = pd.DataFrame(positions)

        logger.info(f"仓位信号生成完成，信号数量: {(positions > 0).sum()}")

        return positions

    def run_combined_strategy(
        self,
        symbols: list[str],
        start_month: str,
        end_month: str,
        frequency: str,
    ) -> Dict:
        """
        运行组合策略

        参数:
            symbol: 交易对
            start_month: 开始月份
            end_month: 结束月份
            frequency: 数据频率

        返回:
            策略结果字典
        """
        logger.info(
            f"开始运行组合策略: all, {start_month}-{end_month}, 因子: {self.factor_name},参数:{self.factor_quantile}"
        )

        # 加载双均线策略数据
        self.donchian_chainel.load_data(symbols, start_month, end_month, frequency)

        # 生成因子仓位信号
        if np.isclose(self.factor_quantile, 1):
            factor_expression = self.factor_name
            positions = pd.DataFrame(
                index=self.donchian_chainel.df_close.index,
                columns=symbols,
                data=np.ones((len(self.donchian_chainel.df_close), len(symbols))),
                dtype=float,
            )
        else:
            factor_expression = self.factor_expressions[self.factor_name]
            factor_expression = (
                f"{self.factor_wrap_func}({factor_expression}, {self.factor_window})"
            )
            positions = self.generate_position_signals(
                symbols, start_month, end_month, frequency, factor_expression
            )
        # 生成双均线信号（结合因子仓位）
        self.donchian_chainel.generate_positions(positions, direction=self.direction)

        trade_statistics = self.donchian_chainel.get_trade_statistics()

        # 计算策略收益
        metrics = self.donchian_chainel.calculate_returns()

        # 6. 整理结果
        result = {
            "symbols": symbols,
            "start_month": start_month,
            "end_month": end_month,
            "frequency": frequency,
            "factor_expression": factor_expression,
            "factor_quantile": self.factor_quantile,
            "metrics": metrics,
            "trade_statistics": trade_statistics,
        }

        logger.info("组合策略运行完成")
        return result


def run_trades_factor_strategy_example():
    """运行trades因子策略示例"""
    params = {
        "factor_name": "itv_mean",
        "direction": "both",
        "factor_quantile": 0.9,
        "factor_wrap_func": "ts_autocorr",
        "factor_window": 120,
        "entry_window": 10080,
        "exit_window": 100000,
        "stop_loss_pct": 0.01,
        "take_profit_pct": 0.1,
        "trailing_stop_pct": 0.03,
        "max_hold_periods": 10000,
        # "use_volatility_filter": False,  # 是否使用波动率过滤
        # "volatility_window": 3,  # 波动率计算窗口
        # "volatility_threshold": 0.01,  # 波动率阈值
        # "use_ma_filter": False,  # 是否使用均线过滤
        # "ma_window": 24,  # 均线窗口
        "output_dir": config.outputdir,
        "id": "trades_factor_strategy",
        # "use_ma_filter": True,
        # "ma_window": 60,
    }
    # 创建策略实例
    strategy = TradesFactorStrategy(
        **params,
    )

    # 运行单个因子策略
    result = strategy.run_combined_strategy(
        symbols=["BTCUSDT"],
        start_month="202405",
        end_month="202507",
        frequency="1m",
    )

    # 打印结果
    if "metrics" in result and result["metrics"]:
        metrics = result["metrics"]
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
