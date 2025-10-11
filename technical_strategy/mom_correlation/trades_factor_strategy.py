import os
import sys
import pandas as pd
import numpy as np
import logging
import factor_tree_py as ft
import matplotlib.pyplot as plt

# 添加模块路径
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from load_data.trades_field_loader import get_trade_field_by_month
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
        mom_window: int = 30,
        return_window: int = 30,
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
        """
        factor_window = return_window
        mom_window = return_window
        self.factor_quantile = factor_quantile
        self.factor_wrap_func = factor_wrap_func
        self.factor_window = factor_window
        self.direction = direction
        self.mom_window = mom_window
        self.return_window = return_window
        self.factor_name = factor_name
        self.output_dir = output_dir
        self.id = id

        # 定义因子表达式
        self.factor_expressions = {
            # "small_order_imbalance": "imbalance(@small_buy_amt,@small_sell_amt)",
            "volatility": "@ret_rv",
            "vol_mean": "(@volume/@count)",
            # "large_order_amount_imbalance": "imbalance(@huge_buy_amt,@huge_sell_amt)",
            # "trend_strength": "abs(@close-@open)/(@high-@low)",
            # "ret_acorr": "@ret_acorr",
            # "dir_swt_rt": "@dir_swt_rt",
            # 已经测试过:
            "large_order_amount_imbalance": "imbalance(@huge_buy_amt,@huge_sell_amt)",
            "price_correlation": "@p_acorr",
            "large_order_concentration": "(@huge_amt/@amount)",
        }

    def load_data(
        self,
        symbols: list[str],
        start_month: str,
        end_month: str,
        frequency: str,
        expression: str,
    ) -> pd.DataFrame:
        """
        加载数据
        参数:
            symbol: 交易对
            start_month: 开始月份
            end_month: 结束月份
            frequency: 数据频率
            expression: 因子表达式

        返回:
            数据框
        """
        try:
            # 解析表达式获取输入列
            factor_values_df = {}
            mom_df = {}
            close_df = {}
            ret_df = {}
            input_columns = ft.FactorTree.get_input_names(expression)
            logger.info(f"因子表达式: {expression}, 需要的输入列: {input_columns}")
            for symbol in symbols:
                df = get_trade_field_by_month(
                    symbol=symbol,
                    start_month=start_month,
                    end_month=end_month,
                    frequency=frequency,
                    columns=(
                        input_columns + ["close"]
                        if "close" not in input_columns
                        else input_columns
                    ),
                )
                df.ffill(inplace=True)

                real_mom_window = int(self.mom_window / int(frequency.replace("m", "")))
                mom_df[symbol] = df["close"] / df["close"].shift(real_mom_window) - 1
                mom_df[symbol].fillna(0, inplace=True)
                real_return_window = int(
                    self.return_window / int(frequency.replace("m", ""))
                )
                ret_df[symbol] = (
                    df["close"].shift(-real_return_window) / df["close"] - 1
                )
                ret_df[symbol].fillna(0, inplace=True)

                close_df[symbol] = df["close"]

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

            logger.info(
                f"因子值计算完成，范围: [{factor_values_df[symbol].min():.4f}, {factor_values_df[symbol].max():.4f}]"
            )
            result = {
                "factor_values": pd.DataFrame(factor_values_df),
                "mom_values": pd.DataFrame(mom_df),
                "ret_values": pd.DataFrame(ret_df),
                "close": pd.DataFrame(close_df),
            }
            return result

        except Exception as e:
            logger.error(f"因子计算失败: {e}")
            raise

    def calculate_metrics(
        self,
        symbols: list[str],
        start_month: str,
        end_month: str,
        frequency: str,
        factor_expression: str,
    ) -> dict:
        """
        生成仓位信号

        参数:
            symbols: 交易对
            start_month: 开始月份
            end_month: 结束月份
            frequency: 数据频率
            factor_expression: 因子表达式

        返回:
            metrics字典
        """
        # 计算因子值
        data = self.load_data(
            symbols, start_month, end_month, frequency, factor_expression
        )
        factor_values_df = data["factor_values"]
        mom_values_df = data["mom_values"]
        ret_values_df = data["ret_values"]
        close_df = data["close"]

        # 根据因子值生成仓位信号
        ic = {}
        rolling_window = int(60 * 24 * 30 / int(frequency.replace("m", "")))

        for symbol in factor_values_df.columns:
            factor_values = factor_values_df[symbol]
            close_values = close_df[symbol]
            # 当因子值超过阈值时，设置仓位大小
            # 使用滚动一周的分位数阈值筛选
            rolling_high = factor_values.rolling(window=rolling_window).quantile(
                min(self.factor_quantile + 0.25, 1)
            )
            rolling_low = factor_values.rolling(window=rolling_window).quantile(
                self.factor_quantile
            )
            valid_mask = (factor_values <= rolling_high) & (
                factor_values >= rolling_low
            )

            # 根据direction进一步筛选
            if self.direction == "buy":
                # 在因子筛选基础上，再筛选mom为正的部分
                direction_mask = valid_mask & (mom_values_df[symbol] > 0)
            elif self.direction == "sell":
                # 在因子筛选基础上，再筛选mom为负的部分
                direction_mask = valid_mask & (mom_values_df[symbol] < 0)
            else:  # self.direction == "both"
                # 保持原有逻辑，不额外筛选
                direction_mask = valid_mask

            # 计算在最终mask下，mom和ret的corr
            mom_corr = mom_values_df[symbol][direction_mask].corr(
                ret_values_df[symbol][direction_mask]
            )
            ic[symbol] = mom_corr

            # 可选：绘制筛选结果图表（取第一个symbol作为示例）
            if config.draw and symbol == symbols[0]:
                self.plot_filtered_data(
                    day="20240604",  # 可以作为参数传入
                    symbol=symbol,
                    factor_values=factor_values,
                    close_values=close_values,
                    valid_mask=direction_mask,  # 使用最终的筛选mask
                    save_path=f"{self.output_dir}/{self.id}_factor_filter_{symbol}_20240604.png",
                )

        original_ic = {}
        for symbol in mom_values_df.columns:
            mom_values = mom_values_df[symbol]
            ret_values = ret_values_df[symbol]

            # 根据direction筛选原始IC计算
            if self.direction == "buy":
                # 只计算mom为正的部分
                direction_mask = mom_values > 0
                mom_corr = mom_values[direction_mask].corr(ret_values[direction_mask])
            elif self.direction == "sell":
                # 只计算mom为负的部分
                direction_mask = mom_values < 0
                mom_corr = mom_values[direction_mask].corr(ret_values[direction_mask])
            else:  # self.direction == "both"
                # 计算全部数据的相关性
                mom_corr = mom_values.corr(ret_values)

            original_ic[symbol] = mom_corr
        return {"ic": ic, "original_ic": original_ic}

    def plot_filtered_data(
        self,
        day: str,
        symbol: str,
        factor_values: pd.Series,
        close_values: pd.Series,
        valid_mask: pd.Series,
        save_path: str | None = None,
    ):
        """
        画出价格走势，并用另一种颜色标注被因子筛选出来的部分

        参数:
            day: 日期字符串，如 "2024-05-20" 或 "20240520"
            symbol: 品种名称
            factor_values: 因子值序列
            close_values: 收盘价序列
            valid_mask: 因子筛选的mask
            save_path: 图片保存路径，若为None则不保存仅展示
        """
        # 解析日期并构造当日区间（保持时区一致）
        day_ts = pd.to_datetime(day)
        tzinfo = close_values.index.tz
        start_ts = pd.Timestamp(day_ts.date(), tz=tzinfo)
        end_ts = start_ts + pd.Timedelta(days=14)

        # 取当日价格和因子数据
        day_mask = (close_values.index >= start_ts) & (close_values.index < end_ts)
        close_day = close_values.loc[day_mask]
        factor_day = factor_values.loc[day_mask]
        valid_day = valid_mask.loc[day_mask]

        if close_day.empty:
            logger.warning("No price data for the specified day.")
            return

        # 绘图
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

        # 上图：价格走势
        ax1.plot(
            close_day.index,
            close_day.values,
            label=f"{symbol} Close Price",
            color="#1f77b4",
            linewidth=1.5,
            alpha=0.7,
        )

        # 标注被因子筛选出来的部分
        filtered_close = close_day.copy()
        filtered_close[~valid_day] = np.nan
        ax1.plot(
            filtered_close.index,
            filtered_close.values,
            label="Factor Filtered Points",
            color="#ff4444",
            linewidth=2.5,
            alpha=0.9,
        )

        # 用散点图突出显示筛选出的点
        filtered_points = close_day[valid_day]
        if not filtered_points.empty:
            ax1.scatter(
                filtered_points.index,
                filtered_points.values,
                color="#ff0000",
                s=20,
                alpha=0.8,
                zorder=5,
                label="Filtered Data Points",
            )

        ax1.set_title(f"Price Chart with Factor Filter - {symbol} - {start_ts.date()}")
        ax1.set_ylabel("Price")
        ax1.legend(loc="best", fontsize=10)
        ax1.grid(True, alpha=0.3)

        # 下图：因子值
        ax2.plot(
            factor_day.index,
            factor_day.values,
            label="Factor Values",
            color="#2ca02c",
            linewidth=1.2,
            alpha=0.8,
        )

        # 标注筛选区间
        filtered_factor = factor_day.copy()
        filtered_factor[~valid_day] = np.nan
        ax2.plot(
            filtered_factor.index,
            filtered_factor.values,
            label="Filtered Factor Values",
            color="#ff4444",
            linewidth=2.5,
            alpha=0.9,
        )

        # 用散点图突出显示筛选出的因子值
        filtered_factor_points = factor_day[valid_day]
        if not filtered_factor_points.empty:
            ax2.scatter(
                filtered_factor_points.index,
                filtered_factor_points.values,
                color="#ff0000",
                s=20,
                alpha=0.8,
                zorder=5,
                label="Filtered Factor Points",
            )

        # 添加因子分位数阈值线（如果有的话）
        rolling_window = int(60 * 24 * 30 / 15)  # 假设15分钟数据
        if len(factor_day) > rolling_window:
            rolling_high = (
                factor_values.rolling(window=rolling_window)
                .quantile(self.factor_quantile + 0.1)
                .loc[day_mask]
            )
            rolling_low = (
                factor_values.rolling(window=rolling_window)
                .quantile(self.factor_quantile - 0.1)
                .loc[day_mask]
            )

            ax2.plot(
                rolling_high.index,
                rolling_high.values,
                label=f"Upper Threshold ({self.factor_quantile + 0.1:.1%})",
                color="#9467bd",
                linewidth=1,
                alpha=0.6,
                linestyle="--",
            )
            ax2.plot(
                rolling_low.index,
                rolling_low.values,
                label=f"Lower Threshold ({self.factor_quantile - 0.1:.1%})",
                color="#9467bd",
                linewidth=1,
                alpha=0.6,
                linestyle="--",
            )

        ax2.set_title(f"Factor Values with Filter Range - {self.factor_name}")
        ax2.set_xlabel("Time")
        ax2.set_ylabel("Factor Value")
        ax2.legend(loc="best", fontsize=10)
        ax2.grid(True, alpha=0.3)

        # 统计信息
        total_points = len(close_day)
        filtered_points_count = valid_day.sum()
        filter_ratio = filtered_points_count / total_points if total_points > 0 else 0

        # 在图上添加统计信息
        stats_text = f"Total Points: {total_points}\nFiltered Points: {filtered_points_count}\nFilter Ratio: {filter_ratio:.2%}"
        ax1.text(
            0.02,
            0.98,
            stats_text,
            transform=ax1.transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
        )

        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=160, bbox_inches="tight")
            logger.info(f"Factor filter chart saved: {save_path}")
            plt.close(fig)
        else:
            plt.show()

    def run_combined_strategy(
        self,
        symbols: list[str],
        start_month: str,
        end_month: str,
        frequency: str,
    ) -> dict:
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

        # 生成因子仓位信号
        if np.isclose(self.factor_quantile, 1):
            raise ValueError("factor_quantile不能为1")

        factor_expression = self.factor_expressions[self.factor_name]
        real_window = int(self.factor_window / int(frequency.replace("m", "")))
        factor_expression = (
            f"{self.factor_wrap_func}({factor_expression}, {real_window})"
        )
        metrics = self.calculate_metrics(
            symbols, start_month, end_month, frequency, factor_expression
        )

        # 6. 整理结果
        result = {
            "symbols": symbols,
            "start_month": start_month,
            "end_month": end_month,
            "frequency": frequency,
            "factor_expression": factor_expression,
            "factor_quantile": self.factor_quantile,
            "metrics": metrics,
        }

        return result


def run_trades_factor_strategy_example():
    """运行trades因子策略示例"""
    params = {
        "factor_name": "size_imbalance",
        "direction": "both",
        "factor_quantile": 0.95,
        "factor_wrap_func": "ts_mean",
        "factor_window": 60,
        "mom_window": 60,
        "return_window": 60,
        "output_dir": config.outputdir,
        "id": "trades_factor_strategy",
    }
    # 创建策略实例
    strategy = TradesFactorStrategy(
        **params,
    )

    # 运行单个因子策略
    result = strategy.run_combined_strategy(
        symbols=config.symbols,
        start_month="202405",
        end_month="202504",
        frequency="30m",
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
