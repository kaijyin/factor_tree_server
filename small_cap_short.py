#!/usr/bin/env python3
"""
Small Cap Short Strategy - 做空所有代币长期持有策略
策略逻辑：做空所有代币，每个代币权重为1，长期持有
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from util.evaluate import PortfolioMetrics

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.helper import get_month_range, create_complete_time_index, serialize_for_json

# 设置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class SmallCapShortStrategy:
    """做空所有代币的长期持有策略"""

    def __init__(
        self, start_month: str, end_month: str, symbols: list, frequency: str = "1m"
    ):
        """
        初始化策略

        Args:
            start_month: 开始月份 (YYYYMM)
            end_month: 结束月份 (YYYYMM)
            symbols: 代币列表
            frequency: 数据频率
        """
        self.start_month = start_month
        self.end_month = end_month
        self.symbols = symbols
        self.frequency = frequency
        self.monthly_data = {}  # 存储月度数据

        # 数据目录
        self.data_dir = os.path.join(
            config.datadir, config.market_type, "trades", "field", frequency
        )

        # 结果存储
        self.results = {}
        self.portfolio_returns = None
        self.cumulative_returns = None
        self.daily_returns = {}  # 每日收益率数据
        self.market_cap_groups = {}  # 按市值分组的收益率
        self.btc_data = {}  # BTC数据用于对冲
        self.hedged_returns = {}  # 对冲后的收益率

        # 加载市值数据
        self.symbol_info = self.load_symbol_info()

    def load_monthly_data(self):
        """加载所有月份的价格数据"""
        logger.info("开始加载月度数据...")

        # 获取月份范围
        months = get_month_range(self.start_month, self.end_month)

        for month in months:
            logger.info(f"加载 {month} 月份数据...")
            month_data = {}

            for symbol in self.symbols:
                try:
                    # 构建文件路径
                    file_path = os.path.join(self.data_dir, month, f"{symbol}.parquet")

                    if os.path.exists(file_path):
                        df = pd.read_parquet(file_path)
                        if not df.empty:
                            # 确保有close价格数据
                            if "close" in df.columns:
                                # 确保索引是datetime类型
                                if not isinstance(df.index, pd.DatetimeIndex):
                                    df.index = pd.to_datetime(df.index)
                                month_data[symbol] = df
                            else:
                                logger.warning(f"{symbol} 在 {month} 没有close价格数据")
                    else:
                        logger.warning(f"文件不存在: {file_path}")

                except Exception as e:
                    logger.error(f"加载 {symbol} 在 {month} 的数据失败: {e}")
                    continue

            # 加载BTC数据用于对冲
            try:
                btc_file_path = os.path.join(self.data_dir, month, "BTCUSDT.parquet")
                if os.path.exists(btc_file_path):
                    btc_df = pd.read_parquet(btc_file_path)
                    if not btc_df.empty and "close" in btc_df.columns:
                        if not isinstance(btc_df.index, pd.DatetimeIndex):
                            btc_df.index = pd.to_datetime(btc_df.index)
                        self.btc_data[month] = btc_df
                        logger.info(f"{month} 月份加载了 BTC 数据")
                    else:
                        logger.warning(f"BTC 在 {month} 没有有效数据")
                else:
                    logger.warning(f"BTC 文件不存在: {btc_file_path}")
            except Exception as e:
                logger.error(f"加载 BTC 在 {month} 的数据失败: {e}")

            if month_data:
                self.monthly_data[month] = month_data
                logger.info(f"{month} 月份加载了 {len(month_data)} 个代币的数据")
            else:
                logger.warning(f"{month} 月份没有加载到任何数据")

    def load_symbol_info(self) -> pd.DataFrame:
        """加载代币信息，包括市值数据"""
        try:
            # 读取symbols.csv文件
            symbols_file = os.path.join(os.path.dirname(__file__), "symbols.csv")
            if os.path.exists(symbols_file):
                df = pd.read_csv(symbols_file)
                logger.info(f"加载代币信息: {len(df)} 个代币")
                return df
            else:
                logger.warning("未找到symbols.csv文件")
                return pd.DataFrame()
        except Exception as e:
            logger.error(f"加载代币信息失败: {e}")
            return pd.DataFrame()

    def get_market_cap_group(
        self, symbol: str, symbol_rank: int, total_symbols: int
    ) -> str:
        """根据代币排名获取市值分组（固定10组，每组数量平均）"""
        if total_symbols == 0:
            return "Group_1"

        # 计算每个组的代币数量
        symbols_per_group = total_symbols // 10
        remainder = total_symbols % 10

        # 计算当前代币应该属于哪个组
        group_index = symbol_rank // symbols_per_group
        if symbol_rank >= symbols_per_group * 10:  # 处理余数
            group_index = 9

        return f"Group_{group_index + 1}"

    def load_symbol_data(self, symbol: str) -> tuple:
        """
        加载单个代币的数据，只返回第一个月的最开始价格和最后一个月的最后价格

        Args:
            symbol: 代币名称

        Returns:
            tuple: (start_price, end_price, start_time, end_time)
        """
        months = get_month_range(self.start_month, self.end_month)

        start_price = None
        end_price = None
        start_time = None
        end_time = None

        # 获取第一个月的最开始价格
        first_month = months[0]
        first_file = os.path.join(self.data_dir, first_month, f"{symbol}.parquet")

        if os.path.exists(first_file):
            try:
                df = pd.read_parquet(first_file, columns=["close"])
                if "close" in df.columns and not df.empty:
                    start_price = df["close"].iloc[0]
                    start_time = df.index[0]
                    logger.debug(f"加载 {symbol} {first_month} 开始价格: {start_price}")
            except Exception as e:
                logger.warning(f"加载 {symbol} {first_month} 开始价格失败: {e}")

        # 获取最后一个月的最后价格
        last_month = months[-1]
        last_file = os.path.join(self.data_dir, last_month, f"{symbol}.parquet")

        if os.path.exists(last_file):
            try:
                df = pd.read_parquet(last_file, columns=["close"])
                if "close" in df.columns and not df.empty:
                    end_price = df["close"].iloc[-1]
                    end_time = df.index[-1]
                    logger.debug(f"加载 {symbol} {last_month} 结束价格: {end_price}")
            except Exception as e:
                logger.warning(f"加载 {symbol} {last_month} 结束价格失败: {e}")

        if start_price is None or end_price is None:
            logger.warning(f"跳过 {symbol}: 缺少开始或结束价格")
            return None, None, None, None

        return start_price, end_price, start_time, end_time

    def calculate_period_return(self, start_price: float, end_price: float) -> float:
        """
        计算期间收益率

        Args:
            start_price: 开始价格
            end_price: 结束价格

        Returns:
            float: 期间收益率
        """
        if start_price is None or end_price is None or start_price == 0:
            return None

        return (end_price - start_price) / start_price

    def run_strategy(self):
        """运行策略"""
        logger.info(f"开始运行做空策略: {self.start_month} - {self.end_month}")
        logger.info(f"代币数量: {len(self.symbols)}")

        # 首先收集所有有效的代币数据
        valid_symbols = []
        symbol_data = {}

        logger.info("第一步：收集所有代币的价格数据...")
        for i, symbol in enumerate(self.symbols):
            logger.info(f"处理代币 {i+1}/{len(self.symbols)}: {symbol}")

            # 加载数据
            start_price, end_price, start_time, end_time = self.load_symbol_data(symbol)

            if start_price is None or end_price is None:
                logger.warning(f"跳过 {symbol}: 缺少价格数据")
                continue

            # 计算期间收益率
            period_return = self.calculate_period_return(start_price, end_price)

            if period_return is None:
                logger.warning(f"跳过 {symbol}: 无法计算收益率")
                continue

            # 存储数据
            symbol_data[symbol] = {
                "start_price": start_price,
                "end_price": end_price,
                "start_time": start_time,
                "end_time": end_time,
                "period_return": period_return,
            }
            valid_symbols.append(symbol)

        logger.info(f"有效代币数: {len(valid_symbols)}")

        # 按收益率排序，用于分组
        valid_symbols.sort(key=lambda x: symbol_data[x]["period_return"], reverse=True)

        # 第二步：按固定10组分配代币
        logger.info("第二步：按收益率排序并分组...")
        market_cap_groups = {}

        for i, symbol in enumerate(valid_symbols):
            # 获取市值分组（基于收益率排名）
            market_cap_group = self.get_market_cap_group(symbol, i, len(valid_symbols))

            # 添加分组信息到数据中
            symbol_data[symbol]["market_cap_group"] = market_cap_group

            # 按市值分组统计
            if market_cap_group not in market_cap_groups:
                market_cap_groups[market_cap_group] = []
            market_cap_groups[market_cap_group].append(
                symbol_data[symbol]["period_return"]
            )

            logger.info(
                f"{symbol} 统计: 开始价格={symbol_data[symbol]['start_price']:.4f}, "
                f"结束价格={symbol_data[symbol]['end_price']:.4f}, "
                f"期间收益率={symbol_data[symbol]['period_return']:.4f}, "
                f"市值分组={market_cap_group}"
            )

        # 存储结果
        self.results = symbol_data

        # 计算整体市场平均收益率
        all_returns = [data["period_return"] for data in symbol_data.values()]
        market_average_return = np.mean(all_returns) if all_returns else 0

        logger.info(f"策略完成! 有效代币数: {len(symbol_data)}")
        logger.info(f"整体市场平均收益率: {market_average_return:.4f}")

        # 按市值分组统计
        self.market_cap_groups = market_cap_groups
        self.market_average_return = market_average_return

    def calculate_max_drawdown(self, returns: pd.Series) -> float:
        """计算最大回撤"""
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()

    def calculate_annual_return(self, returns: pd.Series) -> float:
        """计算年化收益率"""
        if len(returns) == 0:
            return 0
        total_return = (1 + returns).prod() - 1
        years = len(returns) / (252 * 24 * 60)  # 假设1分钟数据
        return (1 + total_return) ** (1 / years) - 1 if years > 0 else 0

    def generate_report(self):
        """生成策略报告"""
        if not self.results:
            logger.error("没有结果数据，请先运行策略")
            return

        # 创建输出目录
        output_dir = os.path.join(
            "output", "small_cap_short", datetime.now().strftime("%Y%m%d%H%M%S")
        )
        os.makedirs(output_dir, exist_ok=True)

        # 1. 生成代币统计报告
        self.generate_symbol_report(output_dir)

        # 2. 生成组合表现图表
        self.generate_portfolio_charts(output_dir)

        # 3. 生成策略总结
        self.generate_strategy_summary(output_dir)

        logger.info(f"报告已生成到: {output_dir}")

    def generate_symbol_report(self, output_dir: str):
        """生成代币统计报告"""
        stats_data = []

        for symbol, stats in self.results.items():
            stats_data.append(
                {
                    "Symbol": symbol,
                    "Start_Price": stats["start_price"],
                    "End_Price": stats["end_price"],
                    "Period_Return": stats["period_return"],
                    "Market_Cap_Group": stats["market_cap_group"],
                    "Start_Time": stats["start_time"],
                    "End_Time": stats["end_time"],
                }
            )

        stats_df = pd.DataFrame(stats_data)
        stats_df = stats_df.sort_values("Period_Return", ascending=False)

        # 保存CSV
        stats_df.to_csv(os.path.join(output_dir, "symbol_statistics.csv"), index=False)

        # 打印统计摘要
        logger.info("\n=== 代币统计摘要 ===")
        logger.info(f"总代币数: {len(stats_df)}")
        logger.info(f"平均期间收益率: {stats_df['Period_Return'].mean():.4f}")
        logger.info(f"收益率中位数: {stats_df['Period_Return'].median():.4f}")
        logger.info(f"收益率标准差: {stats_df['Period_Return'].std():.4f}")

        # 按市值分组统计
        logger.info("\n=== 按市值分组统计 ===")
        for group, returns in self.market_cap_groups.items():
            if returns:
                avg_return = np.mean(returns)
                count = len(returns)
                logger.info(f"{group}: 平均收益率={avg_return:.4f}, 代币数量={count}")

        # 显示前10名和后10名
        logger.info("\n=== 表现最好的10个代币 ===")
        for _, row in stats_df.head(10).iterrows():
            logger.info(
                f"{row['Symbol']}: 期间收益率={row['Period_Return']:.4f}, "
                f"市值分组={row['Market_Cap_Group']}"
            )

        logger.info("\n=== 表现最差的10个代币 ===")
        for _, row in stats_df.tail(10).iterrows():
            logger.info(
                f"{row['Symbol']}: 期间收益率={row['Period_Return']:.4f}, "
                f"市值分组={row['Market_Cap_Group']}"
            )

    def generate_portfolio_charts(self, output_dir: str):
        """生成组合表现图表"""
        if not self.results:
            logger.warning("没有结果数据，跳过图表生成")
            return

        # 创建图表
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle("Token Return Analysis", fontsize=16, fontweight="bold")

        # 1. 整体收益率分布直方图
        all_returns = [stats["period_return"] for stats in self.results.values()]
        axes[0, 0].hist(all_returns, bins=50, alpha=0.7, edgecolor="black")
        axes[0, 0].set_title("Overall Return Distribution")
        axes[0, 0].set_xlabel("Period Return")
        axes[0, 0].set_ylabel("Frequency")
        axes[0, 0].axvline(
            self.market_average_return,
            color="red",
            linestyle="--",
            label=f"Average Return: {self.market_average_return:.4f}",
        )
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # 2. 按市值分组的平均收益率柱状图
        group_names = []
        group_returns = []
        group_counts = []

        for group, returns in self.market_cap_groups.items():
            if returns:
                group_names.append(group)
                group_returns.append(np.mean(returns))
                group_counts.append(len(returns))

        bars = axes[0, 1].bar(group_names, group_returns, alpha=0.7)
        axes[0, 1].set_title("Average Return by Group")
        axes[0, 1].set_ylabel("Average Return")
        axes[0, 1].tick_params(axis="x", rotation=45)
        axes[0, 1].grid(True, alpha=0.3)

        # 在柱状图上添加数值标签
        for bar, count in zip(bars, group_counts):
            height = bar.get_height()
            axes[0, 1].text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{height:.3f}\n(n={count})",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        # 3. 收益率箱线图（按市值分组）
        group_data = []
        group_labels = []
        for group, returns in self.market_cap_groups.items():
            if returns:
                group_data.append(returns)
                group_labels.append(group)

        if group_data:
            axes[1, 0].boxplot(group_data, tick_labels=group_labels)
            axes[1, 0].set_title("Return Distribution by Group")
            axes[1, 0].set_ylabel("Period Return")
            axes[1, 0].tick_params(axis="x", rotation=45)
            axes[1, 0].grid(True, alpha=0.3)

        # 4. 收益率散点图（按市值分组）
        colors = ["red", "blue", "green", "orange", "purple"]
        color_map = {}
        for i, group in enumerate(group_labels):
            color_map[group] = colors[i % len(colors)]

        for symbol, stats in self.results.items():
            group = stats["market_cap_group"]
            if group in color_map:
                axes[1, 1].scatter(
                    group,
                    stats["period_return"],
                    color=color_map[group],
                    alpha=0.6,
                    s=30,
                )

        axes[1, 1].set_title("Token Return Distribution by Group")
        axes[1, 1].set_ylabel("Period Return")
        axes[1, 1].tick_params(axis="x", rotation=45)
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "market_analysis.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    def calculate_equal_weight_short_returns(self):
        """计算等权做空整个市场的每日收益"""
        logger.info("开始计算等权做空每日收益...")

        daily_portfolio_returns = {}

        # 合并所有月份的数据，按日期分组
        all_data = {}
        for month, month_data in self.monthly_data.items():
            for symbol, df in month_data.items():
                if symbol not in all_data:
                    all_data[symbol] = []
                all_data[symbol].append(df)

        # 合并每个代币的数据
        combined_data = {}
        for symbol, dfs in all_data.items():
            if dfs:
                combined_df = pd.concat(dfs).sort_index()
                # 去重，保留最后一个值
                combined_df = combined_df[~combined_df.index.duplicated(keep="last")]
                combined_data[symbol] = combined_df

        # 获取所有日期
        all_dates = set()
        for symbol, df in combined_data.items():
            if not df.empty:
                # 按日分组
                daily_dates = df.index.normalize().unique()
                all_dates.update(daily_dates)

        all_dates = sorted(all_dates)
        logger.info(f"总共有 {len(all_dates)} 个交易日")

        # 计算每日收益
        for i, date in enumerate(all_dates):
            if i == 0:  # 第一天没有前一天的数据，跳过
                continue

            prev_date = all_dates[i - 1]

            # 获取当日和前一日的价格
            daily_returns = {}

            for symbol, df in combined_data.items():
                try:
                    if df.empty or "close" not in df.columns:
                        continue

                    # 获取前一日和当日的收盘价
                    prev_day_data = df[df.index.normalize() == prev_date]
                    curr_day_data = df[df.index.normalize() == date]

                    if not prev_day_data.empty and not curr_day_data.empty:
                        # 取每日最后一个价格作为收盘价
                        prev_price = prev_day_data["close"].iloc[-1]
                        curr_price = curr_day_data["close"].iloc[-1]

                        if prev_price > 0:
                            # 做空收益 = -(curr_price/prev_price - 1) = prev_price/curr_price - 1
                            short_return = prev_price / curr_price - 1
                            daily_returns[symbol] = short_return

                except Exception as e:
                    logger.error(f"计算 {symbol} 在 {date.date()} 的收益率失败: {e}")
                    continue

            if daily_returns:
                # 等权平均
                portfolio_return = np.mean(list(daily_returns.values()))
                daily_portfolio_returns[date.date()] = {
                    "portfolio_return": portfolio_return,
                    "symbol_count": len(daily_returns),
                    "symbol_returns": daily_returns,
                }

                if len(daily_portfolio_returns) % 30 == 0:  # 每30天输出一次进度
                    logger.info(f"已计算 {len(daily_portfolio_returns)} 天的收益")
            else:
                logger.warning(f"{date.date()} 没有有效的收益率数据")

        self.daily_returns = daily_portfolio_returns
        logger.info(f"完成每日收益计算，总共 {len(daily_portfolio_returns)} 天")
        return daily_portfolio_returns

    def calculate_btc_hedged_returns(self, hedge_ratio: float = 1.0):
        """计算BTC对冲后的收益"""
        if not self.daily_returns:
            logger.warning("请先计算每日收益")
            return {}

        logger.info(f"开始计算BTC对冲收益，对冲比例: {hedge_ratio}")

        # 合并所有BTC数据
        btc_combined_data = []
        for month, btc_df in self.btc_data.items():
            if not btc_df.empty:
                btc_combined_data.append(btc_df)

        if not btc_combined_data:
            logger.error("没有BTC数据，无法进行对冲")
            return {}

        btc_combined = pd.concat(btc_combined_data).sort_index()
        btc_combined = btc_combined[~btc_combined.index.duplicated(keep="last")]

        # 获取BTC的每日收益率
        btc_dates = btc_combined.index.normalize().unique()
        btc_daily_returns = {}

        for i, date in enumerate(sorted(btc_dates)):
            if i == 0:
                continue

            prev_date = sorted(btc_dates)[i - 1]

            try:
                prev_day_data = btc_combined[
                    btc_combined.index.normalize() == prev_date
                ]
                curr_day_data = btc_combined[btc_combined.index.normalize() == date]

                if not prev_day_data.empty and not curr_day_data.empty:
                    prev_price = prev_day_data["close"].iloc[-1]
                    curr_price = curr_day_data["close"].iloc[-1]

                    if prev_price > 0:
                        # BTC做多收益 = curr_price/prev_price - 1
                        btc_return = curr_price / prev_price - 1
                        btc_daily_returns[date.date()] = btc_return

            except Exception as e:
                logger.error(f"计算BTC在 {date.date()} 的收益率失败: {e}")
                continue

        logger.info(f"计算了 {len(btc_daily_returns)} 天的BTC收益率")

        # 计算对冲后的收益
        hedged_portfolio_returns = {}

        for date, portfolio_data in self.daily_returns.items():
            if date in btc_daily_returns:
                short_return = portfolio_data["portfolio_return"]
                btc_return = btc_daily_returns[date]

                # 对冲收益 = 做空收益 + hedge_ratio * BTC做多收益
                hedged_return = (
                    1 - hedge_ratio
                ) * short_return + hedge_ratio * btc_return

                hedged_portfolio_returns[date] = {
                    "hedged_return": hedged_return,
                    "short_return": short_return,
                    "btc_return": btc_return,
                    "hedge_ratio": hedge_ratio,
                    "symbol_count": portfolio_data["symbol_count"],
                }

        self.hedged_returns = hedged_portfolio_returns
        logger.info(f"完成BTC对冲收益计算，总共 {len(hedged_portfolio_returns)} 天")
        return hedged_portfolio_returns

    def plot_daily_short_returns(self, output_dir: str):
        """绘制每日等权做空收益曲线"""
        if not self.daily_returns:
            logger.warning(
                "没有每日收益数据，请先运行 calculate_equal_weight_short_returns()"
            )
            return

        # 准备数据
        dates = sorted(self.daily_returns.keys())
        returns = [self.daily_returns[date]["portfolio_return"] for date in dates]
        cumulative_returns = np.cumprod([1 + r for r in returns])

        # 创建图表
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(
            "Equal Weight Short Strategy Analysis (Daily)",
            fontsize=16,
            fontweight="bold",
        )

        # 1. 每日收益率时间序列
        axes[0, 0].plot(range(len(dates)), returns, alpha=0.7, color="red", linewidth=1)
        axes[0, 0].set_title("Daily Equal Weight Short Returns")
        axes[0, 0].set_ylabel("Return")
        axes[0, 0].set_xlabel("Days")
        # 设置x轴标签，每隔一定天数显示一个日期
        step = max(1, len(dates) // 10)
        axes[0, 0].set_xticks(range(0, len(dates), step))
        axes[0, 0].set_xticklabels(
            [dates[i].strftime("%Y-%m-%d") for i in range(0, len(dates), step)],
            rotation=45,
        )
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].axhline(y=0, color="black", linestyle="-", alpha=0.5)

        # 2. 累积收益曲线
        axes[0, 1].plot(
            range(len(dates)),
            cumulative_returns,
            linewidth=2,
            color="red",
            alpha=0.8,
        )
        axes[0, 1].set_title("Cumulative Returns")
        axes[0, 1].set_ylabel("Cumulative Return Multiple")
        axes[0, 1].set_xlabel("Days")
        axes[0, 1].set_xticks(range(0, len(dates), step))
        axes[0, 1].set_xticklabels(
            [dates[i].strftime("%Y-%m-%d") for i in range(0, len(dates), step)],
            rotation=45,
        )
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].axhline(y=1, color="black", linestyle="-", alpha=0.5)

        # 3. 收益率分布
        axes[1, 0].hist(returns, bins=50, alpha=0.7, color="red", edgecolor="black")
        axes[1, 0].set_title("Daily Returns Distribution")
        axes[1, 0].set_xlabel("Return")
        axes[1, 0].set_ylabel("Frequency")
        axes[1, 0].axvline(
            x=np.mean(returns),
            color="blue",
            linestyle="--",
            label=f"Mean: {np.mean(returns):.6f}",
        )
        axes[1, 0].axvline(
            x=np.median(returns),
            color="green",
            linestyle="--",
            label=f"Median: {np.median(returns):.6f}",
        )
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 4. 每日代币数量
        symbol_counts = [self.daily_returns[date]["symbol_count"] for date in dates]
        axes[1, 1].plot(
            range(len(dates)),
            symbol_counts,
            linewidth=1,
            color="blue",
            alpha=0.7,
        )
        axes[1, 1].set_title("Daily Token Count")
        axes[1, 1].set_ylabel("Number of Tokens")
        axes[1, 1].set_xlabel("Days")
        axes[1, 1].set_xticks(range(0, len(dates), step))
        axes[1, 1].set_xticklabels(
            [dates[i].strftime("%Y-%m-%d") for i in range(0, len(dates), step)],
            rotation=45,
        )
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "daily_short_strategy.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        # 输出统计信息
        total_return = cumulative_returns[-1] - 1
        avg_daily_return = np.mean(returns)
        daily_volatility = np.std(returns)

        # 年化指标 (假设252个交易日)
        annualized_return = (1 + avg_daily_return) ** 252 - 1
        annualized_volatility = daily_volatility * np.sqrt(252)
        sharpe_ratio = (
            annualized_return / annualized_volatility
            if annualized_volatility > 0
            else 0
        )

        logger.info(f"Equal Weight Short Strategy Statistics (Daily):")
        logger.info(f"Total Return: {total_return:.4f} ({total_return*100:.2f}%)")
        logger.info(
            f"Average Daily Return: {avg_daily_return:.6f} ({avg_daily_return*100:.4f}%)"
        )
        logger.info(
            f"Daily Volatility: {daily_volatility:.6f} ({daily_volatility*100:.4f}%)"
        )
        logger.info(
            f"Annualized Return: {annualized_return:.4f} ({annualized_return*100:.2f}%)"
        )
        logger.info(
            f"Annualized Volatility: {annualized_volatility:.4f} ({annualized_volatility*100:.2f}%)"
        )
        logger.info(f"Sharpe Ratio (Annualized): {sharpe_ratio:.4f}")
        logger.info(f"Max Daily Return: {max(returns):.6f} ({max(returns)*100:.4f}%)")
        logger.info(f"Min Daily Return: {min(returns):.6f} ({min(returns)*100:.4f}%)")
        logger.info(f"Total Trading Days: {len(dates)}")

    def plot_hedged_comparison(self, output_dir: str):
        """绘制对冲前后的收益对比"""
        if not self.daily_returns or not self.hedged_returns:
            logger.warning("需要先计算每日收益和对冲收益")
            return

        # 准备数据
        dates = sorted(self.hedged_returns.keys())
        short_returns = [self.hedged_returns[date]["short_return"] for date in dates]
        btc_returns = [self.hedged_returns[date]["btc_return"] for date in dates]
        hedged_returns = [self.hedged_returns[date]["hedged_return"] for date in dates]

        # 计算累积收益
        short_cumulative = np.cumprod([1 + r for r in short_returns])
        btc_cumulative = np.cumprod([1 + r for r in btc_returns])
        hedged_cumulative = np.cumprod([1 + r for r in hedged_returns])

        # 创建图表
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(
            "BTC Hedged vs Unhedged Short Strategy Comparison",
            fontsize=16,
            fontweight="bold",
        )

        # 1. 累积收益对比
        axes[0, 0].plot(
            range(len(dates)),
            short_cumulative,
            linewidth=2,
            color="red",
            label="Short Only",
            alpha=0.8,
        )
        axes[0, 0].plot(
            range(len(dates)),
            btc_cumulative,
            linewidth=2,
            color="orange",
            label="BTC Long",
            alpha=0.8,
        )
        axes[0, 0].plot(
            range(len(dates)),
            hedged_cumulative,
            linewidth=2,
            color="blue",
            label="Hedged Strategy",
            alpha=0.8,
        )
        axes[0, 0].set_title("Cumulative Returns Comparison")
        axes[0, 0].set_ylabel("Cumulative Return Multiple")
        axes[0, 0].set_xlabel("Days")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].axhline(y=1, color="black", linestyle="-", alpha=0.5)

        # 设置x轴标签
        step = max(1, len(dates) // 10)
        axes[0, 0].set_xticks(range(0, len(dates), step))
        axes[0, 0].set_xticklabels(
            [dates[i].strftime("%Y-%m-%d") for i in range(0, len(dates), step)],
            rotation=45,
        )

        # 2. 每日收益率对比
        axes[0, 1].plot(
            range(len(dates)),
            short_returns,
            alpha=0.6,
            color="red",
            linewidth=1,
            label="Short Only",
        )
        axes[0, 1].plot(
            range(len(dates)),
            hedged_returns,
            alpha=0.6,
            color="blue",
            linewidth=1,
            label="Hedged Strategy",
        )
        axes[0, 1].set_title("Daily Returns Comparison")
        axes[0, 1].set_ylabel("Daily Return")
        axes[0, 1].set_xlabel("Days")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].axhline(y=0, color="black", linestyle="-", alpha=0.5)
        axes[0, 1].set_xticks(range(0, len(dates), step))
        axes[0, 1].set_xticklabels(
            [dates[i].strftime("%Y-%m-%d") for i in range(0, len(dates), step)],
            rotation=45,
        )

        # 3. 收益率分布对比
        axes[1, 0].hist(
            short_returns,
            bins=50,
            alpha=0.5,
            color="red",
            label="Short Only",
            density=True,
        )
        axes[1, 0].hist(
            hedged_returns,
            bins=50,
            alpha=0.5,
            color="blue",
            label="Hedged Strategy",
            density=True,
        )
        axes[1, 0].set_title("Returns Distribution Comparison")
        axes[1, 0].set_xlabel("Return")
        axes[1, 0].set_ylabel("Density")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 4. 滚动波动率对比 (30天窗口)
        window = 30
        if len(short_returns) > window:
            short_rolling_vol = pd.Series(short_returns).rolling(window).std()
            hedged_rolling_vol = pd.Series(hedged_returns).rolling(window).std()

            axes[1, 1].plot(
                range(len(dates)),
                short_rolling_vol,
                color="red",
                label="Short Only",
                alpha=0.8,
            )
            axes[1, 1].plot(
                range(len(dates)),
                hedged_rolling_vol,
                color="blue",
                label="Hedged Strategy",
                alpha=0.8,
            )
            axes[1, 1].set_title(f"Rolling Volatility ({window}-day)")
            axes[1, 1].set_ylabel("Volatility")
            axes[1, 1].set_xlabel("Days")
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
            axes[1, 1].set_xticks(range(0, len(dates), step))
            axes[1, 1].set_xticklabels(
                [dates[i].strftime("%Y-%m-%d") for i in range(0, len(dates), step)],
                rotation=45,
            )

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "btc_hedged_comparison.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        # 输出对比统计
        self._print_comparison_stats(short_returns, hedged_returns, btc_returns)

    def _print_comparison_stats(self, short_returns, hedged_returns, btc_returns):
        """输出对比统计信息"""
        from util.evaluate import PortfolioMetrics
        import pandas as pd

        # 计算统计指标
        def calc_stats(returns, name, dates=None):
            total_return = np.prod([1 + r for r in returns]) - 1
            avg_return = np.mean(returns)
            volatility = np.std(returns)
            annualized_return = (1 + avg_return) ** 252 - 1  # 使用252个交易日
            annualized_vol = volatility * np.sqrt(252)
            sharpe = annualized_return / annualized_vol if annualized_vol > 0 else 0
            max_return = max(returns)
            min_return = min(returns)

            # 尝试使用PortfolioMetrics计算更详细的指标
            try:
                if dates is not None and len(dates) == len(returns):
                    # 创建带时间索引的DataFrame
                    returns_df = pd.DataFrame(
                        returns, index=pd.to_datetime(dates), columns=["returns"]
                    )
                    sig_df = pd.DataFrame(
                        returns, index=pd.to_datetime(dates), columns=["returns"]
                    )
                    port = PortfolioMetrics(pnl=returns_df, sig=sig_df)
                    port.calculate_all_metrics()
                    logger.info(f"\n{name} Statistics (PortfolioMetrics):")
                    logger.info(str(serialize_for_json(port.metrics)))

                else:
                    raise ValueError("No dates provided for PortfolioMetrics")

            except Exception as e:
                logger.warning(f"PortfolioMetrics计算失败，使用简单统计: {e}")

            # 回退到简单计算
            logger.info(f"\n{name} Statistics (Simple):")
            logger.info(f"  Total Return: {total_return:.4f} ({total_return*100:.2f}%)")
            logger.info(
                f"  Annualized Return: {annualized_return:.4f} ({annualized_return*100:.2f}%)"
            )
            logger.info(
                f"  Annualized Volatility: {annualized_vol:.4f} ({annualized_vol*100:.2f}%)"
            )
            logger.info(f"  Sharpe Ratio: {sharpe:.4f}")
            logger.info(f"  Max Daily Return: {max_return:.6f} ({max_return*100:.4f}%)")
            logger.info(f"  Min Daily Return: {min_return:.6f} ({min_return*100:.4f}%)")

            return {
                "total_return": total_return,
                "annualized_return": annualized_return,
                "annualized_vol": annualized_vol,
                "sharpe": sharpe,
            }

        # 获取日期列表
        dates = sorted(self.daily_returns.keys())

        short_stats = calc_stats(short_returns, "Short Only Strategy", dates)
        hedged_stats = calc_stats(hedged_returns, "BTC Hedged Strategy", dates)
        btc_stats = calc_stats(btc_returns, "BTC Long Strategy", dates)

        # 计算改进指标
        logger.info(f"\nHedging Improvement:")
        vol_reduction = (
            short_stats["annualized_vol"] - hedged_stats["annualized_vol"]
        ) / short_stats["annualized_vol"]
        sharpe_improvement = hedged_stats["sharpe"] - short_stats["sharpe"]

        logger.info(f"  Volatility Reduction: {vol_reduction:.2%}")
        logger.info(f"  Sharpe Ratio Improvement: {sharpe_improvement:.4f}")
        logger.info(
            f"  Return Difference: {(hedged_stats['annualized_return'] - short_stats['annualized_return']):.4f}"
        )

    def generate_strategy_summary(self, output_dir: str):
        """生成策略总结"""
        if not self.results:
            logger.warning("没有结果数据，跳过总结生成")
            return

        # 计算整体市场指标
        all_returns = [stats["period_return"] for stats in self.results.values()]
        market_avg_return = np.mean(all_returns)
        market_std_return = np.std(all_returns)
        market_median_return = np.median(all_returns)

        # 按市值分组统计
        group_stats = {}
        for group, returns in self.market_cap_groups.items():
            if returns:
                group_stats[group] = {
                    "count": len(returns),
                    "avg_return": np.mean(returns),
                    "std_return": np.std(returns),
                    "median_return": np.median(returns),
                }

        # 生成总结报告
        summary = f"""
=== 代币收益率分析报告 ===

分析参数:
- 开始时间: {self.start_month}
- 结束时间: {self.end_month}
- 代币数量: {len(self.symbols)}
- 有效代币数: {len(self.results)}

整体市场表现:
- 平均收益率: {market_avg_return:.4f} ({market_avg_return*100:.2f}%)
- 收益率中位数: {market_median_return:.4f} ({market_median_return*100:.2f}%)
- 收益率标准差: {market_std_return:.4f} ({market_std_return*100:.2f}%)

按市值分组统计:
"""

        for group, stats in group_stats.items():
            summary += f"""
{group}:
- 代币数量: {stats['count']}
- 平均收益率: {stats['avg_return']:.4f} ({stats['avg_return']*100:.2f}%)
- 收益率中位数: {stats['median_return']:.4f} ({stats['median_return']*100:.2f}%)
- 收益率标准差: {stats['std_return']:.4f} ({stats['std_return']*100:.2f}%)
"""

        summary += f"""

分析说明:
本分析计算了从{self.start_month}到{self.end_month}期间各代币的收益率。
收益率 = (结束价格 - 开始价格) / 开始价格

分组方式:
- 按收益率从高到低排序
- 固定分为10组，每组代币数量平均分配
- Group_1: 收益率最高的代币组
- Group_10: 收益率最低的代币组
- 每组包含约 {len(all_returns) // 10} 个代币
"""

        # 保存总结
        with open(
            os.path.join(output_dir, "strategy_summary.txt"), "w", encoding="utf-8"
        ) as f:
            f.write(summary)

        logger.info(summary)


def main():
    """主函数"""
    # 策略参数
    start_month = "202506"
    end_month = "202509"
    frequency = "30m"  # 改为1分钟数据以获得更精确的月度收益

    # 获取代币列表
    symbols = config.cs_symbols_240501_full  # 使用配置文件中的代币列表
    symbols = symbols[-150:]
    print(symbols[0])

    logger.info(f"开始运行做空策略分析")
    logger.info(f"时间范围: {start_month} - {end_month}")
    logger.info(f"代币数量: {len(symbols)}")
    logger.info(f"数据频率: {frequency}")

    # 创建策略实例
    strategy = SmallCapShortStrategy(
        start_month=start_month,
        end_month=end_month,
        symbols=symbols,
        frequency=frequency,
    )

    # 加载月度数据
    strategy.load_monthly_data()

    # 计算等权做空收益
    strategy.calculate_equal_weight_short_returns()

    # 计算BTC对冲收益 (对冲比例可以调整)
    hedge_ratio = 0.6  # 1:1对冲比例
    strategy.calculate_btc_hedged_returns(hedge_ratio)

    # 创建输出目录
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    output_dir = os.path.join("output", "btc_hedged_analysis", timestamp)
    os.makedirs(output_dir, exist_ok=True)

    # 绘制每日收益曲线
    strategy.plot_daily_short_returns(output_dir)

    # 绘制对冲前后对比
    strategy.plot_hedged_comparison(output_dir)

    logger.info(f"分析完成，结果保存在: {output_dir}")

    # 如果需要，也可以运行原有的策略分析
    # strategy.run_strategy()

    logger.info("BTC对冲做空策略分析完成!")


if __name__ == "__main__":
    main()
