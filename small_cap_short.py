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
from datetime import datetime, timedelta
from pathlib import Path

# 将上层目录添加到模块搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from util.helper import get_month_range, create_complete_time_index

# 设置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# 设置matplotlib中文字体
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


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

        # 数据目录
        self.data_dir = os.path.join(
            config.datadir, config.market_type, "trades", "field", frequency
        )

        # 结果存储
        self.results = {}
        self.portfolio_returns = None
        self.cumulative_returns = None

        # 加载市值数据
        self.symbol_info = self.load_symbol_info()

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
            axes[1, 0].boxplot(group_data, labels=group_labels)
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
    start_month = "202405"
    end_month = "202509"
    frequency = "30m"

    # 获取代币列表
    symbols = config.cs_symbols_240501_full  # 使用配置文件中的代币列表

    logger.info(f"开始运行做空策略")
    logger.info(f"时间范围: {start_month} - {end_month}")
    logger.info(f"代币数量: {len(symbols)}")

    # 创建策略实例
    strategy = SmallCapShortStrategy(
        start_month=start_month,
        end_month=end_month,
        symbols=symbols,
        frequency=frequency,
    )

    # 运行策略
    strategy.run_strategy()

    # 生成报告
    strategy.generate_report()

    logger.info("策略运行完成!")


if __name__ == "__main__":
    main()
