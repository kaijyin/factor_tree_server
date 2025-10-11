#!/usr/bin/env python3
"""
简化版IC和PnL绘图脚本
专门为每个因子绘制IC值和夏普比值的分组图
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings

# 添加模块路径
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
import config
from util.evaluate import PortfolioMetrics

warnings.filterwarnings("ignore")

# 设置中文字体
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


class SimpleICPnLPlotter:
    def __init__(self, base_dir: str):
        """
        初始化简化版IC和PnL绘图器

        参数:
            base_dir: 基础目录路径
        """
        self.base_dir = Path(base_dir)
        self.factor_data = {}  # 存储每个因子的数据
        self.split_date = pd.Timestamp("2025-05-01").tz_localize("UTC")

    def load_factor_data(self):
        """加载所有因子的数据"""
        print("正在加载因子数据...")

        # 遍历所有因子目录
        for factor_dir in sorted(self.base_dir.iterdir()):
            if not factor_dir.is_dir():
                continue

            factor_name = factor_dir.name
            print(f"\n处理因子: {factor_name}")

            factor_params = []

            # 遍历所有参数文件
            param_files = [
                f
                for f in factor_dir.glob("*.json")
                if not f.name.endswith("metrics.json")
            ]

            if not param_files:
                print(f"跳过 {factor_name}: 没有参数文件")
                continue

            for param_file in param_files:
                try:
                    with open(param_file, "r", encoding="utf-8") as f:
                        data = json.load(f)

                    params = data.get("params", {})
                    result = data.get("result", {})

                    # 检查对应的PnL文件是否存在
                    file_id = param_file.stem
                    btc_pnl_file = factor_dir / f"{file_id}_BTCUSDT_pnl.csv"

                    if btc_pnl_file.exists():
                        try:
                            # 读取PnL数据
                            btc_pnl_df = pd.read_csv(
                                btc_pnl_file, index_col=0, parse_dates=True
                            )

                            # 计算Sharpe指标
                            sharpe_metrics = self.calculate_sharpe_metrics(btc_pnl_df)

                            # 获取IC值
                            ic_data = result.get("metrics", {}).get("ic", {})
                            btc_ic = ic_data.get("BTCUSDT", 0)

                            param_info = {
                                "file_id": file_id,
                                "params": params,
                                "btc_ic": btc_ic,
                                "sharpe_metrics": sharpe_metrics,
                            }
                            factor_params.append(param_info)

                            print(
                                f"  加载 {file_id}: IC={btc_ic:.4f}, "
                                f"总Sharpe={sharpe_metrics['total_sharpe']:.4f}"
                            )

                        except Exception as e:
                            print(f"  计算 {file_id} 的Sharpe时出错: {e}")
                            continue
                    else:
                        print(f"  跳过 {file_id}: 没有对应的PnL文件")

                except Exception as e:
                    print(f"处理文件 {param_file} 时出错: {e}")
                    continue

            if factor_params:
                self.factor_data[factor_name] = factor_params
                print(f"因子 {factor_name} 成功加载 {len(factor_params)} 个参数")
            else:
                print(f"因子 {factor_name} 没有有效数据")

    def calculate_sharpe_metrics(self, pnl_df: pd.DataFrame) -> Dict[str, float]:
        """计算PnL的夏普比指标"""
        if isinstance(pnl_df, pd.DataFrame):
            pnl_series = pnl_df.iloc[:, 0]
        else:
            pnl_series = pnl_df

        pnl_series = pnl_series.fillna(0)

        # 样本内: 202401-202505
        in_sample_mask = pnl_series.index < self.split_date
        in_sample_pnl = pnl_series[in_sample_mask]

        # 样本外: 202505-202501
        out_sample_mask = pnl_series.index >= self.split_date
        out_sample_pnl = pnl_series[out_sample_mask]

        metrics = {}

        # 总夏普比
        if len(pnl_series) > 0:
            total_df = pd.DataFrame({"portfolio": pnl_series})
            total_port = PortfolioMetrics(sig=total_df, pnl=total_df)
            total_port.calculate_sharpe_ratio()
            metrics["total_sharpe"] = total_port.metrics.get("Sharpe Ratio", 0)
        else:
            metrics["total_sharpe"] = 0

        # 样本内夏普比
        if len(in_sample_pnl) > 0:
            in_sample_df = pd.DataFrame({"portfolio": in_sample_pnl})
            in_sample_port = PortfolioMetrics(sig=in_sample_df, pnl=in_sample_df)
            in_sample_port.calculate_sharpe_ratio()
            metrics["in_sample_sharpe"] = in_sample_port.metrics.get("Sharpe Ratio", 0)
        else:
            metrics["in_sample_sharpe"] = 0

        # 样本外夏普比
        if len(out_sample_pnl) > 0:
            out_sample_df = pd.DataFrame({"portfolio": out_sample_pnl})
            out_sample_port = PortfolioMetrics(sig=out_sample_df, pnl=out_sample_df)
            out_sample_port.calculate_sharpe_ratio()
            metrics["out_sample_sharpe"] = out_sample_port.metrics.get(
                "Sharpe Ratio", 0
            )
        else:
            metrics["out_sample_sharpe"] = 0

        return metrics

    def create_groups(self, values: List[float], n_groups: int = 10) -> List[int]:
        """创建分组标签"""
        if len(values) < n_groups:
            return list(range(len(values)))

        # 使用分位数进行分组
        try:
            groups = pd.qcut(values, q=n_groups, labels=False, duplicates="drop")
            return groups.tolist()
        except:
            # 如果分位数分组失败，使用等距分组
            groups = pd.cut(values, bins=n_groups, labels=False, duplicates="drop")
            return groups.tolist()

    def plot_factor_groups(self, factor_name: str, factor_params: List[Dict]):
        """为单个因子绘制分组图"""
        print(f"绘制因子 {factor_name} 的分组图...")

        # 提取数据
        ic_values = [param["btc_ic"] for param in factor_params]
        total_sharpe = [
            param["sharpe_metrics"]["total_sharpe"] for param in factor_params
        ]
        in_sample_sharpe = [
            param["sharpe_metrics"]["in_sample_sharpe"] for param in factor_params
        ]
        out_sample_sharpe = [
            param["sharpe_metrics"]["out_sample_sharpe"] for param in factor_params
        ]

        # 创建分组
        ic_groups = self.create_groups(ic_values, 10)
        total_sharpe_groups = self.create_groups(total_sharpe, 10)
        in_sample_sharpe_groups = self.create_groups(in_sample_sharpe, 10)
        out_sample_sharpe_groups = self.create_groups(out_sample_sharpe, 10)

        # 创建DataFrame
        df = pd.DataFrame(
            {
                "ic": ic_values,
                "total_sharpe": total_sharpe,
                "in_sample_sharpe": in_sample_sharpe,
                "out_sample_sharpe": out_sample_sharpe,
                "ic_group": ic_groups,
                "total_sharpe_group": total_sharpe_groups,
                "in_sample_sharpe_group": in_sample_sharpe_groups,
                "out_sample_sharpe_group": out_sample_sharpe_groups,
            }
        )

        # 创建子图
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(
            f"Factor {factor_name} IC and Sharpe Group Analysis",
            fontsize=16,
            fontweight="bold",
        )

        # 1. IC分组 vs 总夏普比
        ax1 = axes[0, 0]
        group_stats = (
            df.groupby("ic_group")["total_sharpe"]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        ax1.bar(
            group_stats["ic_group"],
            group_stats["mean"],
            yerr=group_stats["std"],
            capsize=5,
            alpha=0.7,
            color="skyblue",
        )
        ax1.set_title("IC Groups vs Total Sharpe")
        ax1.set_xlabel("IC Groups")
        ax1.set_ylabel("Average Total Sharpe")
        ax1.grid(True, alpha=0.3)

        # 2. IC分组 vs 样本内夏普比
        ax2 = axes[0, 1]
        group_stats = (
            df.groupby("ic_group")["in_sample_sharpe"]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        ax2.bar(
            group_stats["ic_group"],
            group_stats["mean"],
            yerr=group_stats["std"],
            capsize=5,
            alpha=0.7,
            color="lightgreen",
        )
        ax2.set_title("IC Groups vs In-Sample Sharpe")
        ax2.set_xlabel("IC Groups")
        ax2.set_ylabel("Average In-Sample Sharpe")
        ax2.grid(True, alpha=0.3)

        # 3. IC分组 vs 样本外夏普比
        ax3 = axes[1, 0]
        group_stats = (
            df.groupby("ic_group")["out_sample_sharpe"]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        ax3.bar(
            group_stats["ic_group"],
            group_stats["mean"],
            yerr=group_stats["std"],
            capsize=5,
            alpha=0.7,
            color="lightcoral",
        )
        ax3.set_title("IC Groups vs Out-Sample Sharpe")
        ax3.set_xlabel("IC Groups")
        ax3.set_ylabel("Average Out-Sample Sharpe")
        ax3.grid(True, alpha=0.3)

        # 4. 总夏普比分组 vs IC
        ax4 = axes[1, 1]
        group_stats = (
            df.groupby("total_sharpe_group")["ic"]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        ax4.bar(
            group_stats["total_sharpe_group"],
            group_stats["mean"],
            yerr=group_stats["std"],
            capsize=5,
            alpha=0.7,
            color="gold",
        )
        ax4.set_title("Total Sharpe Groups vs IC")
        ax4.set_xlabel("Total Sharpe Groups")
        ax4.set_ylabel("Average IC")
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        # 保存图片
        output_file = f"{factor_name}_ic_sharpe_groups.png"
        plt.savefig(output_file, dpi=300, bbox_inches="tight")
        print(f"图片已保存: {output_file}")

        plt.show()

        # 打印分组统计信息
        print(f"\n因子 {factor_name} 分组统计:")
        print("=" * 50)

        # IC分组统计
        print("IC分组统计:")
        ic_group_stats = (
            df.groupby("ic_group")
            .agg(
                {
                    "ic": ["mean", "std", "min", "max", "count"],
                    "total_sharpe": ["mean", "std"],
                    "in_sample_sharpe": ["mean", "std"],
                    "out_sample_sharpe": ["mean", "std"],
                }
            )
            .round(4)
        )
        print(ic_group_stats)

        # 总夏普比分组统计
        print("\n总夏普比分组统计:")
        sharpe_group_stats = (
            df.groupby("total_sharpe_group")
            .agg(
                {
                    "total_sharpe": ["mean", "std", "min", "max", "count"],
                    "ic": ["mean", "std"],
                    "in_sample_sharpe": ["mean", "std"],
                    "out_sample_sharpe": ["mean", "std"],
                }
            )
            .round(4)
        )
        print(sharpe_group_stats)

        return df

    def save_results(self, output_dir: str = "ic_pnl_groups_results"):
        """保存分析结果"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        # 保存每个因子的详细数据
        for factor_name, factor_params in self.factor_data.items():
            df = self.plot_factor_groups(factor_name, factor_params)
            df.to_csv(
                output_path / f"{factor_name}_groups_data.csv",
                index=False,
                encoding="utf-8-sig",
            )

        print(f"\n所有结果已保存到: {output_path}")


def main():
    """主函数"""
    base_dir = (
        "/home/yinqiang/code/factor_tree_server/output/optimize_trades_fields_corr_30m"
    )

    # 创建绘图器
    plotter = SimpleICPnLPlotter(base_dir)

    # 加载数据
    plotter.load_factor_data()

    if not plotter.factor_data:
        print("没有找到有效的因子数据")
        return

    # 为每个因子绘制分组图
    plotter.save_results()

    print("\nIC和PnL分组分析完成!")


if __name__ == "__main__":
    main()
