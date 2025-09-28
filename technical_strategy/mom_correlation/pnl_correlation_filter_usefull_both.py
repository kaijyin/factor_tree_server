#!/usr/bin/env python3
"""
基于usefull_both目录的PnL相关性筛选程序
筛选出BTC和ETH样本内sharpe都大于1的参数，计算相关性并构建最终组合
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import warnings
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt

try:
    import seaborn as sns
except ImportError:
    sns = None
from collections import defaultdict

# 添加模块路径
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
import config
from util.evaluate import PortfolioMetrics

warnings.filterwarnings("ignore")


class PnLCorrelationFilterUsefulBoth:
    def __init__(self, base_dir: str):
        """
        初始化PnL相关性筛选器

        Args:
            base_dir: 基础目录路径
        """
        self.base_dir = Path(base_dir)
        self.qualified_params = {}  # 存储符合条件的参数
        self.pnl_data = {}  # 存储PnL数据
        self.sharpe_data = {}  # 存储Sharpe数据
        self.cache_file = f"{config.repositorydir}/pnl_data_useful_both.cache"
        self._pnl_cache = {}
        self._load_cache_from_file()

    def _load_cache_from_file(self):
        """从文件加载缓存"""
        try:
            if os.path.exists(self.cache_file):
                with open(self.cache_file, "rb") as f:
                    self._pnl_cache = pickle.load(f)
                print(f"从缓存文件加载 {len(self._pnl_cache)} 个缓存项")
            else:
                print("缓存文件不存在，创建新的缓存")
                self._pnl_cache = {}
        except Exception as e:
            print(f"加载缓存文件失败: {e}，创建新的缓存")
            self._pnl_cache = {}

    def _save_cache_to_file(self):
        """保存缓存到文件"""
        try:
            with open(self.cache_file, "wb") as f:
                pickle.dump(self._pnl_cache, f)
            print(f"缓存已保存到文件: {self.cache_file}")
        except Exception as e:
            print(f"保存缓存文件失败: {e}")

    def clear_cache(self):
        """清除缓存"""
        self._pnl_cache = {}
        if os.path.exists(self.cache_file):
            os.remove(self.cache_file)
        print("缓存已清除")

    def collect_qualified_params(self, min_sharpe: float = 1.0):
        """
        收集符合条件的参数（BTC和ETH样本内sharpe都大于min_sharpe）

        Args:
            min_sharpe: 最小sharpe阈值
        """
        print(f"正在收集符合条件的参数... (最小sharpe: {min_sharpe})")

        all_candidates = []

        # 遍历所有字段目录
        for field_dir in sorted(self.base_dir.iterdir()):
            if not field_dir.is_dir():
                continue

            field_name = field_dir.name
            print(f"处理字段: {field_name}")

            # 遍历所有参数文件
            param_files = [
                f
                for f in field_dir.glob("*.json")
                if not f.name.endswith("metrics.json")
            ]
            if not param_files:
                print(f"跳过 {field_name}: 没有参数文件")
                continue

            for param_file in param_files:
                try:
                    with open(param_file, "r", encoding="utf-8") as f:
                        data = json.load(f)

                    params = data.get("params", {})
                    result = data.get("result", {})
                    metrics = result.get("metrics", {})

                    # 获取BTC和ETH的sharpe
                    # 检查对应的pnl文件是否存在
                    file_id = param_file.stem
                    btc_pnl_file = field_dir / f"{file_id}_BTCUSDT_pnl.csv"
                    eth_pnl_file = field_dir / f"{file_id}_ETHUSDT_pnl.csv"

                    if btc_pnl_file.exists() and eth_pnl_file.exists():
                        # 读取PnL数据并计算样本内202401-202501的sharpe
                        try:
                            btc_pnl_df = pd.read_csv(
                                btc_pnl_file, index_col=0, parse_dates=True
                            )
                            eth_pnl_df = pd.read_csv(
                                eth_pnl_file, index_col=0, parse_dates=True
                            )

                            # 筛选样本内时间段 202401-202501
                            start_date = pd.Timestamp("2024-01-01")
                            end_date = pd.Timestamp("2025-01-31")

                            btc_pnl_sample = btc_pnl_df[
                                (btc_pnl_df.index >= start_date)
                                & (btc_pnl_df.index <= end_date)
                            ]
                            eth_pnl_sample = eth_pnl_df[
                                (eth_pnl_df.index >= start_date)
                                & (eth_pnl_df.index <= end_date)
                            ]

                            if len(btc_pnl_sample) == 0 or len(eth_pnl_sample) == 0:
                                continue

                            # 使用PortfolioMetrics计算样本内sharpe
                            btc_pnl_df_sample = pd.DataFrame(
                                {"portfolio": btc_pnl_sample.iloc[:, 0]}
                            )
                            eth_pnl_df_sample = pd.DataFrame(
                                {"portfolio": eth_pnl_sample.iloc[:, 0]}
                            )

                            btc_portfolio = PortfolioMetrics(
                                sig=btc_pnl_df_sample, pnl=btc_pnl_df_sample
                            )
                            eth_portfolio = PortfolioMetrics(
                                sig=eth_pnl_df_sample, pnl=eth_pnl_df_sample
                            )

                            btc_portfolio.calculate_all_metrics()
                            eth_portfolio.calculate_all_metrics()

                            btc_sharpe = btc_portfolio.metrics.get("Sharpe Ratio", 0)
                            eth_sharpe = eth_portfolio.metrics.get("Sharpe Ratio", 0)

                            # 检查是否都大于阈值
                            if btc_sharpe > min_sharpe and eth_sharpe > min_sharpe:
                                param_info = {
                                    "field_name": field_name,
                                    "file_id": file_id,
                                    "params": params,
                                    "result": result,
                                    "btc_sharpe": btc_sharpe,
                                    "eth_sharpe": eth_sharpe,
                                    "btc_pnl_file": str(btc_pnl_file),
                                    "eth_pnl_file": str(eth_pnl_file),
                                }
                                all_candidates.append(param_info)
                                print(
                                    f"  找到符合条件的参数: {file_id}, BTC Sharpe: {btc_sharpe:.4f}, ETH Sharpe: {eth_sharpe:.4f}"
                                )
                        except Exception as e:
                            print(f"  计算 {file_id} 的sharpe时出错: {e}")
                            continue

                except Exception as e:
                    print(f"处理文件 {param_file} 时出错: {e}")
                    continue

        # 存储符合条件的参数
        self.qualified_params = {
            candidate["file_id"]: candidate for candidate in all_candidates
        }

        print(f"\n总共找到 {len(all_candidates)} 个符合条件的参数")
        return len(all_candidates)

    def load_pnl_data(self):
        """加载所有选中参数的PnL数据，带缓存机制"""
        print("\n正在加载PnL数据...")

        # 生成缓存键
        cache_key = tuple(
            sorted(
                (
                    param_id,
                    info["btc_pnl_file"],
                    info["eth_pnl_file"],
                    info["btc_sharpe"],
                    info["eth_sharpe"],
                )
                for param_id, info in self.qualified_params.items()
            )
        )

        # 检查缓存
        if cache_key in self._pnl_cache:
            print("使用缓存的PnL数据...")
            cached_data = self._pnl_cache[cache_key]
            self.pnl_data = cached_data["pnl_data"].copy()
            self.sharpe_data = cached_data["sharpe_data"].copy()
            print(f"从缓存加载 {len(self.pnl_data)} 个PnL序列")
            return

        # 缓存未命中，重新加载数据
        print("缓存未命中，重新加载PnL数据...")
        loaded_count = 0

        for param_id, info in self.qualified_params.items():
            try:
                # 读取BTC和ETH的PnL数据
                btc_pnl_df = pd.read_csv(
                    info["btc_pnl_file"], index_col=0, parse_dates=True
                )
                eth_pnl_df = pd.read_csv(
                    info["eth_pnl_file"], index_col=0, parse_dates=True
                )

                if isinstance(btc_pnl_df, pd.DataFrame):
                    btc_pnl_series = btc_pnl_df.iloc[:, 0]
                else:
                    btc_pnl_series = btc_pnl_df

                if isinstance(eth_pnl_df, pd.DataFrame):
                    eth_pnl_series = eth_pnl_df.iloc[:, 0]
                else:
                    eth_pnl_series = eth_pnl_df

                # 合并BTC和ETH的PnL
                combined_pnl = btc_pnl_series + eth_pnl_series
                combined_pnl = combined_pnl.fillna(0)

                # 存储合并后的PnL
                self.pnl_data[param_id] = combined_pnl
                self.sharpe_data[param_id] = (
                    info["btc_sharpe"] + info["eth_sharpe"]
                ) / 2  # 平均sharpe
                loaded_count += 1

                print(
                    f"加载 {param_id}: {len(combined_pnl)} 个数据点, 平均Sharpe={(info['btc_sharpe'] + info['eth_sharpe']) / 2:.4f}"
                )

            except Exception as e:
                print(f"加载PnL文件 {param_id} 时出错: {e}")
                continue

        # 将数据存入缓存并保存到文件
        if loaded_count > 0:
            self._pnl_cache[cache_key] = {
                "pnl_data": self.pnl_data.copy(),
                "sharpe_data": self.sharpe_data.copy(),
            }
            print(f"数据已缓存，缓存大小: {len(self._pnl_cache)}")
            self._save_cache_to_file()

        print(f"\n成功加载 {len(self.pnl_data)} 个PnL序列")

    def resample_to_daily(self):
        """将PnL数据resample到日频"""
        print("\n将PnL数据resample到日频...")

        daily_pnl_data = {}

        for param_id, pnl_series in self.pnl_data.items():
            try:
                # resample到日频，取每日的总和
                daily_pnl = pnl_series.resample("1D").sum()
                daily_pnl_data[param_id] = daily_pnl

                print(f"{param_id}: {len(pnl_series)} -> {len(daily_pnl)} 个数据点")

            except Exception as e:
                print(f"resample {param_id} 时出错: {e}")
                continue

        # 转换为DataFrame
        self.daily_pnl_df = pd.DataFrame(daily_pnl_data).fillna(0)
        print(f"\n日频PnL DataFrame shape: {self.daily_pnl_df.shape}")

    def filter_by_correlation(self, corr_threshold: float = 0.5):
        """根据相关性筛选参数"""
        print(f"\n开始相关性筛选，阈值: {corr_threshold}")

        if not hasattr(self, "daily_pnl_df"):
            print("错误: 请先调用resample_to_daily()方法")
            return

        # 计算相关性矩阵
        corr_matrix = self.daily_pnl_df.corr()

        # 筛选逻辑：如果相关性大于阈值，选择sharpe大的那个
        remove_params = set()

        for param1 in self.daily_pnl_df.columns:
            if param1 in remove_params:
                continue

            for param2 in self.daily_pnl_df.columns:
                if param1 == param2 or param2 in remove_params:
                    continue

                if abs(corr_matrix[param1][param2]) > corr_threshold:
                    # 比较sharpe，保留较大的
                    sharpe1 = self.sharpe_data[param1]
                    sharpe2 = self.sharpe_data[param2]

                    if sharpe1 > sharpe2:
                        remove_params.add(param2)
                        print(
                            f"移除 {param2} (Sharpe={sharpe2:.4f}) vs 保留 {param1} (Sharpe={sharpe1:.4f}), "
                            f"相关性={corr_matrix[param1][param2]:.4f}"
                        )
                    else:
                        remove_params.add(param1)
                        print(
                            f"移除 {param1} (Sharpe={sharpe1:.4f}) vs 保留 {param2} (Sharpe={sharpe2:.4f}), "
                            f"相关性={corr_matrix[param1][param2]:.4f}"
                        )
                        break

        # 保留的参数
        self.selected_params = list(set(self.daily_pnl_df.columns) - remove_params)

        print(f"\n筛选结果:")
        print(f"原始参数数: {len(self.daily_pnl_df.columns)}")
        print(f"移除参数数: {len(remove_params)}")
        print(f"保留参数数: {len(self.selected_params)}")

        print(f"\n保留的参数:")
        for param in sorted(self.selected_params):
            print(f"  {param}: Sharpe={self.sharpe_data[param]:.4f}")

        # 生成筛选后的PnL DataFrame
        self.filtered_pnl_df = self.daily_pnl_df[self.selected_params]

        return self.selected_params

    def create_final_portfolio(self):
        """等权相加创建最终组合"""
        print("\n创建最终等权组合...")

        if not hasattr(self, "filtered_pnl_df"):
            print("错误: 请先调用filter_by_correlation()方法")
            return

        # 等权相加
        self.final_pnl = self.filtered_pnl_df.mean(axis=1)

        print(f"最终组合PnL统计:")
        print(f"数据点数: {len(self.final_pnl)}")
        print(f"时间范围: {self.final_pnl.index.min()} 到 {self.final_pnl.index.max()}")

        # 转换为DataFrame格式以便使用PortfolioMetrics
        self.final_pnl_df = pd.DataFrame({"portfolio": self.final_pnl})

        return self.final_pnl

    def analyze_in_out_sample_performance(self, split_date: str = "2025-05-01"):
        """分析样本内外表现差异"""
        print(f"\n分析样本内外表现，分割日期: {split_date}")

        if not hasattr(self, "final_pnl"):
            print("错误: 请先调用create_final_portfolio()方法")
            return

        split_timestamp = pd.Timestamp(split_date).tz_localize("UTC")

        # 样本内: 202401-202505
        in_sample_mask = self.final_pnl.index < split_timestamp
        in_sample_pnl = self.final_pnl[in_sample_mask]

        # 样本外: 202505-202501
        out_sample_mask = self.final_pnl.index >= split_timestamp
        out_sample_pnl = self.final_pnl[out_sample_mask]

        print(f"样本内数据点数: {len(in_sample_pnl)}")
        print(f"样本外数据点数: {len(out_sample_pnl)}")

        # 计算样本内表现
        if len(in_sample_pnl) > 0:
            in_sample_df = pd.DataFrame({"portfolio": in_sample_pnl})
            in_sample_port = PortfolioMetrics(sig=in_sample_df, pnl=in_sample_df)
            in_sample_port.calculate_all_metrics()

            print(f"\n样本内表现 (202401-202505):")
            for metric, value in in_sample_port.metrics.items():
                print(f"  {metric}: {value}")

        # 计算样本外表现
        if len(out_sample_pnl) > 0:
            out_sample_df = pd.DataFrame({"portfolio": out_sample_pnl})
            out_sample_port = PortfolioMetrics(sig=out_sample_df, pnl=out_sample_df)
            out_sample_port.calculate_all_metrics()

            print(f"\n样本外表现 (202505-202501):")
            for metric, value in out_sample_port.metrics.items():
                print(f"  {metric}: {value}")

        # 整体表现
        overall_port = PortfolioMetrics(sig=self.final_pnl_df, pnl=self.final_pnl_df)
        overall_port.calculate_all_metrics()
        overall_port.draw_curve()

        print(f"\n整体表现:")
        for metric, value in overall_port.metrics.items():
            print(f"  {metric}: {value}")

        # 绘制样本内外PnL图表
        self.plot_in_out_sample_pnl(
            in_sample_pnl,
            out_sample_pnl,
            split_timestamp,
            in_sample_metrics=(
                in_sample_port.metrics if len(in_sample_pnl) > 0 else None
            ),
            out_sample_metrics=(
                out_sample_port.metrics if len(out_sample_pnl) > 0 else None
            ),
            overall_metrics=overall_port.metrics,
        )

        return {
            "in_sample_metrics": (
                in_sample_port.metrics if len(in_sample_pnl) > 0 else {}
            ),
            "out_sample_metrics": (
                out_sample_port.metrics if len(out_sample_pnl) > 0 else {}
            ),
            "overall_metrics": overall_port.metrics,
        }

    def plot_in_out_sample_pnl(
        self,
        in_sample_pnl,
        out_sample_pnl,
        split_timestamp,
        in_sample_metrics=None,
        out_sample_metrics=None,
        overall_metrics=None,
    ):
        """绘制样本内外PnL对比图"""

        # 创建图形
        fig = plt.figure(figsize=(22, 14))
        gs = fig.add_gridspec(3, 4, width_ratios=[3, 3, 3, 2], hspace=0.3, wspace=0.3)

        # 子图1: 整体累计收益曲线
        ax1 = fig.add_subplot(gs[0, :3])
        overall_cumulative = self.final_pnl.cumsum()
        ax1.plot(
            overall_cumulative.index,
            overall_cumulative.values,
            linewidth=2,
            label="Overall Cumulative PnL",
            color="black",
        )
        ax1.axvline(
            x=split_timestamp,
            color="red",
            linestyle="--",
            alpha=0.7,
            label=f'Split Point: {split_timestamp.strftime("%Y-%m-%d")}',
        )
        ax1.set_title("Overall Cumulative Returns of Final Portfolio")
        ax1.set_xlabel("Time")
        ax1.set_ylabel("Cumulative PnL")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 子图2: 样本内累计收益
        ax2 = fig.add_subplot(gs[1, :3])
        if len(in_sample_pnl) > 0:
            in_cumulative = in_sample_pnl.cumsum()
            ax2.plot(
                in_cumulative.index,
                in_cumulative.values,
                linewidth=2,
                label="In-Sample Cumulative PnL",
                color="blue",
            )
        ax2.set_title("In-Sample Cumulative Returns")
        ax2.set_xlabel("Time")
        ax2.set_ylabel("Cumulative PnL")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 子图3: 样本外累计收益
        ax3 = fig.add_subplot(gs[2, :3])
        if len(out_sample_pnl) > 0:
            out_cumulative = out_sample_pnl.cumsum()
            ax3.plot(
                out_cumulative.index,
                out_cumulative.values,
                linewidth=2,
                label="Out-of-Sample Cumulative PnL",
                color="orange",
            )
        ax3.set_title("Out-of-Sample Cumulative Returns")
        ax3.set_xlabel("Time")
        ax3.set_ylabel("Cumulative PnL")
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 右侧指标面板
        ax_metrics = fig.add_subplot(gs[:, 3])
        ax_metrics.axis("off")

        # 准备指标文本
        metrics_text = []

        # 整体指标
        metrics_text.append("=== Overall Performance ===")
        if overall_metrics:
            metrics_text.append(
                f"Annual Return: {overall_metrics.get('Annualized Return', 0):.2%}"
            )
            metrics_text.append(
                f"Sharpe Ratio: {overall_metrics.get('Sharpe Ratio', 0):.3f}"
            )
            metrics_text.append(
                f"Sortino Ratio: {overall_metrics.get('Sortino Ratio', 0):.3f}"
            )
            metrics_text.append(
                f"Max Drawdown: {overall_metrics.get('Max Drawdown', 0):.2%}"
            )
            metrics_text.append(
                f"Calmar Ratio: {overall_metrics.get('Calmar Ratio', 0):.3f}"
            )
            metrics_text.append(f"Volatility: {overall_metrics.get('Std', 0):.4f}")
        metrics_text.append("")

        # 样本内指标
        metrics_text.append("=== In-Sample Performance ===")
        if in_sample_metrics:
            metrics_text.append(
                f"Annual Return: {in_sample_metrics.get('Annualized Return', 0):.2%}"
            )
            metrics_text.append(
                f"Sharpe Ratio: {in_sample_metrics.get('Sharpe Ratio', 0):.3f}"
            )
            metrics_text.append(
                f"Sortino Ratio: {in_sample_metrics.get('Sortino Ratio', 0):.3f}"
            )
            metrics_text.append(
                f"Max Drawdown: {in_sample_metrics.get('Max Drawdown', 0):.2%}"
            )
            metrics_text.append(
                f"Calmar Ratio: {in_sample_metrics.get('Calmar Ratio', 0):.3f}"
            )
            metrics_text.append(f"Volatility: {in_sample_metrics.get('Std', 0):.4f}")
        metrics_text.append("")

        # 样本外指标
        metrics_text.append("=== Out-of-Sample Performance ===")
        if out_sample_metrics:
            metrics_text.append(
                f"Annual Return: {out_sample_metrics.get('Annualized Return', 0):.2%}"
            )
            metrics_text.append(
                f"Sharpe Ratio: {out_sample_metrics.get('Sharpe Ratio', 0):.3f}"
            )
            metrics_text.append(
                f"Sortino Ratio: {out_sample_metrics.get('Sortino Ratio', 0):.3f}"
            )
            metrics_text.append(
                f"Max Drawdown: {out_sample_metrics.get('Max Drawdown', 0):.2%}"
            )
            metrics_text.append(
                f"Calmar Ratio: {out_sample_metrics.get('Calmar Ratio', 0):.3f}"
            )
            metrics_text.append(f"Volatility: {out_sample_metrics.get('Std', 0):.4f}")
        metrics_text.append("")

        # 样本内外对比
        if in_sample_metrics and out_sample_metrics:
            metrics_text.append("=== In vs Out-of-Sample ===")
            sharpe_diff = out_sample_metrics.get(
                "Sharpe Ratio", 0
            ) - in_sample_metrics.get("Sharpe Ratio", 0)
            return_diff = out_sample_metrics.get(
                "Annualized Return", 0
            ) - in_sample_metrics.get("Annualized Return", 0)
            calmar_diff = out_sample_metrics.get(
                "Calmar Ratio", 0
            ) - in_sample_metrics.get("Calmar Ratio", 0)
            metrics_text.append(f"Sharpe Diff: {sharpe_diff:.3f}")
            metrics_text.append(f"Return Diff: {return_diff:.2%}")
            metrics_text.append(f"Calmar Diff: {calmar_diff:.3f}")

        # 在右侧面板显示指标
        y_pos = 0.98
        for line in metrics_text:
            if line.startswith("==="):
                ax_metrics.text(
                    0.02,
                    y_pos,
                    line,
                    transform=ax_metrics.transAxes,
                    fontsize=12,
                    fontweight="bold",
                    verticalalignment="top",
                )
                y_pos -= 0.025
            elif line == "":
                y_pos -= 0.015
            else:
                ax_metrics.text(
                    0.02,
                    y_pos,
                    line,
                    transform=ax_metrics.transAxes,
                    fontsize=12,
                    verticalalignment="top",
                )
                y_pos -= 0.025

        plt.savefig("in_out_sample_pnl_useful_both.png", dpi=300, bbox_inches="tight")

    def visualize_correlation_matrix(self):
        """可视化相关性矩阵"""

        if not hasattr(self, "daily_pnl_df"):
            print("错误: 请先调用resample_to_daily()方法")
            return

        # 原始相关性矩阵
        corr_matrix = self.daily_pnl_df.corr()

        plt.figure(figsize=(15, 12))

        # 子图1: 原始相关性矩阵
        plt.subplot(2, 1, 1)
        sns.heatmap(
            corr_matrix,
            annot=False,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8},
        )
        plt.title("Correlation Matrix of All Parameters (Daily PnL)")

        # 子图2: 筛选后相关性矩阵
        if hasattr(self, "filtered_pnl_df"):
            plt.subplot(2, 1, 2)
            filtered_corr = self.filtered_pnl_df.corr()
            sns.heatmap(
                filtered_corr,
                annot=True,
                fmt=".2f",
                cmap="RdBu_r",
                center=0,
                linewidths=0.5,
                cbar_kws={"shrink": 0.8},
            )
            plt.title("Correlation Matrix of Filtered Parameters (Daily PnL)")

        plt.tight_layout()
        plt.savefig("correlation_matrix_useful_both.png", dpi=300, bbox_inches="tight")
        plt.show()

    def save_results(self, output_dir: str = "correlation_filter_results_useful_both"):
        """保存筛选结果"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        # 保存最终组合PnL
        if hasattr(self, "final_pnl"):
            self.final_pnl.to_csv(
                output_path / "final_portfolio_pnl.csv", encoding="utf-8-sig"
            )

        # 保存筛选后的所有参数PnL
        if hasattr(self, "filtered_pnl_df"):
            self.filtered_pnl_df.to_csv(
                output_path / "filtered_parameters_pnl.csv", encoding="utf-8-sig"
            )

        # 保存筛选结果摘要
        if hasattr(self, "selected_params"):
            summary = {
                "selected_parameters": self.selected_params,
                "parameter_sharpe": {
                    param: self.sharpe_data[param] for param in self.selected_params
                },
                "total_parameters": (
                    len(self.daily_pnl_df.columns)
                    if hasattr(self, "daily_pnl_df")
                    else 0
                ),
                "selected_count": len(self.selected_params),
            }

            with open(output_path / "filter_summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"\n结果已保存到: {output_path}")


def main():
    """主函数"""
    base_dir = "/home/yinqiang/code/factor_tree_server/output/optimize_trades_fields_corr/usefull_both"

    # 创建筛选器
    filter_tool = PnLCorrelationFilterUsefulBoth(base_dir)

    # 步骤1: 收集符合条件的参数（BTC和ETH样本内sharpe都大于1）
    filter_tool.collect_qualified_params(min_sharpe=1.0)

    # 步骤2: 加载PnL数据
    filter_tool.load_pnl_data()

    # 步骤3: resample到日频
    filter_tool.resample_to_daily()

    # 步骤4: 相关性筛选
    filter_tool.filter_by_correlation(corr_threshold=0.5)

    # 步骤5: 创建最终组合
    filter_tool.create_final_portfolio()

    # 步骤6: 样本内外表现分析
    filter_tool.analyze_in_out_sample_performance(split_date="2025-05-01")

    # 步骤7: 可视化
    # filter_tool.visualize_correlation_matrix()

    # 步骤8: 保存结果
    filter_tool.save_results()

    print("\n筛选完成!")


if __name__ == "__main__":
    main()
