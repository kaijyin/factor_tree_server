#!/usr/bin/env python3
"""
基于sample.ipynb的PnL相关性筛选逻辑，应用到rerun_useful_params.py的结果
对不同字段和function取sharpe最大的组合，筛选相关性低于0.5的因子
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
import seaborn as sns
from collections import defaultdict

# 添加模块路径
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
import config
from util.evaluate import PortfolioMetrics


class PnLCorrelationFilter:
    def __init__(self, base_dir: str):
        """
        初始化PnL相关性筛选器

        Args:
            base_dir: 基础目录路径
        """
        self.base_dir = Path(base_dir)
        self.field_func_best = {}  # 存储每个字段+function的最佳参数组合
        self.pnl_data = {}  # 存储PnL数据
        self.sharpe_data = {}  # 存储Sharpe数据
        self.cache_file = f"{config.repositorydir}/pnl_data.cache"  # 缓存文件路径
        self._pnl_cache = {}  # 内存缓存
        self._load_cache_from_file()  # 启动时加载缓存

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

    def collect_best_combinations(self, filter_key: str = "factor_func"):
        """
        收集最佳sharpe组合

        Args:
            filter_key: 筛选粒度
                - "factor": 每个因子字段只取sharpe最高的一个（不考虑function）
                - "factor_func": 每个因子字段+function组合取sharpe最高的一个
        """
        print(f"正在收集所有原始结果... (筛选模式: {filter_key})")

        all_candidates = []  # 存储所有候选文件信息

        # 遍历所有字段目录
        for field_dir in sorted(self.base_dir.iterdir()):
            if not field_dir.is_dir():
                continue

            field_name = field_dir.name
            useful_dir = field_dir / "useful"

            if not useful_dir.exists():
                print(f"跳过 {field_name}: 没有useful目录")
                continue

            # 遍历所有原始结果文件（不是rerun_开头的）
            original_files = [
                f for f in useful_dir.glob("*.json") if not f.name.startswith("rerun_")
            ]
            if not original_files:
                print(f"跳过 {field_name}: 没有原始结果文件")
                continue

            print(f"处理字段: {field_name}, 找到 {len(original_files)} 个原始文件")

            for original_file in original_files:
                try:
                    with open(original_file, "r", encoding="utf-8") as f:
                        data = json.load(f)

                    params = data.get("params", {})
                    result = data.get("result", {})
                    metrics = result.get("metrics", {})

                    factor_name = params.get("factor_name", field_name)
                    factor_wrap_func = params.get("factor_wrap_func", "none")
                    factor_window = params.get("factor_window", "N/A")
                    sharpe_ratio = metrics.get("Sharpe Ratio", 0)

                    # 检查对应的pnl文件是否存在
                    file_id = original_file.stem
                    pnl_file = useful_dir / f"{file_id}_pnl.csv"

                    if not pnl_file.exists():
                        print(f"警告: 找不到对应的pnl文件: {pnl_file}")
                        continue

                    file_info = {
                        "field_name": factor_name,
                        "function": factor_wrap_func,
                        "window": factor_window,
                        "file_id": file_id,
                        "pnl_file": str(pnl_file),
                        "sharpe": sharpe_ratio,
                        "params": params,
                        "result": result,
                    }

                    all_candidates.append(file_info)

                except Exception as e:
                    print(f"处理文件 {original_file} 时出错: {e}")
                    continue

        # 根据filter_key进行筛选
        if filter_key == "factor":
            # 每个因子字段只取sharpe最高的一个
            factor_best = {}  # {factor_name: file_info}

            for candidate in all_candidates:
                factor_name = candidate["field_name"]
                sharpe = candidate["sharpe"]

                if (
                    factor_name not in factor_best
                    or sharpe > factor_best[factor_name]["sharpe"]
                ):
                    factor_best[factor_name] = candidate

            # 转换为原有格式
            for factor_name, best_info in factor_best.items():
                key = (factor_name, best_info["function"])
                self.field_func_best[key] = best_info

            print(f"\n找到 {len(all_candidates)} 个候选文件")
            print(f"按因子筛选后保留 {len(factor_best)} 个最佳组合")

        elif filter_key == "factor_func":
            # 每个因子字段+function组合取sharpe最高的一个
            field_func_candidates = defaultdict(list)

            for candidate in all_candidates:
                factor_name = candidate["field_name"]
                function = candidate["function"]
                sharpe = candidate["sharpe"]
                key = (factor_name, function)
                field_func_candidates[key].append((sharpe, candidate))

            # 选择每个字段+function组合的最佳sharpe
            for key, candidates in field_func_candidates.items():
                candidates.sort(key=lambda x: x[0], reverse=True)
                best_sharpe, best_info = candidates[0]
                self.field_func_best[key] = best_info

            print(f"\n找到 {len(all_candidates)} 个候选文件")
            print(f"按因子+函数筛选后保留 {len(field_func_candidates)} 个最佳组合")

        else:
            raise ValueError(
                f"不支持的filter_key: {filter_key}，请使用 'factor' 或 'factor_func'"
            )

        # 输出选择的组合
        for key, best_info in sorted(self.field_func_best.items()):
            field_name, func_name = key
            print(
                f"{field_name:>20} + {func_name:>15}: Sharpe={best_info['sharpe']:.4f}, "
                f"window={best_info['window']}, file_id={best_info['file_id']}"
            )

        print(f"\n总共选择了 {len(self.field_func_best)} 个最佳组合")

    def load_pnl_data(self):
        """加载所有选中组合的PnL数据，带缓存机制"""
        print("\n正在加载PnL数据...")

        # 生成缓存键，基于当前选中的组合
        cache_key = tuple(
            sorted(
                (key, info["pnl_file"], info["sharpe"], info["window"])
                for key, info in self.field_func_best.items()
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

        for key, info in self.field_func_best.items():
            field_name, func_name = key
            pnl_file = info["pnl_file"]

            try:
                # 读取PnL数据
                pnl_df = pd.read_csv(pnl_file, index_col=0, parse_dates=True)
                if isinstance(pnl_df, pd.DataFrame):
                    pnl_df = pnl_df.iloc[:, 0]  # 取第一列

                # 生成组合标识符
                combo_id = f"{field_name}-{func_name}-{info['window']}"

                self.pnl_data[combo_id] = pnl_df.fillna(0)
                self.sharpe_data[combo_id] = info["sharpe"]
                loaded_count += 1

                print(
                    f"加载 {combo_id}: {len(pnl_df)} 个数据点, Sharpe={info['sharpe']:.4f}"
                )

            except Exception as e:
                print(f"加载PnL文件 {pnl_file} 时出错: {e}")
                continue

        # 将数据存入缓存并保存到文件
        if loaded_count > 0:
            self._pnl_cache[cache_key] = {
                "pnl_data": self.pnl_data.copy(),
                "sharpe_data": self.sharpe_data.copy(),
            }
            print(f"数据已缓存，缓存大小: {len(self._pnl_cache)}")
            self._save_cache_to_file()  # 保存到文件

        print(f"\n成功加载 {len(self.pnl_data)} 个PnL序列")

    def resample_to_daily(self):
        """将PnL数据resample到日频"""
        print("\n将PnL数据resample到日频...")

        daily_pnl_data = {}

        for combo_id, pnl_series in self.pnl_data.items():
            try:
                # resample到日频，取每日的总和
                daily_pnl = pnl_series.resample("1D").sum()
                daily_pnl_data[combo_id] = daily_pnl

                print(f"{combo_id}: {len(pnl_series)} -> {len(daily_pnl)} 个数据点")

            except Exception as e:
                print(f"resample {combo_id} 时出错: {e}")
                continue

        # 转换为DataFrame
        self.daily_pnl_df = pd.DataFrame(daily_pnl_data).fillna(0)
        print(f"\n日频PnL DataFrame shape: {self.daily_pnl_df.shape}")

    def filter_by_correlation(self, corr_threshold: float = 0.5):
        """根据相关性筛选因子"""
        print(f"\n开始相关性筛选，阈值: {corr_threshold}")

        if not hasattr(self, "daily_pnl_df"):
            print("错误: 请先调用resample_to_daily()方法")
            return

        # 计算相关性矩阵
        corr_matrix = self.daily_pnl_df.corr()

        # 筛选逻辑：如果相关性大于阈值，选择sharpe大的那个
        remove_combos = set()

        for combo1 in self.daily_pnl_df.columns:
            if combo1 in remove_combos:
                continue

            for combo2 in self.daily_pnl_df.columns:
                if combo1 == combo2 or combo2 in remove_combos:
                    continue

                if abs(corr_matrix[combo1][combo2]) > corr_threshold:
                    # 比较sharpe，保留较大的
                    sharpe1 = self.sharpe_data[combo1]
                    sharpe2 = self.sharpe_data[combo2]

                    if sharpe1 > sharpe2:
                        remove_combos.add(combo2)
                        print(
                            f"移除 {combo2} (Sharpe={sharpe2:.4f}) vs 保留 {combo1} (Sharpe={sharpe1:.4f}), "
                            f"相关性={corr_matrix[combo1][combo2]:.4f}"
                        )
                    else:
                        remove_combos.add(combo1)
                        print(
                            f"移除 {combo1} (Sharpe={sharpe1:.4f}) vs 保留 {combo2} (Sharpe={sharpe2:.4f}), "
                            f"相关性={corr_matrix[combo1][combo2]:.4f}"
                        )
                        break

        # 保留的组合
        self.selected_combos = list(set(self.daily_pnl_df.columns) - remove_combos)

        print(f"\n筛选结果:")
        print(f"原始组合数: {len(self.daily_pnl_df.columns)}")
        print(f"移除组合数: {len(remove_combos)}")
        print(f"保留组合数: {len(self.selected_combos)}")

        print(f"\n保留的组合:")
        for combo in sorted(self.selected_combos):
            print(f"  {combo}: Sharpe={self.sharpe_data[combo]:.4f}")

        # 生成筛选后的PnL DataFrame
        self.filtered_pnl_df = self.daily_pnl_df[self.selected_combos]

        return self.selected_combos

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

        # 样本内: 202404-202504
        in_sample_mask = self.final_pnl.index < split_timestamp
        in_sample_pnl = self.final_pnl[in_sample_mask]

        # 样本外: 202504-202507
        out_sample_mask = self.final_pnl.index >= split_timestamp
        out_sample_pnl = self.final_pnl[out_sample_mask]

        print(f"样本内数据点数: {len(in_sample_pnl)}")
        print(f"样本外数据点数: {len(out_sample_pnl)}")

        # 计算样本内表现
        if len(in_sample_pnl) > 0:
            in_sample_df = pd.DataFrame({"portfolio": in_sample_pnl})
            in_sample_port = PortfolioMetrics(sig=in_sample_df, pnl=in_sample_df)
            in_sample_port.calculate_all_metrics()

            print(f"\n样本内表现 (202404-202504):")
            for metric, value in in_sample_port.metrics.items():
                print(f"  {metric}: {value}")

        # 计算样本外表现
        if len(out_sample_pnl) > 0:
            out_sample_df = pd.DataFrame({"portfolio": out_sample_pnl})
            out_sample_port = PortfolioMetrics(sig=out_sample_df, pnl=out_sample_df)
            out_sample_port.calculate_all_metrics()

            print(f"\n样本外表现 (202504-202507):")
            for metric, value in out_sample_port.metrics.items():
                print(f"  {metric}: {value}")

        overall_port = PortfolioMetrics(sig=self.final_pnl_df, pnl=self.final_pnl_df)
        overall_port.calculate_all_metrics()
        overall_port.draw_curve()

        print(f"\n整体表现:")
        for metric, value in overall_port.metrics.items():
            print(f"  {metric}: {value}")

        # 绘制样本内外PnL图表，传入已计算的指标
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

        # 比较关键指标
        if len(in_sample_pnl) > 0 and len(out_sample_pnl) > 0:
            print(f"\n样本内外表现对比:")
            in_sharpe = in_sample_port.metrics.get("Sharpe Ratio", 0)
            out_sharpe = out_sample_port.metrics.get("Sharpe Ratio", 0)
            in_return = in_sample_port.metrics.get("Annualized Return", 0)
            out_return = out_sample_port.metrics.get("Annualized Return", 0)

            print(
                f"  Sharpe Ratio: 样本内={in_sharpe:.4f}, 样本外={out_sharpe:.4f}, 差异={out_sharpe-in_sharpe:.4f}"
            )
            print(
                f"  Annual Return: 样本内={in_return:.4f}, 样本外={out_return:.4f}, 差异={out_return-in_return:.4f}"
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
        """绘制样本内外PnL对比图，右侧显示指标"""

        # 创建图形，使用GridSpec来控制布局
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
        ax_metrics.axis("off")  # 关闭坐标轴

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
            metrics_text.append(
                f"BPs Return: {overall_metrics.get('BPs Return', 0):.1f}"
            )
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
            metrics_text.append(
                f"BPs Return: {in_sample_metrics.get('BPs Return', 0):.1f}"
            )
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
            metrics_text.append(
                f"BPs Return: {out_sample_metrics.get('BPs Return', 0):.1f}"
            )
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

        # 在右侧面板显示指标，更紧凑的布局
        y_pos = 0.98
        for line in metrics_text:
            if line.startswith("==="):
                # 标题用粗体，稍微减小字体
                ax_metrics.text(
                    0.02,
                    y_pos,
                    line,
                    transform=ax_metrics.transAxes,
                    fontsize=12,
                    fontweight="bold",
                    verticalalignment="top",
                )
                y_pos -= 0.025  # 标题后的间距稍小
            elif line == "":
                # 空行间距更小
                y_pos -= 0.015
            else:
                # 普通指标，减小字体和间距
                ax_metrics.text(
                    0.02,
                    y_pos,
                    line,
                    transform=ax_metrics.transAxes,
                    fontsize=12,
                    verticalalignment="top",
                )
                y_pos -= 0.025  # 减小行间距

        plt.savefig("in_out_sample_pnl.png", dpi=300, bbox_inches="tight")
        # plt.show()

        # 输出统计信息
        print(f"\n样本内外PnL统计对比:")
        if len(in_sample_pnl) > 0:
            print(f"样本内:")
            print(f"  累计收益: {in_sample_pnl.sum():.4f}")
            print(f"  日均收益: {in_sample_pnl.mean():.6f}")
            print(f"  收益标准差: {in_sample_pnl.std():.6f}")
            print(f"  最大单日收益: {in_sample_pnl.max():.6f}")
            print(f"  最小单日收益: {in_sample_pnl.min():.6f}")

        if len(out_sample_pnl) > 0:
            print(f"样本外:")
            print(f"  累计收益: {out_sample_pnl.sum():.4f}")
            print(f"  日均收益: {out_sample_pnl.mean():.6f}")
            print(f"  收益标准差: {out_sample_pnl.std():.6f}")
            print(f"  最大单日收益: {out_sample_pnl.max():.6f}")
            print(f"  最小单日收益: {out_sample_pnl.min():.6f}")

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
        plt.title("Correlation Matrix of All Combinations (Daily PnL)")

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
            plt.title("Correlation Matrix of Filtered Combinations (Daily PnL)")

        plt.tight_layout()
        plt.savefig("correlation_matrix.png", dpi=300, bbox_inches="tight")

    def save_results(self, output_dir: str = "correlation_filter_results"):
        """保存筛选结果"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        # 保存最终组合PnL
        if hasattr(self, "final_pnl"):
            self.final_pnl.to_csv(
                output_path / "final_portfolio_pnl.csv", encoding="utf-8-sig"
            )

        # 保存筛选后的所有组合PnL
        if hasattr(self, "filtered_pnl_df"):
            self.filtered_pnl_df.to_csv(
                output_path / "filtered_combinations_pnl.csv", encoding="utf-8-sig"
            )

        # 保存筛选结果摘要
        if hasattr(self, "selected_combos"):
            summary = {
                "selected_combinations": self.selected_combos,
                "combination_sharpe": {
                    combo: self.sharpe_data[combo] for combo in self.selected_combos
                },
                "total_combinations": (
                    len(self.daily_pnl_df.columns)
                    if hasattr(self, "daily_pnl_df")
                    else 0
                ),
                "selected_count": len(self.selected_combos),
            }

            with open(output_path / "filter_summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"\n结果已保存到: {output_path}")


def main():
    """主函数"""
    base_dir = (
        "/home/yinqiang/code/factor_tree_server/output/optimize_trades_fields_upgrade"
    )

    # 创建筛选器
    filter_tool = PnLCorrelationFilter(base_dir)

    # 步骤1: 收集最佳组合
    # filter_key="factor": 每个因子字段只取sharpe最高的一个
    # filter_key="factor_func": 每个因子字段+function组合取sharpe最高的一个
    filter_tool.collect_best_combinations(filter_key="factor_func")

    # 步骤2: 加载PnL数据
    filter_tool.load_pnl_data()

    # 步骤3: resample到日频
    filter_tool.resample_to_daily()

    # 步骤4: 相关性筛选
    filter_tool.filter_by_correlation(corr_threshold=0.8)

    # 步骤5: 创建最终组合
    filter_tool.create_final_portfolio()

    # 步骤6: 样本内外表现分析
    filter_tool.analyze_in_out_sample_performance(split_date="2025-05-01")

    # 步骤7: 可视化
    filter_tool.visualize_correlation_matrix()

    # 步骤8: 保存结果
    filter_tool.save_results()

    print("\n筛选完成!")


if __name__ == "__main__":
    main()
