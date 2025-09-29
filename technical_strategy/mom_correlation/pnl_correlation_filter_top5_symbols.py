#!/usr/bin/env python3
"""
新的PnL相关性筛选和组合脚本
每次取样本内sharpe最高的5个symbol，要求每个symbol的sharpe都大于阈值，
然后把pnl相加，组合为该参数下的pnl，再对该字段下每个满足条件的参数的pnl，
进行样本内相关性筛选，要求小于阈值的pnl，再相加组合成该字段最终的pnl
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
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from util.evaluate import PortfolioMetrics

warnings.filterwarnings("ignore")


class Top5SymbolsPnLCorrelationFilter:
    def __init__(self, base_dir: str):
        """
        初始化Top5 Symbols PnL相关性筛选器

        Args:
            base_dir: 基础目录路径
        """
        self.base_dir = Path(base_dir)
        self.qualified_params_by_field = {}  # 按字段存储符合条件的参数
        self.pnl_data_by_field = {}  # 按字段存储PnL数据
        self.sharpe_data_by_field = {}  # 按字段存储Sharpe数据
        self.field_portfolios = {}  # 存储每个字段的组合结果
        self.cache_file = f"{config.repositorydir}/top5_pnl_data_by_field.cache"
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

    def collect_qualified_params_by_field(
        self, min_sharpe: float = 1.0, top_k: int = 5, split_date: str = "2025-04-01"
    ):
        """
        按字段收集符合条件的参数（每个参数取样本内sharpe最高的top_k个symbol）

        Args:
            min_sharpe: 最小sharpe阈值
            top_k: 取top k个symbol
        """
        print(
            f"正在按字段收集符合条件的参数... (最小sharpe: {min_sharpe}, top-{top_k})"
        )

        # 遍历所有字段目录
        for field_dir in sorted(self.base_dir.iterdir()):
            if not field_dir.is_dir():
                continue

            field_name = field_dir.name
            print(f"\n处理字段: {field_name}")

            field_candidates = []

            # 遍历所有参数文件
            param_files = [
                f
                for f in field_dir.glob("*.json")
                if not f.name.endswith("metrics.json") and "_pos" in f.name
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

                    # 获取基础文件ID（去掉后缀）
                    file_id = param_file.stem.split("_pos")[0]

                    # 查找所有symbol的metrics文件
                    symbol_metrics_files = list(
                        field_dir.glob(f"{file_id}_pos*_*_metrics.json")
                    )

                    if len(symbol_metrics_files) == 0:
                        print(f"  跳过 {file_id}: 没有找到symbol metrics文件")
                        continue

                    # 收集每个symbol的sharpe数据
                    symbol_sharpe_data = {}
                    symbol_pnl_files = {}

                    for metrics_file in symbol_metrics_files:
                        try:
                            with open(metrics_file, "r", encoding="utf-8") as f:
                                metrics_data = json.load(f)

                            symbol = metrics_data.get("symbol", "")
                            if not symbol:
                                continue

                            # 检查对应的pnl文件是否存在
                            pnl_file = (
                                metrics_file.parent
                                / f"{metrics_file.stem.replace('_metrics', '_pnl')}.csv"
                            )
                            if not pnl_file.exists():
                                continue

                            # 读取PnL数据并计算样本内202401-202501的sharpe
                            pnl_df = pd.read_csv(
                                pnl_file, index_col=0, parse_dates=True
                            )

                            end_date = pd.Timestamp(split_date).tz_localize("UTC")

                            pnl_sample = pnl_df[(pnl_df.index < end_date)]

                            if len(pnl_sample) == 0:
                                continue

                            # 使用PortfolioMetrics计算样本内sharpe
                            pnl_df_sample = pd.DataFrame(
                                {"portfolio": pnl_sample.iloc[:, 0]}
                            )

                            portfolio = PortfolioMetrics(
                                sig=pnl_df_sample, pnl=pnl_df_sample
                            )
                            portfolio.calculate_sharpe_ratio()

                            sharpe = portfolio.metrics.get("Sharpe Ratio", 0)

                            symbol_sharpe_data[symbol] = sharpe
                            symbol_pnl_files[symbol] = str(pnl_file)

                        except Exception as e:
                            print(
                                f"    处理symbol metrics文件 {metrics_file} 时出错: {e}"
                            )
                            continue

                    # 选择sharpe最高的top_k个symbol，且都大于阈值
                    if len(symbol_sharpe_data) < top_k:
                        print(
                            f"  跳过 {file_id}: 只有 {len(symbol_sharpe_data)} 个symbol，少于 {top_k}"
                        )
                        continue

                    # 按sharpe排序，选择top_k
                    sorted_symbols = sorted(
                        symbol_sharpe_data.items(), key=lambda x: x[1], reverse=True
                    )
                    top_k_symbols = sorted_symbols[:top_k]

                    # 检查top_k个symbol的sharpe是否都大于阈值
                    if all(sharpe > min_sharpe for symbol, sharpe in top_k_symbols):
                        selected_symbols = [symbol for symbol, sharpe in top_k_symbols]
                        selected_sharpes = [sharpe for symbol, sharpe in top_k_symbols]
                        selected_pnl_files = [
                            symbol_pnl_files[symbol] for symbol in selected_symbols
                        ]

                        param_info = {
                            "field_name": field_name,
                            "file_id": file_id,
                            "params": params,
                            "result": result,
                            "selected_symbols": selected_symbols,
                            "selected_sharpes": selected_sharpes,
                            "selected_pnl_files": selected_pnl_files,
                            "avg_sharpe": np.mean(selected_sharpes),
                        }
                        field_candidates.append(param_info)
                        print(
                            f"  找到符合条件的参数: {file_id}, "
                            f"Top-{top_k} symbols: {selected_symbols}, "
                            f"Sharpes: {[f'{s:.4f}' for s in selected_sharpes]}, "
                            f"Avg Sharpe: {np.mean(selected_sharpes):.4f}"
                        )
                    else:
                        print(
                            f"  跳过 {file_id}: Top-{top_k} symbols的sharpe未全部大于阈值 {min_sharpe}"
                        )

                except Exception as e:
                    print(f"处理文件 {param_file} 时出错: {e}")
                    continue

            # 存储该字段的符合条件的参数
            if field_candidates:
                self.qualified_params_by_field[field_name] = {
                    candidate["file_id"]: candidate for candidate in field_candidates
                }
                print(
                    f"字段 {field_name} 找到 {len(field_candidates)} 个符合条件的参数"
                )
            else:
                print(f"字段 {field_name} 没有符合条件的参数")

        total_params = sum(
            len(params) for params in self.qualified_params_by_field.values()
        )
        print(
            f"\n总共找到 {total_params} 个符合条件的参数，分布在 {len(self.qualified_params_by_field)} 个字段中"
        )
        return total_params

    def load_pnl_data_by_field(self):
        """按字段加载PnL数据（每个参数组合top-k个symbols的PnL）"""
        print("\n正在按字段加载PnL数据...")

        for field_name, field_params in self.qualified_params_by_field.items():
            print(f"\n处理字段: {field_name}")

            # 生成缓存键
            cache_key = tuple(
                sorted(
                    (
                        param_id,
                        tuple(info["selected_symbols"]),
                        tuple(info["selected_pnl_files"]),
                        tuple(info["selected_sharpes"]),
                    )
                    for param_id, info in field_params.items()
                )
            )

            # 检查缓存
            if cache_key in self._pnl_cache:
                print(f"使用缓存的PnL数据...")
                cached_data = self._pnl_cache[cache_key]
                field_pnl_data = cached_data["pnl_data"].copy()
                field_sharpe_data = cached_data["sharpe_data"].copy()

                # 转换为DataFrame
                daily_pnl_df = pd.DataFrame(field_pnl_data).fillna(0)
                self.pnl_data_by_field[field_name] = daily_pnl_df
                self.sharpe_data_by_field[field_name] = field_sharpe_data
                print(f"从缓存加载 {len(daily_pnl_df.columns)} 个PnL序列")
                continue

            # 缓存未命中，重新加载数据
            print("缓存未命中，重新加载PnL数据...")
            field_pnl_data = {}
            field_sharpe_data = {}
            loaded_count = 0

            for param_id, info in field_params.items():
                try:
                    # 读取并组合top-k个symbols的PnL数据
                    combined_pnl = None

                    for symbol, pnl_file in zip(
                        info["selected_symbols"], info["selected_pnl_files"]
                    ):
                        pnl_df = pd.read_csv(pnl_file, index_col=0, parse_dates=True)

                        if isinstance(pnl_df, pd.DataFrame):
                            pnl_series = pnl_df.iloc[:, 0]
                        else:
                            pnl_series = pnl_df

                        if combined_pnl is None:
                            combined_pnl = pnl_series
                        else:
                            combined_pnl = combined_pnl + pnl_series

                    if combined_pnl is not None:
                        combined_pnl = combined_pnl.fillna(0)

                        # 存储组合后的PnL
                        field_pnl_data[param_id] = combined_pnl
                        field_sharpe_data[param_id] = info["avg_sharpe"]
                        loaded_count += 1

                        print(
                            f"加载 {param_id}: {len(combined_pnl)} 个数据点, "
                            f"组合 {len(info['selected_symbols'])} 个symbols, "
                            f"平均Sharpe={info['avg_sharpe']:.4f}"
                        )

                except Exception as e:
                    print(f"加载PnL文件 {param_id} 时出错: {e}")
                    continue

            # 存储到字段数据中
            self.pnl_data_by_field[field_name] = field_pnl_data
            self.sharpe_data_by_field[field_name] = field_sharpe_data

            # 将数据存入缓存并保存到文件
            if loaded_count > 0:
                self._pnl_cache[cache_key] = {
                    "pnl_data": field_pnl_data.copy(),
                    "sharpe_data": field_sharpe_data.copy(),
                }
                print(f"数据已缓存，缓存大小: {len(self._pnl_cache)}")
                self._save_cache_to_file()

            print(f"字段 {field_name} 成功加载 {len(field_pnl_data)} 个PnL序列")

    def resample_to_daily_by_field(self):
        """将每个字段的PnL数据resample到日频"""
        print("\n将每个字段的PnL数据resample到日频...")

        for field_name, field_pnl_data in self.pnl_data_by_field.items():
            print(f"\n处理字段: {field_name}")
            daily_pnl_data = {}

            for param_id, pnl_series in field_pnl_data.items():
                try:
                    # resample到日频，取每日的总和
                    daily_pnl = pnl_series.resample("1D").sum()
                    daily_pnl_data[param_id] = daily_pnl

                    print(f"{param_id}: {len(pnl_series)} -> {len(daily_pnl)} 个数据点")

                except Exception as e:
                    print(f"resample {param_id} 时出错: {e}")
                    continue

            # 转换为DataFrame
            daily_pnl_df = pd.DataFrame(daily_pnl_data).fillna(0)
            self.pnl_data_by_field[field_name] = daily_pnl_df
            print(f"字段 {field_name} 日频PnL DataFrame shape: {daily_pnl_df.shape}")

    def filter_by_correlation_by_field(self, corr_threshold: float = 0.5):
        """按字段进行相关性筛选，使用样本内数据（202401-202501）"""
        print(f"\n开始按字段进行相关性筛选，阈值: {corr_threshold}")

        # 定义样本内时间段
        start_date = pd.Timestamp("2024-01-01").tz_localize("UTC")
        end_date = pd.Timestamp("2025-01-31").tz_localize("UTC")

        for field_name, daily_pnl_df in self.pnl_data_by_field.items():
            print(f"\n处理字段: {field_name}")

            if not isinstance(daily_pnl_df, pd.DataFrame):
                print(f"字段 {field_name} 数据格式错误，跳过")
                continue

            # 筛选样本内数据用于相关性计算
            in_sample_mask = (daily_pnl_df.index >= start_date) & (
                daily_pnl_df.index <= end_date
            )
            in_sample_pnl_df = daily_pnl_df[in_sample_mask]

            print(f"样本内数据点数: {len(in_sample_pnl_df)}")

            if len(in_sample_pnl_df) == 0:
                print(f"字段 {field_name} 没有样本内数据，跳过")
                continue

            # 计算样本内数据的相关性矩阵
            corr_matrix = in_sample_pnl_df.corr()

            # 筛选逻辑：如果相关性大于阈值，选择sharpe大的那个
            remove_params = set()

            for param1 in daily_pnl_df.columns:
                if param1 in remove_params:
                    continue

                for param2 in daily_pnl_df.columns:
                    if param1 == param2 or param2 in remove_params:
                        continue

                    if abs(corr_matrix[param1][param2]) > corr_threshold:
                        # 比较sharpe，保留较大的
                        sharpe1 = self.sharpe_data_by_field[field_name][param1]
                        sharpe2 = self.sharpe_data_by_field[field_name][param2]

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
            selected_params = list(set(daily_pnl_df.columns) - remove_params)

            print(f"字段 {field_name} 筛选结果:")
            print(f"原始参数数: {len(daily_pnl_df.columns)}")
            print(f"移除参数数: {len(remove_params)}")
            print(f"保留参数数: {len(selected_params)}")

            print(f"保留的参数:")
            for param in sorted(selected_params):
                print(
                    f"  {param}: Sharpe={self.sharpe_data_by_field[field_name][param]:.4f}"
                )

            # 生成筛选后的PnL DataFrame
            filtered_pnl_df = daily_pnl_df[selected_params]
            self.pnl_data_by_field[field_name] = filtered_pnl_df

    def create_field_portfolios(self):
        """为每个字段创建等权组合"""
        print("\n为每个字段创建等权组合...")

        for field_name, filtered_pnl_df in self.pnl_data_by_field.items():
            print(f"\n处理字段: {field_name}")

            if not isinstance(filtered_pnl_df, pd.DataFrame):
                print(f"字段 {field_name} 数据格式错误，跳过")
                continue

            if filtered_pnl_df.empty:
                print(f"字段 {field_name} 没有数据，跳过")
                continue

            # 等权相加
            field_portfolio = filtered_pnl_df.mean(axis=1)
            self.field_portfolios[field_name] = field_portfolio

            print(f"字段 {field_name} 组合PnL统计:")
            print(f"参数组合数: {len(filtered_pnl_df.columns)}")
            print(f"数据点数: {len(field_portfolio)}")
            print(
                f"时间范围: {field_portfolio.index.min()} 到 {field_portfolio.index.max()}"
            )

    def analyze_field_performance(self, split_date: str = "2025-02-01"):
        """分析每个字段的样本内外表现"""
        print(f"\n分析每个字段的样本内外表现，分割日期: {split_date}")

        split_timestamp = pd.Timestamp(split_date).tz_localize("UTC")
        field_results = {}

        for field_name, field_portfolio in self.field_portfolios.items():
            print(f"\n=== 字段: {field_name} ===")

            # 样本内: 202401-split_date
            in_sample_mask = field_portfolio.index < split_timestamp
            in_sample_pnl = field_portfolio[in_sample_mask]

            # 样本外: split_date-end
            out_sample_mask = field_portfolio.index >= split_timestamp
            out_sample_pnl = field_portfolio[out_sample_mask]

            print(f"样本内数据点数: {len(in_sample_pnl)}")
            print(f"样本外数据点数: {len(out_sample_pnl)}")

            # 计算样本内表现
            in_sample_metrics = {}
            if len(in_sample_pnl) > 0:
                in_sample_df = pd.DataFrame({"portfolio": in_sample_pnl})
                in_sample_port = PortfolioMetrics(sig=in_sample_df, pnl=in_sample_df)
                in_sample_port.calculate_all_metrics()
                in_sample_metrics = in_sample_port.metrics

                print(f"\n样本内表现 (2024-01-01 至 {split_date}):")
                for metric, value in in_sample_metrics.items():
                    print(f"  {metric}: {value}")

            # 计算样本外表现
            out_sample_metrics = {}
            if len(out_sample_pnl) > 0:
                out_sample_df = pd.DataFrame({"portfolio": out_sample_pnl})
                out_sample_port = PortfolioMetrics(sig=out_sample_df, pnl=out_sample_df)
                out_sample_port.calculate_all_metrics()
                out_sample_metrics = out_sample_port.metrics

                print(f"\n样本外表现 ({split_date} 至结束):")
                for metric, value in out_sample_metrics.items():
                    print(f"  {metric}: {value}")

            # 整体表现
            overall_df = pd.DataFrame({"portfolio": field_portfolio})
            overall_port = PortfolioMetrics(sig=overall_df, pnl=overall_df)
            overall_port.calculate_all_metrics()
            overall_metrics = overall_port.metrics

            print(f"\n整体表现:")
            for metric, value in overall_metrics.items():
                print(f"  {metric}: {value}")

            field_results[field_name] = {
                "in_sample_metrics": in_sample_metrics,
                "out_sample_metrics": out_sample_metrics,
                "overall_metrics": overall_metrics,
                "portfolio": field_portfolio,
                "param_count": len(self.pnl_data_by_field[field_name].columns),
            }

        return field_results

    def plot_field_performance(
        self,
        field_results: Dict,
        split_date: str = "2025-02-01",
        min_sharpe: float = 1.0,
        corr_threshold: float = 0.5,
        top_k: int = 5,
    ):
        """绘制每个字段的表现图表"""
        print(f"\n绘制每个字段的表现图表...")

        split_timestamp = pd.Timestamp(split_date).tz_localize("UTC")
        n_fields = len(field_results)

        if n_fields == 0:
            print("没有字段数据可以绘制")
            return

        # 创建子图布局
        fig, axes = plt.subplots(n_fields, 2, figsize=(20, 5 * n_fields))
        if n_fields == 1:
            axes = axes.reshape(1, -1)

        # 设置总标题
        fig.suptitle(
            f"Top-{top_k} Symbols Field Performance Comparison\n"
            f"Min Sharpe: {min_sharpe}, Correlation Threshold: {corr_threshold}, "
            f"Split Date: {split_date}",
            fontsize=16,
            fontweight="bold",
            y=0.98,
        )

        for i, (field_name, results) in enumerate(field_results.items()):
            portfolio = results["portfolio"]
            in_sample_metrics = results["in_sample_metrics"]
            out_sample_metrics = results["out_sample_metrics"]
            overall_metrics = results["overall_metrics"]
            param_count = results["param_count"]

            # 子图1: 累计收益曲线
            ax1 = axes[i, 0]
            cumulative = portfolio.cumsum()
            ax1.plot(cumulative.index, cumulative.values, linewidth=2, color="blue")
            ax1.axvline(
                x=split_timestamp,
                color="red",
                linestyle="--",
                alpha=0.7,
                label=f'Split Point: {split_timestamp.strftime("%Y-%m-%d")}',
            )
            ax1.set_title(f"Field {field_name} - Cumulative Returns")
            ax1.set_xlabel("Time")
            ax1.set_ylabel("Cumulative PnL")
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            # 子图2: 指标对比
            ax2 = axes[i, 1]
            ax2.axis("off")

            # 准备指标文本
            metrics_text = []
            metrics_text.append(f"=== Field: {field_name} ===")
            metrics_text.append(f"Parameter Combinations: {param_count}")
            metrics_text.append(f"Top-{top_k} Symbols per Parameter")
            metrics_text.append("")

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

            # 在右侧面板显示指标
            y_pos = 0.98
            for line in metrics_text:
                if line.startswith("==="):
                    ax2.text(
                        0.02,
                        y_pos,
                        line,
                        transform=ax2.transAxes,
                        fontsize=16,
                        fontweight="bold",
                        verticalalignment="top",
                    )
                    y_pos -= 0.050
                elif line == "":
                    y_pos -= 0.030
                else:
                    ax2.text(
                        0.02,
                        y_pos,
                        line,
                        transform=ax2.transAxes,
                        fontsize=14,
                        verticalalignment="top",
                    )
                    y_pos -= 0.040

        plt.tight_layout()
        plt.savefig(
            "top5_symbols_field_performance_comparison.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.show()

    def save_results(self, output_dir: str = "top5_symbols_correlation_filter_results"):
        """保存筛选结果"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        # 保存每个字段的组合PnL
        for field_name, portfolio in self.field_portfolios.items():
            portfolio.to_csv(
                output_path / f"{field_name}_top5_portfolio_pnl.csv",
                encoding="utf-8-sig",
            )

        # 保存筛选结果摘要
        summary = {
            "field_summary": {},
            "total_fields": len(self.field_portfolios),
        }

        for field_name, portfolio in self.field_portfolios.items():
            field_info = self.qualified_params_by_field.get(field_name, {})

            field_summary = {
                "selected_parameters": list(self.pnl_data_by_field[field_name].columns),
                "parameter_count": len(self.pnl_data_by_field[field_name].columns),
                "portfolio_length": len(portfolio),
                "time_range": {
                    "start": str(portfolio.index.min()),
                    "end": str(portfolio.index.max()),
                },
                "parameter_details": {},
            }

            # 添加每个参数的详细信息
            for param_id, param_info in field_info.items():
                if param_id in self.pnl_data_by_field[field_name].columns:
                    field_summary["parameter_details"][param_id] = {
                        "selected_symbols": param_info["selected_symbols"],
                        "selected_sharpes": param_info["selected_sharpes"],
                        "avg_sharpe": param_info["avg_sharpe"],
                    }

            summary["field_summary"][field_name] = field_summary

        with open(
            output_path / "top5_symbols_filter_summary.json", "w", encoding="utf-8"
        ) as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"\n结果已保存到: {output_path}")


def main():
    """主函数"""
    base_dir = "/home/yinqiang/code/factor_tree_server/output/optimize_trades_fields_corr_more_symbols/usefull"

    # 创建筛选器
    filter_tool = Top5SymbolsPnLCorrelationFilter(base_dir)
    min_sharpe = 1
    corr_threshold = 0.8
    split_date = "2025-05-01"
    top_k = 8

    # 步骤1: 按字段收集符合条件的参数（每个参数取样本内sharpe最高的top_k个symbol）
    filter_tool.collect_qualified_params_by_field(
        min_sharpe=min_sharpe, top_k=top_k, split_date=split_date
    )

    # 步骤2: 按字段加载PnL数据（组合top_k个symbols的PnL）
    filter_tool.load_pnl_data_by_field()

    # 步骤3: 按字段resample到日频
    filter_tool.resample_to_daily_by_field()

    # 步骤4: 按字段进行相关性筛选
    filter_tool.filter_by_correlation_by_field(corr_threshold=corr_threshold)

    # 步骤5: 为每个字段创建组合
    filter_tool.create_field_portfolios()

    # 步骤6: 分析每个字段的样本内外表现
    field_results = filter_tool.analyze_field_performance(split_date=split_date)

    # 步骤7: 绘制每个字段的表现图表
    filter_tool.plot_field_performance(
        field_results,
        split_date=split_date,
        min_sharpe=min_sharpe,
        corr_threshold=corr_threshold,
        top_k=top_k,
    )

    # 步骤8: 保存结果
    filter_tool.save_results()

    print(f"\nTop-{top_k} Symbols按字段筛选完成!")


if __name__ == "__main__":
    main()
