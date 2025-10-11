#!/usr/bin/env python3
"""
脚本功能：从每个目录下的所有结果文件中，提取每个return_window里BTCUSDT的IC绝对值最大和最小的json文件，
并保存到usefull目录下。
"""

import os
import json
import shutil
from pathlib import Path
from collections import defaultdict


def extract_best_results():
    # 基础路径
    base_dir = "/home/yinqiang/code/factor_tree_server/output/optimize_trades_fields_corr_30m_buy_sell"

    # 遍历所有子目录
    for subdir in os.listdir(base_dir):
        subdir_path = os.path.join(base_dir, subdir)
        if not os.path.isdir(subdir_path):
            continue

        print(f"处理目录: {subdir}")

        # 为每个子目录创建usefull子目录
        output_dir = os.path.join(base_dir, "usefull_both", subdir)
        os.makedirs(output_dir, exist_ok=True)

        # 存储该目录下每个(return_window, factor_wrap_func)组合的IC数据
        combo_data = defaultdict(list)

        # 统计信息
        total_files = 0
        valid_files = 0

        # 遍历该目录下的所有json文件
        for filename in os.listdir(subdir_path):
            if (not filename.endswith(".json")) or filename.endswith("metrics.json"):
                continue

            total_files += 1
            file_path = os.path.join(subdir_path, filename)

            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                # 提取return_window、factor_wrap_func、mom_window和所有标的的IC值
                return_window = data["params"]["return_window"]
                # factor_window = data["params"]["factor_window"]
                factor_wrap_func = data["params"]["factor_wrap_func"]
                direction = data["params"]["direction"]
                # if direction != "both":
                #     continue
                factor_quantile = data["params"]["factor_quantile"]
                # mom_window = data["params"]["mom_window"]

                # 获取IC和original_ic数据
                ic_metrics = data["result"]["metrics"]["ic"]
                original_ic_metrics = data["result"]["metrics"]["original_ic"]

                # 检查条件1: mom_window和return_window必须一致
                # if mom_window != return_window or mom_window != factor_window:
                #     continue
                if factor_wrap_func != "ts_mean":
                    continue
                if factor_quantile not in [0, 0.75]:
                    continue

                # 检查条件2: 所有标的的IC绝对值都大于对应的original_ic绝对值
                # 检查条件3: 所有资产的IC变化方向必须一致
                is_valid = True
                direction_consistent = True

                # 先检查所有标的的IC绝对值都大于original_ic绝对值
                for symbol in ["BTCUSDT", "ETHUSDT"]:
                    if symbol in ic_metrics and symbol in original_ic_metrics:
                        ic_value = ic_metrics[symbol]
                        original_ic_value = original_ic_metrics[symbol]
                        ic_abs = abs(ic_value)
                        original_ic_abs = abs(original_ic_value)

                        # 条件2: IC绝对值必须大于original_ic绝对值
                        if ic_abs <= original_ic_abs:
                            is_valid = False
                            break
                    else:
                        is_valid = False
                        break

                # 如果基本条件满足，再检查方向一致性
                if is_valid:
                    # 计算每个标的的IC变化方向
                    btc_increased = False
                    eth_increased = False

                    if "BTCUSDT" in ic_metrics and "BTCUSDT" in original_ic_metrics:
                        btc_ic = ic_metrics["BTCUSDT"]
                        btc_original = original_ic_metrics["BTCUSDT"]
                        # BTC的IC是否增大了（数值增大）
                        btc_increased = btc_ic > btc_original

                    if "ETHUSDT" in ic_metrics and "ETHUSDT" in original_ic_metrics:
                        eth_ic = ic_metrics["ETHUSDT"]
                        eth_original = original_ic_metrics["ETHUSDT"]
                        # ETH的IC是否增大了（数值增大）
                        eth_increased = eth_ic > eth_original

                    # 条件3: 所有资产的IC变化方向必须一致（都增大或都减小）
                    if btc_increased != eth_increased:
                        direction_consistent = False

                # 只有同时满足所有条件才认为有效
                if is_valid and direction_consistent:
                    valid_files += 1
                    combo_key = (return_window, factor_wrap_func)
                    combo_data[combo_key].append(
                        {
                            "file_path": file_path,
                            "filename": filename,
                            "ic": ic_metrics.get("BTCUSDT"),
                            "data": data,
                        }
                    )

            except (json.JSONDecodeError, KeyError, TypeError) as e:
                print(f"处理文件 {file_path} 时出错: {e}")
                continue

        # 为该目录下每个(return_window, factor_wrap_func)组合找到IC最大和最小的文件
        results = {}

        for combo_key, files in combo_data.items():
            if not files:
                continue

            return_window, factor_wrap_func = combo_key

            # 按IC值排序
            files_sorted = sorted(files, key=lambda x: x["ic"])

            # 最小值
            min_file = files_sorted[0]
            # 最大值
            max_file = files_sorted[-1]

            results[combo_key] = {"min": min_file, "max": max_file}

            print(
                f"  Return Window {return_window}, Factor Wrap Func {factor_wrap_func}:"
            )
            print(f"    最小IC: {min_file['ic']:.4f} (文件: {min_file['filename']})")
            print(f"    最大IC: {max_file['ic']:.4f} (文件: {max_file['filename']})")

        # 保存该目录的结果到对应的usefull子目录
        for combo_key, result in results.items():
            return_window, factor_wrap_func = combo_key

            # 保存最小IC的文件
            min_file = result["min"]
            min_output_path = os.path.join(
                output_dir,
                f"return_window_{return_window}_func_{factor_wrap_func}_min_ic_{min_file['filename']}",
            )
            shutil.copy2(min_file["file_path"], min_output_path)

            # 保存最大IC的文件
            max_file = result["max"]
            max_output_path = os.path.join(
                output_dir,
                f"return_window_{return_window}_func_{factor_wrap_func}_max_ic_{max_file['filename']}",
            )
            shutil.copy2(max_file["file_path"], max_output_path)

            print(
                f"    已保存 return_window {return_window}, func {factor_wrap_func} 的结果文件"
            )

        # 为该目录生成汇总报告
        summary_path = os.path.join(output_dir, "summary_report.txt")
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(f"{subdir} 目录 BTCUSDT IC分析报告\n")
            f.write("=" * 50 + "\n")
            f.write(
                "筛选条件:\n"
                "1. mom_window和return_window必须一致\n"
                "2. 所有标的(BTCUSDT+ETHUSDT)的IC绝对值都必须大于对应的original_ic绝对值\n"
                "3. 所有资产的IC变化方向必须一致(都增大或都减小)\n"
            )
            f.write("=" * 50 + "\n\n")

            for combo_key, result in results.items():
                return_window, factor_wrap_func = combo_key
                min_file = result["min"]
                max_file = result["max"]

                f.write(
                    f"Return Window: {return_window}, Factor Wrap Func: {factor_wrap_func}\n"
                )
                f.write(f"  最小IC: {min_file['ic']:.6f}\n")
                f.write(f"    文件: {min_file['filename']}\n")
                f.write(
                    f"    因子表达式: {min_file['data']['result']['factor_expression']}\n"
                )
                f.write(f"  最大IC: {max_file['ic']:.6f}\n")
                f.write(f"    文件: {max_file['filename']}\n")
                f.write(
                    f"    因子表达式: {max_file['data']['result']['factor_expression']}\n"
                )
                f.write("\n")

        print(f"  目录 {subdir} 处理完成！结果已保存到: {output_dir}")
        print(f"  汇总报告: {summary_path}")
        if total_files == 0:
            print("  没有处理任何文件")
            continue
        print(
            f"  总文件数: {total_files}, 有效文件数: {valid_files}, 筛选率: {valid_files/total_files*100:.1f}%"
        )
        print(
            f"  该目录处理了 {len(results)} 个不同的(return_window, factor_wrap_func)组合\n"
        )

    print("所有目录处理完成！")


if __name__ == "__main__":
    extract_best_results()
