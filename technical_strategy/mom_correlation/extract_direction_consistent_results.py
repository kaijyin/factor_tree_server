#!/usr/bin/env python3
"""
脚本功能：从每个字段目录下的所有json文件中，筛选出IC有70%都朝着同一个方向移动的参数，
并拷贝到usefull/字段/目录下。

筛选条件：
1. 计算所有标的中IC相对于original_ic的变化方向
2. 如果有70%及以上的标的IC朝着同一个方向移动，则认为该参数有效
3. 将有效的参数文件拷贝到对应的目录下
"""

import os
import json
import shutil
from pathlib import Path
from collections import defaultdict


def analyze_ic_direction_consistency(ic_metrics, original_ic_metrics, threshold=0.7):
    """
    分析IC变化方向的一致性

    Args:
        ic_metrics: 当前IC值字典
        original_ic_metrics: 原始IC值字典
        threshold: 一致性阈值（默认0.7即70%）

    Returns:
        tuple: (是否满足阈值, 朝正方向变化的比例, 朝负方向变化的比例, 总标的数)
    """
    if not ic_metrics or not original_ic_metrics:
        return False, 0, 0, 0

    # 获取共同的标的
    common_symbols = set(ic_metrics.keys()) & set(original_ic_metrics.keys())

    if len(common_symbols) == 0:
        return False, 0, 0, 0

    positive_direction_count = 0  # IC增大的标的数量
    negative_direction_count = 0  # IC减小的标的数量

    for symbol in common_symbols:
        ic_value = ic_metrics[symbol]
        original_ic_value = original_ic_metrics[symbol]

        # 计算IC的变化方向（数值变化）
        if ic_value > original_ic_value:
            positive_direction_count += 1
        elif ic_value < original_ic_value:
            negative_direction_count += 1
        # 相等的情况不计入任何方向

    total_count = len(common_symbols)
    positive_ratio = positive_direction_count / total_count if total_count > 0 else 0
    negative_ratio = negative_direction_count / total_count if total_count > 0 else 0

    # 判断是否有70%及以上朝着同一个方向
    direction_consistent = positive_ratio >= threshold or negative_ratio >= threshold

    return direction_consistent, positive_ratio, negative_ratio, total_count


def extract_direction_consistent_results():
    """提取IC方向一致的结果文件"""
    # 基础路径
    base_dir = "/home/yinqiang/code/factor_tree_server/output/optimize_trades_fields_corr_more_symbols"

    if not os.path.exists(base_dir):
        print(f"错误：基础目录不存在 {base_dir}")
        return

    # 遍历所有字段目录
    for field_dir in os.listdir(base_dir):
        field_dir_path = os.path.join(base_dir, field_dir)
        if not os.path.isdir(field_dir_path):
            continue

        print(f"处理字段目录: {field_dir}")

        # 创建输出目录
        output_dir = os.path.join(base_dir, "usefull", field_dir)
        os.makedirs(output_dir, exist_ok=True)

        # 统计信息
        total_files = 0
        valid_files = 0
        direction_stats = defaultdict(int)

        # 遍历该字段目录下的所有json文件
        for filename in os.listdir(field_dir_path):
            if not filename.endswith(".json"):
                continue

            total_files += 1
            file_path = os.path.join(field_dir_path, filename)

            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                # 获取参数信息
                params = data.get("params", {})
                result = data.get("result", {})
                metrics = result.get("metrics", {})

                ic_metrics = metrics.get("ic", {})
                original_ic_metrics = metrics.get("original_ic", {})

                # 分析IC方向一致性
                is_consistent, positive_ratio, negative_ratio, total_symbols = (
                    analyze_ic_direction_consistency(
                        ic_metrics, original_ic_metrics, threshold=0.7
                    )
                )

                if is_consistent and total_symbols >= 2:  # 至少要有2个标的
                    valid_files += 1

                    # 确定主要方向
                    main_direction = (
                        "positive" if positive_ratio > negative_ratio else "negative"
                    )
                    direction_stats[main_direction] += 1

                    # 生成输出文件名
                    direction_suffix = f"_pos{positive_ratio:.2f}_neg{negative_ratio:.2f}_total{total_symbols}"
                    output_filename = (
                        f"{os.path.splitext(filename)[0]}{direction_suffix}.json"
                    )
                    output_path = os.path.join(output_dir, output_filename)

                    # 拷贝文件
                    shutil.copy2(file_path, output_path)

                    print(f"  ✓ 有效文件: {filename}")
                    print(
                        f"    正方向比例: {positive_ratio:.2f}, 负方向比例: {negative_ratio:.2f}"
                    )
                    print(f"    总标的数: {total_symbols}, 主要方向: {main_direction}")
                    print(f"    已拷贝到: {output_filename}")

            except (json.JSONDecodeError, KeyError, TypeError) as e:
                print(f"  ❌ 处理文件 {filename} 时出错: {e}")
                continue

        # 生成该字段的汇总报告
        summary_path = os.path.join(output_dir, "direction_consistency_report.txt")
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(f"{field_dir} 字段 IC方向一致性分析报告\n")
            f.write("=" * 60 + "\n")
            f.write("筛选条件:\n")
            f.write("1. IC相对于original_ic的变化方向计算\n")
            f.write("2. 70%及以上的标的IC朝着同一个方向移动\n")
            f.write("3. 至少包含2个标的进行比较\n")
            f.write("=" * 60 + "\n\n")

            f.write(f"处理统计:\n")
            f.write(f"  总文件数: {total_files}\n")
            f.write(f"  有效文件数: {valid_files}\n")
            if total_files > 0:
                f.write(f"  筛选率: {valid_files/total_files*100:.1f}%\n")
            f.write(f"\n方向分布:\n")
            for direction, count in direction_stats.items():
                f.write(f"  {direction}方向: {count} 个文件\n")
            f.write("\n")

            # 如果有有效文件，分析各个文件的详细信息
            if valid_files > 0:
                f.write("有效文件详细信息:\n")
                f.write("-" * 40 + "\n")

                # 重新遍历有效文件获取详细信息
                for filename in os.listdir(output_dir):
                    if (
                        filename.endswith(".json")
                        and filename != "direction_consistency_report.txt"
                    ):
                        original_filename = filename.split("_pos")[0] + ".json"
                        original_path = os.path.join(field_dir_path, original_filename)

                        if os.path.exists(original_path):
                            try:
                                with open(original_path, "r", encoding="utf-8") as file:
                                    file_data = json.load(file)

                                params = file_data.get("params", {})
                                result = file_data.get("result", {})

                                f.write(f"文件: {original_filename}\n")
                                f.write(
                                    f"  因子表达式: {result.get('factor_expression', 'N/A')}\n"
                                )
                                f.write(
                                    f"  return_window: {params.get('return_window', 'N/A')}\n"
                                )
                                f.write(
                                    f"  factor_wrap_func: {params.get('factor_wrap_func', 'N/A')}\n"
                                )
                                f.write(
                                    f"  factor_quantile: {params.get('factor_quantile', 'N/A')}\n"
                                )
                                f.write(
                                    f"  direction: {params.get('direction', 'N/A')}\n"
                                )

                                # 提取方向信息
                                if "_pos" in filename:
                                    pos_ratio = filename.split("_pos")[1].split("_neg")[
                                        0
                                    ]
                                    neg_ratio = filename.split("_neg")[1].split(
                                        "_total"
                                    )[0]
                                    total_symbols = filename.split("_total")[1].split(
                                        ".json"
                                    )[0]
                                    f.write(f"  正方向比例: {pos_ratio}\n")
                                    f.write(f"  负方向比例: {neg_ratio}\n")
                                    f.write(f"  总标的数: {total_symbols}\n")

                                f.write("\n")

                            except Exception as e:
                                f.write(f"  读取文件详情失败: {e}\n\n")

        print(f"  字段 {field_dir} 处理完成！")
        print(f"    总文件数: {total_files}")
        print(f"    有效文件数: {valid_files}")
        if total_files > 0:
            print(f"    筛选率: {valid_files/total_files*100:.1f}%")
        print(f"    结果已保存到: {output_dir}")
        print(f"    汇总报告: {summary_path}")
        print(f"    方向分布: {dict(direction_stats)}")
        print("-" * 50)

    print("所有字段处理完成！")


def analyze_specific_field(field_name, threshold=0.7):
    """分析特定字段的IC方向一致性"""
    base_dir = "/home/yinqiang/code/factor_tree_server/output/optimize_trades_fields_corr_more_symbols"
    field_dir_path = os.path.join(base_dir, field_name)

    if not os.path.exists(field_dir_path):
        print(f"错误：字段目录不存在 {field_dir_path}")
        return

    print(f"分析字段: {field_name}")
    print(f"一致性阈值: {threshold*100}%")
    print("-" * 40)

    for filename in os.listdir(field_dir_path):
        if not filename.endswith(".json"):
            continue

        file_path = os.path.join(field_dir_path, filename)

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            ic_metrics = data["result"]["metrics"]["ic"]
            original_ic_metrics = data["result"]["metrics"]["original_ic"]

            is_consistent, positive_ratio, negative_ratio, total_symbols = (
                analyze_ic_direction_consistency(
                    ic_metrics, original_ic_metrics, threshold
                )
            )

            status = "✓" if is_consistent else "✗"
            main_direction = (
                "positive" if positive_ratio > negative_ratio else "negative"
            )

            print(f"{status} {filename}")
            print(f"    正方向: {positive_ratio:.2f}, 负方向: {negative_ratio:.2f}")
            print(f"    总标的: {total_symbols}, 主要方向: {main_direction}")

            if is_consistent:
                print(f"    因子表达式: {data['result']['factor_expression']}")
            print()

        except Exception as e:
            print(f"❌ {filename}: 处理失败 - {e}")


if __name__ == "__main__":
    extract_direction_consistent_results()
