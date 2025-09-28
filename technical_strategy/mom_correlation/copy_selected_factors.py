#!/usr/bin/env python3
"""
脚本用于查找符合条件的因子数据并拷贝到指定目录
条件：factor_quantile为0或0.75，factor_wrap_func为ts_mean
"""

import os
import json
import shutil
import glob
from pathlib import Path


def find_and_copy_selected_factors():
    """查找并拷贝符合条件的因子数据"""

    # 源目录和目标目录
    source_dir = "/home/yinqiang/code/factor_tree_server/output/optimize_trades_fields_corr/usefull"
    target_base_dir = "/home/yinqiang/code/factor_tree_server/output/copy"

    # 创建目标目录
    os.makedirs(target_base_dir, exist_ok=True)

    # 统计信息
    total_found = 0
    total_copied = 0

    # 遍历所有因子目录
    for factor_dir in os.listdir(source_dir):
        factor_path = os.path.join(source_dir, factor_dir)
        if not os.path.isdir(factor_path):
            continue

        print(f"\n处理因子目录: {factor_dir}")

        # 查找所有.json文件（原始参数文件）
        json_files = glob.glob(os.path.join(factor_path, "*.json"))

        for json_file in json_files:
            # 跳过metrics.json文件，只处理原始参数文件
            if "_metrics.json" in json_file:
                continue

            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    data = json.load(f)

                # 检查条件：factor_quantile为0或0.75，factor_wrap_func为ts_mean
                params = data.get("params", {})
                factor_quantile = params.get("factor_quantile")
                factor_wrap_func = params.get("factor_wrap_func")

                if factor_quantile in [0, 0.75] and factor_wrap_func == "ts_mean":
                    total_found += 1
                    print(f"  找到符合条件的因子: {os.path.basename(json_file)}")
                    print(f"    factor_quantile: {factor_quantile}")
                    print(f"    factor_wrap_func: {factor_wrap_func}")

                    # 创建目标目录
                    target_factor_dir = os.path.join(target_base_dir, factor_dir)
                    os.makedirs(target_factor_dir, exist_ok=True)

                    # 拷贝原始参数文件
                    target_json_file = os.path.join(
                        target_factor_dir, os.path.basename(json_file)
                    )
                    shutil.copy2(json_file, target_json_file)
                    total_copied += 1

                    # 查找对应的metrics和png文件
                    base_name = os.path.basename(json_file).replace(".json", "")

                    # 拷贝BTC和ETH的metrics和png文件
                    for symbol in ["BTCUSDT", "ETHUSDT"]:
                        # 拷贝metrics文件
                        metrics_file = f"{base_name}_{symbol}_metrics.json"
                        source_metrics = os.path.join(factor_path, metrics_file)
                        if os.path.exists(source_metrics):
                            target_metrics = os.path.join(
                                target_factor_dir, metrics_file
                            )
                            shutil.copy2(source_metrics, target_metrics)
                            total_copied += 1

                        # 拷贝PNL图片文件
                        png_file = f"{base_name}_{symbol}.png"
                        source_png = os.path.join(factor_path, png_file)
                        if os.path.exists(source_png):
                            target_png = os.path.join(target_factor_dir, png_file)
                            shutil.copy2(source_png, target_png)
                            total_copied += 1

                        # 拷贝PNL CSV文件
                        csv_file = f"{base_name}_{symbol}_pnl.csv"
                        source_csv = os.path.join(factor_path, csv_file)
                        if os.path.exists(source_csv):
                            target_csv = os.path.join(target_factor_dir, csv_file)
                            shutil.copy2(source_csv, target_csv)
                            total_copied += 1

                    print(f"    已拷贝到: {target_factor_dir}")

            except Exception as e:
                print(f"  处理文件 {json_file} 时出错: {e}")
                continue

    print(f"\n总结:")
    print(f"找到符合条件的因子: {total_found}")
    print(f"拷贝的文件总数: {total_copied}")
    print(f"目标目录: {target_base_dir}")


if __name__ == "__main__":
    find_and_copy_selected_factors()
