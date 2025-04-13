import csv


def filter_factors_by_ic(input_csv_path, output_csv_path, ic_threshold=0.005):
    """
    过滤因子，只保留 IC 值大于指定阈值且非 NaN 的因子。

    参数:
        input_csv_path: 输入的 CSV 文件路径
        output_csv_path: 输出的 CSV 文件路径
        ic_threshold: IC 值的阈值（默认 0.05）
    """
    filtered_data = []

    # 打开输入文件并读取数据
    with open(input_csv_path, "r", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        headers = reader.fieldnames  # 获取表头

        for row in reader:
            # 检查 IC 值是否大于阈值且非 NaN
            try:
                ic_value = float(row["ic"])
                if abs(ic_value) > ic_threshold:
                    filtered_data.append(row)
            except ValueError:
                # 如果 IC 值无法转换为浮点数（如 NaN），跳过该行
                continue

    # 写入过滤后的数据到输出文件
    with open(output_csv_path, "w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=headers)
        writer.writeheader()  # 写入表头
        writer.writerows(filtered_data)  # 写入数据

    print(f"处理完成，生成的文件位于: {output_csv_path}")


# 示例调用
input_csv_path = "features_sorted.csv"  # 输入的 CSV 文件路径
output_csv_path = "filtered_features.csv"  # 输出的 CSV 文件路径
filter_factors_by_ic(input_csv_path, output_csv_path)
