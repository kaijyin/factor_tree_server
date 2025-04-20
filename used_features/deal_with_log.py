import re
import csv
import os


def process_and_filter_log_file(log_file_path, filtered_csv_path, ic_threshold=0.005):
    """
    处理日志文件和现有的 CSV 文件，筛选因子并去重，更新 CSV 文件。

    参数:
        log_file_path: 日志文件路径
        filtered_csv_path: 已筛选的 CSV 文件路径
        ic_threshold: IC 值的绝对值阈值（默认 0.005）
    """
    # 正则表达式匹配日志内容
    expression_pattern = r"Expression: (.+)"
    reason_pattern = r"Reason: (.+)"
    ic_pattern = r"IC Mean: ([\d\.\-nan]+)"
    ir_pattern = r"IR: ([\d\.\-nan]+)"
    sharpe_pattern = r"Sharpe Mean: ([\d\.\-nan]+)"
    start_date_pattern = r"Start Date: (\d+)"
    end_date_pattern = r"End Date: (\d+)"
    frequency_pattern = r"Frequency: (\w+)"
    ret_frequency_pattern = r"RetFrequency:(\w+)"
    interval_days_pattern = r"Interval Days: (\d+)"

    # 存储解析后的数据
    log_data = []

    # 读取日志文件
    with open(log_file_path, "r", encoding="utf-8") as log_file:
        lines = log_file.readlines()
        current_entry = {}

        for line in lines:
            # 匹配每一项
            expression_match = re.search(expression_pattern, line)
            reason_match = re.search(reason_pattern, line)
            ic_match = re.search(ic_pattern, line)
            ir_match = re.search(ir_pattern, line)
            sharpe_match = re.search(sharpe_pattern, line)
            start_date_match = re.search(start_date_pattern, line)
            end_date_match = re.search(end_date_pattern, line)
            frequency_match = re.search(frequency_pattern, line)
            ret_frequency_match = re.search(ret_frequency_pattern, line)
            interval_days_match = re.search(interval_days_pattern, line)

            # 提取匹配到的内容
            if expression_match:
                current_entry["expression"] = expression_match.group(1)
            if reason_match:
                current_entry["reason"] = reason_match.group(1)
            if ic_match:
                current_entry["ic"] = ic_match.group(1)
            if ir_match:
                current_entry["ir"] = ir_match.group(1)
            if sharpe_match:
                current_entry["sharpe"] = sharpe_match.group(1)
            if start_date_match:
                current_entry["start_date"] = start_date_match.group(1)
            if end_date_match:
                current_entry["end_date"] = end_date_match.group(1)
            if frequency_match:
                current_entry["frequency"] = frequency_match.group(1)
            if ret_frequency_match:
                current_entry["ret_frequency"] = ret_frequency_match.group(1)
            if interval_days_match:
                current_entry["interval_days"] = interval_days_match.group(1)

            # 如果遇到分隔符，表示一个完整的条目结束
            if "--------------------------------------------------" in line:
                if current_entry:
                    log_data.append(current_entry)
                    current_entry = {}

    # 从 filtered_features.csv 中读取现有数据
    csv_data = []
    if os.path.exists(filtered_csv_path):
        with open(filtered_csv_path, "r", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            csv_data = list(reader)

    # 合并日志数据和 CSV 数据
    combined_data = log_data + csv_data

    # 对表达式去重（保留第一个出现的条目）
    unique_data = {entry["expression"]: entry for entry in combined_data}.values()

    # 按 IC 的绝对值排序，并过滤符合条件的因子
    filtered_and_sorted_data = sorted(
        (
            entry
            for entry in unique_data
            if (
                entry.get("ic") not in ["nan", ""]
                and abs(float(entry["ic"])) > ic_threshold
            )
            or (entry.get("ir") not in ["nan", ""] and abs(float(entry["ir"])) > 1)
            or (
                entry.get("sharpe") not in ["nan", ""]
                and abs(float(entry["sharpe"])) > 1
            )
        ),
        key=lambda x: abs(float(x["ic"])) if x.get("ic") not in ["nan", ""] else 0,
        reverse=True,
    )

    # 写入更新后的数据到 filtered_features.csv
    with open(filtered_csv_path, "w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        # 写入表头
        writer.writerow(
            [
                "expression",
                "reason",
                "ic",
                "ir",
                "sharpe",
                "start_date",
                "end_date",
                "frequency",
                "ret_frequency",
                "interval_days",
            ]
        )
        # 写入数据
        for entry in filtered_and_sorted_data:
            writer.writerow(
                [
                    entry.get("expression", ""),
                    entry.get("reason", ""),
                    entry.get("ic", ""),
                    entry.get("ir", ""),
                    entry.get("sharpe", ""),
                    entry.get("start_date", ""),
                    entry.get("end_date", ""),
                    entry.get("frequency", ""),
                    entry.get("ret_frequency", ""),
                    entry.get("interval_days", ""),
                ]
            )

    print(f"处理完成，更新后的文件位于: {filtered_csv_path}")


# 示例调用
log_file_path = "features.log"  # 日志文件路径
filtered_csv_path = "filtered_features.csv"  # 已筛选的 CSV 文件路径
process_and_filter_log_file(log_file_path, filtered_csv_path)
