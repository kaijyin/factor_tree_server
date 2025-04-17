import pandas as pd

# 文件路径
files = [
    "features_sorted.csv",
    "features_0417.log",
    "features_0413.log",
    "valid_feature.csv",
    "filtered_sorted_features.csv",
    "filtered_features.csv",
]

# 初始化一个空的DataFrame
all_features = pd.DataFrame()

# 逐个读取文件并合并
for file in files:
    if file.endswith(".csv"):
        # 读取CSV文件
        df = pd.read_csv(file)
    elif file.endswith(".log"):
        # 读取LOG文件
        with open(file, "r", encoding="utf-8") as f:
            lines = f.readlines()
        # 提取LOG文件中的因子信息
        data = []
        for line in lines:
            if line.startswith("Expression:"):
                expression = line.split("Expression:")[1].strip()
            elif line.startswith("Reason:"):
                reason = line.split("Reason:")[1].strip()
            elif line.startswith("IC Mean:"):
                ic = float(line.split("IC Mean:")[1].split(",")[0].strip())
                ir = float(line.split("IR:")[1].split(",")[0].strip())
                sharpe = float(line.split("Sharpe Mean:")[1].split(",")[0].strip())
                start_date = line.split("Start Date:")[1].split(",")[0].strip()
                end_date = line.split("End Date:")[1].split(",")[0].strip()
                frequency = (
                    line.split("Frequency:")[1].split("RetFrequency:")[0].strip()
                )
                ret_frequency = line.split("RetFrequency:")[1].split(",")[0].strip()
                interval_days = int(line.split("Interval Days:")[1].strip())
                data.append(
                    [
                        expression,
                        reason,
                        ic,
                        ir,
                        sharpe,
                        start_date,
                        end_date,
                        frequency,
                        ret_frequency,
                        interval_days,
                    ]
                )
        # 创建DataFrame
        df = pd.DataFrame(
            data,
            columns=[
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
            ],
        )
    else:
        continue
    # 合并数据
    all_features = pd.concat([all_features, df], ignore_index=True)

# 去重（基于表达式去重）
all_features = all_features.drop_duplicates(subset=["expression"])

# 按照IC绝对值降序排序
all_features = all_features.sort_values(by="ic", key=abs, ascending=False)
# 保存到CSV文件
all_features.to_csv("features.csv", index=False, encoding="utf-8")

print("去重并排序后的因子已保存到 features.csv 文件中。")
