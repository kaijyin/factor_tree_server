import pandas as pd
import json

# 读取表达式映射文件
mapping_file = "/media/yin/20501/crypto_data/futures/factors/expression_mapping.json"
with open(mapping_file, "r") as f:
    expression_mapping = json.load(f)

# 读取CSV文件
csv_file = (
    "/home/yin/code/agent/factor_tree_server/features/normalized_filtered_features.csv"
)
df = pd.read_csv(csv_file)

# 为每个表达式查找对应的索引
idx_list = []
not_found = []

for i, expr in enumerate(df["expression"]):
    idx = expression_mapping.get(expr)
    if idx is None:
        not_found.append((i, expr))
    idx_list.append(idx)

# 将索引添加为第一列
df.insert(0, "idx", idx_list)

# 删除expression列
df.drop("expression", axis=1, inplace=True)
df.drop("reason", axis=1, inplace=True)

# 保存处理后的文件
output_file = "/home/yin/code/agent/factor_tree_server/features/normalized_filtered_features_with_idx.csv"
df.to_csv(output_file, index=False)

# 打印结果统计
print(f"处理完成！文件已保存至: {output_file}")
print(
    f"总行数: {len(df)}, 成功映射: {len(df) - len(not_found)}, 未找到映射: {len(not_found)}"
)

# 如果有未找到映射的表达式，打印前几个
if not_found:
    print(f"\n警告: {len(not_found)}个表达式在映射文件中未找到对应索引")
    for i, expr in not_found[:3]:  # 只显示前3个
        print(f"第{i+1}行: {expr[:50]}..." if len(expr) > 50 else f"第{i+1}行: {expr}")
    if len(not_found) > 3:
        print(f"...以及另外{len(not_found) - 3}个")
