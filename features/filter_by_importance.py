import pandas as pd


# 读取文件
def mark_unimportant_features():
    print("开始读取文件")

    # 读取特征重要性文件
    # importance_df = pd.read_csv("lgbm_finance_feature_importance.csv")
    importance_df = pd.read_csv("linear_finance_feature_importance.csv")

    # 读取因子列表文件
    features_df = pd.read_csv("normalized_filtered_features.csv")
    features_df["delete"] = True

    # 获取重要性为0的因子表达式
    important_features = importance_df[importance_df["Importance"] > 0][
        "Expression"
    ].tolist()
    print(f"找到 {len(important_features)} 个重要性>0的因子")

    # importance_df_sorted = importance_df.sort_values("Importance", ascending=False)
    # important_features = importance_df_sorted.head(100)["Expression"].tolist()
    # 按照importance降序排列

    deleted_before = features_df["delete"].sum()

    # 计数器
    marked_count = 0

    # 遍历所有不重要的因子表达式
    for expr in important_features:
        if not pd.isna(expr) and expr.strip():  # 确保表达式不为空
            # 在特征表中找到匹配的表达式并标记删除
            mask = features_df["expression"] == expr
            if mask.any():
                features_df.loc[mask, "delete"] = False
                marked_count += mask.sum()

    # 记录更新后标记为删除的因子数量
    deleted_after = features_df["delete"].sum()

    print(f"标记了 {marked_count} 个因子为有效状态")
    print(f"删除状态变化: {deleted_before} -> {deleted_after}")

    # 保存更新后的文件
    features_df.to_csv("normalized_filtered_features_train.csv", index=False)
    print("已保存更新后的文件到 'normalized_filtered_features_train.csv'")


if __name__ == "__main__":
    mark_unimportant_features()
