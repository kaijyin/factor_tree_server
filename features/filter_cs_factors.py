import pandas as pd
import numpy as np
import os


def filter_factors(csv_file_path, output_file_path=None):
    """
    筛选CSV文件中IC绝对值大于0.01且nan_ratio低于0.01的因子

    Args:
        csv_file_path (str): 输入CSV文件路径
        output_file_path (str): 输出CSV文件路径，如果为None则自动生成

    Returns:
        pd.DataFrame: 筛选后的数据框
    """
    # 读取CSV文件
    try:
        df = pd.read_csv(csv_file_path)
        print(f"成功读取文件: {csv_file_path}")
        print(f"原始数据行数: {len(df)}")
    except Exception as e:
        print(f"读取文件失败: {e}")
        return None

    # 检查必要的列是否存在
    required_columns = ["ic", "nan_ratio"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"缺少必要的列: {missing_columns}")
        return None

    # 筛选条件
    condition1 = np.abs(df["ic"]) > 0.01  # IC绝对值大于0.01
    condition2 = df["nan_ratio"] < 0.01  # nan_ratio低于0.01

    # 应用筛选条件
    filtered_df = df[condition1 & condition2].copy()

    print(f"筛选后数据行数: {len(filtered_df)}")
    print(f"筛选率: {len(filtered_df)/len(df)*100:.2f}%")

    # 显示筛选结果统计
    if len(filtered_df) > 0:
        print(f"\n筛选结果统计:")
        print(f"IC范围: [{filtered_df['ic'].min():.4f}, {filtered_df['ic'].max():.4f}]")
        print(
            f"nan_ratio范围: [{filtered_df['nan_ratio'].min():.4f}, {filtered_df['nan_ratio'].max():.4f}]"
        )
        print(f"IC绝对值均值: {np.abs(filtered_df['ic']).mean():.4f}")

        # 显示前10个最佳因子
        print(f"\n按IC绝对值排序的前10个因子:")
        top_factors = filtered_df.iloc[np.abs(filtered_df["ic"]).argsort()[::-1]].head(
            10
        )
        for idx, row in top_factors.iterrows():
            print(
                f"IC: {row['ic']:7.4f}, nan_ratio: {row['nan_ratio']:6.4f}, expression: {row['expression'][:60]}..."
            )

    # 保存筛选结果
    if output_file_path is None:
        # 自动生成输出文件名
        base_name = os.path.splitext(csv_file_path)[0]
        output_file_path = f"{base_name}_filtered.csv"

    # 按照ic绝对值排序
    filtered_df = filtered_df.sort_values(by="ic", key=np.abs, ascending=False)
    try:
        filtered_df.to_csv(output_file_path, index=False)
        print(f"\n筛选结果已保存到: {output_file_path}")
    except Exception as e:
        print(f"保存文件失败: {e}")

    return filtered_df


def analyze_filtered_factors(filtered_df):
    """
    分析筛选后的因子特征

    Args:
        filtered_df (pd.DataFrame): 筛选后的数据框
    """
    if len(filtered_df) == 0:
        print("没有符合条件的因子")
        return

    print(f"\n=== 因子特征分析 ===")

    # IC分布分析
    positive_ic = filtered_df[filtered_df["ic"] > 0]
    negative_ic = filtered_df[filtered_df["ic"] < 0]

    print(
        f"正IC因子数量: {len(positive_ic)} ({len(positive_ic)/len(filtered_df)*100:.1f}%)"
    )
    print(
        f"负IC因子数量: {len(negative_ic)} ({len(negative_ic)/len(filtered_df)*100:.1f}%)"
    )

    # IR分析（如果存在IR列）
    if "ir" in filtered_df.columns:
        print(f"\nIR统计:")
        print(f"IR均值: {filtered_df['ir'].mean():.4f}")
        print(f"IR标准差: {filtered_df['ir'].std():.4f}")
        print(f"IR绝对值最大: {np.abs(filtered_df['ir']).max():.4f}")

    # delete标记分析（如果存在delete列）
    if "delete" in filtered_df.columns:
        not_deleted = filtered_df[filtered_df["delete"] == False]
        print(
            f"\n未删除的优质因子数量: {len(not_deleted)} ({len(not_deleted)/len(filtered_df)*100:.1f}%)"
        )


def main():
    """主函数"""
    # 设置文件路径
    csv_file = (
        "/home/yin/code/agent/factor_tree_server/features/cross_session_features.csv"
    )

    # 检查文件是否存在
    if not os.path.exists(csv_file):
        print(f"文件不存在: {csv_file}")
        return

    # 执行筛选
    print("=== 开始筛选因子 ===")
    print(f"筛选条件: |IC| > 0.01 且 nan_ratio < 0.01")

    filtered_df = filter_factors(csv_file)

    if filtered_df is not None:
        # 分析筛选结果
        analyze_filtered_factors(filtered_df)


if __name__ == "__main__":
    main()
