#!/usr/bin/env python3
import json
import re
import sys


def remove_hash_symbols(input_file, output_file=None):
    """从JSON文件中的表达式里移除所有#符号"""
    try:
        # 读取JSON文件
        with open(input_file, "r") as f:
            data = json.load(f)

        # 遍历所有表达式并替换#符号
        modified_data = {}
        replaced_count = 0

        for expr, value in data.items():
            # 使用正则表达式替换#符号，但保留后面的数字
            modified_expr = re.sub(r"#", "", expr)
            modified_data[modified_expr] = value

            # 计算替换次数
            if "#" in expr:
                replaced_count += expr.count("#")

        # 如果没有指定输出文件，则覆盖输入文件
        output_path = output_file if output_file else input_file

        # 将修改后的内容写入文件
        with open(output_path, "w") as f:
            json.dump(modified_data, f, indent=4)

        print(f"处理完成，共替换了 {replaced_count} 个#符号")
        print(f"结果已保存到: {output_path}")
        return True

    except Exception as e:
        print(f"错误: {e}")
        return False


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python remove_hash.py <输入文件> [输出文件]")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None

    remove_hash_symbols(input_file, output_file)
