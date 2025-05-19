#!/usr/bin/env python3
# filepath: convert_zsh_history.py

import os
import re
import datetime
from pathlib import Path

# 获取用户主目录下的.zsh_history文件路径
zsh_history_path = os.path.expanduser("~/.zsh_history")
output_file = "history.txt"

# 正则表达式匹配时间戳和命令
pattern = r": (\d+):\d+;(.*)"

try:
    with (
        open(zsh_history_path, "r", errors="replace") as f_in,
        open(output_file, "w") as f_out,
    ):
        for line in f_in:
            match = re.match(pattern, line.strip())
            if match:
                timestamp, command = match.groups()
                # 将时间戳转换为GMT+8时区的日期时间
                dt = datetime.datetime.fromtimestamp(
                    int(timestamp), tz=datetime.timezone(datetime.timedelta(hours=8))
                )
                formatted_time = dt.strftime("%Y-%m-%d %H:%M:%S")
                # 写入输出文件
                f_out.write(f"{formatted_time} | {command}\n")

    print(f"转换完成! 结果已保存到 {output_file}")
except Exception as e:
    print(f"转换过程中出错: {e}")
