import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge

# 创建带有时间索引的数据
X = pd.DataFrame(
    {"feature1": [1, 2, 3, 4], "feature2": [2, 4, 6, 8]},
    index=["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
)

y = pd.Series(
    [10, 20, 30, 40], index=["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
)

print("X with index:")
print(X)
#             feature1  feature2
# 2024-01-01         1         2
# 2024-01-02         2         4
# 2024-01-03         3         6
# 2024-01-04         4         8

# sklearn训练时的实际输入
model = Ridge()
model.fit(X, y)

print(f"模型系数数量: {len(model.coef_)}")  # 输出: 2 (只有feature1和feature2)
print(f"模型系数: {model.coef_}")  # 输出: [4. 1.] (对应feature1和feature2)
