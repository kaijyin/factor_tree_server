# CrossSectionEvaluator 收益计算错误报告

## 🚨 严重错误：收益除以 ret_step 是错误的

### 问题位置
`util/evaluate.py` L1629 和 L1633-1638

### 错误代码

```python
# L1629 - 错误！
seg_return_per_period = seg_mean_returns[seg_id] / self.ret_step
seg_returns_dict[seg_id].append(seg_return_per_period)

# L1633-1638 - 错误！
long_mean_per_period = (
    seg_mean_returns[self.seg_num - 1] - transaction_cost
) / self.ret_step
short_mean_per_period = (
    -seg_mean_returns[0] - transaction_cost
) / self.ret_step
long_short_returns.append(long_mean_per_period + short_mean_per_period)
```

### 问题分析

#### 1. 收益率的定义
- `seg_mean_returns[seg_id]` 已经是该组在 **ret_step 个时间周期** 内的总收益率
- 例如：如果 ret_step=2（预测1小时），seg_mean_returns 就是 **1小时的收益率**

#### 2. 错误的除法操作
```python
seg_return_per_period = seg_mean_returns[seg_id] / self.ret_step
```

这行代码将收益率除以 ret_step，**这是错误的**，因为：
- 如果 ret_step=2，这相当于把1小时收益率除以2
- 这会让收益率看起来只有实际值的 **1/ret_step**
- 这完全扭曲了收益的真实大小

#### 3. 实际影响

假设：
- ret_step = 2 (预测30分钟→1小时的收益)
- 某组真实1小时收益率 = 0.2%

**错误计算**:
```
seg_return_per_period = 0.2% / 2 = 0.1%  # ❌ 错误！
```

**正确应该是**:
```
seg_return_per_period = 0.2%  # ✅ 直接使用
```

### 为什么会出现这个错误？

可能是混淆了两个概念：
1. **持仓周期** (holding period): 持有资产的时间长度
2. **收益率周期** (return period): 收益率计算的时间跨度

在这个实现中：
- `seg_mean_returns[seg_id]` 已经是完整的 ret_step 周期收益
- 不应该再除以 ret_step

### 正确的理解

```python
# 在 t 时刻：
# - 使用 t 时刻的因子值进行选股
# - 计算的是 close[t+ret_step] / close[t] - 1 的收益率
# - 这个收益率就是持有 ret_step 个周期的收益
# - 应该直接使用，不需要除以 ret_step

# 例如：
# t=0: factor_value -> 选股 -> 计算 return[0:2] (两个30分钟，即1小时)
# t=1: factor_value -> 选股 -> 计算 return[1:3]
# t=2: factor_value -> 选股 -> 计算 return[2:4]
# ...

# 每个时刻的收益率都已经是完整的 ret_step 周期收益
# 时间序列上这些收益会有重叠，但每个单独的收益不应该缩放
```

### 关于"平均"的混淆

可能的错误理解：
> "我在 ret_step=2 的时间里调仓，所以要把收益平均分配到每个周期"

**这是错误的**！因为：
1. 我们记录的是每个调仓点的收益，不是连续的持仓收益
2. 每个时刻 t 的记录应该是：**从 t 开始持有 ret_step 个周期的总收益**
3. 不应该把这个收益"平均"到每个周期

### 正确的实现

```python
# 计算每个分组的收益（不扣手续费）
for seg_id in range(self.seg_num):
    # ✅ 直接使用，不要除以 ret_step
    seg_returns_dict[seg_id].append(seg_mean_returns[seg_id])

# 计算多空策略收益（扣除手续费）
# ✅ 直接使用，不要除以 ret_step
long_mean_return = seg_mean_returns[self.seg_num - 1] - transaction_cost
short_mean_return = -seg_mean_returns[0] - transaction_cost
long_short_returns.append(long_mean_return + short_mean_return)
```

### 影响范围

这个错误影响：
1. ✅ **IC 计算**：不受影响（IC 是相关性，不受缩放影响）
2. ❌ **收益率**：被低估了 ret_step 倍
3. ❌ **Sharpe Ratio**：因为收益和标准差都被缩小，Sharpe 可能接近正确（但仍有偏差）
4. ❌ **年化收益**：严重低估
5. ❌ **最大回撤**：被低估
6. ❌ **所有绝对收益指标**：都被低估

### 验证方法

检查以下是否异常：
1. 年化收益是否异常小？（应该是百分之几到几十，不应该是千分之几）
2. 单期收益是否太小？（30分钟预测1小时，收益不应该只有万分之几）
3. 不同 ret_step 设置下，收益是否反比例变化？

### 立即行动

需要修改以下两处：
1. L1629: 删除 `/ self.ret_step`
2. L1633-1638: 删除两个 `/ self.ret_step`

---

## 更新时间
2025-11-06

## 严重程度
🔴 **高** - 导致所有收益指标严重错误

