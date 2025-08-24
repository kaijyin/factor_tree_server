---
applyTo: '**'
---

# 算子分类

## 定义
- **ts（时间序列）**：时间序列算子需要一个参数 `window`（窗口大小）。在每个算子内部，默认存在一个 `min_count`（最小观测数）。`min_count` 是窗口中需要有值的最小观测数，`NaN` 也被视为一个观测。例如，`ts_sum` 的 `min_count=1`，因此对于 `ts_sum(x, 3)`，若 `x=[1, NaN, 2, NaN]`，返回 `[1, 1, 3, 2]`。
- **cs（横截面）**：横截面算子在同一时间点对多个样本（如股票）进行操作。
- **in（日内）**：日内算子会在每天开始时重置缓存。例如，`in_ts_mean(@close, 10)` 计算 `close` 的过去 10 次观测的均值，但不使用前一天的数据。
- **ad（聚合数据）**：聚合算子对多天的数据在相同时间索引（tidx）上进行聚合。例如，`ad_mean(@volume, 10)` 返回过去 10 天在相同时间索引上的 `volume` 均值。

## 注意事项
- 基础字段前缀 `@` 表示直接使用基础数据字段，如 `@open`、`@high`、`@low`、`@close`、`@volume` 等。
- 建议表达式尽可能使用中缀表达式，结构更清晰。即包含 `+`、`-`、`*`、`/`或者负号`-`，举例 `(ts_mean(@close,30)-@close)/ts_std(@volume,30)`。
- 支持比较运算符`>`和`<`，举例 `if(@close > ts_mean(@close,20),1,0)`
- 常量可以作为算子值输入，但一般不使用。示例：`subtract(@open,10)`
- 设置双精度浮点数的 `epsilon=1e-9`，如果分母的绝对值小于 `epsilon`，返回 `NaN`。
- 注意仔细查看基础数据字段的文档，除了基本的ohlcv,还建议多多使用衍生字段，比如 `@buy_amt`、`@sell_amt`、`@buy_vol`、`@sell_vol` 等隐藏更多信息的衍生字段。

---

## 一元算子

### 元素级操作
- **null(x)**：返回 `x` 的原始值，不做任何修改。
- **abs(x)**：计算 `x` 的绝对值。
- **if(condition, x, y)**：如果 `condition > 0`，则返回 `x`，否则返回 `y`。如果 `condition` 为 `NaN`，则返回 `NaN`。
- **sign(x)**：返回符号函数，`x > 0` 时返回 `1`，`x < 0` 时返回 `-1`，`x == 0` 时返回 `0`。
- **expm1(x)**：计算 `e^x - 1`，对小值 `x` 提供更高的精度。
- **log1p(x)**：计算 `log(1 + x)`，对小值 `x` 提供更高的精度。
- **symlog1p(x)**：计算 `log1p(abs(x)) * sign(x)`，保留符号。
- **relu(x)**：如果 `x > 0`，返回 `x`；否则返回 `0`。
- **minus(x)**：计算 `-x`。
- **inverse(x)**：计算 `1 / x`，如果 `x == 0`，返回 `NaN`。
- **sqrt(x)**：计算 `x` 的平方根，如果 `x < 0`，返回 `NaN`。
- **power2(x)**：计算 `x^2`。
- **positive(x)**：如果 `x >= 0`，返回 `x`；否则返回 `NaN`。
- **negative(x)**：如果 `x < 0`，返回 `x`；否则返回 `NaN`。

---

### 时间序列操作
- **ts_delay(x, window=1)**：返回 `x(t-window)`，如果窗口中观测数不足，返回 `NaN`。
- **ts_diff(x, window=1)**：计算 `x(t) - x(t-window)`，如果窗口中观测数不足，返回 `NaN`。
- **ts_ret(x, window=1)**：计算 `x(t) / x(t-window) - 1`，如果窗口中观测数不足，返回 `NaN`。
- **ts_min(x, window=1)**：计算滑动窗口的最小值，`min_count=1`,注意是包含当前值的最小。
- **ts_max(x, window=1)**：计算滑动窗口的最大值，`min_count=1`,注意是包含当前值的最小。
- **ts_mean(x, window=1)**：计算滑动窗口的均值，`min_count=1`。
- **ts_ema(x, window=1)**：计算指数移动平均值。如果窗口中观测数不足，使用当前观测计算 EMA。
- **ts_sum(x, window=1)**：计算滑动窗口的总和，`min_count=1`。
- **ts_std(x, window=1)**：计算滑动窗口的标准差，`min_count=2`。
- **ts_demean(x, window=1)**：计算 `x - ts_mean(x, window)`。
- **ts_rank(x, window=1)**：计算当前 `x` 在滑动窗口中的排名，范围为 `[0, 1]`，`min_count=1`。
- **ts_zscore(x, window=1)**：计算 `(x - ts_mean(x, window)) / ts_std(x, window)`。
- **ts_absmax(x, window=1)**：计算滑动窗口的绝对最大值标准化，实际计算公式：`x / ts_max(abs(x), window)`，`min_count=1`。
- **ts_demeanmax(x, window=1)**：计算去均值后的绝对最大值标准化，实际计算公式：`ts_absmax(ts_demean(x, window), window)`，`min_count=1`。
- **ts_minmax(x, window=1)**：计算滑动窗口的最小-最大标准化，实际计算公式：`(x - ts_min(x, window)) / (ts_max(x, window) - ts_min(x, window))`，`min_count=1`。
- **ts_mom(x, window=1)**：计算momentum动量,`x / ts_mean(x, window)`。
- **ts_accelerate(x, window=1)**：计算时间序列的二阶差分（加速度），公式为`x_t - 2*x_{t-window} + x_{t-2*window}`。
- **ts_skew(x, window=1)**：计算滑动窗口的偏度，`min_count=window`。
- **ts_kurt(x, window=1)**：计算滑动窗口的峰度，`min_count=window`。
- **ts_concent(x, window=1)**：计算时间序列数组 `xs` 的集中度：`tmps=abs(xs) / sum(abs(xs))`，返回 `sum(tmps**2)`。
- **ts_tcorr(x, window=1)**：计算时间序列 `x` 与其滞后值的自相关，`min_count=window`。
- **ts_rank(x, window=1)**：获取滑动窗口中当前 `x` 的排名值，范围为 `[0, 1]`，`min_count=1`。
- **ts_entropy(x, window=1)**：（未实现）计算滑动窗口的熵值。
- **ts_rawskew(x, window=1)**：计算滑动窗口的原始偏度,实际计算公式：`ts_mean(power3(x), window) / power3(ts_std(x, window))`，`min_count=window`。
- **ts_rawkurt(x, window=1)**：计算滑动窗口的原始峰度,实际计算公式：`ts_mean(power4(x), window) / power4(ts_std(x, window))`，`min_count=window`。
- **ts_meanstd(x, window=1)**：计算滑动窗口均值与方差的比值，实际计算公式: `ts_mean(x, window) / ts_std(x, window)`。
- **ts_squaremean(x, window=1)**：计算滑动窗口的平方均值,实际计算公式：`ts_mean(power2(x), window)`。
- **ts_rms(x, window=1)**：计算滑动窗口的均方根值,实际计算公式：`sqrt(ts_squaremean(x, window))`。
- **ts_autocorr(x, window=1)**：计算时间序列的自相关,实际计算公式：`ts_corr(x, ts_delay(x, 1), window)`。
- **ts_rs(x, window=1)**：计算相对强度,实际计算公式：`ts_mean(relu(ts_diff(x, 1)), window) / ts_mean(abs(ts_diff(x, 1)), window)`。
- **ts_rsi(x, window=1)**：计算相对强弱指标,实际计算公式：`ts_mean(relu(ts_ret(x, 1)), window) / ts_mean(abs(ts_ret(x, 1)), window)`。
- **ts_wave(x, window=1)**：计算波动率,实际计算公式：`ts_squaremean(ts_diff(x, 1), window) / ts_squaremean(x, window)`。
- **ts_gammaalpha(x, window=1)**：计算伽马分布的 alpha 参数,实际计算公式：`power2(ts_mean(x, window) / ts_std(x, window))`。
- **ts_gammabeta(x, window=1)**：计算伽马分布的 beta 参数,实际计算公式：`ts_mean(x, window) / power2(ts_std(x, window))`。
- **ts_downvarpct(x, window=1)**：计算下行方差百分比,实际计算公式：`ts_squaremean(relu(x), window) / ts_squaremean(x, window)`。
- **ts_min_max_cps(x, window=1)**：计算最小-最大变化百分比,实际计算公式：`(ts_max(x, window) - ts_min(x, window)) / x`。

#### 技术指标
- **ts_atr(high, low, window=1)**：计算平均真实波幅（Average True Range），`min_count=1`。第一个参数`high` 是最高价，第二个参数`low` 是最低价。实际计算公式：`ts_mean(high - low, window)`
- **ts_obv(close, volume, window=1)**：计算能量潮指标（On-Balance Volume），`min_count=1`。第一个参数`close` 是收盘价，第二个参数`volume` 是成交量。实际计算公式：`ts_sum(if(diff(close,1),volume,minus(volume)),window)`
---

### 横截面操作

- **cs_demean(x)**：类似于 `ts_demean`，但在横截面上去均值。
- **cs_rank(x)**：对横截面数据进行排名，并缩放到 `[-0.5, 0.5]`。
- **cs_minmax(x)**：对横截面数据进行最小-最大标准化,实际计算公式：`(x - cs_min(x)) / (cs_max(x) - cs_min(x))`。
- **cs_mean(x)**：用横截面数据的`均值`填充所有非 `NaN` 值。
- **cs_sum(x)**：用横截面数据的`总和`填充所有非 `NaN` 值。
- **cs_std(x)**：用横截面数据的标准差填充所有非 `NaN` 值。
- **cs_zscore(x)**：计算 `(x - cs_mean(x)) / cs_std(x)`。
- **cs_winsorize(x, std=6)**：对横截面数据进行 `std` 倍标准差的 Winsorize 处理。
- **cs_quantilize(x, bins=10)**：将横截面数据按值分组，返回计算每个样本所在的组号，返回值为 `{NaN, 0, 1, ..., bins-1}`。

---
### 聚合算子

- **ad_mean(x, window=1)**：返回过去 `window` 天在相同时间索引上的 `x` 的均值。
- **ad_sum(x, window=1)**：返回过去 `window` 天在相同时间索引上的 `x` 的总和。

---

## 二元算子

### 元素级操作

- **less(x, y)**：如果`x`小于`y` 返回`1`,否则返回`0`。
- **greater(x, y)**：如果 `x` 大于 `y` 返回`1`，否则返回`0`。
- **add(x, y)**：计算 `x + y`。
- **subtract(x, y)**：计算 `x - y`。
- **multiply(x, y)**：计算 `x * y`。
- **divide(x, y)**：计算 `x / y`，如果 `y` 接近 0，返回 `NaN`。
- **imbalance(x, y)**：计算 `(x - y) / (abs(x) + abs(y))`。
---
### 时间序列（二元算子）

- **ts_corr(x, y, window=1)**：计算 `x` 和 `y` 的 Pearson 相关系数，`min_count=window`。
  - **先验知识**：相关系数用于衡量两个时间序列之间的相关性强弱，范围为 `[-1, 1]`。
- **ts_rankcorr(x, y, window=1)**：计算 `x` 和 `y` 的 Spearman 相关系数，`min_count=window`。
- **ts_cov(x, y, window=1)**：计算 `x` 和 `y` 的协方差，`min_count=window`。
- **ts_ols_alpha(x, y, window=1)**：对 `y = a + b*x + e` 进行回归，获取截距 `a`，`min_count=window`。
  - **先验知识**：截距表示回归线与 y 轴的交点，常用于线性回归分析。
- **ts_ols_beta(x, y, window=1)**：对 `y = a + b*x + e` 进行回归，获取斜率 `b`，`min_count=window`。
- **ts_wmean(x, y, window=1)**：计算 `y` 加权的 `x` 平均值，`min_count=1`。
- **ts_wstd(x, y, window=1)**：计算 `y` 加权的 `x` 标准差，`min_count=window`。
- **ts_wskew(x, y, window=1)**：计算 `y` 加权的 `x` 偏度，`min_count=window`。
- **ts_coskewness(x, y, window=1)**：计算 `x` 和 `y` 的协偏度，`min_count=window`。
- **ts_ols_res_std(x, y, window=1)**：对 `y = a + b*x + e` 进行回归，获取残差 `e`，然后计算 `e` 的标准差。
- **ts_ols_yhat_std(x, y, window=1)**：对 `y = a + b*x + e` 进行回归，获取预测值 `y_hat`，然后计算 `y_hat` 的标准差。
- **ts_conv(x, y, window=1)**：计算滑动窗口中 `x` 和 `y` 的卷积,实际计算公式：`ts_mean(multiply(x, y))`。
- **ts_twapywap(x, y, window=1)**：计算时间加权平均价与加权平均价的比值,实际计算公式：`ts_mean(x, window) / ts_wmean(x, y, window)`。

- **ts_mi(x, y, window=1)**：（未实现）计算 `x` 和 `y` 的互信息。
  - **先验知识**：互信息用于衡量两个时间序列之间的非线性依赖关系。

- **ts_kldiv(x, y, window=1)**：（未实现）计算 `x` 和 `y` 的 KL 散度。
  - **先验知识**：KL 散度用于衡量两个分布之间的差异。

### 横截面操作

- **cs_ols_res(x, y)**：类似于 `ts_ols_res`，但在横截面上对 `y` 回归 `x`。
  - **先验知识**：横截面回归残差用于衡量个体相对于整体的偏离程度。

以下横截面算子具有参数 `group`。`group` 算子表示在每个组内进行计算。`group` 值可以是浮点数或 `NaN`，对于 `group` 值小于 0 的情况，将其视为 `NaN`。

- **cs_group_demean(X, group)**：在组内对 `X` 去均值。
- **cs_group_rank(X, group)**：在组内对 `X` 进行排名，并缩放到 `[-0.5, 0.5]`。
- **cs_group_minmax(X, group)**：在组内对 `X` 进行最小-最大标准化，结果范围为 `[0, 1]`。
- **cs_group_zscore(X, group)**：计算组内 `X` 的 Z-score 标准化值。
- **cs_group_mean(X, group)**：计算每个组内 `X` 的均值，并将组内所有值填充为该均值。
- **cs_group_sum(X, group)**：计算每个组内 `X` 的总和，并将组内所有值填充为该总和。
- **cs_group_std(X, group)**：计算每个组内 `X` 的标准差，并将组内所有值填充为该标准差。
---

### 时间序列过滤器

- **ts_topk_mean(X, Y, window=10, ratio=0.5)**：对于每只股票，找到 `Y` 在窗口中排名前 `k=int(ratio * window)` 的索引，计算这些索引对应的 `X` 的均值。如果窗口中观测数不足，返回 `NaN`。
  - **先验知识**：此操作用于识别表现突出/异常的数据点，并计算其均值。
- **ts_botk_mean(X, Y, window=10, ratio=0.5)**：对于每只股票，找到 `Y` 在窗口中排名后 `k=int(ratio * window)` 的索引，计算这些索引对应的 `X` 的均值。如果窗口中观测数不足，返回 `NaN`。
  - **先验知识**：此操作用于识别表现突出/异常的数据点,并计算其均值。
- **ts_topk_std(X, Y, window=10, ratio=0.5)**：对于每只股票，找到 `Y` 在窗口中排名前 `k=int(ratio * window)` 的索引，计算这些索引对应的 `X` 的标准差。如果窗口中观测数不足，返回 `NaN`。
- **ts_botk_std(X, Y, window=10, ratio=0.5)**：对于每只股票，找到 `Y` 在窗口中排名后 `k=int(ratio * window)` 的索引，计算这些索引对应的 `X` 的标准差。如果窗口中观测数不足，返回 `NaN`。
- **ts_filter_top_ratio(X, Y, window=10, ratio=0.2)**：对于每只股票，保留 `Y` 在窗口中排名前 `20%` 的数据点对应的 `X` 值，其余返回 `NaN`。
- **ts_filter_bot_ratio(X, Y, window=10, ratio=0.2)**：对于每只股票，保留 `Y` 在窗口中排名后 `20%` 的数据点对应的 `X` 值，其余返回 `NaN`。
- **ts_filter_up(X, Y, window=1)**：如果 `Y` 相较于前一个窗口的值增加，则保留 `X`，否则返回 `NaN`。
- **ts_filter_down(X, Y, window=1)**：如果 `Y` 相较于前一个窗口的值减少，则保留 `X`，否则返回 `NaN`。
- **ts_topk_rms(X, Y, window=10, ratio=0.5)**：对于每只股票，找到 Y 在窗口中排名前 k=int(ratio * window) 的索引，计算这些索引对应的 X 的均方根值，min_count=window。接受 NaN 值。
- **ts_botk_rms(X, Y, window=10, ratio=0.5)**：对于每只股票，找到 Y 在窗口中排名后 k=int(ratio * window) 的索引，计算这些索引对应的 X 的均方根值，min_count=window。接受 NaN 值。
- **ts_topk_skew(X, Y, window=10, ratio=0.5)**：对于每只股票，找到 Y 在窗口中排名前 k=int(ratio * window) 的索引，计算这些索引对应的 X 的偏度值，min_count=window。接受 NaN 值。
- **ts_botk_skew(X, Y, window=10, ratio=0.5)**：对于每只股票，找到 Y 在窗口中排名后 k=int(ratio * window) 的索引，计算这些索引对应的 X 的偏度值，min_count=window。接受 NaN 值。
- **ts_topk_rawskew(X, Y, window=10, ratio=0.5)**：对于每只股票，找到 Y 在窗口中排名前 k=int(ratio * window) 的索引，计算这些索引对应的 X 的原始偏度值，min_count=window。接受 NaN 值。
- **ts_botk_rawskew(X, Y, window=10, ratio=0.5)**：对于每只股票，找到 Y 在窗口中排名后 k=int(ratio * window) 的索引，计算这些索引对应的 X 的原始偏度值，min_count=window。接受 NaN 值。
---