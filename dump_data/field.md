# Trades 字段说明

本文档对应 dump_data/trades_fileld.py 中 _aggregate_to_frequency 生成的字段，按输出顺序分组说明。若分母为 0，结果记为 NaN。

## 1) 基础 OHLCV 与计数
- open/high/low/close：周期内第一/最高/最低/最后成交价。
- volume：周期内成交量之和（sum qty）。
- amount：周期内成交额之和（sum quote_qty）。
- count：周期内成交笔数。
- buy_cnt/sell_cnt：按 is_buyer_maker 划分的主买/主卖笔数。
- buy_vol/sell_vol：主买/主卖的成交量之和。
- buy_amt/sell_amt：主买/主卖的成交额之和。

## 2) 期内描述统计
- price_mean/price_std：成交价均值、标准差（逐笔）。
- vol_mean/vol_std：每笔成交量的均值、标准差。
- amt_mean/amt_std：每笔成交额的均值、标准差。
- twap：时间加权均价，按成交顺序 1..n 加权的加权平均。
- vwap：交易量加权均价

## 3) 相关性
- price_vol_corr：周期内价格与成交量的皮尔逊相关系数。
- price_autocorr：价格与时间顺序(1..n)的相关，反映单周期内单调趋势。
- vol_autocorr：成交量与时间顺序(1..n)的相关。

## 4) 均价/占比/不平衡
- buy_vol_ratio：主买量 / 总量。
- buy_amt_ratio：主买额 / 总额。
- vol_imb, amt_imb：方向不平衡度 (买-卖)/(买+卖)，分别基于量与额。
- cnt_imb：笔数不平衡度 (buy_cnt - sell_cnt)/(buy_cnt + sell_cnt)。
- buy_vol_mean/sell_vol_mean：主买/主卖的平均单笔成交量。

## 5) 波动/收益/价差
- hl_spread_pct：(high - low)/close，相对价差。
- ret_oc：收开收益 close/open - 1。
- close_to_vwap_pct：(close - vwap)/vwap，收盘相对 VWAP 偏离。

## 6) 速度/流动性/离散度
- trades_per_sec：count / period_seconds，单位时间成交笔数。
- amihud_illiquidity：|ret_oc| / amount，Amihud 非流动性度量。
- vol_cv：每笔成交量的变异系数 vol_std / vol_mean。

## 7) 尺寸分桶相关
分桶依据：以 amount 的分位数阈值 [0.20, 0.50, 0.80, 0.95] 构造边界 [-inf, q20, q50, q80, q95, inf]，标签默认为：
tiny, small, mid, large, huge。以下每个 b 表示其中一个桶。
举例：cnt_b　实际存储字段名为 cnt_tiny,cnt_small,cnt_mid,cnt_large,cnt_huge．

汇总指标：
- cnt_b/vol_b/amt_b：该桶的笔数/量/额。
- buy_cnt_b/sell_cnt_b：该桶的主买/主卖笔数。
- buy_vol_b/sell_vol_b：该桶的主买/主卖成交量。
- buy_amt_b/sell_amt_b：该桶的主买/主卖成交额。

派生指标：
- vwap_b：该桶成交量加权均价，即：（amt_b/vol_b）。
- vol_ratio_b/amt_ratio_b/cnt_ratio_b：该桶的量/额/笔数占总体的比例。
- buy_vol_ratio_b/buy_amt_ratio_b/buy_cnt_ratio_b：桶内主买相对桶总量/总额/总笔数的占比。
- vol_imb_b/amt_imb_b/cnt_imb_b：桶内方向不平衡度 (买-卖)/(买+卖)，基于量/额/笔数。

## 8) 跨桶集中度
- bucket_vol_entropy：对各桶的 vol_ratio_b 计算熵：-Σ p_b ln p_b（p_b 为 vol_ratio_b，0 视为 0）。数值越小，成交越集中于少数桶。