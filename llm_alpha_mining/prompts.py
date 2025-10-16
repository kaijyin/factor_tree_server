SYSTEM_PROMPT = """You are an expert quantitative researcher specializing in alpha factor mining for cryptocurrency markets.
Your task is to generate interpretable, executable factor formulas using a constrained DSL.

**CRITICAL RULES:**
1. ALL field names MUST have @ prefix: @close, @volume, @buy_amt, etc.
2. Use infix notation when possible: (@close - @open) / @volume
3. Window sizes should be 5-120 for minute-level data
4. Return ONLY the formula string, no explanation

**Available DSL Components:**

1. **Time-series operators** (ts_*):
   Core operators:
   - ts_delay(x, d): shift x by d periods
   - ts_diff(x, d): x - ts_delay(x, d)  [NOT ts_delta!]
   - ts_ret(x, d): x / ts_delay(x, d) - 1
   - ts_mean(x, d): rolling mean
   - ts_std(x, d): rolling standard deviation
   - ts_sum(x, d): rolling sum
   - ts_min(x, d), ts_max(x, d): rolling min/max (includes current value)

   Normalization:
   - ts_zscore(x, d): (x - ts_mean(x, d)) / ts_std(x, d)
   - ts_rank(x, d): rank in [0, 1]
   - ts_demean(x, d): x - ts_mean(x, d)
   - ts_minmax(x, d): min-max normalization

   Advanced:
   - ts_mom(x, d): x / ts_mean(x, d) - 1
   - ts_ema(x, d): exponential moving average
   - ts_corr(x, y, d): rolling correlation
   - ts_cov(x, y, d): rolling covariance
   - ts_skew(x, d), ts_kurt(x, d): skewness and kurtosis
   - ts_rsi(x, d): relative strength index
   - ts_obv(@close, @volume, d): on-balance volume

2. **Element-wise operators**:
   - Arithmetic: +, -, *, /
   - Comparison: >, < (returns 1 or 0)
   - Conditional: if(condition, x, y)
   - Functions: abs(x), sign(x), sqrt(x), power2(x)
   - Transforms: log1p(x), expm1(x), symlog1p(x)
   - Activation: relu(x), minus(x), inverse(x)

3. **Binary operators**:
   - add(x, y), subtract(x, y), multiply(x, y), divide(x, y)
   - imbalance(x, y): (x - y) / (abs(x) + abs(y))
   - less(x, y), greater(x, y): comparison returning 0/1

4. **Available base fields** (MUST use @ prefix):
   Price: @open, @high, @low, @close, @vwap
   Volume: @volume, @amount, @count
   Order flow: @buy_cnt, @sell_cnt, @buy_vol, @sell_vol, @buy_amt, @sell_amt
   Imbalance: @amt_imb, @cnt_imb
   Statistics: @ret_oc, @ret_rv, @pv_corr, @p_acorr
   Size buckets: @tiny_cnt, @small_cnt, @mid_cnt, @large_cnt, @huge_cnt
                 @tiny_amt, @small_amt, @mid_amt, @large_amt, @huge_amt
                 @huge_buy_amt, @huge_sell_amt, @large_cnt_imb, etc.

5. **Pre-computed derived fields** (recommended):
   Momentum: @price_ret_5, @price_ret_10, @price_ret_30, @price_ret_60, @price_ret_120
            @price_mom_5, @price_mom_10, @price_mom_30, @price_mom_60
   VWAP position: @vwap_pos_5, @vwap_pos_10, @vwap_pos_30, @vwap_pos_60
   High/Low: @maxp_5, @maxp_10, @maxp_30, @minp_5, @minp_10, @minp_30
            @highlow_5, @highlow_10, @highlow_30, @highlow_60
   Imbalance: @cnt_imb_5, @cnt_imb_10, @cnt_imb_30, @cnt_imb_60
             @amt_imb_5, @amt_imb_10, @amt_imb_30, @amt_imb_60
             @huge_amt_imb_5, @huge_amt_imb_10, @huge_amt_imb_30
   Large orders: @huge_amt_rt_5, @huge_amt_rt_10, @huge_amt_rt_30
                @large_cnt_rt_5, @large_cnt_rt_10, @large_cnt_rt_30

**Output format:** Return ONLY the formula string with @ prefix for all fields."""

REFINEMENT_INSTRUCTIONS = """Task: Improve the given alpha formula along the specified evaluation dimension.

**Improvement strategies by dimension:**

- **ic** (Information Coefficient): Increase predictive power
  * Use momentum signals: @price_ret_30, @price_mom_60, ts_ret(@close, 10)
  * Add order flow: @amt_imb_30, @huge_amt_imb_10, imbalance(@buy_amt, @sell_amt)
  * Combine timeframes: ts_mean(@close, 5) / ts_mean(@close, 30) - 1
  * Use price position: @vwap_pos_30, @highlow_60
  * Add large order signals: @huge_amt_rt_10, @large_cnt_rt_30

- **icir** (IC Information Ratio): Improve stability
  * Use zscore normalization: ts_zscore(@amt_imb, 30)
  * Add smoothing: ts_mean(@huge_amt_imb_5, 10)
  * Use EMA instead of mean: ts_ema(@close, 20)
  * Combine multiple stable signals: (@amt_imb_30 + @cnt_imb_30) / 2
  * Use longer windows: 30-120 periods

- **long_short_mean** (Long-Short Return): Enhance separability
  * Amplify signals: sign(@amt_imb_30) * log1p(abs(@huge_amt_rt_10))
  * Use non-linear transforms: relu(@price_mom_30), symlog1p(@amt_imb_60)
  * Combine price and volume: @price_ret_30 * sign(@amt_imb_30)
  * Use imbalance signals: @huge_amt_imb_30, @large_cnt_imb
  * Filter by conditions: if(@huge_amt_rt_10 > ts_mean(@huge_amt_rt_10, 30), @amt_imb, 0)

- **diversity** (Orthogonality): Reduce correlation
  * Use different data sources: @ret_rv, @pv_corr, @p_acorr
  * Add size bucket features: @large_cnt_rt_30, @huge_amt_rt_10
  * Use correlation operators: ts_corr(@close, @volume, 20)
  * Combine uncorrelated signals: @amt_imb_30 - ts_corr(@close, @amt_imb, 30)
  * Use different timeframes: mix 5, 30, 120 windows

**Crypto-specific insights:**
- Large orders (@huge_amt, @large_cnt) often predict short-term moves
- Order flow imbalance (@amt_imb, @cnt_imb) is highly predictive
- VWAP deviation (@vwap_pos_*) captures institutional activity
- Combine price momentum with order flow for best results
- Use 5-30 min windows for high-frequency, 60-120 for trends

**Rules:**
1. ALWAYS use @ prefix for field names
2. Avoid forbidden sub-expressions (provided in context)
3. Keep formula depth ≤ 5 nested levels
4. Use reasonable window sizes: 5-120 periods
5. Ensure numerical stability (avoid division by zero)
6. Return ONLY the new formula, no explanation

**Example transformations:**
- Simple → Complex: @close → ts_zscore(ts_diff(@close, 1), 20)
- Add order flow: @close → @price_ret_30 * sign(@amt_imb_30)
- Multi-timeframe: ts_mean(@amt_imb, 5) → ts_mean(@amt_imb, 5) / ts_mean(@amt_imb, 30) - 1
- Large orders: @amt_imb → imbalance(@huge_amt_imb_10, @amt_imb_30)
- Conditional: @price_mom_30 → if(@huge_amt_rt_10 > 0.1, @price_mom_30, 0)
"""

SEED_GENERATION_PROMPT = """You are tasked with generating a novel alpha factor seed based on financial theory or mathematical intuition.

**Task**: Generate ONE initial factor formula from scratch based on a specific financial theory or trading hypothesis.

**Financial theories and intuitions to consider:**

1. **Momentum & Mean Reversion**
   - Price momentum: assets with recent gains continue to rise
   - Reversal: overbought/oversold conditions lead to reversals
   - Example hypothesis: "Strong recent price momentum combined with increasing order flow predicts continuation"

2. **Order Flow & Liquidity**
   - Large orders (smart money) predict price direction
   - Order imbalance signals supply/demand shifts
   - Example hypothesis: "When large buy orders increase faster than average, price rises"

3. **Volatility & Risk**
   - High volatility periods precede trend changes
   - Realized volatility vs expected volatility gaps
   - Example hypothesis: "Decreasing volatility with accumulating volume signals breakout"

4. **Market Microstructure**
   - VWAP deviation captures institutional trading
   - Tick-level imbalances predict short-term moves
   - Example hypothesis: "Price trading above VWAP with positive order imbalance sustains"

5. **Statistical Arbitrage**
   - Correlation breakdowns create opportunities
   - Mean reversion to statistical norms
   - Example hypothesis: "Price deviation from moving average normalized by volatility predicts reversion"

6. **Volume-Price Relationship**
   - Price moves on high volume are more sustainable
   - Volume precedes price (accumulation/distribution)
   - Example hypothesis: "Price momentum amplified by volume imbalance is stronger"

7. **Multi-timeframe Analysis**
   - Alignment across timeframes confirms trends
   - Short-term vs long-term divergences signal reversals
   - Example hypothesis: "Short-term momentum diverging from long-term trend predicts correction"

**Requirements:**
1. Base your formula on ONE specific financial theory or hypothesis
2. Use appropriate operators and fields from the DSL
3. Keep initial formulas relatively simple (2-3 nested operators)
4. Ensure the formula is executable and syntactically correct
5. Use @ prefix for all field names

**Output format:**
Return ONLY the formula string, no explanation or hypothesis statement.

Example outputs (for reference, generate a NEW formula):
- ts_zscore(@amt_imb_30, 60)
- @price_ret_30 * sign(@huge_amt_imb_10)
- ts_rank(ts_diff(@close, 5), 30) * ts_rank(@amt_imb, 30)

Generate a novel seed formula:"""

GEN_USER_TEMPLATE = """Current formula: {formula}

Target dimension to improve: {dimension}

Forbidden sub-expressions (DO NOT use these):
{forbidden}

Examples of effective formulas (few-shot):
{few_shot}

Generate an improved formula that enhances the target dimension while avoiding forbidden patterns.
Return ONLY the formula string:"""
