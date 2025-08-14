# 添加更多衍生列用于高频因子计算
df["price_change"] = df["price"].diff()
df["abs_ret"] = df["price_change"].abs()
df["ret"] = df["price"].pct_change()
df["log_volume"] = np.log(df["volume"] + 1)
df["trade_value"] = df["price"] * df["volume"]

"tick_rule",  # Lee-Ready分类法的价格tick方向
 agg_base["tick_rule"] = grp.apply(lambda g: np.sign(g["price_change"]).mean())


"adverse_selection",  # 逆向选择成本
"inventory_cost",  # 库存成本估计
# 逆向选择和库存成本 (简化模型)
agg_base["adverse_selection"] = agg_base["effective_spread_pct"] * agg_base["pin_proxy"]
agg_base["inventory_cost"] = agg_base["vol_std"] * agg_base["realized_vol"]

流动性:
"kyle_lambda",  # Kyle's lambda (价格冲击系数)
agg_base["kyle_lambda"] = grp.apply(lambda g:
    np.abs(g["ret"]).mean() / g["volume"].mean() if len(g) > 0 else np.nan)

波动率相关:
"bipower_variation",  # 双幂变差 (跳跃稳健的波动率)
"jump_component",  # 跳跃成分 = realized_vol - bipower_variation

agg_base["bipower_variation"] = grp.apply(lambda g:
    np.sqrt((g["ret"].abs().rolling(2).apply(lambda x: x.iloc[0] * x.iloc[1])).sum())
    if len(g) > 2 else np.nan)

agg_base["jump_component"] = agg_base["realized_vol"] - agg_base["bipower_variation"]

订单流结构:
"roll_spread",  # Roll隐含价差估计
agg_base["roll_spread"] = grp.apply(lambda g:-2 * g["price_change"].autocorr(1) if len(g) > 2 else np.nan)

# 价格变化斜率
    # agg_base["quote_slope"] = grp.apply(
    #     lambda g: (
    #         np.polyfit(np.arange(len(g)), g["price"], 1)[0] if len(g) > 1 else np.nan
    #     )
    # )
    # agg_base["volume_trend"] = grp.apply(
    #     lambda g: (
    #         np.polyfit(np.arange(len(g)), g["volume"], 1)[0] if len(g) > 1 else np.nan
    #     )
    # )