import numpy as np

import factor_tree_py as ft
from load_data.trades_field_loader import get_trade_field_by_month
from util.math import adf_test

FIELD_MAP = {
    "@vwap": "@amount/@volume",
    "@ret_oc": "(@close/@open-1)",
    "@trend_strength": "abs(@close-@open)/(@high-@low)",
    "@vwap_pos_5": "(@close/ts_mean(@vwap,5)-1)",
    "@vwap_pos_10": "(@close/ts_mean(@vwap,10)-1)",
    "@vwap_pos_30": "(@close/ts_mean(@vwap,30)-1)",
    "@vwap_pos_60": "(@close/ts_mean(@vwap,60)-1)",
    "@vwap_pos_120": "(@close/ts_mean(@vwap,120)-1)",
    "@vwap_pos_240": "(@close/ts_mean(@vwap,240)-1)",
    "@price_ret_5": "ts_ret(@close,5)",
    "@price_ret_10": "ts_ret(@close,10)",
    "@price_ret_30": "ts_ret(@close,30)",
    "@price_ret_60": "ts_ret(@close,60)",
    "@price_ret_120": "ts_ret(@close,120)",
    "@price_ret_240": "ts_ret(@close,240)",
    "@price_ret_1440": "ts_ret(@close,1440)",
    "@price_mom_5": "(@close/ts_mean(@close,5) -1)",
    "@price_mom_10": "(@close/ts_mean(@close,10) -1)",
    "@price_mom_30": "(@close/ts_mean(@close,30) -1)",
    "@price_mom_60": "(@close/ts_mean(@close,60) -1)",
    "@price_mom_120": "(@close/ts_mean(@close,120) -1)",
    "@price_mom_240": "(@close/ts_mean(@close,240) -1)",
    "@maxp_5": "(ts_max(@high,5)-@close)",
    "@maxp_10": "(ts_max(@high,10)-@close)",
    "@maxp_30": "(ts_max(@high,30)-@close)",
    "@maxp_60": "(ts_max(@high,60)-@close)",
    "@maxp_120": "(ts_max(@high,120)-@close)",
    "@maxp_240": "(ts_max(@high,240)-@close)",
    "@maxp_1440": "(ts_max(@high,1440)-@close)",
    "@minp_5": "(@close-ts_min(@low,5))",
    "@minp_10": "(@close-ts_min(@low,10))",
    "@minp_30": "(@close-ts_min(@low,30))",
    "@minp_60": "(@close-ts_min(@low,60))",
    "@minp_120": "(@close-ts_min(@low,120))",
    "@minp_240": "(@close-ts_min(@low,240))",
    "@minp_1440": "(@close-ts_min(@low,1440))",
    "@highlow_5": "((@close-ts_min(@low,5))/(ts_max(@high,5)-ts_min(@low,5))-0.5)",
    "@highlow_10": "((@close-ts_min(@low,10))/(ts_max(@high,10)-ts_min(@low,10))-0.5)",
    "@highlow_30": "((@close-ts_min(@low,30))/(ts_max(@high,30)-ts_min(@low,30))-0.5)",
    "@highlow_60": "((@close-ts_min(@low,60))/(ts_max(@high,60)-ts_min(@low,60))-0.5)",
    "@highlow_120": "((@close-ts_min(@low,120))/(ts_max(@high,120)-ts_min(@low,120))-0.5)",
    "@highlow_240": "((@close-ts_min(@low,240))/(ts_max(@high,240)-ts_min(@low,240))-0.5)",
    "@highlow_1440": "((@close-ts_min(@low,1440))/(ts_max(@high,1440)-ts_min(@low,1440))-0.5)",
    "@cnt_imb": "imbalance(@buy_cnt,@sell_cnt)",
    "@amt_imb": "imbalance(@buy_amt,@sell_amt)",
    "@huge_amt_imb": "imbalance(@huge_buy_amt,@huge_sell_amt)",
    "@huge_amt_rt": "(@huge_amt/@amount)",
    "@large_amt_imb": "imbalance(@large_buy_amt,@large_sell_amt)",
    "@large_amt_rt": "(@large_amt/@amount)",
    "@small_cnt_imb": "imbalance(@small_buy_cnt,@small_sell_cnt)",
    "@small_vol_imb": "imbalance(@small_buy_vol,@small_sell_vol)",
    "@large_cnt_imb": "imbalance(@large_buy_cnt,@large_sell_cnt)",
    "@large_vol_imb": "imbalance(@large_buy_vol,@large_sell_vol)",
    "@cnt_imb_5": "imbalance(ts_sum(@buy_cnt,5),ts_sum(@sell_cnt,5))",
    "@cnt_imb_10": "imbalance(ts_sum(@buy_cnt,10),ts_sum(@sell_cnt,10))",
    "@cnt_imb_30": "imbalance(ts_sum(@buy_cnt,30),ts_sum(@sell_cnt,30))",
    "@cnt_imb_60": "imbalance(ts_sum(@buy_cnt,60),ts_sum(@sell_cnt,60))",
    "@cnt_imb_120": "imbalance(ts_sum(@buy_cnt,120),ts_sum(@sell_cnt,120))",
    "@amt_imb_5": "imbalance(ts_sum(@buy_amt,5),ts_sum(@sell_amt,5))",
    "@amt_imb_10": "imbalance(ts_sum(@buy_amt,10),ts_sum(@sell_amt,10))",
    "@amt_imb_30": "imbalance(ts_sum(@buy_amt,30),ts_sum(@sell_amt,30))",
    "@amt_imb_60": "imbalance(ts_sum(@buy_amt,60),ts_sum(@sell_amt,60))",
    "@amt_imb_120": "imbalance(ts_sum(@buy_amt,120),ts_sum(@sell_amt,120))",
    "@huge_amt_imb_5": "imbalance(ts_sum(@huge_buy_amt,5),ts_sum(@huge_sell_amt,5))",
    "@huge_amt_imb_10": "imbalance(ts_sum(@huge_buy_amt,10),ts_sum(@huge_sell_amt,10))",
    "@huge_amt_imb_30": "imbalance(ts_sum(@huge_buy_amt,30),ts_sum(@huge_sell_amt,30))",
    "@huge_amt_imb_60": "imbalance(ts_sum(@huge_buy_amt,60),ts_sum(@huge_sell_amt,60))",
    "@huge_amt_imb_120": "imbalance(ts_sum(@huge_buy_amt,120),ts_sum(@huge_sell_amt,120))",
    "@huge_amt_rt_5": "(ts_sum(@huge_amt,5)/ts_sum(@amount,5))",
    "@huge_amt_rt_10": "(ts_sum(@huge_amt,10)/ts_sum(@amount,10))",
    "@huge_amt_rt_30": "(ts_sum(@huge_amt,30)/ts_sum(@amount,30))",
    "@huge_amt_rt_60": "(ts_sum(@huge_amt,60)/ts_sum(@amount,60))",
    "@huge_amt_rt_mom_05": "(@huge_amt_rt/@ts_mean(@huge_amt_rt,5)-1)",
    "@huge_amt_rt_mom_10": "(@huge_amt_rt_5/@ts_mean(@huge_amt_rt,10)-1)",
    "@huge_amt_rt_mom_30": "(@huge_amt_rt_10/@ts_mean(@huge_amt_rt,30)-1)",
    "@huge_amt_rt_mom_60": "(@huge_amt_rt_30/@ts_mean(@huge_amt_rt,60)-1)",
    "@large_cnt_rt_5": "ts_sum(@large_cnt+@huge_cnt,5)/ts_sum(@count,5)",
    "@large_cnt_rt_10": "ts_sum(@large_cnt+@huge_cnt,10)/ts_sum(@count,10)",
    "@large_cnt_rt_30": "ts_sum(@large_cnt+@huge_cnt,30)/ts_sum(@count,30)",
    "@large_cnt_rt_60": "ts_sum(@large_cnt+@huge_cnt,60)/ts_sum(@count,60)",
    "@large_cnt_rt_120": "ts_sum(@large_cnt+@huge_cnt,120)/ts_sum(@count,120)",
    "@large_cnt_rt_mom_5": "(@large_cnt_rt/@large_cnt_rt_5 -1)",
    "@large_cnt_rt_mom_10": "(@large_cnt_rt_5/@large_cnt_rt_10 -1)",
    "@large_cnt_rt_mom_30": "(@large_cnt_rt_10/@large_cnt_rt_30 -1)",
    "@large_cnt_rt_mom_60": "(@large_cnt_rt_30/@large_cnt_rt_60 -1)",
    "@large_small_cnt_imbb_5": "ts_mean(imbalance(@large_cnt_imb,@small_cnt_imb),5)",
    "@large_small_cnt_imbb_10": "ts_mean(imbalance(@large_cnt_imb,@small_cnt_imb),10)",
    "@large_small_cnt_imbb_30": "ts_mean(imbalance(@large_cnt_imb,@small_cnt_imb),30)",
    "@large_small_cnt_imbb_60": "ts_mean(imbalance(@large_cnt_imb,@small_cnt_imb),60)",
    "@large_small_cnt_imbb_120": "ts_mean(imbalance(@large_cnt_imb,@small_cnt_imb),120)",
    "@large_small_vol_imbb_5": "ts_mean(imbalance(@large_vol_imb,@small_vol_imb),5)",
    "@large_small_vol_imbb_10": "ts_mean(imbalance(@large_vol_imb,@small_vol_imb),10)",
    "@large_small_vol_imbb_30": "ts_mean(imbalance(@large_vol_imb,@small_vol_imb),30)",
    "@large_small_vol_imbb_60": "ts_mean(imbalance(@large_vol_imb,@small_vol_imb),60)",
    "@large_small_vol_imbb_120": "ts_mean(imbalance(@large_vol_imb,@small_vol_imb),120)",
    "@amt_cnt_imbb_5": "ts_mean(imbalance(@amt_imb,@cnt_imb),5)",
    "@amt_cnt_imbb_10": "ts_mean(imbalance(@amt_imb,@cnt_imb),10)",
    "@amt_cnt_imbb_30": "ts_mean(imbalance(@amt_imb,@cnt_imb),30)",
    "@amt_cnt_imbb_60": "ts_mean(imbalance(@amt_imb,@cnt_imb),60)",
    "@amt_cnt_imbb_120": "ts_mean(imbalance(@amt_imb,@cnt_imb),120)",
    "@ret_rv_5": "ts_mean(@ret_rv,5)",
    "@ret_rv_10": "ts_mean(@ret_rv,10)",
    "@ret_rv_30": "ts_mean(@ret_rv,30)",
    "@ret_rv_60": "ts_mean(@ret_rv,60)",
    "@ret_rv_120": "ts_mean(@ret_rv,120)",
    "@ret_rv_mom_5": "(@ret_rv/ts_mean(@ret_rv,5)-1)",
    "@ret_rv_mom_10": "(@ret_rv/ts_mean(@ret_rv,10)-1)",
    "@ret_rv_mom_30": "(@ret_rv/ts_mean(@ret_rv,30)-1)",
    "@ret_rv_mom_60": "(@ret_rv/ts_mean(@ret_rv,60)-1)",
    "@ret_rv_mom_120": "(@ret_rv/ts_mean(@ret_rv,120)-1)",
    "@vol_mean": "(@volume/@count)",
    "@vol_cv": "(@vol_std/@vol_mean)",
}


def replace_expression(expression: str) -> str:
    """替换因子表达式"""

    while True:
        origin_expression = expression
        for key, value in reversed(FIELD_MAP.items()):
            expression = expression.replace(key, value)
        if expression == origin_expression:
            break
    return expression


def parse_expression(expression: str) -> dict:
    """解析因子表达式"""
    result = {}
    try:
        expression = replace_expression(expression)
        parse_expression = ft.FactorTree.parse_expression(expression)
        result["parse_expression"] = parse_expression
        result["input_columns"] = ft.FactorTree.get_input_names(parse_expression)
    except Exception as e:
        result["parse_expression"] = ""
        result["input_columns"] = []
        result["error"] = str(e)
    return result


def is_stable(
    expression: str,
    input_columns: list[str],
    symbol: str = "BTCUSDT",
    start_month: str = "202501",
    end_month: str = "202501",
    frequency: str = "1m",
) -> bool:
    """检验表达式是否平稳"""

    df = get_trade_field_by_month(
        symbol=symbol,
        start_month=start_month,
        end_month=end_month,
        frequency=frequency,
        columns=input_columns,
    )
    df.ffill(inplace=True)
    # 截断为一周的数据
    df = df.iloc[-7 * 24 * 60 :]
    init_args = ft.InitArgs(1)
    factor_tree = ft.FactorTree(init_args)
    factor_tree.create_tree(expression)
    factors = []
    for _, row in df.iterrows():
        data = {col: np.array([row[col]], dtype=np.float64) for col in input_columns}
        factor_value = factor_tree.update(data)
        factors.append(factor_value[0])
    factors_np = np.array(factors)
    factors_np = np.nan_to_num(factors_np)
    stable = adf_test(factors_np)
    return stable
