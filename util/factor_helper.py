import numpy as np

import factor_tree_py as ft
from load_data.trades_field_loader import get_trade_field_by_month
from util.math import adf_test

FIELD_MAP = {
    # 成交量加权平均价
    "@vwap": "@amount/@volume",
    # 趋势强度: 实体占振幅比例
    "@trend": "abs(@close-@open)/(@high-@low)",
    "@trend_5": "abs(@close-ts_delay(@open,5))/(ts_max(@high,5)-ts_min(@low,5))",
    "@trend_10": "abs(@close-ts_delay(@open,10))/(ts_max(@high,10)-ts_min(@low,10))",
    "@trend_30": "abs(@close-ts_delay(@open,30))/(ts_max(@high,30)-ts_min(@low,30))",
    "@trend_60": "abs(@close-ts_delay(@open,60))/(ts_max(@high,60)-ts_min(@low,60))",
    "@trend_240": "abs(@close-ts_delay(@open,60))/(ts_max(@high,60)-ts_min(@low,60))",
    # 价格动量: 当前价格相对前N周期价格偏离度
    # 期间收益率 (收盘/开盘-1)
    "@ret_oc": "(@close/@open-1)",
    # 价格收益率 (不同周期)
    "@ret_oc_5": "ts_ret(@close,5)",
    "@ret_oc_10": "ts_ret(@close,10)",
    "@ret_oc_30": "ts_ret(@close,30)",
    "@ret_oc_60": "ts_ret(@close,60)",
    "@ret_oc_240": "ts_ret(@close,240)",
    # 价格动量: 当前价格相对均线偏离度
    "@price_mom_5": "ts_mom(@close,5)",
    "@price_mom_10": "ts_mom(@close,10)",
    "@price_mom_30": "ts_mom(@close,30)",
    "@price_mom_60": "ts_mom(@close,60)",
    "@price_mom_240": "ts_mom(@close,240)",
    # 波动率: 价格变动剧烈程度
    "@ret_rv_5": "ts_std(@ret_oc,5)",
    "@ret_rv_10": "ts_std(@ret_oc,10)",
    "@ret_rv_30": "ts_std(@ret_oc,30)",
    "@ret_rv_60": "ts_std(@ret_oc,60)",
    "@ret_rv_240": "ts_std(@ret_oc,240)",
    # 波动率变化率: 波动率的动量
    "@ret_rv_mom_5": "ts_mom(@ret_rv_5,5)",
    "@ret_rv_mom_10": "ts_mom(@ret_rv_10,10)",
    "@ret_rv_mom_30": "ts_mom(@ret_rv_30,30)",
    "@ret_rv_mom_60": "ts_mom(@ret_rv_60,60)",
    "@ret_rv_mom_240": "ts_mom(@ret_rv_240,240)",
    # 成交额动量: 当前成交额相对均值偏离度
    "@amt_mom_5": "ts_mom(@amount,5)",
    "@amt_mom_10": "ts_mom(@amount,10)",
    "@amt_mom_30": "ts_mom(@amount,30)",
    "@amt_mom_60": "ts_mom(@amount,60)",
    "@amt_mom_240": "ts_mom(@amount,240)",
    # 交易笔数不平衡度: 买卖笔数差异
    "@cnt_imb": "imbalance(@buy_cnt,@sell_cnt)",
    # 累计交易笔数不平衡度 (不同周期)
    "@cnt_imb_5": "imbalance(ts_sum(@buy_cnt,5),ts_sum(@sell_cnt,5))",
    "@cnt_imb_10": "imbalance(ts_sum(@buy_cnt,10),ts_sum(@sell_cnt,10))",
    "@cnt_imb_30": "imbalance(ts_sum(@buy_cnt,30),ts_sum(@sell_cnt,30))",
    "@cnt_imb_60": "imbalance(ts_sum(@buy_cnt,60),ts_sum(@sell_cnt,60))",
    "@cnt_imb_240": "imbalance(ts_sum(@buy_cnt,240),ts_sum(@sell_cnt,240))",
    # 成交额不平衡度: 买卖金额差异
    "@amt_imb": "imbalance(@buy_amt,@sell_amt)",
    # 累计成交额不平衡度 (不同周期)
    "@amt_imb_5": "imbalance(ts_sum(@buy_amt,5),ts_sum(@sell_amt,5))",
    "@amt_imb_10": "imbalance(ts_sum(@buy_amt,10),ts_sum(@sell_amt,10))",
    "@amt_imb_30": "imbalance(ts_sum(@buy_amt,30),ts_sum(@sell_amt,30))",
    "@amt_imb_60": "imbalance(ts_sum(@buy_amt,60),ts_sum(@sell_amt,60))",
    "@amt_imb_240": "imbalance(ts_sum(@buy_amt,240),ts_sum(@sell_amt,240))",
    # 普通散户成交额不平衡度: 中等买卖金额差异
    "@mid_amt_imb": "imbalance(@mid_buy_amt,@mid_sell_amt)",
    # 累计散户成交额不平衡度 (不同周期)
    "@mid_amt_imb_5": "imbalance(ts_sum(@mid_buy_amt,5),ts_sum(@mid_sell_amt,5))",
    "@mid_amt_imb_10": "imbalance(ts_sum(@mid_buy_amt,10),ts_sum(@mid_sell_amt,10))",
    "@mid_amt_imb_30": "imbalance(ts_sum(@mid_buy_amt,30),ts_sum(@mid_sell_amt,30))",
    "@mid_amt_imb_60": "imbalance(ts_sum(@mid_buy_amt,60),ts_sum(@mid_sell_amt,60))",
    "@mid_amt_imb_240": "imbalance(ts_sum(@mid_buy_amt,240),ts_sum(@mid_sell_amt,240))",
    # 散户成交数占比动量: 当前占比相对均值偏离度
    # 散户数量占比: 中等笔数/总笔数
    "@mid_cnt_rt": "(@mid_cnt/@count)",
    # 散户累计成交数占比 (不同周期)
    "@mid_cnt_rt_5": "(ts_sum(@mid_cnt,5)/ts_sum(@count,5))",
    "@mid_cnt_rt_10": "(ts_sum(@mid_cnt,10)/ts_sum(@count,10))",
    "@mid_cnt_rt_30": "(ts_sum(@mid_cnt,30)/ts_sum(@count,30))",
    "@mid_cnt_rt_60": "(ts_sum(@mid_cnt,60)/ts_sum(@count,60))",
    "@mid_cnt_rt_240": "(ts_sum(@mid_cnt,240)/ts_sum(@count,240))",
    # 散户数量占比动量: 当前占比
    "@mid_cnt_rt_mom_5": "ts_mom(@mid_cnt_rt,5)",
    "@mid_cnt_rt_mom_10": "ts_mom(@mid_cnt_rt,10)",
    "@mid_cnt_rt_mom_30": "ts_mom(@mid_cnt_rt,30)",
    "@mid_cnt_rt_mom_60": "ts_mom(@mid_cnt_rt,60)",
    "@mid_cnt_rt_mom_240": "ts_mom(@mid_cnt_rt,240)",
    # 散户成交额占比: 中等金额/总金额
    "@mid_amt_rt": "(@mid_amt/@amount)",
    # 累计散户成交额占比 (不同周期)
    "@mid_amt_rt_5": "(ts_sum(@mid_amt,5)/ts_sum(@amount,5))",
    "@mid_amt_rt_10": "(ts_sum(@mid_amt,10)/ts_sum(@amount,10))",
    "@mid_amt_rt_30": "(ts_sum(@mid_amt,30)/ts_sum(@amount,30))",
    "@mid_amt_rt_60": "(ts_sum(@mid_amt,60)/ts_sum(@amount,60))",
    "@mid_amt_rt_240": "(ts_sum(@mid_amt,240)/ts_sum(@amount,240))",
    # 散户成交额占比动量: 当前占比相对均值偏离度
    "@mid_amt_rt_mom_05": "ts_mom(@mid_amt_rt,5)",
    "@mid_amt_rt_mom_10": "ts_mom(@mid_amt_rt,10)",
    "@mid_amt_rt_mom_30": "ts_mom(@mid_amt_rt,30)",
    "@mid_amt_rt_mom_60": "ts_mom(@mid_amt_rt,60)",
    "@mid_amt_rt_mom_240": "ts_mom(@mid_amt_rt,240)",
    # 机构成交额不平衡度: 大单买卖金额差异
    "@huge_amt_imb": "imbalance(@huge_buy_amt,@huge_sell_amt)",
    # 机构累计大单成交额不平衡度 (不同周期)
    "@huge_amt_imb_5": "imbalance(ts_sum(@huge_buy_amt,5),ts_sum(@huge_sell_amt,5))",
    "@huge_amt_imb_10": "imbalance(ts_sum(@huge_buy_amt,10),ts_sum(@huge_sell_amt,10))",
    "@huge_amt_imb_30": "imbalance(ts_sum(@huge_buy_amt,30),ts_sum(@huge_sell_amt,30))",
    "@huge_amt_imb_60": "imbalance(ts_sum(@huge_buy_amt,60),ts_sum(@huge_sell_amt,60))",
    "@huge_amt_imb_240": "imbalance(ts_sum(@huge_buy_amt,240),ts_sum(@huge_sell_amt,240))",
    # 机构大单数量占比: 大单笔数/总笔数
    "@huge_cnt_rt": "(@huge_cnt/@count)",
    # 机构累计大单数量占比 (不同周期)
    "@huge_cnt_rt_5": "(ts_sum(@huge_cnt,5)/ts_sum(@count,5))",
    "@huge_cnt_rt_10": "(ts_sum(@huge_cnt,10)/ts_sum(@count,10))",
    "@huge_cnt_rt_30": "(ts_sum(@huge_cnt,30)/ts_sum(@count,30))",
    "@huge_cnt_rt_60": "(ts_sum(@huge_cnt,60)/ts_sum(@count,60))",
    "@huge_cnt_rt_240": "(ts_sum(@huge_cnt,240)/ts_sum(@count,240))",
    # 机构大单数量占比动量: 当前占比相对均值偏离度
    "@huge_cnt_rt_mom_5": "ts_mom(@huge_cnt_rt,5)",
    "@huge_cnt_rt_mom_10": "ts_mom(@huge_cnt_rt,10)",
    "@huge_cnt_rt_mom_30": "ts_mom(@huge_cnt_rt,30)",
    "@huge_cnt_rt_mom_60": "ts_mom(@huge_cnt_rt,60)",
    "@huge_cnt_rt_mom_240": "ts_mom(@huge_cnt_rt,240)",
    # 机构大单成交额占比: 大单金额/总金额
    "@huge_amt_rt": "(@huge_amt/@amount)",
    # 机构累计大单成交额占比 (不同周期)
    "@huge_amt_rt_5": "(ts_sum(@huge_amt,5)/ts_sum(@amount,5))",
    "@huge_amt_rt_10": "(ts_sum(@huge_amt,10)/ts_sum(@amount,10))",
    "@huge_amt_rt_30": "(ts_sum(@huge_amt,30)/ts_sum(@amount,30))",
    "@huge_amt_rt_60": "(ts_sum(@huge_amt,60)/ts_sum(@amount,60))",
    "@huge_amt_rt_240": "(ts_sum(@huge_amt,240)/ts_sum(@amount,240))",
    # 机构大单成交额占比动量: 当前占比相对均值偏离度
    "@huge_amt_rt_mom_5": "ts_mom(@huge_amt_rt,5)",
    "@huge_amt_rt_mom_10": "ts_mom(@huge_amt_rt,10)",
    "@huge_amt_rt_mom_30": "ts_mom(@huge_amt_rt,30)",
    "@huge_amt_rt_mom_60": "ts_mom(@huge_amt_rt,60)",
    "@huge_amt_rt_mom_240": "ts_mom(@huge_amt_rt,240)",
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
