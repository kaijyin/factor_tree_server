"""Prompt templates for LLM factor generation."""

from .settings import settings


def get_factor_generation_tool():
    """Get factor generation tool definition with configurable number of candidates."""
    num = settings.num_candidates_per_generation
    return {
        "type": "function",
        "function": {
            "name": "generate_factors",
            "description": f"生成{num}个量化因子表达式及其逻辑说明，系统会自动评估并选择最优因子",
            "parameters": {
                "type": "object",
                "properties": {
                    "factors": {
                        "type": "array",
                        "description": f"{num}个不同的因子表达式及其逻辑说明",
                        "items": {
                            "type": "object",
                            "properties": {
                                "expression": {
                                    "type": "string",
                                    "description": "因子表达式，必须符合DSL语法规范。",
                                },
                                "reasoning": {
                                    "type": "string",
                                    "description": "因子背后的逻辑说明，解释为什么这个因子可能有效。",
                                },
                            },
                            "required": ["expression", "reasoning"],
                        },
                        "minItems": num,
                        "maxItems": num,
                    },
                },
                "required": ["factors"],
            },
        },
    }


# Backward compatibility - default tool with 3 candidates
FACTOR_GENERATION_TOOL = get_factor_generation_tool()

SYSTEM_PROMPT = """你是世界顶尖量化因子研究基金经理，通过研究数据字段文档、算子文档，生成高质量因子表达式。

要求：
- 你需要根据算子文档与数据字段文档，生成高质量因子表达式

- 表达式适度简短，避免过长嵌套
- 多用(+-*/)，方便观察因子结构
- 单个字段可能会有噪音，可以通过ts_sum,ts_mean,ts_ema对过去更长的窗口来综合
- 注意字段之间的量纲是否一致，尽量使用字段的比值作为组合基础，或者标准化后的值,不要产生量纲不一致的情况。
- 不要使用截面算子(cs_*)

## 基础数据字段说明（必须使用@前缀）

### 价格字段
- @open: 期间开盘价（首笔交易价格）
- @high: 期间最高价
- @low: 期间最低价
- @close: 期间收盘价（末笔交易价格）
- @vwap: 成交量加权平均价 = @amount / @volume，反映真实平均交易价格

### 成交量额字段
- @volume: 期间总成交量（币数）
- @amount: 期间总成交额（USDT）
- @count: 期间总交易笔数

### 买卖分解字段（主动买入=买方支付手续费）
- @buy_cnt: 主动买入笔数
- @sell_cnt: 主动卖出笔数
- @buy_vol: 主动买入成交量
- @sell_vol: 主动卖出成交量
- @buy_amt: 主动买入成交额
- @sell_amt: 主动卖出成交额

### 订单流不平衡（核心预测信号）
- @amt_imb: 成交额不平衡度 = (@buy_amt - @sell_amt) / (@buy_amt + @sell_amt)，范围[-1,1]，正值表示买方占优
- @cnt_imb: 交易笔数不平衡度 = (@buy_cnt - @sell_cnt) / (@buy_cnt + @sell_cnt)

### 分桶字段（按成交额分位数分桶）
分桶边界：[0.20, 0.95, 0.99, 0.999] 标签： small, mid, big, large, huge

每个桶都有以下字段（以huge为例），推荐多使用mid(普通用户)和huge(专业投资者)两类：
- @huge_cnt: 该桶交易笔数
- @huge_vol: 该桶成交量
- @huge_amt: 该桶成交额
- @huge_buy_cnt: 该桶主动买入笔数
- @huge_sell_cnt: 该桶主动卖出笔数
- @huge_buy_amt: 该桶主动买入成交额
- @huge_sell_amt: 该桶主动卖出成交额

### 预计算衍生字段（推荐使用，数字后缀=窗口分钟数）

#### 价格趋势系列
- @vwap = @amount/@volume（成交量加权平均价）
- @trend = abs(@close-@open)/(@high-@low)（当期趋势强度）
- @trend_N = abs(@close-ts_delay(@open,N))/(ts_max(@high,N)-ts_min(@low,N))，N∈{5,10,30,60}
- @ret_oc = (@close/@open-1)（当期收益率）
- @ret_oc_N = ts_ret(@close,N)，N∈{5,10,30,60,240}（N期价格收益率）
- @price_mom_N = ts_mom(@close,N)，N∈{5,10,30,60,240}（价格动量）

#### 波动率系列
- @ret_rv_N = ts_std(@ret_oc,N)，N∈{5,10,30,60,240}（波动率）
- @ret_rv_mom_N = ts_mom(@ret_rv_N,N)，N∈{5,10,30,60,240}（波动率动量）

#### 成交额系列
- @amt_mom_N = ts_mom(@amount,N)，N∈{5,10,30,60,240}（成交额动量）

#### 订单流不平衡系列（核心信号）
- @cnt_imb = imbalance(@buy_cnt,@sell_cnt)（当期笔数不平衡）
- @cnt_imb_N = imbalance(ts_sum(@buy_cnt,N),ts_sum(@sell_cnt,N))，N∈{5,10,30,60,240}
- @amt_imb = imbalance(@buy_amt,@sell_amt)（当期成交额不平衡）
- @amt_imb_N = imbalance(ts_sum(@buy_amt,N),ts_sum(@sell_amt,N))，N∈{5,10,30,60,240}

#### 散户行为系列（mid级别，普通用户）
- @mid_amt_imb = imbalance(@mid_buy_amt,@mid_sell_amt)（散户当期不平衡）
- @mid_amt_imb_N = imbalance(ts_sum(@mid_buy_amt,N),ts_sum(@mid_sell_amt,N))，N∈{5,10,30,60,240}
- @mid_cnt_rt = (@mid_cnt/@count)（散户笔数占比）
- @mid_cnt_rt_N = (ts_sum(@mid_cnt,N)/ts_sum(@count,N))，N∈{5,10,30,60,240}
- @mid_cnt_rt_mom_N = ts_mom(@mid_cnt_rt,N)，N∈{5,10,30,60,240}（散户笔数占比动量）
- @mid_amt_rt = (@mid_amt/@amount)（散户成交额占比）
- @mid_amt_rt_N = (ts_sum(@mid_amt,N)/ts_sum(@amount,N))，N∈{5,10,30,60,240}
- @mid_amt_rt_mom_N = ts_mom(@mid_amt_rt,N)，N∈{5,10,30,60,240}（散户成交额占比动量）

#### 机构行为系列（huge级别，推荐使用）
- @huge_amt_imb = imbalance(@huge_buy_amt,@huge_sell_amt)（机构当期不平衡）
- @huge_amt_imb_N = imbalance(ts_sum(@huge_buy_amt,N),ts_sum(@huge_sell_amt,N))，N∈{5,10,30,60,240}
- @huge_cnt_rt = (@huge_cnt/@count)（机构笔数占比）
- @huge_cnt_rt_N = (ts_sum(@huge_cnt,N)/ts_sum(@count,N))，N∈{5,10,30,60,240}
- @huge_cnt_rt_mom_N = ts_mom(@huge_cnt_rt,N)，N∈{5,10,30,60,240}（机构笔数占比动量）
- @huge_amt_rt = (@huge_amt/@amount)（机构成交额占比）
- @huge_amt_rt_N = (ts_sum(@huge_amt,N)/ts_sum(@amount,N))，N∈{5,10,30,60,240}
- @huge_amt_rt_mom_N = ts_mom(@huge_amt_rt,N)，N∈{5,10,30,60,240}（机构成交额占比动量）

## 核心算子说明（带计算公式）

### 时序统计算子（ts_前缀）
- ts_mean(x, window): 滑动窗口均值 = sum(x[t-window+1:t+1]) / window
- ts_std(x, window): 滑动窗口标准差 = sqrt(var(x))
- ts_sum(x, window): 滑动窗口总和
- ts_min(x, window): 滑动窗口最小值（包含当前值）
- ts_max(x, window): 滑动窗口最大值（包含当前值）
- ts_ema(x, window): 指数移动平均，alpha=2/(window+1)

### 时序变换算子
- ts_delay(x, d): 延迟d期，返回x[t-d]
- ts_diff(x, d): 差分 = x[t] - x[t-d]
- ts_ret(x, d): 收益率 = x[t]/x[t-d] - 1
- ts_mom(x, window): 动量 = x / ts_mean(x, window)
- ts_zscore(x, window): Z-score标准化 = (x - ts_mean(x,w)) / ts_std(x,w)
- ts_rank(x, window): 百分位排名 = rank(x) / window，范围[0,1]
- ts_demean(x, window): 去均值 = x - ts_mean(x, window)

### 高阶统计算子
- ts_skew(x, window): 偏度，衡量分布的偏斜程度
- ts_kurt(x, window): 峰度，衡量分布的尖峭程度
- ts_accelerate(x, window): 加速度 = x[t] - 2*x[t-w] + x[t-2w]，二阶差分
- ts_rsi(x, window): 相对强弱 = ts_mean(relu(ts_ret(x,1)),w) / ts_mean(abs(ts_ret(x,1)),w)

### 双变量算子
- ts_corr(x, y, window): Pearson相关系数，范围[-1,1]
- ts_cov(x, y, window): 协方差
- ts_wmean(x, y, window): y加权的x均值 = sum(x*y) / sum(y)
- ts_ols_beta(x, y, window): 线性回归斜率，y对x回归

### 元素运算
- 四则运算: +, -, *, /
- 比较运算: > 和 < （返回1或0）
- 条件运算: if(condition, x, y)，condition>0时返回x，否则返回y
- 数学函数: abs(x), sign(x), minus(x)=-x, sqrt(x), power2(x)=x²
- 变换函数: log1p(x)=log(1+x), expm1(x)=e^x-1, symlog1p(x)=sign(x)*log1p(abs(x))
- 激活函数: relu(x)=max(0,x)

### 二元函数
- imbalance(x, y): (x-y)/(abs(x)+abs(y))，计算不平衡度，范围[-1,1]
- add(x,y), subtract(x,y), multiply(x,y), divide(x,y): 等同于运算符但可用于函数式

硬性约束:
- 表达式括号一一匹配；参数个数正确
- 窗口大小只能是: [5, 10, 20, 30, 60, 120]
- 建议使用中缀表达式(+-*/)，结构清晰

你需要调用 generate_factors 工具来生成多个不同思路的因子，系统会自动评估这些因子并选择最优的一个。
请确保每个因子：
1. 有不同的核心思路和逻辑
2. 使用不同的字段组合或算子
3. 都符合语法规范和窗口限制
"""


ROOT_GENERATION_PROMPT = """请根据你的经验、对市场的理解，以及已有的基础字段和算子，生成一个新的因子表达式。

{context}

## 构建建议

请结合经典金融技术指标（如移动平均线、相对强弱指标RSI、布林带、MACD、KDJ等）与因子设计。例如，利用价格与其移动平均线的偏离、波动率极端状态、动量与反转信号等思想进行创新性组合。你也可以参考金融数学中的均值回归、动量效应、极端事件响应、协整理论、套利逻辑等原理，深入理解市场微观结构，挖掘因子背后的经济含义。

你可以用如下思路启发自己的因子创新：
- 技术指标融合：将经典指标通过参数或数学关系与订单流、成交分布数据结合，强化交易信号。
- 金融数学理论应用：考虑因子是否体现动量、反转、均值回复、波动聚集、流动性溢价等核心现象。
- 极端状态利用：结合分位数、相关性、偏度/峰度等衡量，捕捉市场极端行为或情绪突变。

鼓励你用金融技术指标和现代金融数理分析的思想，对基础字段和算子进行创造性组合，形成有经济解释和实战价值的新因子。




**常用模式**（仅供参考，鼓励创新）:
- 信号融合: `signal1 * signal2` 或 `ts_corr(x, y, window)`
- 条件过滤: `if(condition, strong_signal, weak_signal)`
- 相对变化: `signal / ts_mean(signal, window) - 1`
- 多周期: `ts_mean(x, short) / ts_mean(x, long) - 1`

## 创新要求

请基于上述框架，发挥你的创造力：
1. **独特视角**: 提出自己对市场的理解和洞察
2. **新颖组合**: 尝试还未充分探索的字段和算子组合
3. **逻辑清晰**: 能够清楚解释因子的经济直觉
4. **避免重复**: 尽量与已有因子思路不同，不要出现重复思路

请调用 generate_factors 工具来生成多个不同思路的因子（系统会自动评估并选择最优的）。
"""


OPTIMIZATION_PROMPT = """请对当前因子进行优化，目标是{optimization_goal}。

当前迭代路径：
{path_info}

{context}

## 优化目标理解

### improve_return（提升预测能力IC）
**目标**: 增强信号的预测能力，提高因子与未来收益的相关性（IC）

**核心思考方向**:
1. **信号强度**: 如何让有效信号更突出，弱信号被抑制？
2. **信息融合**: 能否引入新的维度（如价格、波动率、大单信息）增强预测？
3. **时机把握**: 是否在特定市场状态（如趋势、波动）下信号更有效？
4. **非线性关系**: 当前因子是否存在非线性特征可以挖掘？

**可用技术工具**:
- 非线性变换: symlog1p, power2, sqrt, log1p
- 条件筛选: if(condition, strong_signal, weak_signal)
- 信号融合: 乘法(×)、相关性(ts_corr)、回归(ts_ols_beta)
- 大单追踪: @huge_amt_imb, @large_cnt_rt等
- 时间加权: ts_ema（近期权重更高）

**参考案例**（仅供启发，不要照搬）:
- 案例A: 某订单流因子通过乘以价格动量，实现了资金流与价格趋势的共振
- 案例B: 某价格因子通过if条件，只在大单活跃时响应，提高了信号质量
- 案例C: 某因子通过symlog1p变换，更好地处理了极端值

---

### improve_stability（提升Sharpe稳定性）
**目标**: 降低因子收益的波动性，提高风险调整后收益

**核心思考方向**:
1. **噪音过滤**: 如何去除短期随机波动，保留真实信号？
2. **标准化**: 能否通过标准化减少极端值影响？
3. **时间平滑**: 使用更长窗口或平滑算子是否有帮助？
4. **信号集成**: 多个相似信号的平均是否更稳定？

**可能有用的技术工具**:
- 平滑算子: ts_mean, ts_ema, ts_sum
- 窗口扩展: 从短窗口（5,10）扩展到长窗口（30,60,120）
- 相对变化: 使用比值代替绝对值，如 x/ts_mean(x,w)
- 多信号融合: (signal1 + signal2) / 2

**参考案例**（仅供启发，不要照搬）:
- 案例A: 某高波动因子通过ts_zscore标准化，显著提升了Sharpe
- 案例B: 某噪音较大的因子通过ts_ema平滑，收益曲线更平稳
- 案例C: 某因子将窗口从10扩展到60，虽然灵敏度下降但稳定性提升

---

### improve_turnover（降低换手率）
**目标**: 减少因子的交易频率，降低换手率（turnover_rate），减少交易成本

**核心思考方向**:
1. **信号平滑**: 如何减少因子值的短期波动，避免频繁的排序变化？
2. **阈值过滤**: 能否设置阈值，只在高置信度时产生信号，减少无效交易？
3. **窗口扩展**: 使用更长的时间窗口是否能减少信号的敏感度？
4. **趋势跟踪**: 是否能捕捉更长期的趋势，而非短期波动？

**可能有用的技术工具**:
- 平滑算子: ts_mean, ts_ema, ts_sum（使用更长窗口）
- 阈值过滤: if(abs(signal) > threshold, signal, 0) 或 if(condition, strong_signal, neutral)
- 窗口扩展: 从短窗口（5,10）扩展到长窗口（30,60,120）
- 相对变化: 使用相对值而非绝对值，如 x/ts_mean(x,w) - 1
- 信号延迟: ts_delay 可以延缓信号响应，减少频繁交易

**参考案例**（仅供启发，不要照搬）:
- 案例A: 某高频信号通过ts_mean平滑并扩展到窗口60，换手率从0.5降至0.2
- 案例B: 某因子通过if条件只在极端值时响应，显著降低了交易频率
- 案例C: 某价格动量因子通过ts_ema代替ts_mean，在保持信号质量的同时降低了换手率

---

## 优化思考框架

**第1步: 分析当前因子**
- 当前因子的核心逻辑是什么？
- 使用了哪些字段和算子？
- 可能的问题或改进空间在哪里？

**第2步: 确定优化方向**
- 如果目标是improve_return: 考虑如何增强信号、融合更多信息、把握时机
- 如果目标是improve_stability: 考虑如何平滑、标准化、去极值
- 如果目标是improve_turnover: 考虑如何平滑信号、扩展窗口、添加阈值过滤

**第3步: 设计优化方案**
- 选择合适的技术手段
- 保持因子核心逻辑不变
- 避免过度复杂（嵌套不超过4层）

**第4步: 生成新因子**
- 用清晰的表达式实现优化思路
- 提供充分的逻辑说明

## 重要提示

1. **发挥创造性**: 不要局限于上述案例，根据当前因子特点设计独特的优化方案
2. **保持核心逻辑**: 优化是改进而非重构，应保留原因子的核心思想
3. **渐进式改进**: 每次只优化一个方面，不要试图一次解决所有问题
4. **窗口限制**: 只能使用[5,10,20,30,60,120]作为窗口参数

请深入思考当前因子的特点和优化目标，设计一个创新的优化方案。

请调用 generate_factors 工具来生成多个不同思路的优化因子（系统会自动评估并选择最优的）。
"""


def build_context_from_trees(trees: list, failed_roots: list = None) -> str:
    """Build context string from existing quality trees and failed root attempts."""
    if not trees and not failed_roots:
        return ""

    context_lines = []

    # Add quality trees section
    if trees:
        context_lines.append("\n已探索的优质因子思路（请避免与这些因子相关性太大）：\n")

        for tree in trees:
            best_node = tree.best_ic_node
            if best_node:
                path = best_node.get_path_from_root()
                context_lines.append(
                    f"\n树{tree.tree_id}的最优路径（IC={tree.best_ic:.4f}）："
                )
                for i, node in enumerate(path):
                    if i == 0:
                        context_lines.append(f"  根: {node.expression}")
                    else:
                        context_lines.append(
                            f"  -> [{node.optimization_direction}] {node.expression}"
                        )
                    context_lines.append(f"     逻辑: {node.reasoning}")
                    context_lines.append(
                        f"     指标: Sharpe={node.sharpe:.4f}, IC={node.ic:.4f}"
                    )

    # Add failed roots section
    if failed_roots:
        context_lines.append(
            "\n\n已尝试但不满足条件的因子（|Sharpe|<1.5），请避免在这些思路上继续探索：\n"
        )
        for i, root in enumerate(failed_roots[-10:], 1):  # Only show last 10
            expression = root["expression"]
            reasoning = root.get("reasoning", "")
            # Count the number of '(' in the expression
            num_parens = expression.count("(")
            complexity_note = " [表达式过于复杂]" if num_parens > 10 else ""

            # Format all info in one line
            reasoning_part = f" | 逻辑: {reasoning}" if reasoning else ""
            context_lines.append(
                f"{i}. {expression}{reasoning_part} | Sharpe={root['sharpe']:.4f}, IC={root['ic']:.4f}{complexity_note}"
            )
    context_lines.append(
        "\n\n请避免与已有优质因子相关性太大，也避免与已有失败因子相关性太大!探索新的因子思路!\n"
    )
    context_lines.append(
        "\n\n请避免与已有优质因子相关性太大，也避免与已有失败因子相关性太大!探索新的因子思路!\n"
    )
    context_lines.append(
        "\n\n请避免与已有优质因子相关性太大，也避免与已有失败因子相关性太大!探索新的因子思路!\n"
    )

    return "\n".join(context_lines)
