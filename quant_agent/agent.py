"""
QuantResearchAgent - 自主因子研究员 Agent。

核心循环（Agentic Loop）：
1. 构建上下文（实验历史 + 当前状态 + 自适应提示）
2. LLM 决定下一步行动（调用工具）
3. 执行工具，获取结果
4. 工具结果反馈给 LLM（内循环，允许连续工具调用）
5. 更新记忆
6. 检查停止条件

参考 Anthropic "Building Effective Agents" 的 Autonomous Agent 模式。
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from typing import Optional

# 确保项目根目录在 path 中
_repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_dir not in sys.path:
    sys.path.insert(0, _repo_dir)

from quant_agent import config as agent_config
from quant_agent.llm.client import AgentLLMClient
from quant_agent.memory.experiment_store import ExperimentStore
from quant_agent.memory.context_builder import ContextBuilder
from quant_agent.prompts.system import (
    get_system_prompt,
    get_factor_mode,
    ITERATION_PROMPT_TEMPLATE,
)

# 导入工具模块（触发注册）
from quant_agent.tools import registry
import quant_agent.tools.backtest  # noqa: F401
import quant_agent.tools.search  # noqa: F401
import quant_agent.tools.memory_tools  # noqa: F401
import quant_agent.tools.analysis  # noqa: F401

logger = logging.getLogger(__name__)


class QuantResearchAgent:
    """
    自主因子研究员 Agent。

    特点：
    - 完全自主决策：LLM 决定搜索资料、设计因子、回测还是优化
    - 结构化记忆：所有实验结果持久化，避免重复
    - 反馈驱动：回测结果直接反馈给 LLM，驱动下一步决策
    - 自适应策略：根据连续失败次数、类别成功率动态调整
    - Token 预算控制：智能裁剪上下文，避免膨胀
    """

    def __init__(
        self,
        research_goal: str = "",
        model: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> None:
        # LLM 客户端
        self.llm = AgentLLMClient(
            model=model,
            temperature=temperature,
        )

        # 实验存储
        self.experiment_store = ExperimentStore(agent_config.EXPERIMENT_STORE_PATH)

        # 注入实验存储到记忆工具
        from quant_agent.tools.memory_tools import set_store

        set_store(self.experiment_store)

        # 上下文构建器
        self.context_builder = ContextBuilder(
            max_chars=agent_config.CONTEXT_MAX_TOKENS * 3
        )

        # 因子挖掘模式
        self.factor_mode = get_factor_mode()

        # 研究目标
        if research_goal:
            self.research_goal = research_goal
        elif self.factor_mode == "crosssection":
            self.research_goal = f"自主探索并发现 IC > {agent_config.TARGET_CS_IC}、多空收益分化明显的高质量截面因子"
        else:
            self.research_goal = (
                f"自主探索并发现 sharpe > {agent_config.TARGET_SHARPE}, "
                f"bps_return > {agent_config.TARGET_BPS_RETURN} 的高质量 CTA 时序因子"
            )

        # 工具 schemas
        self.tool_schemas = registry.get_tool_schemas()

        # 运行状态
        self.iteration = 0
        self.consecutive_failures = 0
        self.total_backtests = 0

        logger.info(f"QuantResearchAgent initialized")
        logger.info(f"Factor mode: {self.factor_mode}")
        logger.info(f"Research goal: {self.research_goal}")
        logger.info(f"Available tools: {registry.tool_names}")
        logger.info(
            f"Loaded {len(self.experiment_store.experiments)} historical experiments"
        )

    def run(self, max_iterations: int = 0) -> dict:
        """
        运行 Agent 主循环。

        Args:
            max_iterations: 最大迭代次数，0 表示使用配置默认值

        Returns:
            运行结果摘要
        """
        max_iter = max_iterations or agent_config.MAX_ITERATIONS

        logger.info("=" * 80)
        logger.info("🚀 QuantResearchAgent 启动")
        logger.info(f"目标: {self.research_goal}")
        logger.info(f"最大迭代: {max_iter}")
        logger.info("=" * 80)

        # 初始化 LLM 消息（根据 factor_mode 选择对应 prompt）
        self.llm.reset_messages(get_system_prompt())

        start_time = time.time()

        try:
            for self.iteration in range(1, max_iter + 1):
                logger.info(f"\n{'='*60}")
                logger.info(f"📍 迭代 {self.iteration}/{max_iter}")
                logger.info(f"{'='*60}")

                should_stop = self._run_one_iteration(max_iter)

                if should_stop:
                    logger.info("🛑 Agent 决定停止")
                    break

                # 检查连续失败
                if self.consecutive_failures >= agent_config.MAX_CONSECUTIVE_FAILURES:
                    logger.warning(
                        f"⚠️ 连续失败 {self.consecutive_failures} 次，"
                        f"超过阈值 {agent_config.MAX_CONSECUTIVE_FAILURES}"
                    )
                    # 不停止，但重置计数器，让 Agent 换方向
                    self.consecutive_failures = 0

        except KeyboardInterrupt:
            logger.info("\n🛑 用户中断")
        except Exception as e:
            logger.error(f"❌ Agent 运行异常: {e}", exc_info=True)

        elapsed = time.time() - start_time
        summary = self._build_summary(elapsed)

        logger.info("\n" + "=" * 80)
        logger.info("📊 运行总结")
        logger.info("=" * 80)
        for k, v in summary.items():
            logger.info(f"  {k}: {v}")

        return summary

    def _run_one_iteration(self, max_iter: int) -> bool:
        """
        执行一次 Agent 迭代。

        Returns:
            True 表示应该停止
        """
        # 1. 构建上下文
        context = self.context_builder.build(
            experiment_store=self.experiment_store,
            research_goal=self.research_goal,
            iteration=self.iteration,
            max_iterations=max_iter,
            consecutive_failures=self.consecutive_failures,
        )

        # 2. 构建用户消息
        user_message = ITERATION_PROMPT_TEMPLATE.format(context=context)
        self.llm.add_user_message(user_message)

        # 3. LLM 决策 + 工具调用内循环
        tool_call_count = 0
        search_call_count = 0  # 本轮搜索次数
        max_tool_calls = agent_config.MAX_TOOL_CALLS_PER_TURN
        max_search = agent_config.MAX_SEARCH_PER_TURN

        while tool_call_count < max_tool_calls:
            response = self.llm.chat(tools=self.tool_schemas)

            if response.finish_reason == "error":
                logger.error(f"LLM 调用出错: {response.content}")
                return False

            # 如果有文本内容，记录 Agent 的思考
            if response.content:
                logger.info(f"🤖 Agent 思考:\n{response.content[:500]}")

            # 如果没有工具调用，本轮结束
            if not response.has_tool_calls():
                logger.info("Agent 本轮思考完毕，无工具调用")
                break

            # 执行工具调用
            for tc in response.tool_calls:
                # 搜索次数限制：超出后注入提示让 LLM 转入因子设计
                if tc.name in ("web_search", "search_arxiv"):
                    if search_call_count >= max_search:
                        logger.info(
                            f"🔍 本轮搜索已达上限({max_search}次)，跳过并提示 LLM 转入设计阶段"
                        )
                        self.llm.add_tool_result(
                            tc.id,
                            '{"message": "本轮搜索次数已达上限，请基于已获取的信息直接设计并回测因子。"}',
                        )
                        continue
                    search_call_count += 1

                tool_call_count += 1
                logger.info(f"🔧 调用工具: {tc.name}")
                logger.info(
                    f"   参数: {json.dumps(tc.arguments, ensure_ascii=False, default=str)[:300]}"
                )

                result = registry.execute(tc.name, tc.arguments)

                # 跟踪回测次数和成功/失败
                self._track_tool_result(tc.name, tc.arguments, result)

                # 截断过长的工具结果
                if len(result) > 5000:
                    result = result[:5000] + "\n... (结果已截断)"

                logger.info(f"   结果: {result[:300]}")

                # 反馈给 LLM
                self.llm.add_tool_result(tc.id, result)

        # 4. Token 预算管理
        token_est = self.llm.get_token_estimate()
        if token_est > 50000:
            logger.info(f"Token 估算 {token_est}，裁剪消息历史")
            self.llm.trim_messages(max_messages=30)

        return False

    def _track_tool_result(self, tool_name: str, arguments: dict, result: str) -> None:
        """跟踪工具调用结果，更新运行状态。"""
        if tool_name == "evaluate_factor":
            self.total_backtests += 1
            try:
                result_dict = json.loads(result) if isinstance(result, str) else result
                if "error" in result_dict:
                    self.consecutive_failures += 1
                elif result_dict.get("is_quality", False):
                    self.consecutive_failures = 0
                    logger.info("🎯 发现优质因子！")
                else:
                    sharpe = result_dict.get("sharpe_ratio", 0)
                    if abs(sharpe) >= 1.5:
                        # 接近目标，不算完全失败
                        self.consecutive_failures = max(
                            0, self.consecutive_failures - 1
                        )
                    else:
                        self.consecutive_failures += 1
            except (json.JSONDecodeError, TypeError):
                self.consecutive_failures += 1

    def _build_summary(self, elapsed: float) -> dict:
        """构建运行总结。"""
        stats = self.experiment_store.get_statistics()
        successes = self.experiment_store.get_successes()

        summary = {
            "运行时间": f"{elapsed:.1f} 秒",
            "总迭代数": self.iteration,
            "总回测数": self.total_backtests,
            "总实验记录": stats["total_experiments"],
            "成功因子数": stats["successes"],
            "失败实验数": stats["failures"],
            "成功率": stats["success_rate"],
        }

        if successes:
            best = max(successes, key=lambda e: e.metrics.get("sharpe_ratio", 0))
            summary["最佳因子"] = best.expression
            summary["最佳 Sharpe"] = best.metrics.get("sharpe_ratio", 0)
            summary["最佳 BPS"] = best.metrics.get("bps_return", 0)

        return summary
