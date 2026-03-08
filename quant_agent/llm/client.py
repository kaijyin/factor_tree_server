"""LLM 客户端：支持多轮对话 + 工具调用的 Agent Loop 客户端。"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from openai import OpenAI

from quant_agent import config as agent_config

logger = logging.getLogger(__name__)


@dataclass
class ToolCall:
    """一次工具调用。"""

    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class AgentResponse:
    """Agent LLM 响应。"""

    content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    finish_reason: str = ""

    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0


class AgentLLMClient:
    """
    支持 Agent Loop 的 LLM 客户端。

    特点：
    - 基于 OpenAI SDK（兼容 DeepSeek, OpenAI, 其他兼容 API）
    - 维护多轮消息历史
    - 支持连续工具调用
    - 错误重试
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> None:
        self.base_url = (base_url or agent_config.LLM_BASE_URL).rstrip("/")
        self.api_key = api_key or agent_config.LLM_API_KEY
        self.model = model or agent_config.LLM_MODEL
        self.temperature = (
            temperature if temperature is not None else agent_config.LLM_TEMPERATURE
        )
        self.max_tokens = max_tokens or agent_config.LLM_MAX_TOKENS

        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=agent_config.LLM_TIMEOUT,
            max_retries=2,
        )

        # 消息历史
        self.messages: List[Dict[str, Any]] = []

        logger.info(
            f"LLM Client initialized: model={self.model}, base_url={self.base_url}"
        )

    def reset_messages(self, system_prompt: str) -> None:
        """重置消息历史，设置系统提示。"""
        self.messages = [{"role": "system", "content": system_prompt}]

    def add_user_message(self, content: str) -> None:
        """添加用户消息。"""
        self.messages.append({"role": "user", "content": content})

    def add_tool_result(self, tool_call_id: str, result: str) -> None:
        """添加工具调用结果。"""
        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": result,
            }
        )

    def chat(self, tools: Optional[List[Dict]] = None) -> AgentResponse:
        """
        发送当前消息历史给 LLM，获取响应。

        Args:
            tools: 工具 schema 列表（OpenAI function calling 格式）

        Returns:
            AgentResponse，可能包含文本内容和/或工具调用
        """
        max_retries = 5
        base_delay = 10.0  # 秒

        for attempt in range(max_retries):
            try:
                kwargs = {
                    "model": self.model,
                    "messages": self.messages,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                }
                if tools:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = "auto"

                logger.info(f"Sending request to LLM (messages={len(self.messages)})")
                response = self.client.chat.completions.create(**kwargs)

                choice = response.choices[0]
                message = choice.message

                # 将 assistant 消息添加到历史
                msg_dict: Dict[str, Any] = {"role": "assistant"}
                if message.content:
                    msg_dict["content"] = message.content
                if message.tool_calls:
                    msg_dict["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in message.tool_calls
                    ]
                self.messages.append(msg_dict)

                # 构建响应
                agent_response = AgentResponse(
                    content=message.content or "",
                    finish_reason=choice.finish_reason or "",
                )

                if message.tool_calls:
                    for tc in message.tool_calls:
                        try:
                            arguments = json.loads(tc.function.arguments)
                        except json.JSONDecodeError:
                            logger.error(
                                f"Failed to parse tool arguments: {tc.function.arguments}"
                            )
                            arguments = {}

                        agent_response.tool_calls.append(
                            ToolCall(
                                id=tc.id,
                                name=tc.function.name,
                                arguments=arguments,
                            )
                        )

                logger.info(
                    f"LLM response: content_len={len(agent_response.content)}, "
                    f"tool_calls={len(agent_response.tool_calls)}, "
                    f"finish_reason={agent_response.finish_reason}"
                )

                return agent_response

            except Exception as e:
                # 判断是否为 429 / overloaded，若是则指数退避重试
                err_str = str(e)
                is_rate_limit = (
                    "429" in err_str
                    or "overloaded" in err_str
                    or "rate" in err_str.lower()
                )
                if is_rate_limit and attempt < max_retries - 1:
                    delay = base_delay * (2**attempt)
                    logger.warning(
                        f"LLM rate limit / overloaded (attempt {attempt + 1}/{max_retries}), "
                        f"retrying in {delay:.0f}s..."
                    )
                    time.sleep(delay)
                    continue

                logger.error(f"LLM request failed: {e}", exc_info=True)
                return AgentResponse(content=f"[LLM ERROR] {e}", finish_reason="error")

        # 所有重试耗尽
        return AgentResponse(
            content="[LLM ERROR] max retries exceeded", finish_reason="error"
        )

    def get_token_estimate(self) -> int:
        """粗略估算当前消息历史的 token 数。"""
        total_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in self.messages)
        return total_chars // 3  # 粗略估算：3 chars ≈ 1 token

    def trim_messages(self, max_messages: int = 40) -> None:
        """裁剪消息历史，保留系统消息 + 最近的消息。"""
        if len(self.messages) <= max_messages:
            return

        # 保留第一条系统消息
        system = self.messages[0] if self.messages[0]["role"] == "system" else None
        kept = self.messages[-max_messages + (1 if system else 0) :]

        if system:
            self.messages = [system] + kept
        else:
            self.messages = kept

        logger.info(f"Trimmed messages to {len(self.messages)}")
