"""工具注册中心：统一管理所有可用工具。"""

from __future__ import annotations

import json
import inspect
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ToolDef:
    """工具定义"""

    name: str
    description: str
    parameters: Dict[str, Any]  # JSON Schema
    func: Callable
    required: List[str] = field(default_factory=list)


class ToolRegistry:
    """
    工具注册中心。

    所有工具统一注册，自动生成 OpenAI function calling 格式的 schema，
    并提供统一的执行入口。
    """

    def __init__(self) -> None:
        self._tools: Dict[str, ToolDef] = {}

    # ── 注册 ──────────────────────────────────────────
    def register(
        self,
        func: Callable,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        required: Optional[List[str]] = None,
    ) -> None:
        """注册一个工具。"""
        if name in self._tools:
            logger.warning(f"Tool '{name}' already registered, overwriting.")
        self._tools[name] = ToolDef(
            name=name,
            description=description,
            parameters=parameters,
            func=func,
            required=required or [],
        )
        logger.info(f"Registered tool: {name}")

    def tool(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        required: Optional[List[str]] = None,
    ):
        """装饰器：注册工具。"""

        def decorator(func: Callable) -> Callable:
            self.register(func, name, description, parameters, required)
            return func

        return decorator

    # ── 查询 ──────────────────────────────────────────
    @property
    def tool_names(self) -> List[str]:
        return list(self._tools.keys())

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """获取所有已启用工具的 OpenAI function calling schema 列表。"""
        from quant_agent import config as agent_config

        enabled = set(getattr(agent_config, "ENABLED_TOOLS", []))
        schemas = []
        for t in self._tools.values():
            if enabled and t.name not in enabled:
                logger.debug(f"Tool '{t.name}' not in ENABLED_TOOLS, skipping.")
                continue
            schema = {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": {
                        "type": "object",
                        "properties": t.parameters,
                        "required": t.required,
                    },
                },
            }
            schemas.append(schema)
        return schemas

    # ── 执行 ──────────────────────────────────────────
    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """
        执行工具调用。

        Args:
            tool_name: 工具名称
            arguments: 工具参数（dict）

        Returns:
            工具执行结果的字符串表示
        """
        if tool_name not in self._tools:
            return json.dumps(
                {"error": f"Unknown tool: {tool_name}. Available: {self.tool_names}"},
                ensure_ascii=False,
            )

        from quant_agent import config as agent_config

        enabled = set(getattr(agent_config, "ENABLED_TOOLS", []))
        if enabled and tool_name not in enabled:
            return json.dumps(
                {
                    "error": f"Tool '{tool_name}' is not enabled in config (ENABLED_TOOLS)."
                },
                ensure_ascii=False,
            )

        tool_def = self._tools[tool_name]
        try:
            logger.info(f"Executing tool: {tool_name}")
            logger.debug(
                f"Arguments: {json.dumps(arguments, ensure_ascii=False, default=str)[:500]}"
            )

            result = tool_def.func(**arguments)

            # 确保返回字符串
            if isinstance(result, str):
                return result
            return json.dumps(result, ensure_ascii=False, default=str, indent=2)

        except Exception as e:
            error_msg = f"Tool '{tool_name}' execution failed: {type(e).__name__}: {e}"
            logger.error(error_msg, exc_info=True)
            return json.dumps({"error": error_msg}, ensure_ascii=False)


# 全局工具注册中心
registry = ToolRegistry()
