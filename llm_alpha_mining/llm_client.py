"""LLM client for factor generation using Langchain framework."""

from typing import Optional, List, Dict, Any
import logging

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from .settings import settings

logger = logging.getLogger(__name__)


class LLMClient:
    """OpenAI-compatible Chat Completions client using Langchain."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 60.0,
        temperature: Optional[float] = None,
    ) -> None:
        self.base_url = (base_url or settings.openai_base_url).rstrip("/")
        self.api_key = api_key or settings.openai_api_key
        self.model = model or settings.openai_model
        self.timeout = timeout
        self.temperature = (
            temperature if temperature is not None else settings.llm_temperature
        )

        # Initialize Langchain ChatOpenAI client
        self.llm = ChatOpenAI(
            model=self.model,
            openai_api_key=self.api_key,
            openai_api_base=self.base_url,
            temperature=self.temperature,
            timeout=self.timeout,
            max_retries=2,
        )

    def chat(self, system: str, user: str) -> str:
        """Send a chat completion request and return the response."""
        logger.info(f"Sending request to LLM model: {self.model}")
        try:
            messages = [
                SystemMessage(content=system),
                HumanMessage(content=user),
            ]

            response = self.llm.invoke(messages)
            content = response.content.strip()

            logger.info(f"Received response from LLM (length: {len(content)})")
            return content
        except Exception as e:
            logger.error(f"LLM request failed: {e}")
            raise

    def chat_with_tools(
        self,
        system: str,
        user: str,
        tools: List[Dict[str, Any]],
        tool_choice: str = "required",
    ) -> Dict[str, Any]:
        """
        Send a chat completion request with tools and return the tool call.

        Args:
            system: System prompt
            user: User prompt
            tools: List of tool definitions in OpenAI format
            tool_choice: "auto", "required", "none", or specific tool name

        Returns:
            Dictionary containing tool call information:
            {
                "name": tool_name,
                "arguments": {...}
            }
        """
        logger.info(
            f"Sending request to LLM model: {self.model} with {len(tools)} tools"
        )
        try:
            messages = [
                SystemMessage(content=system),
                HumanMessage(content=user),
            ]

            # Bind tools to LLM
            # Convert tool_choice to langchain format
            llm_with_tools = self.llm.bind_tools(
                tools=tools,
                tool_choice=tool_choice if tool_choice != "required" else "any",
            )

            response = llm_with_tools.invoke(messages)

            # Check if there are tool calls
            if not response.tool_calls:
                logger.error("No tool calls in response")
                raise ValueError("LLM did not return tool calls")

            # Get the first tool call
            tool_call = response.tool_calls[0]
            tool_name = tool_call["name"]
            arguments = tool_call["args"]

            return {"name": tool_name, "arguments": arguments}

        except Exception as e:
            logger.error(f"LLM request with tools failed: {e}")
            raise
