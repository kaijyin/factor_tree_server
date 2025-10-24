"""LLM client for factor generation."""

import httpx
from typing import Optional, List, Dict, Any
import logging
import json

from .settings import settings

logger = logging.getLogger(__name__)


class LLMClient:
    """OpenAI-compatible Chat Completions client via httpx."""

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
        self._headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def chat(self, system: str, user: str) -> str:
        """Send a chat completion request and return the response."""
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
        }

        logger.info(f"Sending request to LLM model: {self.model}")
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, headers=self._headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            response = data["choices"][0]["message"]["content"].strip()
            logger.info(f"Received response from LLM (length: {len(response)})")
            return response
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
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "tools": tools,
            "tool_choice": tool_choice,
            "temperature": self.temperature,
        }

        logger.info(
            f"Sending request to LLM model: {self.model} with {len(tools)} tools"
        )
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, headers=self._headers, json=payload)
                resp.raise_for_status()
                data = resp.json()

            message = data["choices"][0]["message"]

            # Check if there are tool calls
            if "tool_calls" not in message or not message["tool_calls"]:
                logger.error("No tool calls in response")
                raise ValueError("LLM did not return tool calls")

            # Get the first tool call
            tool_call = message["tool_calls"][0]
            tool_name = tool_call["function"]["name"]

            # Parse arguments (they come as JSON string)
            arguments = json.loads(tool_call["function"]["arguments"])

            logger.info(f"Received tool call: {tool_name}")
            logger.debug(f"Arguments: {arguments}")

            return {"name": tool_name, "arguments": arguments}

        except Exception as e:
            logger.error(f"LLM request with tools failed: {e}")
            raise
