"""搜索工具：支持 Web 搜索和 arXiv 论文搜索。

Provider 选择（通过环境变量 SEARCH_PROVIDER 或 config.py 配置）：
  - duckduckgo : 默认，无需 API Key，pip install duckduckgo-search
  - brave      : Brave Search API，需 BRAVE_API_KEY
  - gemini     : Google Gemini grounding search，需 GEMINI_API_KEY
  - kimi       : Moonshot Kimi 内置 $web_search，需 KIMI_API_KEY / MOONSHOT_API_KEY
"""

from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from typing import Optional

from quant_agent.tools import registry
from quant_agent import config as agent_config

logger = logging.getLogger(__name__)


# ─── DuckDuckGo（默认，无需 Key）────────────────────────────────────────────


def _duckduckgo_search(query: str, max_results: int = 5) -> list[dict]:
    """使用 DuckDuckGo 搜索（无需 API Key）。"""
    try:
        from duckduckgo_search import DDGS

        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append(
                    {
                        "title": r.get("title", ""),
                        "url": r.get("href", ""),
                        "content": r.get("body", "")[:500],
                    }
                )
        return results
    except ImportError:
        return [
            {"error": "duckduckgo_search 未安装，请执行: pip install duckduckgo-search"}
        ]
    except Exception as e:
        logger.error(f"DuckDuckGo search failed: {e}")
        return [{"error": str(e)}]


# ─── Brave Search ────────────────────────────────────────────────────────────


def _brave_search(query: str, max_results: int = 5) -> list[dict]:
    """使用 Brave Search API 搜索，需配置 BRAVE_API_KEY。"""
    api_key = agent_config.BRAVE_API_KEY
    if not api_key:
        return [{"error": "BRAVE_API_KEY 未配置，请设置环境变量或在 config.py 中配置"}]

    try:
        import requests

        resp = requests.get(
            "https://api.search.brave.com/res/v1/web/search",
            headers={
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "X-Subscription-Token": api_key,
            },
            params={
                "q": query,
                "count": min(max_results, 10),
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()

        results = []
        for r in data.get("web", {}).get("results", []):
            results.append(
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "content": r.get("description", "")[:500],
                }
            )
        return results
    except Exception as e:
        logger.error(f"Brave search failed: {e}")
        return [{"error": str(e)}]


# ─── Gemini Grounding Search ──────────────────────────────────────────────────


def _gemini_search(query: str, max_results: int = 5) -> list[dict]:
    """使用 Google Gemini grounding search，需配置 GEMINI_API_KEY。"""
    api_key = agent_config.GEMINI_API_KEY
    if not api_key:
        return [{"error": "GEMINI_API_KEY 未配置，请设置环境变量或在 config.py 中配置"}]

    model = agent_config.GEMINI_MODEL
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    try:
        import requests

        resp = requests.post(
            endpoint,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            json={
                "contents": [{"parts": [{"text": query}]}],
                "tools": [{"google_search": {}}],
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()

        if data.get("error"):
            err = data["error"]
            return [
                {"error": f"Gemini API error ({err.get('code')}): {err.get('message')}"}
            ]

        candidate = (data.get("candidates") or [{}])[0]
        # 提取文本内容
        parts = candidate.get("content", {}).get("parts", [])
        content = "\n".join(p.get("text", "") for p in parts if p.get("text"))

        # 提取 grounding citations
        chunks = candidate.get("groundingMetadata", {}).get("groundingChunks", [])
        citations = [
            {
                "title": c.get("web", {}).get("title", ""),
                "url": c.get("web", {}).get("uri", ""),
                "content": "",
            }
            for c in chunks
            if c.get("web", {}).get("uri")
        ][:max_results]

        # 把摘要作为第一条结果返回
        results = [{"title": "Gemini Answer", "url": "", "content": content[:800]}]
        results.extend(citations)
        return results
    except Exception as e:
        logger.error(f"Gemini search failed: {e}")
        return [{"error": str(e)}]


# ─── Kimi / Moonshot $web_search ─────────────────────────────────────────────


def _kimi_search(query: str, max_results: int = 5) -> list[dict]:
    """使用 Kimi (Moonshot) 内置 $web_search 工具，需配置 KIMI_API_KEY 或 MOONSHOT_API_KEY。

    $web_search 是 builtin_function，需要两轮对话：
      Turn 1: 发送查询 → 模型返回 tool_calls（声明要搜索）
      Turn 2: 回传空 tool result → 模型返回带 search_results 的最终答复
    """
    api_key = agent_config.KIMI_API_KEY
    if not api_key:
        return [
            {
                "error": "KIMI_API_KEY / MOONSHOT_API_KEY 未配置，请设置环境变量或在 config.py 中配置"
            }
        ]

    base_url = agent_config.KIMI_BASE_URL.rstrip("/")
    # 使用搜索专用模型（kimi-k2-thinking 不适合搜索）
    model = agent_config.KIMI_SEARCH_MODEL
    endpoint = f"{base_url}/chat/completions"
    tools = [{"type": "builtin_function", "function": {"name": "$web_search"}}]

    try:
        import requests

        messages: list[dict] = [{"role": "user", "content": query}]

        # ── Turn 1 ──────────────────────────────────────────────────────────
        resp = requests.post(
            endpoint,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            json={"model": model, "messages": messages, "tools": tools},
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        logger.debug(f"Kimi search turn1 keys: {list(data.keys())}")

        choice1 = (data.get("choices") or [{}])[0]
        msg1 = choice1.get("message", {})
        tool_calls = msg1.get("tool_calls") or []

        if tool_calls:
            # ── Turn 2：回传 tool result，让 Kimi 完成搜索 ──────────────────
            messages.append(msg1)  # assistant 消息（含 tool_calls）
            for tc in tool_calls:
                # 关键：content 必须原封不动地回传 arguments（json 字符串）
                # 文档说明："只需要原封不动返回 arguments 即可"
                tc_args_str = tc.get("function", {}).get("arguments", "{}")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", ""),
                        "name": tc.get("function", {}).get("name", "$web_search"),
                        "content": tc_args_str,  # 原封不动回传 arguments
                    }
                )

            resp2 = requests.post(
                endpoint,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                json={"model": model, "messages": messages, "tools": tools},
                timeout=60,
            )
            resp2.raise_for_status()
            data = resp2.json()
            logger.debug(f"Kimi search turn2 keys: {list(data.keys())}")
        else:
            logger.debug(
                "Kimi search: turn1 returned no tool_calls, using turn1 data directly"
            )

        # ── 解析结果 ─────────────────────────────────────────────────────────
        results = []
        # search_results 字段（Moonshot API 在顶层返回）
        for r in (data.get("search_results") or [])[:max_results]:
            results.append(
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "content": r.get("content", "")[:500],
                }
            )

        # 若无 search_results，把模型的文字回答作为摘要
        if not results:
            choice = (data.get("choices") or [{}])[0]
            answer = choice.get("message", {}).get("content", "")
            if answer:
                results.append(
                    {"title": "Kimi Answer", "url": "", "content": answer[:800]}
                )
            else:
                logger.warning(
                    f"Kimi search: empty response. data keys={list(data.keys())}"
                )

        return results
    except Exception as e:
        logger.error(f"Kimi search failed: {e}")
        return [{"error": str(e)}]


def _arxiv_search(query: str, max_results: int = 5) -> list[dict]:
    """搜索 arXiv 论文。"""
    try:
        import urllib.request
        import xml.etree.ElementTree as ET

        encoded_query = urllib.parse.quote(query)
        url = f"http://export.arxiv.org/api/query?search_query=all:{encoded_query}&start=0&max_results={max_results}&sortBy=relevance"

        req = urllib.request.Request(url, headers={"User-Agent": "QuantAgent/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            xml_data = resp.read().decode("utf-8")

        root = ET.fromstring(xml_data)
        ns = {"atom": "http://www.w3.org/2005/Atom"}

        results = []
        for entry in root.findall("atom:entry", ns):
            title = entry.find("atom:title", ns)
            summary = entry.find("atom:summary", ns)
            link = entry.find("atom:id", ns)
            published = entry.find("atom:published", ns)

            results.append(
                {
                    "title": title.text.strip() if title is not None else "",
                    "url": link.text.strip() if link is not None else "",
                    "summary": (
                        summary.text.strip()[:400] if summary is not None else ""
                    ),
                    "published": (
                        published.text.strip()[:10] if published is not None else ""
                    ),
                }
            )
        return results
    except Exception as e:
        logger.error(f"arXiv search failed: {e}")
        return [{"error": str(e)}]


# ─── 注册工具 ─────────────────────────────────────────


_SEARCH_DISPATCH = {
    "duckduckgo": _duckduckgo_search,
    "brave": _brave_search,
    "gemini": _gemini_search,
    "kimi": _kimi_search,
}


@registry.tool(
    name="web_search",
    description=(
        "搜索互联网获取量化研究资料。可以搜索量化策略、CTA因子、技术分析等。\n"
        "建议使用英文关键词以获得更好的结果。\n"
        f"当前 provider: {agent_config.SEARCH_PROVIDER or 'duckduckgo'} "
        "(可通过环境变量 SEARCH_PROVIDER 切换: duckduckgo | brave | gemini | kimi)\n"
        "注意：返回结果可能是综合文字摘要（无独立URL），这是正常现象，内容本身已包含搜索到的信息。"
        "收到结果后请直接基于内容设计因子，不要因为没有URL而反复搜索。"
    ),
    parameters={
        "query": {
            "type": "string",
            "description": "搜索查询词。建议使用英文关键词，如 'CTA momentum factor cryptocurrency intraday'。",
        },
        "max_results": {
            "type": "integer",
            "description": "最大返回结果数，默认 5。",
        },
    },
    required=["query"],
)
def web_search(query: str, max_results: int = 5) -> list[dict]:
    """搜索互联网获取量化研究资料。"""
    provider = (agent_config.SEARCH_PROVIDER or "duckduckgo").strip().lower()
    logger.info(f"Web search [{provider}]: '{query}' (max_results={max_results})")

    search_fn = _SEARCH_DISPATCH.get(provider)
    if search_fn is None:
        logger.warning(f"未知的 SEARCH_PROVIDER='{provider}'，回退到 duckduckgo")
        search_fn = _duckduckgo_search

    results = search_fn(query, max_results)
    if not results:
        return [{"message": "未找到相关结果"}]
    return results


@registry.tool(
    name="search_arxiv",
    description=(
        "搜索 arXiv 上的量化金融论文。\n"
        "适合搜索学术性的因子研究、市场微观结构、CTA策略等论文。\n"
        "返回论文列表，每条包含 title, url, summary, published。"
    ),
    parameters={
        "query": {
            "type": "string",
            "description": "搜索查询词，如 'cryptocurrency momentum factor', 'order flow imbalance prediction'。",
        },
        "max_results": {
            "type": "integer",
            "description": "最大返回结果数，默认 5。",
        },
    },
    required=["query"],
)
def search_arxiv(query: str, max_results: int = 5) -> list[dict]:
    """搜索 arXiv 论文。"""
    logger.info(f"arXiv search: '{query}' (max_results={max_results})")
    return _arxiv_search(query, max_results)
