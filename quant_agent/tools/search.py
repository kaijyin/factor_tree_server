"""搜索工具：支持 Web 搜索和 arXiv 论文搜索。"""

from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from typing import Optional

from quant_agent.tools import registry
from quant_agent import config as agent_config

logger = logging.getLogger(__name__)


def _tavily_search(query: str, max_results: int = 5) -> list[dict]:
    """使用 Tavily API 搜索。"""
    api_key = agent_config.SEARCH_API_KEY
    if not api_key:
        return [{"error": "TAVILY_API_KEY 未配置，请设置环境变量"}]

    try:
        import requests

        resp = requests.post(
            "https://api.tavily.com/search",
            json={
                "api_key": api_key,
                "query": query,
                "max_results": max_results,
                "include_answer": True,
                "search_depth": "advanced",
            },
            timeout=30,
        )
        data = resp.json()

        results = []
        if data.get("answer"):
            results.append({"type": "answer", "content": data["answer"]})
        for r in data.get("results", []):
            results.append(
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "content": r.get("content", "")[:500],
                }
            )
        return results
    except Exception as e:
        logger.error(f"Tavily search failed: {e}")
        return [{"error": str(e)}]


def _duckduckgo_search(query: str, max_results: int = 5) -> list[dict]:
    """Fallback：使用 DuckDuckGo Lite 搜索（无需 API Key）。"""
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
            {
                "error": "duckduckgo_search 未安装，且 TAVILY_API_KEY 未配置。请安装: pip install duckduckgo-search"
            }
        ]
    except Exception as e:
        logger.error(f"DuckDuckGo search failed: {e}")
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


@registry.tool(
    name="web_search",
    description=(
        "搜索互联网获取量化研究资料。可以搜索量化策略、CTA因子、技术分析等。\n"
        "建议使用英文关键词以获得更好的结果。\n"
        "返回搜索结果列表，每条包含 title, url, content。"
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
    logger.info(f"Web search: '{query}' (max_results={max_results})")

    # 优先使用 Tavily，fallback 到 DuckDuckGo
    if agent_config.SEARCH_API_KEY:
        results = _tavily_search(query, max_results)
    else:
        results = _duckduckgo_search(query, max_results)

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
