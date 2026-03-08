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

        messages: list[dict] = [
            {
                "role": "system",
                "content": (
                    "你是一名专业的量化金融研究员，擅长期货CTA策略和截面因子挖掘。"
                    "在搜索并阅读网页内容后，请重点关注以下方面进行总结：\n"
                    "1. 量化因子/信号的具体构造方法和数学公式；\n"
                    "2. 用到的数据字段（价格、成交量、订单流、买卖不平衡等）；\n"
                    "3. 回看窗口、数据频率等关键参数设置；\n"
                    "4. 策略或因子的有效性结论（IC、Sharpe、胜率等）；\n"
                    "5. 对构造新量化因子的启发和可借鉴的计算逻辑。\n"
                    "如果搜索结果与量化因子挖掘关系不大，请如实说明，并提炼其中可能有价值的部分。"
                    "回答请使用中文。"
                ),
            },
            {"role": "user", "content": query},
        ]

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
        # 注意：$web_search builtin 不返回原始 URL 列表。
        # Kimi 后端自行搜索、爬取并阅读网页，最终返回综合总结文字（finish_reason=stop）。
        # 原始搜索内容已计入 prompt_tokens，不暴露给调用方，这是正常行为。
        results = []
        choice = (data.get("choices") or [{}])[0]
        answer = choice.get("message", {}).get("content", "")
        if answer:
            results.append({"title": "Kimi Web Search", "url": "", "content": answer})
        else:
            logger.warning(
                f"Kimi search: empty response. data keys={list(data.keys())}"
            )

        return results
    except Exception as e:
        logger.error(f"Kimi search failed: {e}")
        return [{"error": str(e)}]


def _arxiv_search(query: str, max_results: int = 5) -> list[dict]:
    """搜索 arXiv 论文。根据 ARXIV_READ_MODE 决定是只读摘要还是读取 PDF 全文。"""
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

        entries = []
        for entry in root.findall("atom:entry", ns):
            title = entry.find("atom:title", ns)
            summary = entry.find("atom:summary", ns)
            link = entry.find("atom:id", ns)
            published = entry.find("atom:published", ns)
            entries.append(
                {
                    "title": title.text.strip() if title is not None else "",
                    "url": link.text.strip() if link is not None else "",
                    "summary": summary.text.strip() if summary is not None else "",
                    "published": (
                        published.text.strip()[:10] if published is not None else ""
                    ),
                }
            )

        read_mode = getattr(agent_config, "ARXIV_READ_MODE", "summary").strip().lower()
        if read_mode != "pdf":
            return entries

        # ─── PDF 模式：下载 PDF → 提取文字 → LLM 总结 ───
        concurrency = getattr(agent_config, "ARXIV_PDF_CONCURRENCY", 3)
        pdf_entries = entries[:concurrency]  # 限制同时处理数量
        logger.info(
            f"arXiv PDF mode: processing {len(pdf_entries)}/{len(entries)} papers"
        )

        results = []
        for entry in pdf_entries:
            paper_url = entry["url"]  # e.g. http://arxiv.org/abs/2301.12345v1
            paper_id = paper_url.rstrip("/").split("/")[-1]
            pdf_url = f"https://arxiv.org/pdf/{paper_id}.pdf"

            logger.info(f"  Downloading PDF: {pdf_url}")
            pdf_text = _download_and_extract_pdf(pdf_url)
            if not pdf_text:
                logger.warning(
                    f"  PDF extraction failed for {paper_id}, falling back to summary"
                )
                results.append(entry)
                continue

            logger.info(
                f"  Extracted {len(pdf_text)} chars from {paper_id}, sending to LLM..."
            )
            llm_analysis = _llm_summarize_paper(
                title=entry["title"],
                pdf_text=pdf_text,
            )
            results.append(
                {
                    "title": entry["title"],
                    "url": entry["url"],
                    "published": entry["published"],
                    "summary": entry["summary"],
                    "pdf_analysis": llm_analysis,
                }
            )

        # 未处理的论文仍返回摘要
        for entry in entries[concurrency:]:
            results.append(entry)

        return results
    except Exception as e:
        logger.error(f"arXiv search failed: {e}")
        return [{"error": str(e)}]


# ─── arXiv PDF 下载与解析 ──────────────────────────────────────────────


def _download_and_extract_pdf(pdf_url: str) -> str:
    """下载 arXiv PDF 并提取文字内容。

    依赖 pymupdf (pip install pymupdf)。如果未安装，返回空字符串并降级到 summary 模式。
    """
    try:
        import fitz  # pymupdf
    except ImportError:
        logger.error("pymupdf 未安装，无法使用 PDF 模式。请运行: pip install pymupdf")
        return ""

    try:
        # 下载 PDF 到内存
        req = urllib.request.Request(
            pdf_url,
            headers={"User-Agent": "QuantAgent/1.0 (mailto:quantagent@example.com)"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            pdf_bytes = resp.read()

        max_pages = getattr(agent_config, "ARXIV_PDF_MAX_PAGES", 12)
        max_chars = getattr(agent_config, "ARXIV_PDF_MAX_CHARS", 30000)

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        text_parts = []
        total_chars = 0

        for page_num in range(min(len(doc), max_pages)):
            page = doc[page_num]
            page_text = page.get_text("text")
            text_parts.append(page_text)
            total_chars += len(page_text)
            if total_chars >= max_chars:
                break

        doc.close()

        full_text = "\n".join(text_parts)
        if len(full_text) > max_chars:
            full_text = full_text[
                :max_chars
            ] + "\n\n[... 文本已截断，仅保留前 {} 字符 ...]".format(max_chars)

        return full_text.strip()
    except Exception as e:
        logger.error(f"PDF download/extract failed for {pdf_url}: {e}")
        return ""


def _llm_summarize_paper(title: str, pdf_text: str) -> str:
    """调用 LLM 对论文全文进行分析，提取核心理论和实现方法。

    使用配置中的 KIMI_SEARCH_MODEL（较快的模型）来节省时间和 token。
    """
    try:
        api_key = agent_config.KIMI_API_KEY or agent_config.LLM_API_KEY
        base_url = agent_config.KIMI_BASE_URL or agent_config.LLM_BASE_URL
        # 使用搜索模型（快且便宜），不用主模型
        model = (
            getattr(agent_config, "KIMI_SEARCH_MODEL", None) or agent_config.LLM_MODEL
        )

        endpoint = f"{base_url.rstrip('/')}/chat/completions"

        system_prompt = """你是一名量化金融研究专家。请仔细阅读以下学术论文内容，提取并输出以下信息：

## 输出格式要求：

### 1. 核心理论
- 论文的核心研究问题是什么？
- 提出了什么创新理论/假说？
- 关键发现和结论是什么？

### 2. 因子/信号构造方法
- 论文中使用了哪些具体的因子或交易信号？
- 每个因子的数学公式或计算方法是什么？（尽可能写出具体公式）
- 输入变量有哪些？（价格、成交量、订单流等）

### 3. 实现细节
- 数据频率是什么？（tick/分钟/日/周）
- 回看窗口/参数设置是什么？
- 是否有正则化/标准化处理？

### 4. 对量化因子挖掘的启发
- 基于本文的方法论，可以如何构造新的量化因子？
- 有哪些可以直接借鉴的计算逻辑？

请用中文回答，保持简洁但完整。重点关注可以转化为具体因子表达式的内容。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"论文标题：{title}\n\n以下是论文全文内容：\n\n{pdf_text}",
            },
        ]

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

        import requests

        resp = requests.post(
            endpoint,
            headers=headers,
            json={
                "model": model,
                "messages": messages,
                "temperature": 0.3,
                "max_tokens": 4096,
            },
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()

        answer = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        if not answer:
            logger.warning(f"LLM paper summary returned empty for: {title}")
            return "[LLM 未返回分析内容]"

        logger.info(f"  LLM analysis complete for '{title}' ({len(answer)} chars)")
        return answer
    except Exception as e:
        logger.error(f"LLM paper summarization failed: {e}")
        return f"[LLM 分析失败: {e}]"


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
        f"当前阅读模式: {getattr(agent_config, 'ARXIV_READ_MODE', 'summary')} "
        "（可通过 ARXIV_READ_MODE 切换: summary=仅摘要 | pdf=下载PDF全文由LLM深度分析）\n"
        "summary 模式返回: title, url, summary, published。\n"
        "pdf 模式额外返回: pdf_analysis（含核心理论、因子公式、实现细节、量化启发）。"
    ),
    parameters={
        "query": {
            "type": "string",
            "description": "搜索查询词，如 'cryptocurrency momentum factor', 'order flow imbalance prediction'。",
        },
        "max_results": {
            "type": "integer",
            "description": "最大返回结果数，默认 10，建议 5~20。",
        },
    },
    required=["query"],
)
def search_arxiv(query: str, max_results: int = 10) -> list[dict]:
    """搜索 arXiv 论文。"""
    logger.info(f"arXiv search: '{query}' (max_results={max_results})")
    return _arxiv_search(query, max_results)
