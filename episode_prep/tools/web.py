"""Tavily web search tool."""

from __future__ import annotations

import os

from crewai.tools import tool
from tavily import TavilyClient


@tool("Tavily Web Search")
def tavily_search_tool(query: str, max_results: int = 8) -> str:
    """Search the public web for industry, practitioner, and trade sources.

    Use this for: vendor announcements, agency blog posts, regulatory news,
    APBA/CASP/BHCOE/BACB publications, news articles, podcast/conference
    coverage. Do NOT use this for peer-reviewed academic papers — use the
    academic search tools for those.

    Args:
        query: Search query. Be specific — short specific queries beat broad ones.
        max_results: How many results to return (default 8, max 15).

    Returns:
        Markdown-formatted list of results with title, URL, and snippet.
    """
    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    max_results = min(max_results, 15)
    response = client.search(
        query=query,
        max_results=max_results,
        search_depth="advanced",
        include_answer=False,
    )
    results = response.get("results", [])
    if not results:
        return f"No results for query: {query}"

    lines = [f"# Tavily results for: {query}", ""]
    for i, r in enumerate(results, 1):
        title = r.get("title", "(untitled)")
        url = r.get("url", "")
        content = (r.get("content") or "").strip()
        lines.append(f"## {i}. {title}")
        lines.append(f"URL: {url}")
        lines.append(f"{content}")
        lines.append("")
    return "\n".join(lines)
