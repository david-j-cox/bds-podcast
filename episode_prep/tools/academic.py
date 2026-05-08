"""Academic search tools: Semantic Scholar, arXiv, PubMed."""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from typing import Any

import arxiv
import requests
from crewai.tools import tool


# ---------------------------------------------------------------------------
# Semantic Scholar
# ---------------------------------------------------------------------------

SEMANTIC_SCHOLAR_API = "https://api.semanticscholar.org/graph/v1/paper/search"


@tool("Semantic Scholar Search")
def semantic_scholar_search_tool(query: str, limit: int = 10) -> str:
    """Search Semantic Scholar for peer-reviewed papers across all fields.

    Best for: cross-disciplinary searches, finding highly-cited papers,
    discovering papers regardless of venue. Returns title, authors, year,
    venue, abstract, and citation count.

    Args:
        query: Search query (paper-style keywords work better than questions).
        limit: How many papers to return (default 10, max 20).

    Returns:
        Markdown-formatted list of papers.
    """
    limit = min(limit, 20)
    params = {
        "query": query,
        "limit": limit,
        "fields": "title,authors,year,venue,abstract,citationCount,url,externalIds",
    }
    # Semantic Scholar's public API rate-limits hard (~1 req/sec, 429s common).
    # Retry with exponential backoff on 429s before giving up.
    last_error: str = ""
    for attempt in range(4):
        try:
            resp = requests.get(SEMANTIC_SCHOLAR_API, params=params, timeout=30)
            if resp.status_code == 429:
                time.sleep(2 ** attempt)  # 1s, 2s, 4s, 8s
                last_error = f"429 rate-limited (attempt {attempt + 1})"
                continue
            resp.raise_for_status()
            data = resp.json()
            papers = data.get("data", [])
            if not papers:
                return f"No Semantic Scholar results for: {query}"
            return _format_papers(f"Semantic Scholar results for: {query}", papers)
        except requests.RequestException as exc:
            last_error = str(exc)
            time.sleep(2 ** attempt)
    return (
        f"Semantic Scholar unavailable after retries ({last_error}). "
        f"Try arXiv or PubMed for: {query}"
    )


def _format_papers(header: str, papers: list[dict[str, Any]]) -> str:
    lines = [f"# {header}", ""]
    for i, p in enumerate(papers, 1):
        title = p.get("title", "(untitled)")
        year = p.get("year", "n.d.")
        authors_list = p.get("authors") or []
        authors = ", ".join(a.get("name", "") for a in authors_list[:5])
        if len(authors_list) > 5:
            authors += ", et al."
        venue = p.get("venue") or "(no venue)"
        cites = p.get("citationCount", 0)
        url = p.get("url") or (p.get("externalIds") or {}).get("DOI", "")
        if url and not url.startswith("http"):
            url = f"https://doi.org/{url}"
        abstract = (p.get("abstract") or "").strip()
        lines.append(f"## {i}. {title} ({year})")
        lines.append(f"**Authors:** {authors}")
        lines.append(f"**Venue:** {venue} · **Citations:** {cites}")
        if url:
            lines.append(f"**URL:** {url}")
        if abstract:
            lines.append(f"\n{abstract}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# arXiv
# ---------------------------------------------------------------------------


@tool("arXiv Search")
def arxiv_search_tool(query: str, limit: int = 8) -> str:
    """Search arXiv for preprints, primarily in CS, ML, stats, and quant fields.

    Best for: cutting-edge ML/AI work, methods papers, papers that may not
    yet be peer-reviewed. Less useful for clinical or behavioral-health
    topics unless they involve computational methods.

    Args:
        query: Search query.
        limit: How many papers to return (default 8, max 20).

    Returns:
        Markdown-formatted list of preprints.
    """
    limit = min(limit, 20)
    search = arxiv.Search(
        query=query,
        max_results=limit,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    try:
        results = list(arxiv.Client().results(search))
    except Exception as exc:  # noqa: BLE001 — arxiv lib raises various
        return f"arXiv request failed: {exc}"

    if not results:
        return f"No arXiv results for: {query}"

    lines = [f"# arXiv results for: {query}", ""]
    for i, r in enumerate(results, 1):
        authors = ", ".join(a.name for a in r.authors[:5])
        if len(r.authors) > 5:
            authors += ", et al."
        year = r.published.year if r.published else "n.d."
        lines.append(f"## {i}. {r.title} ({year})")
        lines.append(f"**Authors:** {authors}")
        lines.append(f"**arXiv ID:** {r.entry_id}")
        if r.summary:
            lines.append(f"\n{r.summary.strip()}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# PubMed (E-utilities)
# ---------------------------------------------------------------------------

PUBMED_SEARCH_API = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_SUMMARY_API = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


@tool("PubMed Search")
def pubmed_search_tool(query: str, limit: int = 10) -> str:
    """Search PubMed for biomedical and clinical literature.

    Best for: clinical research, behavioral health, health services research,
    autism intervention literature, medical-side ABA work. The strongest
    source for clinically-grounded ABA topics.

    Args:
        query: Search query (PubMed-style boolean is fine: "ABA AND telehealth").
        limit: How many papers to return (default 10, max 25).

    Returns:
        Markdown-formatted list of papers.
    """
    limit = min(limit, 25)
    try:
        search_resp = requests.get(
            PUBMED_SEARCH_API,
            params={
                "db": "pubmed",
                "term": query,
                "retmax": limit,
                "retmode": "json",
            },
            timeout=30,
        )
        search_resp.raise_for_status()
        ids = search_resp.json().get("esearchresult", {}).get("idlist", [])
    except requests.RequestException as exc:
        return f"PubMed search failed: {exc}"

    if not ids:
        return f"No PubMed results for: {query}"

    time.sleep(0.34)  # NCBI courtesy: ≤3 req/sec without API key
    try:
        fetch_resp = requests.get(
            PUBMED_SUMMARY_API,
            params={
                "db": "pubmed",
                "id": ",".join(ids),
                "rettype": "abstract",
                "retmode": "xml",
            },
            timeout=30,
        )
        fetch_resp.raise_for_status()
    except requests.RequestException as exc:
        return f"PubMed fetch failed: {exc}"

    return _parse_pubmed_xml(query, fetch_resp.text)


def _parse_pubmed_xml(query: str, xml_text: str) -> str:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        return f"PubMed XML parse failed: {exc}"

    lines = [f"# PubMed results for: {query}", ""]
    for i, article in enumerate(root.findall(".//PubmedArticle"), 1):
        title_el = article.find(".//ArticleTitle")
        title = "".join(title_el.itertext()).strip() if title_el is not None else "(untitled)"
        year_el = article.find(".//PubDate/Year") or article.find(".//PubDate/MedlineDate")
        year = year_el.text if year_el is not None and year_el.text else "n.d."
        author_els = article.findall(".//Author")
        authors = []
        for a in author_els[:5]:
            last = a.findtext("LastName") or ""
            initials = a.findtext("Initials") or ""
            full = f"{last} {initials}".strip()
            if full:
                authors.append(full)
        author_str = ", ".join(authors) + (", et al." if len(author_els) > 5 else "")
        journal = article.findtext(".//Journal/Title") or "(no journal)"
        pmid = article.findtext(".//PMID") or ""
        abstract_parts = [
            "".join(el.itertext()).strip()
            for el in article.findall(".//Abstract/AbstractText")
        ]
        abstract = "\n\n".join(p for p in abstract_parts if p)

        lines.append(f"## {i}. {title} ({year})")
        lines.append(f"**Authors:** {author_str}")
        lines.append(f"**Journal:** {journal}")
        if pmid:
            lines.append(f"**PMID:** {pmid} · https://pubmed.ncbi.nlm.nih.gov/{pmid}/")
        if abstract:
            lines.append(f"\n{abstract}")
        lines.append("")
    return "\n".join(lines)
