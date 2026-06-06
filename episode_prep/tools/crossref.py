"""Crossref lookup tools for citation verification.

Crossref's REST API is free, no key required. Two modes:
  - Look up a known DOI (authoritative — confirms the DOI resolves and
    returns canonical title/authors/year).
  - Search by free-text title/author (best for verifying a citation when
    no DOI is given, or detecting that the cited DOI is wrong).
"""

from __future__ import annotations

from typing import Any

import requests
from crewai.tools import tool

CROSSREF_WORKS = "https://api.crossref.org/works"
DATACITE_WORKS = "https://api.datacite.org/dois"

# arXiv mints its DOIs through DataCite, NOT Crossref, so a Crossref lookup of
# an arXiv DOI always 404s. Detect the prefix up front and resolve via DataCite
# instead — otherwise every arXiv citation reads as "DOI NOT FOUND" and churns
# the refcheck verify+correct loop to its round cap. (Zenodo, figshare, and
# other DataCite registrants 404 on Crossref for the same reason; the 404 path
# below falls back to DataCite for those too.)
ARXIV_DOI_PREFIX = "10.48550/arxiv."

# Crossref asks for a User-Agent with contact info as a courtesy.
HEADERS = {
    "User-Agent": (
        "bds-podcast-prep/0.1 "
        "(https://github.com/davidjcox/bds-podcast; mailto:cox.david.j@gmail.com)"
    ),
}


@tool("Crossref DOI Lookup")
def crossref_doi_lookup_tool(doi: str) -> str:
    """Resolve a DOI via the Crossref REST API.

    Use this when a citation includes a DOI — this is the authoritative
    way to confirm the DOI exists and matches the cited paper.

    Args:
        doi: The DOI, with or without the 'https://doi.org/' prefix.

    Returns:
        Markdown-formatted record with canonical title, authors, year,
        venue, and the resolved URL — or an error message if the DOI
        does not resolve. arXiv DOIs are resolved via DataCite, not
        Crossref (Crossref does not register them).
    """
    doi_clean = doi.strip().removeprefix("https://doi.org/").removeprefix("http://doi.org/")
    if doi_clean.lower().startswith(ARXIV_DOI_PREFIX):
        return _datacite_lookup(doi_clean)
    url = f"{CROSSREF_WORKS}/{doi_clean}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        if resp.status_code == 404:
            # Not in Crossref — may be registered with DataCite instead.
            return _datacite_lookup(doi_clean)
        resp.raise_for_status()
    except requests.RequestException as exc:
        return f"Crossref request failed for {doi_clean}: {exc}"
    return _format_work(resp.json().get("message", {}))


def _datacite_lookup(doi: str) -> str:
    """Resolve a DOI via the DataCite REST API.

    Used for arXiv DOIs (and any DOI that 404s on Crossref). DataCite is the
    registration agency for arXiv, Zenodo, figshare, and most data/preprint
    DOIs, so this is the authoritative confirmation for those.
    """
    try:
        resp = requests.get(f"{DATACITE_WORKS}/{doi}", headers=HEADERS, timeout=20)
        if resp.status_code == 404:
            return f"DOI NOT FOUND: {doi}"
        resp.raise_for_status()
    except requests.RequestException as exc:
        return f"DataCite request failed for {doi}: {exc}"
    return _format_datacite(resp.json().get("data", {}).get("attributes", {}))


def _format_datacite(attrs: dict[str, Any]) -> str:
    if not attrs:
        return "(empty DataCite record)"
    titles = attrs.get("titles") or []
    title = titles[0].get("title") if titles and titles[0].get("title") else "(no title)"
    creators = attrs.get("creators") or []
    authors_fmt: list[str] = []
    for c in creators[:6]:
        family = c.get("familyName", "")
        given = c.get("givenName", "")
        if family:
            authors_fmt.append(f"{family}, {given[0] + '.' if given else ''}".strip(", "))
        elif c.get("name"):
            authors_fmt.append(c["name"])
    if len(creators) > 6:
        authors_fmt.append("et al.")
    year = attrs.get("publicationYear", "n.d.")
    venue = attrs.get("publisher") or "(no venue)"
    doi = attrs.get("doi", "")
    url = attrs.get("url") or (f"https://doi.org/{doi}" if doi else "")
    pub_type = (attrs.get("types") or {}).get("resourceTypeGeneral", "")
    parts = [
        f"**Title:** {title}",
        f"**Authors:** {', '.join(authors_fmt) if authors_fmt else '(none listed)'}",
        f"**Year:** {year}",
        f"**Venue:** {venue}",
        f"**Type:** {pub_type}",
    ]
    if doi:
        parts.append(f"**DOI:** {doi}")
    if url:
        parts.append(f"**URL:** {url}")
    return "\n".join(parts)


@tool("Crossref Title Search")
def crossref_title_search_tool(query: str, rows: int = 5) -> str:
    """Search Crossref by free-text query (title, authors, etc.).

    Use this when a citation has no DOI, or when you suspect the cited
    DOI is wrong and want to find the actual paper. Returns the top
    candidate matches with their canonical Crossref records.

    Args:
        query: Free-text query (paper title + first author works best).
        rows: How many candidates to return (default 5, max 10).

    Returns:
        Markdown-formatted list of candidate records.
    """
    rows = min(rows, 10)
    params = {"query": query, "rows": rows}
    try:
        resp = requests.get(CROSSREF_WORKS, headers=HEADERS, params=params, timeout=20)
        resp.raise_for_status()
    except requests.RequestException as exc:
        return f"Crossref search failed: {exc}"
    items = resp.json().get("message", {}).get("items", [])
    if not items:
        return f"No Crossref results for: {query}"
    lines = [f"# Crossref candidates for: {query}", ""]
    for i, item in enumerate(items, 1):
        lines.append(f"## Candidate {i}")
        lines.append(_format_work(item))
        lines.append("")
    return "\n".join(lines)


def _format_work(work: dict[str, Any]) -> str:
    if not work:
        return "(empty Crossref record)"
    title_list = work.get("title") or []
    title = title_list[0] if title_list else "(no title)"
    authors_list = work.get("author") or []
    authors_fmt: list[str] = []
    for a in authors_list[:6]:
        family = a.get("family", "")
        given = a.get("given", "")
        if family:
            authors_fmt.append(f"{family}, {given[0] + '.' if given else ''}".strip(", "))
    if len(authors_list) > 6:
        authors_fmt.append("et al.")
    issued = work.get("issued", {}).get("date-parts", [[None]])
    year = issued[0][0] if issued and issued[0] else "n.d."
    venue_list = work.get("container-title") or []
    venue = venue_list[0] if venue_list else "(no venue)"
    doi = work.get("DOI", "")
    doi_url = f"https://doi.org/{doi}" if doi else ""
    pub_type = work.get("type", "")

    parts = [
        f"**Title:** {title}",
        f"**Authors:** {', '.join(authors_fmt) if authors_fmt else '(none listed)'}",
        f"**Year:** {year}",
        f"**Venue:** {venue}",
        f"**Type:** {pub_type}",
    ]
    if doi:
        parts.append(f"**DOI:** {doi}")
    if doi_url:
        parts.append(f"**URL:** {doi_url}")
    return "\n".join(parts)
