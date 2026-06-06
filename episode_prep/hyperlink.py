"""
Citation hyperlinker.

Turns plain APA-style in-text citations into clickable markdown links by
resolving each (author, year) against the document's own reference list and
wrapping the year token in a link. Handles parenthetical groups
("(Stanford HAI, 2026a, 2026b)"), semicolon-separated multi-source groups,
narrative forms ("Holmes et al. (2025)"), possessives ("Cox's (2025)"), and
common abbreviations (CASP, BACB).

It is resolve-gated: only (author, year) pairs that actually match a reference
URL are touched, so non-citation parentheticals like "(88% of organizations)"
are never altered.

Used by the pipeline to pre-link the brief and outline; also runnable
standalone:
    python -m episode_prep.hyperlink <target.md> [refs_source.md]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# In-text abbreviations -> the reference list's leading author/org text.
ALIASES = {
    "casp": "council of autism service providers",
    "bacb": "behavior analyst certification board",
}

_REF_HEAD = re.compile(r"^(.+?)\.?\s*\((\d{4}[a-z]?)")
_URL = re.compile(r"https?://\S+")


def _build_ref_map(refs_markdown: str) -> dict[tuple[str, str], str]:
    """Map (author_key, year) -> url from a References section."""
    m = re.search(r"\n##+\s*References\b", refs_markdown)
    section = refs_markdown[m.start():] if m else refs_markdown
    ref_map: dict[tuple[str, str], str] = {}
    for raw in section.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        head = _REF_HEAD.match(line)
        urls = _URL.findall(line)
        if not head or not urls:
            continue
        author_str = head.group(1).strip()
        year = head.group(2)
        url = urls[-1].rstrip(").,;")
        first_tok = author_str.split(",")[0].strip().lower()
        for key in {first_tok, author_str.lower()}:
            ref_map[(key, year)] = url
    return ref_map


def _resolve(author: str, year: str, ref_map: dict[tuple[str, str], str]) -> str | None:
    a = author.strip().lower().replace("’", "'").strip()
    if a.endswith("'s"):
        a = a[:-2]
    a = re.sub(r"\s+et al\.?$", "", a).strip()
    if " & " in a:
        a = a.split(" & ")[0].strip()
    if " and " in a:
        a = a.split(" and ")[0].strip()
    if "," in a:
        a = a.split(",")[0].strip()
    a = re.sub(r"^the ", "", a)
    a = ALIASES.get(a, a)
    return ref_map.get((a, year))


def hyperlink_markdown(text: str, refs_source: str | None = None) -> str:
    """Return `text` with in-text citations hyperlinked.

    refs_source supplies the reference list when the target has none of its
    own (e.g. the outline borrows the brief's references). Defaults to `text`.
    """
    ref_map = _build_ref_map(refs_source if refs_source is not None else text)
    if not ref_map:
        return text

    # Only touch the body; leave a References section verbatim.
    m = re.search(r"\n##+\s*References\b", text)
    body, tail = (text[:m.start()], text[m.start():]) if m else (text, "")

    def link_years(author: str, years_str: str) -> str:
        def repl(ym: re.Match) -> str:
            y = ym.group(0)
            url = _resolve(author, y, ref_map)
            return f"[{y}]({url})" if url else y
        return re.sub(r"\d{4}[a-z]?", repl, years_str)

    def fix_segment(seg: str) -> str:
        sm = re.match(r"^(\s*)(.+?),\s*((?:\d{4}[a-z]?)(?:,\s*\d{4}[a-z]?)*)\s*$", seg)
        if not sm:
            return seg
        pre, author, years = sm.groups()
        return f"{pre}{author}, {link_years(author, years)}"

    def fix_paren(pm: re.Match) -> str:
        inner = pm.group(1)
        if not re.search(r"\d{4}[a-z]?", inner):
            return pm.group(0)
        segs = inner.split(";")
        if not all(
            re.match(r"^\s*.+?,\s*(?:\d{4}[a-z]?)(?:,\s*\d{4}[a-z]?)*\s*$", s)
            for s in segs
        ):
            return pm.group(0)
        return "(" + ";".join(fix_segment(s) for s in segs) + ")"

    body = re.sub(r"\(([^()]*\d{4}[a-z]?[^()]*)\)", fix_paren, body)

    def fix_narrative(nm: re.Match) -> str:
        author, poss, year = nm.group(1), nm.group(2) or "", nm.group(3)
        url = _resolve(author, year, ref_map)
        return f"{author}{poss} ([{year}]({url}))" if url else nm.group(0)

    narr_re = re.compile(
        r"([A-Z][A-Za-z.\-’']*(?:\s+(?:et al\.|&|and|[A-Z][A-Za-z.\-’']*))*?)"
        r"(’s|'s)?\s\((\d{4}[a-z]?)\)"
    )
    body = narr_re.sub(fix_narrative, body)
    return body + tail


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: python -m episode_prep.hyperlink <target.md> [refs_source.md]", file=sys.stderr)
        return 1
    target = Path(sys.argv[1])
    refs_source = Path(sys.argv[2]).read_text(encoding="utf-8") if len(sys.argv) > 2 else None
    out = hyperlink_markdown(target.read_text(encoding="utf-8"), refs_source)
    target.write_text(out, encoding="utf-8")
    n = out.count("](http")
    print(f"hyperlinked {target.name}: {n} links in document")
    return 0


if __name__ == "__main__":
    sys.exit(main())
