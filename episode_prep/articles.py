"""
Source-article downloader.

Reads the reference list out of a finished brief and downloads every openly
reachable source into an `Articles/` folder so the hosts can read the
originals. Open-access PDFs are saved as `.pdf`; HTML pages (news, blogs,
abstract landing pages, trackers) are saved as `.html`. Paywalled or blocked
sources can't be retrieved in full — those are recorded in `index.md` with
their status so the hosts know to use library access.

Run standalone against an episode folder:
    python -m episode_prep.articles "<episode folder>"

Or call build_articles_folder(brief_markdown, out_dir) from the pipeline.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

import requests

# A browser-ish UA — many publishers 403 the default python-requests agent.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/pdf,*/*",
}

URL_RE = re.compile(r"https?://[^\s)>\]]+")
# "Author A. B., & C. (Year[a]). ..." -> capture author lead-in + year.
REF_HEAD_RE = re.compile(r"^(.+?)\.?\s*\((\d{4}[a-z]?)")


@dataclass
class Source:
    idx: int
    label: str          # full reference text (citation)
    url: str
    author: str         # lead author / org, for the filename
    year: str


@dataclass
class Result:
    source: Source
    filename: str | None
    status: str         # "pdf", "html", or an error/paywall note


def extract_sources(brief_markdown: str) -> list[Source]:
    """Pull (citation, url) pairs from the brief's References section."""
    m = re.search(r"\n##+\s*References\b", brief_markdown)
    section = brief_markdown[m.start():] if m else brief_markdown
    sources: list[Source] = []
    seen_urls: set[str] = set()
    idx = 0
    for raw in section.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        urls = URL_RE.findall(line)
        if not urls:
            continue
        url = urls[-1].rstrip(").,;")
        if url in seen_urls:
            continue
        seen_urls.add(url)
        head = REF_HEAD_RE.match(line)
        author = head.group(1).strip() if head else "source"
        year = head.group(2) if head else ""
        label = URL_RE.sub("", line).strip().rstrip(".") or url
        idx += 1
        sources.append(Source(idx=idx, label=label, url=url, author=author, year=year))
    return sources


def _slug(text: str, maxlen: int = 40) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()
    return text[:maxlen].strip("-")


def _filename_base(src: Source) -> str:
    # First author surname / first org word + year, e.g. "03_stanford-hai_2026a".
    author_slug = _slug(src.author.split(",")[0]) or "source"
    parts = [f"{src.idx:02d}", author_slug]
    if src.year:
        parts.append(src.year)
    return "_".join(parts)


def _download_one(src: Source, out_dir: Path) -> Result:
    base = _filename_base(src)
    # Idempotent: skip if we already have a non-empty file for this source.
    for existing in out_dir.glob(f"{base}.*"):
        if existing.stat().st_size > 0:
            return Result(src, existing.name, existing.suffix.lstrip(".") or "saved")
    try:
        resp = requests.get(src.url, headers=HEADERS, timeout=45, allow_redirects=True)
    except requests.RequestException as exc:
        return Result(src, None, f"FAILED ({type(exc).__name__})")
    if resp.status_code != 200:
        return Result(src, None, f"FAILED (HTTP {resp.status_code})")

    ctype = resp.headers.get("Content-Type", "").lower()
    is_pdf = "application/pdf" in ctype or src.url.lower().endswith(".pdf") or resp.content[:5] == b"%PDF-"
    ext = "pdf" if is_pdf else ("html" if "html" in ctype else "bin")
    path = out_dir / f"{base}.{ext}"
    path.write_bytes(resp.content)
    note = "pdf" if is_pdf else ("html" if ext == "html" else f"saved ({ctype or 'unknown type'})")
    # PubMed/PMC/DOI HTML pages are usually abstract/landing pages, not full text.
    if ext == "html" and re.search(r"pubmed\.ncbi|doi\.org|/abs/|/article", src.url):
        note = "html (abstract/landing page — full text may need library access)"
    return Result(src, path.name, note)


def _write_index(results: list[Result], out_dir: Path) -> None:
    lines = [
        "# Articles",
        "",
        "Original sources downloaded from the brief's reference list. PDFs are "
        "full documents; `.html` files are saved web pages (some are abstract or "
        "landing pages where the full text sits behind a paywall — those are "
        "noted, and you can reach them through library access via the linked URL).",
        "",
    ]
    ok = [r for r in results if r.filename]
    missing = [r for r in results if not r.filename]
    lines.append(f"_{len(ok)} of {len(results)} sources downloaded._")
    lines.append("")
    lines.append("| # | File | Source | Status |")
    lines.append("|---|------|--------|--------|")
    for r in results:
        f = f"`{r.filename}`" if r.filename else "—"
        label = r.source.label.replace("|", "\\|")
        lines.append(f"| {r.source.idx} | {f} | [{label}]({r.source.url}) | {r.status} |")
    lines.append("")
    if missing:
        lines.append("## Could not download (use the linked URL / library access)")
        lines.append("")
        for r in missing:
            lines.append(f"- [{r.source.label}]({r.source.url}) — {r.status}")
        lines.append("")
    (out_dir / "index.md").write_text("\n".join(lines), encoding="utf-8")


def build_articles_folder(brief_markdown: str, out_dir: Path) -> list[Result]:
    """Download every reachable source into out_dir and write index.md."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = extract_sources(brief_markdown)
    results = [_download_one(s, out_dir) for s in sources]
    _write_index(results, out_dir)
    return results


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: python -m episode_prep.articles <episode folder>", file=sys.stderr)
        return 1
    episode_dir = Path(sys.argv[1]).expanduser()
    brief_path = episode_dir / "brief.md"
    if not brief_path.exists():
        print(f"ERROR: no brief.md in {episode_dir}", file=sys.stderr)
        return 1
    out_dir = episode_dir / "Articles"
    results = build_articles_folder(brief_path.read_text(encoding="utf-8"), out_dir)
    ok = sum(1 for r in results if r.filename)
    print(f"Downloaded {ok}/{len(results)} sources into {out_dir}")
    for r in results:
        flag = "✓" if r.filename else "✗"
        print(f"  {flag} [{r.source.idx:02d}] {r.status:50.50}  {r.source.label[:60]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
