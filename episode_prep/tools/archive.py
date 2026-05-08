"""Past-episode archive reader.

Walks the user's Google Drive Podcast/ folder, indexes Season folders and
Episode subfolders by name, and reads any plain-text/markdown notes or
transcripts inside each episode folder.
"""

from __future__ import annotations

from pathlib import Path

from crewai.tools import tool

PODCAST_ROOT = Path(
    "/Users/davidjcox/Library/CloudStorage/"
    "GoogleDrive-cox.david.j@gmail.com/My Drive/Podcast"
)

READABLE_EXTENSIONS = {".md", ".markdown", ".txt", ".rst"}
MAX_FILE_CHARS = 6000  # cap per-file content to keep prompts sane


@tool("Past Episodes Browser")
def past_episodes_tool(query: str = "") -> str:
    """List past Behavioral Data Science Podcast episodes and their notes.

    Walks the Podcast/ Google Drive folder and returns every Season/Episode
    folder name plus the contents of any .md, .markdown, .txt, or .rst files
    inside each episode folder. Use this to find tie-ins to past episodes.

    Args:
        query: Optional. If provided, only episodes whose folder name OR
               note contents contain this term (case-insensitive) are
               returned. Leave empty to get the full archive listing.

    Returns:
        Markdown-formatted list of episodes with notes.
    """
    if not PODCAST_ROOT.exists():
        return f"Podcast root not found at: {PODCAST_ROOT}"

    needle = query.strip().lower() if query else ""
    sections: list[str] = []

    for season_dir in sorted(PODCAST_ROOT.iterdir()):
        if not season_dir.is_dir() or not season_dir.name.lower().startswith(("season", "episode ideas")):
            continue
        season_block = _format_season(season_dir, needle)
        if season_block:
            sections.append(season_block)

    if not sections:
        return f"No matching episodes found for: {query!r}" if needle else "No episodes found."
    return "\n\n".join(sections)


def _format_season(season_dir: Path, needle: str) -> str:
    episodes: list[str] = []
    for ep_dir in sorted(season_dir.iterdir()):
        if not ep_dir.is_dir() or ep_dir.name.startswith("."):
            continue
        ep_block = _format_episode(ep_dir, needle)
        if ep_block:
            episodes.append(ep_block)
    if not episodes:
        return ""
    return f"# {season_dir.name}\n\n" + "\n\n".join(episodes)


def _format_episode(ep_dir: Path, needle: str) -> str:
    notes = _read_notes(ep_dir)
    haystack = (ep_dir.name + "\n" + "\n".join(notes.values())).lower()
    if needle and needle not in haystack:
        return ""
    block = [f"## {ep_dir.name}"]
    if not notes:
        block.append("_(no notes/transcript files in folder)_")
        return "\n".join(block)
    for fname, content in notes.items():
        block.append(f"### {fname}")
        block.append(content)
    return "\n\n".join(block)


def _read_notes(ep_dir: Path) -> dict[str, str]:
    notes: dict[str, str] = {}
    for f in sorted(ep_dir.iterdir()):
        if not f.is_file() or f.suffix.lower() not in READABLE_EXTENSIONS:
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if len(text) > MAX_FILE_CHARS:
            text = text[:MAX_FILE_CHARS] + "\n\n…[truncated]"
        notes[f.name] = text.strip()
    return notes
