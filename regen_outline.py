"""
regen_outline.py — re-run JUST the outline task on an existing episode folder.

Reads brief.md and host_context.md from the episode folder, re-runs the
archive lookup (cheap), then runs the Outline Architect against those
inputs. Saves the result to outline.md (overwriting).

Use this when you've updated the outline prompt and want to regenerate
without paying for the full research pipeline.

Usage:
    python regen_outline.py \\
        --topic "Algorithmic bias in AI tools used by behavioral health agencies" \\
        --episode "Season 5 - Ethics & AI in Behavioral Health/Episode 047 - Unpacking Bias in AI"
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

PODCAST_ROOT = Path(
    "/Users/davidjcox/Library/CloudStorage/"
    "GoogleDrive-cox.david.j@gmail.com/My Drive/Podcast"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Regenerate the outline for an existing episode.")
    p.add_argument("--topic", required=True)
    p.add_argument("--episode", required=True)
    p.add_argument("--output-dir", default=None)
    return p.parse_args()


def main() -> int:
    load_dotenv()
    args = parse_args()

    if args.output_dir:
        ep_dir = Path(args.output_dir).expanduser().resolve()
    else:
        ep_dir = (PODCAST_ROOT / args.episode).resolve()

    brief_path = ep_dir / "brief.md"
    host_context_path = ep_dir / "host_context.md"
    if not brief_path.exists():
        print(f"ERROR: {brief_path} not found.", file=sys.stderr)
        return 1
    brief = brief_path.read_text(encoding="utf-8")
    host_context = (
        host_context_path.read_text(encoding="utf-8")
        if host_context_path.exists()
        else "_(no host_context.md found)_"
    )

    print(f"Topic:    {args.topic}")
    print(f"Episode:  {args.episode}")
    print(f"Folder:   {ep_dir}")
    print()
    print("Re-running archive lookup + outline (skipping research, brief, sources, refcheck).")

    from crewai import Crew, Process, Task

    from episode_prep.agents import archive_researcher, outline_writer

    archivist = archive_researcher()
    outliner = outline_writer()

    # Re-run archive cheaply — folder names haven't changed but the agent
    # decides which to surface based on topic.
    archive_task = Task(
        description=(
            f"Search the Behavioral Data Science Podcast archive for past "
            f"episodes that connect to this topic: {args.topic}\n\n"
            "Use the Past Episodes Browser tool. Identify 2-5 prior "
            "episodes the hosts can reference. For each, explain the "
            "specific tie-in — concrete idea, guest, or moment — that "
            "the hosts can call back to."
        ),
        expected_output=(
            "A markdown document titled '## Archive Tie-ins' with 2-5 entries. "
            "Each: '### Season X, Episode YYY — <title>' followed by 2-3 "
            "sentences describing the connection."
        ),
        agent=archivist,
    )

    outline_task = Task(
        description=(
            f"Produce a podcast outline for the upcoming episode on: {args.topic}\n"
            f"Episode context: {args.episode}\n\n"
            f"**Host context (what David most wants this episode to deliver):**\n"
            f"{host_context}\n\n"
            f"**Existing brief to outline from:**\n\n{brief}\n\n"
            "Use the brief above and the archive tie-ins from the prior task.\n\n"
            "**STYLE — the outline is a conversation MAP, not a script.** "
            "David and Jacob improvise; the outline gives them the arc. "
            "Headings and bullet beats are the spine; example Q&As are "
            "decoration, not the load-bearing structure.\n\n"
            "Required per-segment structure:\n"
            "  - `## N. <heading>` — describe the ARC, not just the topic "
            "    (e.g. 'From definitions to mechanisms', not 'ML bias mechanisms')\n"
            "  - `**Purpose:**` one sentence on what this segment accomplishes\n"
            "    for the listener.\n"
            "  - `**Arc:**` 3-5 LOOSE sub-bullets describing the conversation\n"
            "    beats in order. These are the spine — what the hosts ride.\n"
            "    Concrete (specific finding, mechanism, paper, number) but "
            "    not so detailed that they read as scripted lines.\n"
            "  - `**Example exchange (optional):**` ONE illustrative Q&A pair "
            "    — host attribution + a 3-bullet seed-answer block in "
            "    neutral expert voice. ONE pair per segment, not multiple. "
            "    This is just an example of what an exchange could look like; "
            "    the arc above is what they actually ride.\n"
            "  - `**Callbacks:**` 0-2 specific past-episode bridges (only when "
            "    the connection is concrete — name season + episode + bridge).\n\n"
            "Other constraints:\n"
            "  - 4-6 segments, mapping to a ~45-60 minute conversation\n"
            "  - Honor the 'one thing the listener should walk away with' "
            "    from host context — visible in segment design\n"
            "  - Final segment is a 'closing thoughts' segment fitting the "
            "    season's theme (currently Season 5: Ethics & AI in Behavioral Health)\n"
            "  - Resist adding more Q&As 'to be helpful.' One example per "
            "    segment maximum.\n"
        ),
        expected_output=(
            f"A complete markdown document starting with '# Outline: {args.topic}' "
            "with 4-6 numbered segments. Each segment in this exact order: "
            "**Purpose:** (one sentence), **Arc:** (3-5 sub-bullets — the "
            "conversation map), **Example exchange (optional):** (ONE "
            "host-attributed question + 3-bullet seed answer in neutral "
            "expert voice), **Callbacks:** (0-2 specific bridges)."
        ),
        agent=outliner,
        context=[archive_task],
    )

    crew = Crew(
        agents=[archivist, outliner],
        tasks=[archive_task, outline_task],
        process=Process.sequential,
        verbose=True,
    )
    result = crew.kickoff()

    new_outline = str(result.tasks_output[1].raw)
    out_path = ep_dir / "outline.md"
    out_path.write_text(new_outline, encoding="utf-8")
    print(f"\n✓ {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
