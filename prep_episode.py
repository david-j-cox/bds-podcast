"""
prep_episode.py — CLI entrypoint for the episode-prep crew.

Pipeline:
    1. Host interview (interactive, OR --notes <path> to skip)
    2. Main crew (scope → research → archive → brief → outline → sources)
    3. Reference verify+correct loop (max --refcheck-rounds rounds)
    4. Write outputs to the episode folder

Usage:
    python prep_episode.py \\
        --topic "AI literacy for ABA practitioners" \\
        --episode "Season 5 - Ethics & AI in Behavioral Health/Episode 051 - Foundations of AI Literacy"

Optional:
    --notes path/to/notes.md       use a pre-written notes file instead of the interview
    --refcheck-rounds 10           cap on verifier↔corrector rounds (default 10)
    --skip-refcheck                skip the verify+correct loop entirely
    --output-dir <path>            override output destination

Outputs (written into the episode folder):
    brief.md            — final brief (post-refcheck if enabled)
    outline.md          — podcast outline
    sources.md          — annotated source list
    host_context.md     — captured interview answers / loaded notes
    verification_report.md  — final verifier output (if refcheck ran)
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
    p = argparse.ArgumentParser(description="Prep a Behavioral Data Science Podcast episode.")
    p.add_argument("--topic", required=True, help="Episode topic.")
    p.add_argument(
        "--episode",
        required=True,
        help=(
            "Episode folder, relative to the Drive Podcast/ root. "
            "Example: 'Season 5 - Ethics & AI in Behavioral Health/"
            "Episode 051 - Foundations of AI Literacy'"
        ),
    )
    p.add_argument("--output-dir", default=None, help="Override output directory.")
    p.add_argument(
        "--notes",
        default=None,
        help="Path to a pre-written notes markdown file. Skips the interactive interview.",
    )
    p.add_argument(
        "--refcheck-rounds",
        type=int,
        default=10,
        help="Max rounds of the verifier↔corrector loop (default 10).",
    )
    p.add_argument(
        "--skip-refcheck",
        action="store_true",
        help="Skip the reference verify+correct loop entirely.",
    )
    p.add_argument(
        "--skip-articles",
        action="store_true",
        help="Skip downloading source articles into the Articles/ folder.",
    )
    return p.parse_args()


def resolve_output_dir(episode_arg: str, override: str | None) -> Path:
    if override:
        out = Path(override).expanduser().resolve()
    else:
        out = (PODCAST_ROOT / episode_arg).resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


def main() -> int:
    load_dotenv()

    missing = [k for k in ("ANTHROPIC_API_KEY", "TAVILY_API_KEY") if not os.environ.get(k)]
    if missing:
        print(f"ERROR: missing env vars in .env: {', '.join(missing)}", file=sys.stderr)
        return 1

    args = parse_args()
    output_dir = resolve_output_dir(args.episode, args.output_dir)

    print(f"Topic:    {args.topic}")
    print(f"Episode:  {args.episode}")
    print(f"Output:   {output_dir}")
    print()

    # ---- Step 1: host interview / notes load ----------------------------
    from episode_prep.interview import load_notes_file, run_interview

    if args.notes:
        notes_path = Path(args.notes).expanduser().resolve()
        if not notes_path.exists():
            print(f"ERROR: notes file not found: {notes_path}", file=sys.stderr)
            return 1
        host_context = load_notes_file(notes_path)
        print(f"✓ Loaded host context from {notes_path}")
    else:
        host_context = run_interview(args.topic, args.episode)

    (output_dir / "host_context.md").write_text(host_context, encoding="utf-8")
    print(f"✓ host_context.md saved")

    # ---- Step 2: main crew ----------------------------------------------
    from episode_prep.crew import build_crew

    print("\n" + "=" * 70)
    print("STEP 2: Research crew (scope → research → archive → brief → outline → sources)")
    print("=" * 70)

    crew = build_crew(output_dir=str(output_dir))
    result = crew.kickoff(
        inputs={
            "topic": args.topic,
            "episode": args.episode,
            "host_context": host_context,
        }
    )

    # task indices: 0=scope, 1=academic, 2=industry, 3=archive, 4=brief, 5=outline, 6=sources
    brief = str(result.tasks_output[4].raw)
    outline = str(result.tasks_output[5].raw)
    sources = str(result.tasks_output[6].raw)

    # ---- Step 3: refcheck loop (optional) -------------------------------
    final_brief = brief
    refcheck_report = ""
    if args.skip_refcheck:
        print("\n(skipping reference verify+correct loop per --skip-refcheck)")
    else:
        print("\n" + "=" * 70)
        print(f"STEP 3: Reference verify+correct loop (max {args.refcheck_rounds} rounds)")
        print("=" * 70)
        from episode_prep.refcheck import run_refcheck_loop

        refcheck = run_refcheck_loop(brief, max_rounds=args.refcheck_rounds)
        final_brief = refcheck.final_brief
        refcheck_report = refcheck.final_report
        if refcheck.converged:
            print(f"\n✓ Refcheck converged in {refcheck.rounds} round(s).")
        else:
            print(
                f"\n⚠ Refcheck hit max rounds ({refcheck.rounds}) without converging. "
                "See verification_report.md for remaining issues."
            )

    # ---- Step 4: hyperlink citations ------------------------------------
    # Turn plain (Author, Year) in-text citations into clickable links so the
    # hosts can jump straight to a source while reading. The brief carries its
    # own reference list; the outline borrows the brief's.
    from episode_prep.hyperlink import hyperlink_markdown

    final_brief = hyperlink_markdown(final_brief)
    outline = hyperlink_markdown(outline, refs_source=final_brief)

    # ---- Step 5: write outputs ------------------------------------------
    print("\n" + "=" * 70)
    print("Writing outputs:")
    outputs = {
        "brief.md": final_brief,
        "outline.md": outline,
        "sources.md": sources,
    }
    if refcheck_report:
        outputs["verification_report.md"] = refcheck_report

    for fname, content in outputs.items():
        path = output_dir / fname
        if content.strip():
            path.write_text(content, encoding="utf-8")
            print(f"  ✓ {path}")
        else:
            print(f"  ✗ {path}  (empty)")
    print("=" * 70)

    # ---- Step 6: download source articles -------------------------------
    if args.skip_articles:
        print("(skipping article downloads per --skip-articles)")
    elif final_brief.strip():
        print("\nDownloading source articles into Articles/ ...")
        from episode_prep.articles import build_articles_folder

        results = build_articles_folder(final_brief, output_dir / "Articles")
        ok = sum(1 for r in results if r.filename)
        print(f"  ✓ {ok}/{len(results)} sources saved to {output_dir / 'Articles'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
