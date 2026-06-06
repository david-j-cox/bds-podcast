"""
Reference verification + correction loop.

Runs after the main crew. Each round:
    1. Verifier reads current brief, emits report with STATUS line.
    2. If STATUS: ALL CLEAR → exit; current brief is final.
    3. If STATUS: ISSUES FOUND → Corrector rewrites brief using the report.
       Loop again.

Bounded by max_rounds (default 10). If we hit the cap, we stop and return
the latest brief plus a note that some issues remain — the human reviews
the final verifier report to decide what to do.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from crewai import Crew, Process, Task

from episode_prep.agents import reference_corrector, reference_verifier

STATUS_RE = re.compile(r"STATUS:\s*(ALL CLEAR|ISSUES FOUND)", re.IGNORECASE)


@dataclass
class RefCheckResult:
    final_brief: str
    final_report: str
    rounds: int
    converged: bool


def run_refcheck_loop(initial_brief: str, max_rounds: int = 10) -> RefCheckResult:
    """Iterate Verifier ⇄ Corrector until ALL CLEAR or max_rounds."""
    verifier = reference_verifier()
    corrector = reference_corrector()

    brief = initial_brief
    report = ""

    for round_idx in range(1, max_rounds + 1):
        print(f"\n{'─' * 70}")
        print(f"REFCHECK ROUND {round_idx} of {max_rounds}: VERIFIER")
        print("─" * 70)

        verify_task = Task(
            description=_verifier_prompt(brief),
            expected_output=(
                "A markdown verification report. The very first line MUST be "
                "exactly 'STATUS: ALL CLEAR' or 'STATUS: ISSUES FOUND'. The "
                "rest of the document lists each citation with its verdict "
                "(VERIFIED, WRONG, NOT FOUND), the canonical source if any, "
                "and the discrepancy if WRONG."
            ),
            agent=verifier,
        )
        verify_crew = Crew(
            agents=[verifier],
            tasks=[verify_task],
            process=Process.sequential,
            verbose=True,
        )
        verify_out = verify_crew.kickoff()
        report = str(verify_out.tasks_output[0].raw)

        if _is_all_clear(report):
            print(f"\n✓ Round {round_idx}: STATUS: ALL CLEAR — converged.")
            return RefCheckResult(
                final_brief=brief,
                final_report=report,
                rounds=round_idx,
                converged=True,
            )

        if round_idx == max_rounds:
            print(f"\n⚠ Hit max_rounds ({max_rounds}). Stopping with issues remaining.")
            return RefCheckResult(
                final_brief=brief,
                final_report=report,
                rounds=round_idx,
                converged=False,
            )

        print(f"\n→ Round {round_idx}: issues found. Running corrector.")
        print(f"{'─' * 70}")
        print(f"REFCHECK ROUND {round_idx}: CORRECTOR")
        print("─" * 70)

        correct_task = Task(
            description=_corrector_prompt(brief, report),
            expected_output=(
                "The complete corrected brief in markdown. Same structure "
                "and voice as the input brief; only citations and the "
                "specific surrounding sentences should change."
            ),
            agent=corrector,
        )
        correct_crew = Crew(
            agents=[corrector],
            tasks=[correct_task],
            process=Process.sequential,
            verbose=True,
        )
        correct_out = correct_crew.kickoff()
        brief = str(correct_out.tasks_output[0].raw)

    # Should be unreachable; the max_rounds branch above returns first.
    return RefCheckResult(
        final_brief=brief,
        final_report=report,
        rounds=max_rounds,
        converged=False,
    )


def _is_all_clear(report: str) -> bool:
    # Scan the WHOLE report, not just the first 500 chars: the verifier
    # sometimes writes a preamble ("I now have enough data...") before its
    # STATUS line, which pushed the real verdict past a fixed window and made
    # the loop miss convergence and churn to the round cap. Use the LAST
    # STATUS line found — earlier hits may be the agent restating the
    # instruction ("write 'STATUS: ALL CLEAR' ... otherwise 'ISSUES FOUND'").
    matches = STATUS_RE.findall(report)
    return bool(matches) and matches[-1].upper() == "ALL CLEAR"


def _verifier_prompt(brief: str) -> str:
    return (
        "Verify EVERY citation in the briefing below. Walk through them in "
        "the order they appear. For each one:\n\n"
        "  1. Try Crossref DOI Lookup if a DOI is present.\n"
        "  2. Otherwise try Crossref Title Search with the paper title + "
        "first author surname.\n"
        "  3. If Crossref doesn't find it, try Semantic Scholar, arXiv, or "
        "PubMed depending on the source type.\n"
        "  4. As a last resort, Tavily web search the title.\n\n"
        "For each citation, output one of:\n"
        "  - **VERIFIED** [Author Year]: canonical source confirmed at "
        "<DOI or URL>.\n"
        "  - **WRONG** [Author Year]: cited as X but canonical source is "
        "Y at <URL>. (Discrepancy: ...)\n"
        "  - **NOT FOUND** [Author Year]: no resolvable source after "
        "Crossref + academic APIs + Tavily.\n\n"
        "**Important rule on year mismatches.** A ±1 year mismatch between "
        "the cited year and Crossref's registered year is NOT an error. "
        "Papers are commonly registered online-first in year Y and "
        "formally assigned to a journal issue in year Y+1; both years are "
        "defensible cites in APA-style writing. Mark such cases VERIFIED "
        "with a brief note like 'registered 2023, issue 2024 — both years "
        "acceptable.' Only flag year mismatches of ±2 or more. The "
        "load-bearing fields are DOI, authors, and title; year is secondary.\n\n"
        "After listing all citations, write 'STATUS: ALL CLEAR' on its own "
        "line if every citation is VERIFIED, otherwise 'STATUS: ISSUES "
        "FOUND'. The STATUS line MUST be the FIRST non-empty line of your "
        "response.\n\n"
        "Be efficient — at most ~25 tool calls total. Don't retry the same "
        "lookup twice.\n\n"
        "═══════ BRIEF TO VERIFY ═══════\n\n"
        f"{brief}\n\n"
        "═══════ END BRIEF ═══════"
    )


def _corrector_prompt(brief: str, report: str) -> str:
    return (
        "You will produce a corrected version of the briefing below using "
        "the verification report.\n\n"
        "Rules:\n"
        "  - VERIFIED citations: leave untouched.\n"
        "  - WRONG citations: replace with the canonical metadata the "
        "verifier supplied. Update the inline cite text and any reference-"
        "list entry to match.\n"
        "  - NOT FOUND citations: if the verifier's report includes a "
        "verifiable alternative, swap it in. If not, REWRITE the "
        "surrounding sentence so the claim does not depend on that "
        "citation, OR mark the cite as `[citation needed]` and leave a "
        "trail for human review.\n"
        "  - Do NOT invent new citations.\n"
        "  - Preserve the brief's structure, headings, and voice.\n"
        "  - Output the COMPLETE corrected brief, not just the diff.\n\n"
        "═══════ VERIFICATION REPORT ═══════\n\n"
        f"{report}\n\n"
        "═══════ CURRENT BRIEF ═══════\n\n"
        f"{brief}\n\n"
        "═══════ END ═══════"
    )
