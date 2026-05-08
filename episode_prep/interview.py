"""
Pre-crew host interview.

Runs in plain Python — NOT as a CrewAI agent — because CrewAI agents are
designed to run autonomously and don't pause for input cleanly. This is
the standard pattern for human-in-the-loop in agentic systems: keep the
human interaction outside the agent graph, then pass its output in as
just another piece of input.

Output is a markdown document threaded into the Topic Scoper, Brief
Writer, and Outline Writer task contexts.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from textwrap import dedent

QUESTIONS: tuple[tuple[str, str], ...] = (
    (
        "Known references / authors",
        "Are there specific papers, authors, or sources that MUST be in the "
        "brief? (e.g., 'Jennings & Cox 2024 on AI ethics in ABA') — list "
        "them, one per line. Press Enter on a blank line when done.",
    ),
    (
        "Conceptual distinctions / terminology pitfalls",
        "Are there terms in this topic with multiple meanings the brief "
        "should keep distinct? (e.g., 'bias' has at least three: matching-"
        "law parameter, social/cognitive, ML/fairness.) Describe.",
    ),
    (
        "Angles to AVOID",
        "What framings, hot takes, or dead-ends do you NOT want this episode "
        "to fall into? (Optional — Enter to skip.)",
    ),
    (
        "Season-theme tie-in",
        "How does this episode connect to the broader arc of the current "
        "season? What thread should the outline pull through?",
    ),
    (
        "What would make this episode distinct",
        "What's the *one thing* you most want a listener to walk away "
        "with that they wouldn't get from a generic treatment of this "
        "topic elsewhere?",
    ),
    (
        "Anything else",
        "Anything else the research crew should know up front? (Optional.)",
    ),
)


def _ask_multiline(label: str, prompt: str) -> str:
    """Read multi-line input until a blank line."""
    print(f"\n──── {label} ────")
    print(prompt)
    print("(Type your answer; finish with a blank line.)")
    lines: list[str] = []
    while True:
        try:
            line = input("> ")
        except EOFError:
            break
        if line == "" and lines:
            break
        if line == "" and not lines:
            return ""
        lines.append(line)
    return "\n".join(lines).strip()


def run_interview(topic: str, episode: str) -> str:
    """Interactively collect host context. Returns a markdown document."""
    print("=" * 70)
    print("HOST INTERVIEW — answers feed the research crew")
    print("=" * 70)
    print(f"Topic:    {topic}")
    print(f"Episode:  {episode}")
    print(
        "\nA few questions before research kicks off. Skip any optional "
        "question by entering nothing."
    )

    answers: list[tuple[str, str]] = []
    for label, prompt in QUESTIONS:
        ans = _ask_multiline(label, prompt)
        answers.append((label, ans))

    return _format(topic, episode, answers)


def load_notes_file(path: Path) -> str:
    """Load a pre-written notes file as the host context, no interview."""
    text = path.read_text(encoding="utf-8").strip()
    header = dedent(
        f"""\
        # Host Context (from {path.name})

        _Loaded {datetime.now().isoformat(timespec='seconds')}_

        """
    )
    return header + text


def _format(topic: str, episode: str, answers: list[tuple[str, str]]) -> str:
    parts = [
        "# Host Context",
        "",
        f"_Topic: {topic}_  ",
        f"_Episode: {episode}_  ",
        f"_Captured: {datetime.now().isoformat(timespec='seconds')}_",
        "",
    ]
    for label, ans in answers:
        if not ans:
            continue
        parts.append(f"## {label}")
        parts.append("")
        parts.append(ans)
        parts.append("")
    if len(parts) <= 6:
        parts.append("_(host provided no additional context)_")
    return "\n".join(parts)
