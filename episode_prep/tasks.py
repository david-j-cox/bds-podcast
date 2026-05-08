"""
Tasks for the episode-prep crew.

Mental model:
    Task = description + expected_output + agent + context

`context=[other_task]` is the dataflow wire — the listed task's output gets
injected into this task's prompt at runtime. That's how the brief_writer
sees the research findings, and how the outline_writer sees the brief.

Placeholders like {topic} and {episode} are filled in at kickoff time
from `crew.kickoff(inputs={"topic": ..., "episode": ...})`.
"""

from crewai import Task

from episode_prep.agents import (
    academic_researcher,
    archive_researcher,
    brief_writer,
    industry_researcher,
    outline_writer,
    topic_scoper,
)


def build_tasks(output_dir: str | None = None) -> list[Task]:
    """Construct the full task graph. Returns tasks in execution order.

    `output_dir` is unused at task-construction time — the CLI writes the
    final outputs after kickoff() returns, so paths with shell-special
    characters (e.g. '&' in a Drive folder name) don't trip CrewAI's
    output_file validator.
    """
    del output_dir

    # Instantiate each agent ONCE so identity-based dedupe works downstream
    # (and so we don't pay the cost of re-creating the same agent twice).
    scoper = topic_scoper()
    academic = academic_researcher()
    industry = industry_researcher()
    archivist = archive_researcher()
    briefer = brief_writer()
    outliner = outline_writer()

    scope_task = Task(
        description=(
            "The hosts (Dr. David J. Cox and Jacob Sosine) are preparing an "
            "upcoming episode of the Behavioral Data Science Podcast.\n\n"
            "Topic: {topic}\n"
            "Episode context: {episode}\n\n"
            "**Host context (READ THIS FIRST — these are the hosts' own notes "
            "about what they want surfaced):**\n"
            "{host_context}\n\n"
            "Expand this topic into a structured research plan:\n"
            "  1. 4-6 specific research questions worth answering for the brief.\n"
            "     If the host context names key references, conceptual "
            "     distinctions, or framings, your research questions MUST "
            "     include those threads — they are not optional.\n"
            "  2. 15-20 search queries — a mix of academic-style (PubMed/Semantic Scholar) "
            "     and industry-style (Tavily) — that will surface the right sources.\n"
            "     Include explicit queries to surface any host-named references.\n"
            "  3. A short note on how this topic connects to behavioral health "
            "     practice (so downstream agents know what 'practitioner-relevant' means here).\n"
        ),
        expected_output=(
            "A markdown document with three sections: ## Research Questions, "
            "## Search Queries (subdivided 'Academic' and 'Industry'), and "
            "## Practitioner Lens. Each query should be on its own bullet."
        ),
        agent=scoper,
    )

    academic_task = Task(
        description=(
            "Using the research plan above, run academic searches across "
            "Semantic Scholar, arXiv, and PubMed for the academic-style queries.\n\n"
            "IMPORTANT — efficiency rules:\n"
            "  - Run AT MOST 8 search calls total across all three tools combined.\n"
            "  - Pick the single best tool per query; do not run all three for one query.\n"
            "  - PubMed → clinical/behavioral-health topics.\n"
            "  - arXiv → ML/AI methods, fairness algorithms, computational papers.\n"
            "  - Semantic Scholar → cross-disciplinary or when others miss.\n"
            "  - If a tool returns an error or rate-limit message, MOVE ON to a "
            "    different tool or query. Do not retry the same call.\n\n"
            "After your searches, curate the combined results: deduplicate, drop "
            "low-relevance hits, and rank the top 15-20 most useful sources."
        ),
        expected_output=(
            "A markdown document titled '## Academic Sources' listing the top "
            "15-20 papers. Each entry must include: title, authors, year, venue, "
            "URL or DOI, and a 1-2 sentence summary of why it matters for this "
            "topic. Group by sub-theme if natural."
        ),
        agent=academic,
        context=[scope_task],
    )

    industry_task = Task(
        description=(
            "Using the research plan above, run Tavily web searches for the "
            "industry-style queries.\n\n"
            "IMPORTANT — efficiency rules:\n"
            "  - Run AT MOST 6 Tavily searches.\n"
            "  - Pick the queries most likely to surface practitioner/industry sources.\n\n"
            "Look for: agency blogs, vendor announcements, regulatory news, "
            "APBA/CASP/BHCOE/BACB/Acuity/BHB publications, podcast/conference "
            "coverage, trade press. Skip obviously low-quality results (content "
            "farms, generic SEO pages).\n\n"
            "Curate the combined results into the top 10-15 most useful industry sources."
        ),
        expected_output=(
            "A markdown document titled '## Industry & Practitioner Sources' "
            "listing the top 10-15 sources. Each entry must include: title, "
            "publisher/site, URL, date if available, and a 1-2 sentence summary "
            "of what it contributes."
        ),
        agent=industry,
        context=[scope_task],
    )

    archive_task = Task(
        description=(
            "Search the Behavioral Data Science Podcast archive for past "
            "episodes that connect to this topic: {topic}\n\n"
            "Use the Past Episodes Browser tool. Run it once with no query "
            "to see the full archive, then optionally with topic-specific "
            "search terms to dig deeper.\n\n"
            "Identify any prior episodes the hosts can reference. For each, "
            "explain the *specific* tie-in — not just that the episode is "
            "thematically related, but what concrete idea, guest, or moment "
            "from that episode the hosts can call back to."
        ),
        expected_output=(
            "A markdown document titled '## Archive Tie-ins' with 2-5 entries. "
            "Each entry: '### Season X, Episode YYY — <title>' followed by "
            "2-3 sentences describing the specific connection and what the "
            "hosts could say to bridge from past to present."
        ),
        agent=archivist,
        context=[scope_task],
    )

    brief_task = Task(
        description=(
            "Write a two-part briefing document for David and Jacob on the topic: {topic}\n\n"
            "**Host context (READ FIRST — what David specifically wants surfaced):**\n"
            "{host_context}\n\n"
            "Use the academic sources, industry sources, and archive tie-ins from prior tasks.\n\n"
            "If host context names specific references, you MUST cite them. If "
            "host context flags a conceptual distinction (e.g., multiple "
            "meanings of a term), the brief MUST distinguish those senses "
            "explicitly — do not collapse them.\n\n"
            "Structure:\n"
            "  1. **Executive Summary** (≤400 words). Tight, scannable. The reader "
            "     should know after this whether they need to read further. Cover: "
            "     where the field is now, what's actively contested, what matters "
            "     for behavioral-health agencies.\n"
            "  2. **Long-form Briefing** (~1500-3500 words) with these subsections:\n"
            "     - Historical context & how we got here\n"
            "     - Current active research areas\n"
            "     - Open problems and unresolved debates\n"
            "     - Practical implications for behavioral health agencies\n\n"
            "Cite sources inline using [Author, Year] or [Site/Publisher, YYYY] format. "
            "Do NOT inflate the brief with filler — if the long-form section is "
            "naturally 1600 words, that's fine. Accurate density beats fluffy length."
        ),
        expected_output=(
            "A complete markdown document starting with '# Briefing: {topic}' "
            "and containing the two sections described. Inline citations throughout."
        ),
        agent=briefer,
        context=[scope_task, academic_task, industry_task],
    )

    outline_task = Task(
        description=(
            "Produce a podcast outline for the upcoming episode on: {topic}\n"
            "Episode context: {episode}\n\n"
            "**Host context (what David most wants this episode to deliver):**\n"
            "{host_context}\n\n"
            "Use the briefing document and the archive tie-ins.\n\n"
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
            "A complete markdown document starting with '# Outline: {topic}' "
            "with 4-6 numbered segments. Each segment in this exact order: "
            "**Purpose:** (one sentence), **Arc:** (3-5 sub-bullets — the "
            "conversation map), **Example exchange (optional):** (ONE "
            "host-attributed question + 3-bullet seed answer in neutral "
            "expert voice), **Callbacks:** (0-2 specific bridges)."
        ),
        agent=outliner,
        context=[brief_task, archive_task],
    )

    sources_task = Task(
        description=(
            "Compile the final annotated source list from the academic and "
            "industry research tasks above.\n\n"
            "Combine and deduplicate them. Group into '## Academic Sources' "
            "and '## Industry & Practitioner Sources'. For each source, keep "
            "the citation, URL, and 1-2 sentence summary."
        ),
        expected_output=(
            "A markdown document starting with '# Sources for: {topic}' followed "
            "by the two grouped sections."
        ),
        agent=briefer,
        context=[academic_task, industry_task],
    )

    # Execution order matters for sequential process: dependencies must come first.
    return [
        scope_task,
        academic_task,
        industry_task,
        archive_task,
        brief_task,
        outline_task,
        sources_task,
    ]
