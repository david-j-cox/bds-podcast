"""
The episode-prep Crew.

Crew = agents + tasks + process.

We use Process.sequential: tasks run in the order returned by build_tasks(),
and each task's output is reachable by later tasks via the `context=` wiring
defined in tasks.py.
"""

from __future__ import annotations

from crewai import Crew, Process

from episode_prep.tasks import build_tasks


def build_crew(output_dir: str) -> Crew:
    tasks = build_tasks(output_dir=output_dir)
    agents = list({t.agent for t in tasks})  # dedupe — brief_writer runs twice
    return Crew(
        agents=agents,
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
    )
