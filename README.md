# bds-podcast

Tooling for the Behavioral Data Science Podcast.

## Episode prep crew

A CrewAI multi-agent team that researches a topic and produces:
- `brief.md` — executive summary + long-form briefing
- `outline.md` — podcast outline with segments, questions, and callbacks
- `sources.md` — annotated academic and industry sources

### Setup

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env  # then fill in your keys
```

Required keys in `.env`:
- `ANTHROPIC_API_KEY`
- `TAVILY_API_KEY`

### Run

```bash
.venv/bin/python prep_episode.py \
    --topic "AI literacy for ABA practitioners" \
    --episode "Season 5 - Ethics & AI in Behavioral Health/Episode 051 - Foundations of AI Literacy"
```

Outputs land directly in the matching episode folder inside your Drive `Podcast/` directory.

### Architecture

```
Topic Scoper ──┬──> Academic Researcher ──┐
               ├──> Industry Researcher ──┼──> Brief Writer ──> Outline Writer
               └──> Archive Researcher ───┤                 ↗
                                          └─────────────────┘
                                                            (Sources writer is a side branch off the two researchers)
```

6 agents, 7 tasks, sequential process. See `episode_prep/agents.py`,
`episode_prep/tasks.py`, and `episode_prep/crew.py` — they're commented
in teach-mode style.

## Transcription script

`transcription_and_question_creator.py` — local pipeline that transcribes
`.wav` recordings and generates BACB-style CEU multiple-choice questions.
Uses `OPENAI_API_KEY`.
