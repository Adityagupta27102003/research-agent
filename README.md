# Deep Research Agent

![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![LangGraph](https://img.shields.io/badge/LangGraph-1.x-1C3C3C) ![Claude](https://img.shields.io/badge/LLM-Claude-D97757) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

An autonomous research agent that turns a question into a cited Markdown report. It **plans** sub-questions, **researches them in parallel** with live web search, **critiques its own notes** to find gaps, does follow-up research, and then **writes** a report where every claim links to a source.

Built with **LangGraph** and **Claude** (with Claude's server-side web search tool, so no separate search API key is needed).

Example output:

```text
$ python -m research_agent "How are solid-state batteries progressing toward EV production?"

Plan
  - Which companies have announced solid-state EV battery production timelines?
  - What technical barriers remain (dendrites, manufacturing cost, cycle life)?
  - ...
Researched  Which companies have announced ... (6 sources)
Researched  What technical barriers remain ... (5 sources)
Critic found 2 gap(s), researching more
...
Notes are sufficient, writing report
──────────────────────────── Report ────────────────────────────
# Solid-State Batteries for EVs: State of Play
## TL;DR ...
```

## Architecture

```mermaid
flowchart LR
    S([question]) --> P[plan<br/><i>structured output</i>]
    P -->|Send x N| R1[research]
    P -->|Send x N| R2[research]
    P -->|Send x N| R3[research]
    R1 & R2 & R3 --> C{critique}
    C -->|gaps found| R4[research follow-ups]
    R4 --> C
    C -->|sufficient / round limit| W[write report]
    W --> E([report.md])
```

| Node | What it does | Technique |
|---|---|---|
| `plan` | Splits the question into ≤5 searchable sub-questions | Structured output (Pydantic → JSON schema) |
| `research` | One instance per sub-question, **run in parallel** via LangGraph's `Send` API. Uses Claude's web search tool and extracts the URLs it cited | Map-reduce fan-out, server-side tools, `pause_turn` handling |
| `critique` | Reflects on the combined notes, returns follow-up questions for gaps | Reflection / self-critique loop with a round limit |
| `write` | Writes the report with `[n]` citations | Grounded generation; the source list is appended **in code** so URLs can't be hallucinated |

## Design decisions

- **Parallel fan-out with a reducer.** `findings` is declared `Annotated[list, operator.add]`, so parallel branches append to state safely without overwriting each other.
- **Bounded autonomy.** The critic can only trigger `max_rounds` research rounds, which caps cost and latency.
- **Citations can't be faked.** The model only cites by number, and the numbered list of real URLs is built from the search results.
- **Testable by design.** Models are injected into `build_graph(...)`, so the whole graph runs in tests with fake models and no API key. CI runs them on every push.
- **Effort per node.** Planning and writing use higher reasoning effort; research uses `medium` to keep cost down.

## Quickstart

```bash
git clone <this-repo> && cd research-agent
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env    # then add your ANTHROPIC_API_KEY

python -m research_agent "What are the trade-offs between RAG and long-context LLMs?" --rounds 2 --out report.md
```

| Option | Default | |
|---|---|---|
| `--rounds` | 2 | Max research rounds (1 disables the critic loop) |
| `--max-sub-questions` | 5 | Parallel researchers in the first round |
| `--out` | `report.md` | Output file |
| `CLAUDE_MODEL` env var | `claude-opus-5-5` | Any Claude model, e.g. `claude-sonnet-5-5` |

## Project structure

```
research_agent/
  graph.py      # state, nodes, routing - the whole agent
  prompts.py    # system prompts for each role
  llm.py        # model factory (effort levels, refusal handling)
  __main__.py   # CLI with live progress
tests/          # offline tests with fake models
```

## Tests

```bash
pytest
```

## Ideas to extend

- Add a Streamlit/Gradio UI that streams node updates
- Add LangSmith tracing (`LANGSMITH_TRACING=true`) to inspect each run
- Persist runs with a LangGraph checkpointer so long research jobs can resume

## License

MIT
