"""LangGraph definition of the deep-research agent.

    START -> plan -> [research x N in parallel] -> critique --(gaps?)--> research ...
                                                        +--(enough)--> write -> END
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from . import prompts
from .llm import check_refusal

# ---------------------------------------------------------------- schemas


class ResearchPlan(BaseModel):
    sub_questions: list[str] = Field(description="Focused, independently searchable sub-questions")


class Critique(BaseModel):
    is_sufficient: bool = Field(description="True if the notes fully answer the question")
    gaps: list[str] = Field(default_factory=list, description="Follow-up questions to fill gaps (max 3)")


class Source(TypedDict):
    url: str
    title: str


class Finding(TypedDict):
    question: str
    summary: str
    sources: list[Source]


class ResearchState(TypedDict, total=False):
    question: str
    sub_questions: list[str]  # the batch currently being researched
    findings: Annotated[list[Finding], operator.add]  # parallel branches append here
    round: int
    report: str


class ResearchTask(TypedDict):
    question: str
    topic: str


# ---------------------------------------------------------------- helpers


def extract_sources(content: Any, limit: int = 8) -> list[Source]:
    """Pull source URLs out of a Claude response.

    Prefer URLs the model actually cited; fall back to raw search results.
    """
    if not isinstance(content, list):
        return []
    cited: list[Source] = []
    searched: list[Source] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            for c in block.get("citations") or []:
                if c.get("url"):
                    cited.append({"url": c["url"], "title": c.get("title") or c["url"]})
        elif block.get("type") == "web_search_tool_result" and isinstance(block.get("content"), list):
            for r in block["content"]:
                if isinstance(r, dict) and r.get("url"):
                    searched.append({"url": r["url"], "title": r.get("title") or r["url"]})
    seen: set[str] = set()
    out: list[Source] = []
    for s in cited or searched:
        if s["url"] not in seen:
            seen.add(s["url"])
            out.append(s)
    return out[:limit]


def number_sources(findings: list[Finding]) -> tuple[dict[str, int], list[Source]]:
    """Assign a stable citation number to every unique URL across all findings."""
    index: dict[str, int] = {}
    ordered: list[Source] = []
    for f in findings:
        for s in f["sources"]:
            if s["url"] not in index:
                index[s["url"]] = len(ordered) + 1
                ordered.append(s)
    return index, ordered


def format_notes(findings: list[Finding], index: dict[str, int] | None = None) -> str:
    parts = []
    for f in findings:
        refs = ""
        if index is not None and f["sources"]:
            refs = "\nSources: " + ", ".join(f"[{index[s['url']]}] {s['title']}" for s in f["sources"])
        parts.append(f"### {f['question']}\n{f['summary']}{refs}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------- graph


def build_graph(
    *,
    planner: Runnable,
    researcher: Runnable,
    critic: Runnable,
    writer: Runnable,
    max_rounds: int = 2,
    max_sub_questions: int = 5,
):
    """Wire the agent together. Models are injected so tests can swap in fakes."""

    def plan(state: ResearchState) -> dict:
        result: ResearchPlan = planner.invoke(
            [SystemMessage(prompts.PLANNER.format(n=max_sub_questions)), HumanMessage(state["question"])]
        )
        return {"sub_questions": result.sub_questions[:max_sub_questions], "round": 1}

    def fan_out(state: ResearchState) -> list[Send] | str:
        if not state.get("sub_questions"):
            return "write"
        return [Send("research", {"question": q, "topic": state["question"]}) for q in state["sub_questions"]]

    def research(task: ResearchTask) -> dict:
        messages: list = [SystemMessage(prompts.RESEARCHER.format(topic=task["topic"])), HumanMessage(task["question"])]
        resp: AIMessage = check_refusal(researcher.invoke(messages))
        content = list(resp.content) if isinstance(resp.content, list) else [{"type": "text", "text": resp.content}]
        # Long server-side tool loops can pause; resume them by sending the partial turn back.
        for _ in range(3):
            if resp.response_metadata.get("stop_reason") != "pause_turn":
                break
            messages.append(resp)
            resp = check_refusal(researcher.invoke(messages))
            content += resp.content if isinstance(resp.content, list) else [{"type": "text", "text": resp.content}]
        summary = "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
        return {"findings": [{"question": task["question"], "summary": summary.strip(), "sources": extract_sources(content)}]}

    def critique(state: ResearchState) -> dict:
        if state["round"] >= max_rounds:
            return {"sub_questions": []}
        result: Critique = critic.invoke(
            [
                SystemMessage(prompts.CRITIC),
                HumanMessage(f"Original question: {state['question']}\n\nResearch notes:\n\n{format_notes(state['findings'])}"),
            ]
        )
        if result.is_sufficient or not result.gaps:
            return {"sub_questions": []}
        return {"sub_questions": result.gaps[:3], "round": state["round"] + 1}

    def write(state: ResearchState) -> dict:
        index, sources = number_sources(state["findings"])
        resp: AIMessage = check_refusal(
            writer.invoke(
                [
                    SystemMessage(prompts.WRITER),
                    HumanMessage(f"Question: {state['question']}\n\nResearch notes:\n\n{format_notes(state['findings'], index)}"),
                ]
            )
        )
        # The source list is appended in code so URLs are exact, never hallucinated.
        refs = "\n".join(f"{i}. [{s['title']}]({s['url']})" for i, s in enumerate(sources, 1))
        return {"report": f"{resp.text.strip()}\n\n## Sources\n\n{refs}\n"}

    g = StateGraph(ResearchState)
    g.add_node("plan", plan)
    g.add_node("research", research)
    g.add_node("critique", critique)
    g.add_node("write", write)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", fan_out, ["research", "write"])
    g.add_edge("research", "critique")
    g.add_conditional_edges("critique", fan_out, ["research", "write"])
    g.add_edge("write", END)
    return g.compile()


def default_graph(max_rounds: int = 2, max_sub_questions: int = 5):
    """Build the graph with real Claude models."""
    from .llm import get_llm

    web_search = {"type": "web_search_20260209", "name": "web_search", "max_uses": 5}
    return build_graph(
        planner=get_llm(effort="high").with_structured_output(ResearchPlan, method="json_schema"),
        researcher=get_llm(effort="medium").bind_tools([web_search]),
        critic=get_llm(effort="medium").with_structured_output(Critique, method="json_schema"),
        writer=get_llm(effort="high"),
        max_rounds=max_rounds,
        max_sub_questions=max_sub_questions,
    )
