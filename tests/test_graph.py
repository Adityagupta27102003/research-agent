"""Offline tests: the graph runs end-to-end with fake models (no API key needed)."""

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from research_agent.graph import Critique, ResearchPlan, build_graph, extract_sources


def _search_answer(messages):
    q = messages[-1].content
    return AIMessage(
        content=[
            {"type": "web_search_tool_result", "content": [{"url": "https://uncited.com", "title": "Uncited"}]},
            {
                "type": "text",
                "text": f"Facts about {q}.",
                "citations": [{"url": "https://shared.com", "title": "Shared"}, {"url": f"https://{q}.com", "title": q}],
            },
        ],
        response_metadata={"stop_reason": "end_turn"},
    )


def make_graph(max_rounds=2):
    critic_calls = []

    def critic(_):
        critic_calls.append(1)
        if len(critic_calls) == 1:
            return Critique(is_sufficient=False, gaps=["gap"])
        return Critique(is_sufficient=True, gaps=[])

    graph = build_graph(
        planner=RunnableLambda(lambda _: ResearchPlan(sub_questions=["a", "b"])),
        researcher=RunnableLambda(_search_answer),
        critic=RunnableLambda(critic),
        writer=RunnableLambda(lambda _: AIMessage("# Report\nClaim [1].", response_metadata={})),
        max_rounds=max_rounds,
    )
    return graph, critic_calls


def test_full_run_with_follow_up_round():
    graph, critic_calls = make_graph(max_rounds=3)
    out = graph.invoke({"question": "topic"})
    assert [f["question"] for f in out["findings"]] == ["a", "b", "gap"]
    assert out["round"] == 2
    assert len(critic_calls) == 2
    # Shared source is numbered once; the sources list is built in code.
    assert out["report"].count("https://shared.com") == 1
    assert "## Sources" in out["report"]
    assert "https://uncited.com" not in out["report"]


def test_round_limit_skips_critic():
    graph, critic_calls = make_graph(max_rounds=1)
    out = graph.invoke({"question": "topic"})
    assert len(out["findings"]) == 2
    assert critic_calls == []


def test_extract_sources_falls_back_to_search_results():
    content = [
        {"type": "web_search_tool_result", "content": [{"url": "https://x.com", "title": "X"}, {"url": "https://x.com"}]},
        {"type": "text", "text": "no citations"},
    ]
    assert extract_sources(content) == [{"url": "https://x.com", "title": "X"}]
    assert extract_sources("plain string") == []
