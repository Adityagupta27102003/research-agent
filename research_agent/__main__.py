"""CLI: python -m research_agent "your question" [--rounds 2] [--out report.md]"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown

from .graph import default_graph


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Deep research agent powered by Claude + LangGraph")
    parser.add_argument("question", help="The research question")
    parser.add_argument("--rounds", type=int, default=2, help="Max research rounds (default 2)")
    parser.add_argument("--max-sub-questions", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("report.md"), help="Where to save the report")
    args = parser.parse_args()

    console = Console()
    graph = default_graph(max_rounds=args.rounds, max_sub_questions=args.max_sub_questions)
    report = ""

    with console.status("[bold]Planning...") as status:
        for update in graph.stream({"question": args.question}, stream_mode="updates"):
            for node, data in update.items():
                data = data or {}
                if node == "plan":
                    console.print("[bold cyan]Plan[/]")
                    for q in data.get("sub_questions", []):
                        console.print(f"  - {q}")
                    status.update("[bold]Researching in parallel...")
                elif node == "research":
                    for f in data.get("findings", []):
                        console.print(f"[green]Researched[/] {f['question']} ({len(f['sources'])} sources)")
                elif node == "critique":
                    gaps = data.get("sub_questions") or []
                    if gaps:
                        console.print(f"[yellow]Critic found {len(gaps)} gap(s), researching more[/]")
                        status.update("[bold]Filling gaps...")
                    else:
                        console.print("[bold cyan]Notes are sufficient, writing report[/]")
                        status.update("[bold]Writing report...")
                elif node == "write":
                    report = data["report"]

    console.rule("Report")
    console.print(Markdown(report))
    args.out.write_text(report, encoding="utf-8")
    console.print(f"\n[dim]Saved to {args.out}[/]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
