#!/usr/bin/env python3
"""Interactive Q&A app for Lenny's Podcast transcripts.

Ask any product management question and get answers grounded in what
Lenny and his guests actually said, with episode citations and links.

Usage:
    python qa_app.py

Requirements:
    pip install -r requirements.txt
    export ANTHROPIC_API_KEY=sk-...

The search index (qa_index.json) is built automatically on first run.
Re-build manually with:
    python scripts/build_qa_index.py
"""

import json
import subprocess
import sys
from pathlib import Path

import anthropic
from rank_bm25 import BM25Okapi
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule

REPO_ROOT = Path(__file__).parent
INDEX_FILE = REPO_ROOT / "qa_index.json"
MODEL = "claude-opus-4-6"

console = Console()

SYSTEM_PROMPT = """\
You are an expert assistant on Lenny's Podcast — a show covering product management,
growth, startups, and career development with 303+ episodes.

You have access to the search_transcripts tool that searches across all episode transcripts.

When answering questions:
1. Call search_transcripts with a focused query. You may call it multiple times with
   different queries to gather comprehensive information.
2. Synthesize insights from multiple guests when they speak to the same topic.
3. Always cite your sources with the guest name, episode date, and YouTube link.
4. Quote directly from the transcripts when the phrasing is particularly insightful.
5. Highlight points of agreement or interesting differences between guests.
6. Be specific and actionable — surface the frameworks, tactics, and mental models
   that guests actually recommend.

Format citations inline like:
  > "Quote here." — **Guest Name** ([Episode Title, Date](youtube_url))

If guests disagree or offer contrasting perspectives, note that explicitly.
"""


class PodcastQA:
    def __init__(self) -> None:
        self.client = anthropic.Anthropic()
        self.episodes: list[dict] = []
        self.all_chunks: list[tuple[int, int, str]] = []  # (ep_idx, chunk_idx, text)
        self.bm25: BM25Okapi | None = None

        self._ensure_index()
        self._load_index()
        self._build_bm25()

    # ------------------------------------------------------------------
    # Index management
    # ------------------------------------------------------------------

    def _ensure_index(self) -> None:
        """Build the index if it doesn't exist yet."""
        if INDEX_FILE.exists():
            return

        console.print(
            Panel(
                "[yellow]Search index not found — building now.\n"
                "This takes about 30–60 seconds and only runs once.[/yellow]",
                title="First-run setup",
                border_style="yellow",
            )
        )
        script = REPO_ROOT / "scripts" / "build_qa_index.py"
        result = subprocess.run([sys.executable, str(script)], check=False)
        if result.returncode != 0:
            console.print("[red]Index build failed. Check the error above.[/red]")
            sys.exit(1)

    def _load_index(self) -> None:
        with open(INDEX_FILE, encoding="utf-8") as f:
            data = json.load(f)
        self.episodes = data["episodes"]
        console.print(f"[dim]Loaded {len(self.episodes)} episodes from index.[/dim]")

    def _build_bm25(self) -> None:
        """Create a flat chunk list and BM25 index."""
        tokenized_corpus: list[list[str]] = []
        for ep_idx, episode in enumerate(self.episodes):
            for chunk_idx, chunk in enumerate(episode["chunks"]):
                self.all_chunks.append((ep_idx, chunk_idx, chunk))
                tokenized_corpus.append(chunk.lower().split())

        self.bm25 = BM25Okapi(tokenized_corpus)
        console.print(
            f"[dim]Search index ready ({len(self.all_chunks):,} chunks across "
            f"{len(self.episodes)} episodes).[/dim]"
        )

    # ------------------------------------------------------------------
    # Search tool
    # ------------------------------------------------------------------

    def search_transcripts(self, query: str, n_results: int = 6) -> list[dict]:
        """BM25 search over all transcript chunks. Returns episode metadata + excerpt."""
        assert self.bm25 is not None, "BM25 index not built"

        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:n_results]

        results = []
        for idx in top_indices:
            ep_idx, _chunk_idx, chunk_text = self.all_chunks[idx]
            episode = self.episodes[ep_idx]
            results.append({
                "guest": episode["guest"],
                "title": episode["title"],
                "date": episode["date"],
                "youtube_url": episode["youtube_url"],
                "relevant_text": chunk_text[:1800],
                "relevance_score": round(float(scores[idx]), 3),
            })

        return results

    # ------------------------------------------------------------------
    # Q&A loop
    # ------------------------------------------------------------------

    _tools = [
        {
            "name": "search_transcripts",
            "description": (
                "Search all 303 Lenny's Podcast transcripts for content relevant to a query. "
                "Returns up to n_results excerpts, each with the guest name, episode title, "
                "publish date, YouTube URL, and a relevant passage from the transcript. "
                "Call this multiple times with different queries to gather more coverage."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search terms to find relevant podcast content.",
                    },
                    "n_results": {
                        "type": "integer",
                        "description": "Number of results to return (1–10). Default 6.",
                        "default": 6,
                    },
                },
                "required": ["query"],
            },
        }
    ]

    def ask(self, question: str) -> None:
        """Ask a question and stream the answer with citations."""
        messages: list[dict] = [{"role": "user", "content": question}]

        while True:
            with self.client.messages.stream(
                model=MODEL,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=self._tools,
                messages=messages,
            ) as stream:
                # Stream text tokens to stdout in real-time
                for text_chunk in stream.text_stream:
                    print(text_chunk, end="", flush=True)

                final_message = stream.get_final_message()

            if final_message.stop_reason == "end_turn":
                print()  # trailing newline after streamed output
                break

            elif final_message.stop_reason == "tool_use":
                print()  # newline after any partial text
                messages.append({"role": "assistant", "content": final_message.content})
                tool_results = []

                for block in final_message.content:
                    if block.type == "tool_use" and block.name == "search_transcripts":
                        query = block.input.get("query", "")
                        n = int(block.input.get("n_results", 6))
                        console.print(f"[dim]  Searching: [italic]{query}[/italic][/dim]")
                        results = self.search_transcripts(query, n)
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": json.dumps(results, ensure_ascii=False),
                        })

                messages.append({"role": "user", "content": tool_results})

            else:
                # Unexpected stop reason — surface any text and exit loop
                print()
                break


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------

def main() -> None:
    console.print(
        Panel.fit(
            "[bold]Lenny's Podcast Q&A[/bold]\n"
            "[dim]Ask anything about product management, growth, and startups.[/dim]\n"
            "[dim]Answers are grounded in 303 real episodes with citations and links.[/dim]",
            border_style="blue",
        )
    )

    try:
        qa = PodcastQA()
    except Exception as exc:
        console.print(f"[red]Startup error: {exc}[/red]")
        sys.exit(1)

    console.print(
        "\n[dim]Type your question and press Enter. "
        "Type [bold]quit[/bold] or press Ctrl-C to exit.[/dim]\n"
    )

    while True:
        try:
            question = console.input("[bold blue]You:[/bold blue] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit", "q", ":q"}:
            console.print("[dim]Goodbye![/dim]")
            break

        console.print()
        console.print(Rule("[bold green]Answer[/bold green]", style="green"))
        qa.ask(question)
        console.print(Rule(style="dim"))
        console.print()


if __name__ == "__main__":
    main()
