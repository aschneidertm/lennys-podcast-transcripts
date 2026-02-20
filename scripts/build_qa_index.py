#!/usr/bin/env python3
"""Build a search index from all Lenny's Podcast transcripts.

Run once to create qa_index.json, then use qa_app.py for interactive Q&A.
"""

import json
import re
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).parent.parent
EPISODES_DIR = REPO_ROOT / "episodes"
OUTPUT_FILE = REPO_ROOT / "qa_index.json"

CHUNK_SIZE = 500   # approximate words per chunk
CHUNK_OVERLAP = 80 # words of overlap between consecutive chunks


def parse_frontmatter(content: str) -> tuple[dict, str]:
    """Parse YAML frontmatter delimited by --- and return (metadata, body)."""
    if not content.startswith("---"):
        return {}, content

    parts = content.split("---", 2)
    if len(parts) < 3:
        return {}, content

    try:
        metadata = yaml.safe_load(parts[1])
        return metadata or {}, parts[2].strip()
    except yaml.YAMLError:
        return {}, content


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping word-based chunks."""
    words = text.split()
    if not words:
        return []

    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i : i + chunk_size]
        chunks.append(" ".join(chunk_words))
        i += chunk_size - overlap
        if i + overlap >= len(words) and i < len(words):
            # Avoid tiny trailing chunk; extend last chunk instead
            break

    # If we broke early, merge remaining words into last chunk
    if chunks:
        remaining = words[i :]
        if remaining and len(remaining) < overlap:
            chunks[-1] = chunks[-1] + " " + " ".join(remaining)

    return chunks


def clean_transcript_body(text: str) -> str:
    """Remove markdown headers; keep speaker labels and timestamps for context."""
    # Remove h1/h2 headers
    text = re.sub(r"^#{1,2} .+\n?", "", text, flags=re.MULTILINE)
    # Collapse multiple blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def build_index() -> None:
    episode_dirs = sorted(p for p in EPISODES_DIR.iterdir() if p.is_dir())
    print(f"Processing {len(episode_dirs)} episode directories...", flush=True)

    episodes = []
    errors = 0

    for i, episode_dir in enumerate(episode_dirs):
        transcript_path = episode_dir / "transcript.md"
        if not transcript_path.exists():
            continue

        try:
            content = transcript_path.read_text(encoding="utf-8")
            metadata, body = parse_frontmatter(content)

            if not metadata:
                print(f"  [WARN] No frontmatter: {episode_dir.name}", file=sys.stderr)
                continue

            clean_body = clean_transcript_body(body)
            chunks = chunk_text(clean_body)

            episodes.append({
                "id": episode_dir.name,
                "guest": str(metadata.get("guest", "")),
                "title": str(metadata.get("title", "")),
                "date": str(metadata.get("publish_date", "")),
                "youtube_url": str(metadata.get("youtube_url", "")),
                "description": str(metadata.get("description", ""))[:500],
                "keywords": metadata.get("keywords") or [],
                "chunks": chunks,
            })

        except Exception as exc:
            print(f"  [ERROR] {episode_dir.name}: {exc}", file=sys.stderr)
            errors += 1

        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(episode_dirs)} processed...", flush=True)

    total_chunks = sum(len(ep["chunks"]) for ep in episodes)
    print(f"\nEpisodes indexed : {len(episodes)}")
    print(f"Total chunks     : {total_chunks}")
    if errors:
        print(f"Errors           : {errors}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump({"episodes": episodes}, f, ensure_ascii=False)

    size_mb = OUTPUT_FILE.stat().st_size / 1024 / 1024
    print(f"Index saved to   : {OUTPUT_FILE}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    build_index()
