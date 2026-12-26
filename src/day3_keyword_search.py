"""Day 3, step 1: find relevant chunks with a tiny keyword-overlap retriever.

This is deliberately simple: Chinese text is split into overlapping two-character
tokens, English/numbers into words. A chunk's score is the fraction of the query's
unique tokens that appear in it. It shows what "retrieval" means before we use
BM25/embeddings. It does NOT call the model.

Run from the repository root:
    .venv\\Scripts\\python.exe src\\day3_keyword_search.py
    .venv\\Scripts\\python.exe src\\day3_keyword_search.py --query "发票逾期还能报销吗"
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHUNKS = ROOT / "data" / "chunks.jsonl"
DEFAULT_QUERY = "VPN 连续输错密码会锁定多久？"
TOKEN_PATTERN = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """Lowercase ASCII words/numbers; turn Chinese runs into overlapping bigrams."""
    tokens: list[str] = []
    for match in TOKEN_PATTERN.finditer(text.lower()):
        piece = match.group()
        if "\u4e00" <= piece[0] <= "\u9fff":
            if len(piece) == 1:
                tokens.append(piece)
            else:
                tokens.extend(piece[i : i + 2] for i in range(len(piece) - 1))
        else:
            tokens.append(piece)
    return tokens


def load_chunks(path: Path = DEFAULT_CHUNKS) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def search(
    chunks: list[dict[str, Any]],
    query: str,
    *,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Return the top-k chunks by the fraction of query tokens they contain."""
    if top_k < 1:
        raise ValueError("top_k 必须大于 0")
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return []

    scored: list[dict[str, Any]] = []
    for chunk in chunks:
        matched = query_tokens & set(tokenize(chunk["text"]))
        if not matched:
            continue
        scored.append(
            {
                "chunk": chunk,
                "score": len(matched) / len(query_tokens),
                "matched_terms": sorted(matched),
            }
        )

    scored.sort(key=lambda item: (-item["score"], item["chunk"]["chunk_id"]))
    return scored[:top_k]


def main() -> int:
    parser = argparse.ArgumentParser(description="Day 3 最小关键词检索器")
    parser.add_argument("--query", default=DEFAULT_QUERY)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    results = search(chunks, args.query, top_k=args.top_k)
    print(f"chunks 总数：{len(chunks)}")
    print(f"查询：{args.query}")
    print(f"查询 token：{tokenize(args.query)}")
    if not results:
        print("没有命中任何 chunk。")
        return 0

    for rank, item in enumerate(results, start=1):
        chunk = item["chunk"]
        preview = " ".join(chunk["text"].split())[:100]
        print(f"\n{rank}. {chunk['chunk_id']} | score={item['score']:.3f} | {chunk['title']} · {chunk['section']}")
        print(f"   命中词：{item['matched_terms']}")
        print(f"   预览：{preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
