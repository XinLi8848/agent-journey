"""Day 1: parse the synthetic policy documents and cut them into citable chunks.

Run from the repository root:
    .venv\\Scripts\\python.exe src\\day1_chunk_docs.py

Output is newline-delimited JSON (JSONL); one object per chunk.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "synthetic_docs"
DEFAULT_OUTPUT = ROOT / "data" / "chunks.jsonl"
REQUIRED_FIELDS = (
    "doc_id",
    "title",
    "department",
    "category",
    "effective_date",
    "version",
    "allowed_roles",
)


def parse_document(raw: str) -> tuple[dict[str, Any], str]:
    """Return (metadata, Markdown body) from a document with YAML frontmatter."""
    if not raw.startswith("---"):
        raise ValueError("缺少 YAML frontmatter（文件必须以 --- 开头）")
    parts = raw.split("---", 2)
    if len(parts) != 3:
        raise ValueError("frontmatter 格式错误：需要两条 --- 分隔线")
    metadata = yaml.safe_load(parts[1]) or {}
    if not isinstance(metadata, dict):
        raise ValueError("frontmatter 必须解析为对象")
    missing = [field for field in REQUIRED_FIELDS if not metadata.get(field)]
    if missing:
        raise ValueError(f"frontmatter 缺少字段：{', '.join(missing)}")
    if not isinstance(metadata["allowed_roles"], list):
        raise ValueError("allowed_roles 必须是列表")
    metadata["effective_date"] = str(metadata["effective_date"])
    metadata["version"] = str(metadata["version"])
    return metadata, parts[2].strip()


def split_sections(body: str) -> list[tuple[str, str]]:
    """Split Markdown on level-2 headings; discard the level-1 document title."""
    lines = body.strip().splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]

    sections: list[tuple[str, str]] = []
    heading: str | None = None
    buffer: list[str] = []

    for line in lines:
        if line.startswith("## "):
            if heading is not None:
                sections.append((heading, "\n".join(buffer).strip()))
            heading = line[3:].strip()
            buffer = []
        elif heading is not None:
            buffer.append(line)

    if heading is not None:
        sections.append((heading, "\n".join(buffer).strip()))

    sections = [(name, text) for name, text in sections if text]
    if not sections and lines:
        fallback = "\n".join(lines).strip()
        if fallback:
            sections = [("正文", fallback)]
    return sections


def _sentence_units(text: str) -> list[str]:
    """Split a section into sentence-like units without dropping punctuation."""
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        for piece in re.split(r"(?<=[。！？；!?;])|\n+", paragraph):
            piece = piece.strip()
            if piece:
                units.append(piece)
    return units


def chunk_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """Pack sentences into chunks; carry tail sentences into the next chunk."""
    if max_chars <= 0:
        raise ValueError("max_chars 必须大于 0")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap 必须满足 0 <= overlap < max_chars")

    units = _sentence_units(text)
    if not units:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(units):
        total = 0
        end = start
        while end < len(units) and total + len(units[end]) <= max_chars:
            total += len(units[end])
            end += 1

        if end == start:
            # One sentence is longer than max_chars: hard-split it.
            long_unit = units[start]
            chunks.append(long_unit[:max_chars])
            rest = long_unit[max_chars:]
            if rest:
                units[start] = rest
            else:
                start += 1
            continue

        chunks.append("".join(units[start:end]))
        if end >= len(units):
            break

        tail: list[str] = []
        tail_len = 0
        for unit in reversed(units[start:end]):
            if tail_len + len(unit) > overlap:
                break
            tail.insert(0, unit)
            tail_len += len(unit)

        next_start = end - len(tail)
        if next_start <= start:
            next_start = end  # Always make progress if the tail contains the whole chunk.
        start = next_start

    return chunks


def build_document_chunks(
    metadata: dict[str, Any],
    body: str,
    source_path: str,
    *,
    max_chars: int = 360,
    overlap: int = 60,
) -> list[dict[str, Any]]:
    """Build chunks for one document with stable IDs and inherited metadata."""
    chunks: list[dict[str, Any]] = []
    for section, section_text in split_sections(body):
        prefix = f"【{metadata['title']} · {section}】\n"
        available = max_chars - len(prefix)
        if available < 80:
            raise ValueError("max_chars 太小，放不下 chunk 标题前缀")
        pieces = chunk_text(section_text, available, overlap)
        for piece in pieces:
            index = len(chunks) + 1
            text = prefix + piece
            chunks.append(
                {
                    "chunk_id": f"{metadata['doc_id']}-{index:03d}",
                    "doc_id": metadata["doc_id"],
                    "title": metadata["title"],
                    "section": section,
                    "category": metadata["category"],
                    "department": metadata["department"],
                    "effective_date": metadata["effective_date"],
                    "version": metadata["version"],
                    "allowed_roles": metadata["allowed_roles"],
                    "source_path": source_path,
                    "text": text,
                    "char_count": len(text),
                }
            )
    return chunks


def load_documents(input_dir: Path) -> list[tuple[dict[str, Any], str, str]]:
    """Load all Markdown documents and reject duplicate doc_ids."""
    docs: list[tuple[dict[str, Any], str, str]] = []
    seen: set[str] = set()
    for path in sorted(input_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        metadata, body = parse_document(raw)
        doc_id = str(metadata["doc_id"])
        if doc_id in seen:
            raise ValueError(f"重复的 doc_id：{doc_id}")
        seen.add(doc_id)
        try:
            source = path.relative_to(ROOT).as_posix()
        except ValueError:
            source = path.as_posix()
        docs.append((metadata, body, source))
    return docs


def write_chunks(chunks: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="把模拟制度 Markdown 切成 JSONL chunks")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-chars", type=int, default=360)
    parser.add_argument("--overlap", type=int, default=60)
    args = parser.parse_args()

    docs = load_documents(args.input)
    if not docs:
        raise SystemExit(f"没有找到文档：{args.input}")

    all_chunks: list[dict[str, Any]] = []
    for metadata, body, source in docs:
        all_chunks.extend(
            build_document_chunks(
                metadata,
                body,
                source,
                max_chars=args.max_chars,
                overlap=args.overlap,
            )
        )

    chunk_ids = [chunk["chunk_id"] for chunk in all_chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise SystemExit("发现重复的 chunk_id")

    write_chunks(all_chunks, args.output)
    average = sum(chunk["char_count"] for chunk in all_chunks) / len(all_chunks)
    print(f"文档数：{len(docs)}")
    print(f"chunks：{len(all_chunks)}")
    print(f"平均字符数：{average:.1f}")
    print(f"输出：{args.output}")
    print("首个 chunk 预览：")
    print(all_chunks[0]["text"][:240])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
