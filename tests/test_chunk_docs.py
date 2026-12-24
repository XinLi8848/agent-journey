from __future__ import annotations

import unittest
from pathlib import Path

from src.day1_chunk_docs import (
    build_document_chunks,
    chunk_text,
    load_documents,
    parse_document,
    split_sections,
)


class ChunkDocsTests(unittest.TestCase):
    def test_parse_frontmatter_preserves_metadata(self) -> None:
        raw = """---
doc_id: TEST-001
title: 测试制度
department: 测试部
category: 测试
effective_date: "2026-01-01"
version: "1.0"
allowed_roles:
  - employee
---

# 测试制度

## 规则
这是测试正文。
"""
        metadata, body = parse_document(raw)
        self.assertEqual(metadata["doc_id"], "TEST-001")
        self.assertEqual(metadata["allowed_roles"], ["employee"])
        self.assertIn("这是测试正文", body)

    def test_split_sections_ignores_title_and_drops_empty_sections(self) -> None:
        body = "# 标题\n\n## 第一节\n内容一。\n\n## 空节\n\n## 第二节\n内容二。"
        self.assertEqual(
            split_sections(body),
            [("第一节", "内容一。"), ("第二节", "内容二。")],
        )

    def test_chunk_text_respects_limit_and_keeps_all_sentences(self) -> None:
        text = "".join(f"第{i}句是用于测试分块的中文句子。" for i in range(1, 21))
        chunks = chunk_text(text, max_chars=90, overlap=20)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(chunk) <= 90 for chunk in chunks))
        for i in range(1, 21):
            self.assertTrue(any(f"第{i}句是用于测试分块的中文句子。" in chunk for chunk in chunks))

    def test_build_chunks_inherits_metadata_and_ids(self) -> None:
        metadata = {
            "doc_id": "TEST-001",
            "title": "测试制度",
            "department": "测试部",
            "category": "测试",
            "effective_date": "2026-01-01",
            "version": "1.0",
            "allowed_roles": ["employee"],
        }
        body = "# 测试制度\n\n## 规则\n第一句。第二句。"
        chunks = build_document_chunks(metadata, body, "data/test.md")
        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        self.assertEqual(chunk["chunk_id"], "TEST-001-001")
        self.assertEqual(chunk["section"], "规则")
        self.assertIn("测试制度 · 规则", chunk["text"])
        self.assertEqual(chunk["allowed_roles"], ["employee"])

    def test_real_synthetic_dataset_builds_valid_chunks(self) -> None:
        data_dir = Path(__file__).resolve().parents[1] / "data" / "synthetic_docs"
        docs = load_documents(data_dir)
        self.assertEqual(len(docs), 24)
        all_chunks = [
            chunk
            for metadata, body, source in docs
            for chunk in build_document_chunks(metadata, body, source)
        ]
        self.assertGreaterEqual(len(all_chunks), 24)
        ids = [chunk["chunk_id"] for chunk in all_chunks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(chunk["char_count"] <= 360 for chunk in all_chunks))
        self.assertTrue(all(chunk["allowed_roles"] for chunk in all_chunks))


if __name__ == "__main__":
    unittest.main()
