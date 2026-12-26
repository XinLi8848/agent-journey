from __future__ import annotations

import unittest
from pathlib import Path

from src.day3_keyword_search import load_chunks, search, tokenize


class KeywordSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        root = Path(__file__).resolve().parents[1]
        cls.chunks = load_chunks(root / "data" / "chunks.jsonl")

    def test_tokenize_mixed_text_into_words_and_bigrams(self) -> None:
        tokens = tokenize("VPN 连续输错密码 125*48")
        self.assertIn("vpn", tokens)
        self.assertIn("连续", tokens)
        self.assertIn("密码", tokens)
        self.assertIn("125", tokens)
        self.assertIn("48", tokens)
        self.assertNotIn("连续输错密码", tokens)

    def test_vpn_query_finds_it_001_chunk_first(self) -> None:
        results = search(self.chunks, "VPN 连续输错密码会锁定多久？", top_k=3)
        self.assertTrue(results)
        self.assertEqual(results[0]["chunk"]["chunk_id"], "IT-001-002")
        self.assertIn("vpn", results[0]["matched_terms"])
        self.assertGreater(results[0]["score"], 0)

    def test_reimbursement_query_finds_fin_002(self) -> None:
        results = search(self.chunks, "发票报销逾期多久不予报销", top_k=3)
        self.assertTrue(results)
        self.assertEqual(results[0]["chunk"]["doc_id"], "FIN-002")

    def test_empty_query_returns_nothing(self) -> None:
        self.assertEqual(search(self.chunks, "   ", top_k=3), [])

    def test_top_k_cannot_be_zero(self) -> None:
        with self.assertRaises(ValueError):
            search(self.chunks, "VPN", top_k=0)


if __name__ == "__main__":
    unittest.main()
