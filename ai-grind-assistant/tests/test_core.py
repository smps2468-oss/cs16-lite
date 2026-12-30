"""Unit tests for core memory, vision signature, and AI JSON parsing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.brain import parse_ai_json
from core.memory import ExperienceMemory
from core.vision import VisionEngine


class TestCore(unittest.TestCase):
    def test_parse_ai_json_with_fence(self) -> None:
        raw = '```json\n{"action": "click", "x": 0.42, "y": 0.75, "reason": "點擊開始"}\n```'
        parsed = parse_ai_json(raw)
        self.assertEqual(parsed["action"], "click")
        self.assertAlmostEqual(parsed["x"], 0.42)

    def test_signature_similarity(self) -> None:
        img1 = np.zeros((180, 320, 3), dtype=np.uint8)
        img1[40:80, 100:200] = (0, 255, 0)
        img2 = img1.copy()
        img3 = np.full((180, 320, 3), 255, dtype=np.uint8)

        sig1 = VisionEngine.compute_signature(img1)
        sig2 = VisionEngine.compute_signature(img2)
        sig3 = VisionEngine.compute_signature(img3)

        self.assertGreater(VisionEngine.cosine_similarity(sig1, sig2), 0.99)
        self.assertLess(VisionEngine.cosine_similarity(sig1, sig3), 0.9)

    def test_memory_learn_match_and_persist(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "exp.json"
            mem = ExperienceMemory(db_path=db_path, similarity_threshold=0.92)
            sig = np.ones(32 * 18, dtype=np.float32)
            sig /= np.linalg.norm(sig)

            rule = mem.learn(sig, {"action": "click", "x": 0.5, "y": 0.5}, label="測試點擊", source="user_taught")
            mem.save()

            mem2 = ExperienceMemory(db_path=db_path, similarity_threshold=0.92)
            matched = mem2.match(sig)
            self.assertIsNotNone(matched)
            assert matched is not None
            matched_rule, sim = matched
            self.assertEqual(matched_rule.rule_id, rule.rule_id)
            self.assertGreaterEqual(sim, 0.99)


if __name__ == "__main__":
    unittest.main()
