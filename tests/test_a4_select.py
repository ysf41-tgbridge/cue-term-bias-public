#!/usr/bin/env python3
"""Tests for the A4 selection layer. No network: the model call is stubbed."""
import json
import os
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("GEMINI_API_KEY", "test-key")

import a4_build as a4  # noqa: E402
import a4_select as sel  # noqa: E402

LECTURE = pathlib.Path(HERE.parent / "audio_chain" / "transcript_dfn3.txt")


def item(span, candidates, context=None):
    return {"span": span, "candidates": list(candidates), "context": context or f"[[{span}]]",
            "from_a1": [], "from_skeleton": list(candidates)}


class ParseAnswers(unittest.TestCase):
    def test_plain_json(self):
        raw = '{"answers":[{"span":"الانس","term":"anus"}]}'
        self.assertEqual(a4.parse_answers(raw), {"الانس": "anus"})

    def test_fenced_and_surrounded(self):
        raw = 'here you go:\n```json\n{"answers":[{"span":"الانس","term":"anus"}]}\n```\ndone'
        self.assertEqual(a4.parse_answers(raw), {"الانس": "anus"})

    def test_garbage_is_empty_not_fatal(self):
        self.assertEqual(a4.parse_answers("no json here"), {})
        self.assertEqual(a4.parse_answers(""), {})


class CleanAnswers(unittest.TestCase):
    def setUp(self):
        self.items = [item("الانس", ["anus", "angus"]), item("سبينوس", ["saphenous"])]

    def test_listed_candidate_kept(self):
        clean, rejected = a4.clean_answers(self.items, {"الانس": "anus"})
        self.assertEqual(clean, {"الانس": "anus"})
        self.assertEqual(rejected, [])

    def test_case_does_not_matter(self):
        clean, _ = a4.clean_answers(self.items, {"الانس": "Anus"})
        self.assertEqual(clean["الانس"], "Anus")

    def test_none_kept(self):
        clean, rejected = a4.clean_answers(self.items, {"سبينوس": "none"})
        self.assertEqual(clean, {"سبينوس": "none"})
        self.assertEqual(rejected, [])

    def test_unlisted_term_rejected(self):
        clean, rejected = a4.clean_answers(self.items, {"الانس": "urethra"})
        self.assertEqual(clean, {})
        self.assertEqual(rejected[0]["why"], "not a listed candidate")

    def test_unknown_span_rejected(self):
        clean, rejected = a4.clean_answers(self.items, {"مش موجود": "anus"})
        self.assertEqual(clean, {})
        self.assertEqual(rejected[0]["why"], "span not in items")

    def test_another_spans_candidate_rejected(self):
        clean, _ = a4.clean_answers(self.items, {"سبينوس": "anus"})
        self.assertEqual(clean, {})


class SplitSpans(unittest.TestCase):
    def test_tail_takes_the_whole_word_decision(self):
        text = "وكذلك الميمبرينوس من نص سنتي"
        items = [item("الميمبرينوس", ["membranous"]), item("برينوس", ["perineal", "membranous"])]
        out = a4.merge_split_spans(items, {"الميمبرينوس": "membranous", "برينوس": "perineal"}, text)
        self.assertEqual(out["برينوس"], "membranous")

    def test_separate_word_does_not_override(self):
        text = "الجلانزي بينوس وبعدين"
        items = [item("الجلانزي بينوس", ["glans penis"]), item("بينوس", ["penis"])]
        out = a4.merge_split_spans(items, {"الجلانزي بينوس": "glans penis", "بينوس": "penis"}, text)
        self.assertEqual(out["بينوس"], "penis")

    def test_longer_span_without_decision_changes_nothing(self):
        text = "وكذلك الميمبرينوس من نص"
        items = [item("الميمبرينوس", ["membranous"]), item("برينوس", ["perineal"])]
        out = a4.merge_split_spans(items, {"برينوس": "perineal"}, text)
        self.assertEqual(out["برينوس"], "perineal")

    def test_longer_span_answered_none_changes_nothing(self):
        text = "وكذلك الميمبرينوس من نص"
        items = [item("الميمبرينوس", ["membranous"]), item("برينوس", ["perineal"])]
        out = a4.merge_split_spans(items, {"الميمبرينوس": "none", "برينوس": "perineal"}, text)
        self.assertEqual(out["برينوس"], "perineal")

    def test_unrelated_spans_untouched(self):
        text = "الانس والكليترس"
        items = [item("الانس", ["anus"]), item("الكليترس", ["clitoris"])]
        answers = {"الانس": "anus", "الكليترس": "clitoris"}
        self.assertEqual(a4.merge_split_spans(items, answers, text), answers)


class BuildItems(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = LECTURE.read_text(encoding="utf-8").strip()
        cls.items, cls.latin = a4.build_items(cls.text)

    def test_items_exist(self):
        self.assertGreater(len(self.items), 50)

    def test_every_span_is_arabic(self):
        for it in self.items:
            with self.subTest(span=it["span"]):
                self.assertTrue(a4.ARABIC.search(it["span"]))

    def test_spans_are_in_the_transcript(self):
        # A few of A1's pairs are spelled differently from the transcript tokens; they are still
        # judged (with an empty context) so nothing A1 proposed is dropped.
        found = [it for it in self.items if it["span"] in self.text]
        self.assertGreaterEqual(len(found), int(0.95 * len(self.items)))

    def test_no_candidate_equals_its_own_span(self):
        for it in self.items:
            with self.subTest(span=it["span"]):
                self.assertNotIn(it["span"], it["candidates"])

    def test_skeleton_candidates_are_all_listed(self):
        for it in self.items:
            with self.subTest(span=it["span"]):
                for c in it["from_skeleton"]:
                    self.assertIn(c, it["candidates"])

    def test_context_marks_the_span(self):
        with_context = [it for it in self.items if it["context"]]
        self.assertGreaterEqual(len(with_context), int(0.95 * len(self.items)))
        for it in with_context:
            with self.subTest(span=it["span"]):
                self.assertIn("[[" + it["span"] + "]]", it["context"])


class JudgePrompt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = [item("الانس", ["anus", "angus"]), item("القسطرة", ["catheter"])]
        cls.prompt = a4.judge_prompt(cls.items)

    def test_every_span_and_candidate_is_listed(self):
        for it in self.items:
            self.assertIn(it["span"], self.prompt)
            for c in it["candidates"]:
                self.assertIn(c, self.prompt)

    def test_asks_for_json_and_offers_none(self):
        self.assertIn("JSON", self.prompt)
        self.assertIn("none", self.prompt)

    def test_carries_the_two_traps(self):
        self.assertIn("spongiosum", self.prompt)
        self.assertIn("membranous", self.prompt)


class Decide(unittest.TestCase):
    """The layer applies only listed candidates, and keeps A1's Latin pairs as they were."""

    def setUp(self):
        self.text = LECTURE.read_text(encoding="utf-8").strip()
        self._real_call = a4.call

    def tearDown(self):
        a4.call = self._real_call

    def test_only_listed_candidates_are_applied(self):
        items, latin = a4.build_items(self.text)
        span = items[0]["span"]
        good = items[0]["candidates"][0]
        fake = json.dumps({"answers": [{"span": span, "term": good},
                                      {"span": items[1]["span"], "term": "totally-invented-term"}]})
        a4.call = lambda prompt, key, model, timeout=240: fake
        pairs, info = sel.decide(self.text, "test-key")
        chosen = {p["arabic"]: p["english"] for p in pairs}
        self.assertEqual(chosen[span], good)
        self.assertNotIn("totally-invented-term", chosen.values())
        self.assertEqual(len(info["rejected"]), 1)
        self.assertEqual(len(pairs), 1 + len(latin))

    def test_split_tail_uses_the_whole_word_decision(self):
        items, _ = a4.build_items(self.text)
        whole = next(i for i in items if i["span"] == "الميمبرينوس")
        tail = next(i for i in items if i["span"] == "برينوس")
        fake = json.dumps({"answers": [{"span": whole["span"], "term": "membranous"},
                                      {"span": tail["span"], "term": "perineal"}]})
        a4.call = lambda prompt, key, model, timeout=240: fake
        pairs, _ = sel.decide(self.text, "test-key")
        chosen = {p["arabic"]: p["english"] for p in pairs}
        self.assertEqual(chosen["برينوس"], "membranous")


if __name__ == "__main__":
    unittest.main()
