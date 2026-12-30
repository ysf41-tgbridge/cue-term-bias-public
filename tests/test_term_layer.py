#!/usr/bin/env python3
"""Tests for the text layer's short-term rule and for the pre-fix equivalence."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import text_layer as tl  # noqa: E402


class CuratedShort(unittest.TestCase):
    def test_curated_short_exact_match(self):
        out, rep, _ = tl.repair("دي الانس", ["anus"])
        self.assertEqual(out, "دي anus")
        self.assertEqual(rep[0]["how"], "curated_exact")

    def test_curated_short_with_waw(self):
        out, rep, _ = tl.repair("والانس", ["anus"])
        self.assertEqual(out, "و anus")
        self.assertEqual(len(rep), 1)

    def test_curated_short_not_applied_on_near_miss(self):
        out, rep, _ = tl.repair("الانسس", ["anus"])
        self.assertEqual(out, "الانسس")
        self.assertEqual(rep, [])

    def test_bare_short_word_not_matched(self):
        # أنس (sociability) is an ordinary word: only the article form is whitelisted
        out, rep, _ = tl.repair("أنس", ["anus"])
        self.assertEqual(out, "أنس")
        self.assertEqual(rep, [])

    def test_clitoris_forms(self):
        out, rep, _ = tl.repair("قدامها الكليترس وانتم عارفين كليترس", ["clitoris"])
        self.assertEqual(out, "قدامها clitoris وانتم عارفين clitoris")
        self.assertEqual(len(rep), 2)

    def test_vaginal_is_not_vagina(self):
        out, rep, _ = tl.repair("فاجينال فيستيبيول", ["vagina"])
        self.assertEqual(out, "فاجينال فيستيبيول")
        self.assertEqual(rep, [])

    def test_veins(self):
        out, rep, _ = tl.repair("تسع الفينز وتبقى congested", ["vein"])
        self.assertEqual(out, "تسع veins وتبقى congested")


class Floor(unittest.TestCase):
    def test_exact_short_glossary_term_is_blocked_before_the_fix(self):
        text = "ده الانس"
        before, rep_b, _ = tl.repair(text, ["anus"], floor=4, curated=False)
        self.assertEqual(before, text)
        self.assertEqual(rep_b, [])
        after, rep_a, _ = tl.repair(text, ["anus"], floor=4, curated=True)
        self.assertEqual(after, "ده anus")
        self.assertEqual(len(rep_a), 1)

    def test_one_edit_above_the_floor_still_works(self):
        # prostate -> برستت ; البروستط is one letter away on a 6-consonant skeleton
        out, rep, _ = tl.repair("البروستط", ["prostate"])
        self.assertEqual(out, "prostate")
        self.assertEqual(rep[0]["how"], "one_edit")

    def test_exact_match_above_the_floor(self):
        out, rep, _ = tl.repair("البروستات", ["prostate"])
        self.assertEqual(out, "prostate")
        self.assertEqual(rep[0]["how"], "exact")

    def test_no_one_edit_below_the_floor(self):
        out, rep, _ = tl.repair("فنج", ["vein"])
        self.assertEqual(out, "فنج")
        self.assertEqual(rep, [])

    def test_untouched_when_nothing_matches(self):
        text = "السلام عليكم ورحمة الله"
        out, rep, rev = tl.repair(text, ["creatinine", "prostate"])
        self.assertEqual(out, text)
        self.assertEqual(rep, [])
        self.assertEqual(rev, [])

    def test_prefix_floor_reproduces_pre_fix_output(self):
        text = "السلام عليكم، في هنا فتحة اليوريثرا و ureter والكليترس"
        before, _, _ = tl.repair(text, ["urethra", "ureter"], floor=4, curated=False)
        fixed, _, _ = tl.repair(text, ["urethra", "ureter"], floor=4, curated=True)
        # the only difference must be the curated short term
        self.assertNotEqual(before, fixed)
        self.assertEqual(fixed.replace("و clitoris", "والكليترس"), before)


class Index(unittest.TestCase):
    def test_index_drops_short_skeletons(self):
        idx = tl.index_glossary(["anus", "vagina", "vein", "prostate"])
        self.assertNotIn(tl.translit.ar_skeleton("نس"), idx)
        self.assertIn(tl.translit.ar_skeleton("برستت"), idx)

    def test_surface_normalisation(self):
        self.assertEqual(tl.ar_surface("الأنس"), tl.ar_surface("الانس"))
        self.assertEqual(tl.ar_surface("الكِليترس"), tl.ar_surface("الكليترس"))
        self.assertNotEqual(tl.ar_surface("فاجينا"), tl.ar_surface("فاجينال"))


if __name__ == "__main__":
    unittest.main()
