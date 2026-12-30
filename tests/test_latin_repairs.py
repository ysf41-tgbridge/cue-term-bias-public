#!/usr/bin/env python3
"""One test per repair entry, plus the tests that prove nothing else is touched."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import latin_repairs as lr  # noqa: E402

REPAIRS = lr.load()


class EachEntry(unittest.TestCase):
    def test_every_entry_repairs_itself(self):
        self.assertTrue(REPAIRS, "the table must not be empty")
        for bad, good in REPAIRS.items():
            with self.subTest(entry=bad):
                out, log = lr.fix_text(f"قال {bad} وبعدين {bad}")
                self.assertEqual(out, f"قال {good} وبعدين {good}")
                self.assertEqual(len(log), 2)
                self.assertEqual({h["to"] for h in log}, {good})

    def test_every_entry_keeps_capitals(self):
        for bad, good in REPAIRS.items():
            with self.subTest(entry=bad):
                out, _ = lr.fix_text(bad[:1].upper() + bad[1:])
                self.assertEqual(out, good[:1].upper() + good[1:])

    def test_every_good_form_is_left_alone(self):
        for bad, good in REPAIRS.items():
            with self.subTest(entry=good):
                out, log = lr.fix_text(f"قال {good}")
                self.assertEqual(out, f"قال {good}")
                self.assertEqual(log, [])


class NothingElse(unittest.TestCase):
    def test_unrelated_text_is_byte_identical(self):
        text = ("الurethra جزء من الجسم، ejaculatory duct و vas deferens و duct و ejaculate. "
                "sphincter، meatus، prostate.")
        out, log = lr.fix_text(text)
        self.assertEqual(out, text)
        self.assertEqual(log, [])

    def test_partial_words_are_not_touched(self):
        for text in ("ejaculates", "ejaculate ductile", "vas differenced", "ejaculator"):
            with self.subTest(text=text):
                out, log = lr.fix_text(text)
                self.assertEqual(out, text)
                self.assertEqual(log, [])

    def test_word_boundary(self):
        out, log = lr.fix_text("myejaculate ductx")
        self.assertEqual(out, "myejaculate ductx")
        self.assertEqual(log, [])

    def test_pairs_untouched_when_nothing_matches(self):
        pairs = [{"arabic": "ميتوس", "english": "meatus"}]
        out, log = lr.fix_pairs(pairs)
        self.assertEqual(out, pairs)
        self.assertEqual(log, [])

    def test_pairs_repaired(self):
        pairs = [{"arabic": "الإيجاكيلات ريدكت", "english": "ejaculate duct"},
                 {"arabic": "ميتوس", "english": "meatus"}]
        out, log = lr.fix_pairs(pairs)
        self.assertEqual(out[0]["english"], "ejaculatory duct")
        self.assertEqual(out[1]["english"], "meatus")
        self.assertEqual(len(log), 1)


if __name__ == "__main__":
    unittest.main()
