#!/usr/bin/env python3
"""Tests for the phonetic guard and the silence-based segmenter."""
import math
import pathlib
import struct
import sys
import tempfile
import unittest
import wave

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import phonetic_guard as guard  # noqa: E402
import silence_cut as sc  # noqa: E402


class Guard(unittest.TestCase):
    def test_correct_meatus_kept(self):
        self.assertTrue(guard.accept("ميتوس", "meatus"))

    def test_meatus_to_mucosa_rejected(self):
        self.assertFalse(guard.accept("ميتوس", "mucosa"))

    def test_lymph_nodes_to_lymphadenopathy_rejected(self):
        self.assertFalse(guard.accept("لينف نودز", "lymphadenopathy"))

    def test_inguinal_kept_and_lingual_rejected(self):
        self.assertTrue(guard.accept("الإنجوينال", "inguinal"))
        self.assertFalse(guard.accept("الإنجوينال", "lingual"))

    def test_levator_ani_not_become_visceral_urethral_muscle(self):
        self.assertTrue(guard.accept("ليفاتور اني", "levator ani"))
        self.assertFalse(guard.accept("ليفاتور اني", "visceral urethral muscle"))

    def test_bulbourethral_kept_and_glans_phrase_rejected(self):
        self.assertTrue(guard.accept("بالبوريثرال", "bulbourethral"))
        self.assertFalse(guard.accept("بالبوريثرال", "bulbar urethra glans"))

    def test_catheter_allowlisted(self):
        self.assertTrue(guard.accept("القسطرة", "catheter"))

    def test_latin_pair_passes_untouched(self):
        self.assertTrue(guard.accept("ejaculate reduct", "ejaculatory duct"))

    def test_filter_pairs_returns_reasons(self):
        pairs = [{"arabic": "ميتوس", "english": "meatus"},
                 {"arabic": "ميتوس", "english": "mucosa"},
                 {"arabic": "الانس", "english": "anus"}]
        kept, dropped = guard.filter_pairs(pairs, exempt={("الانس", "anus")})
        self.assertEqual(len(kept), 2)
        self.assertEqual([d["english"] for d in dropped], ["mucosa"])
        self.assertIn("short", dropped[0]["why"])


def _write_wav(path: pathlib.Path, segments, rate: int = 16000):
    """segments: list of (seconds, amplitude). Amplitude 0 is silence."""
    frames = bytearray()
    for seconds, amp in segments:
        n = int(seconds * rate)
        for i in range(n):
            v = int(amp * 12000 * math.sin(2 * math.pi * 220 * i / rate)) if amp else 0
            frames += struct.pack("<h", v)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))


class Segmenter(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.wav = self.tmp / "in.wav"
        # speech, a clear pause just after the 30 s mark, speech, a pause near 60 s, speech
        _write_wav(self.wav, [(30.0, 1.0), (1.0, 0.0), (29.0, 1.0), (1.0, 0.0), (9.0, 1.0)])

    def test_cut_lands_in_the_pause(self):
        frames, rate, n = sc.read_wav(self.wav)
        levels = sc.frame_levels(frames, rate)
        decisions = sc.choose_cuts(n / rate, levels)
        silence = [d for d in decisions if d["how"] == "silence"]
        self.assertGreaterEqual(len(silence), 2)
        for d in silence:
            self.assertLessEqual(abs(d["moved_s"]), sc.SEARCH_S)
        self.assertAlmostEqual(silence[0]["cut"], 30.5, delta=0.6)

    def test_windows_overlap_by_two_seconds(self):
        frames, rate, n = sc.read_wav(self.wav)
        decisions = sc.choose_cuts(n / rate, sc.frame_levels(frames, rate))
        windows, spans = sc.write_windows(self.wav, self.tmp / "win", decisions)
        self.assertEqual(len(windows), len(spans))
        for a, b in zip(spans, spans[1:]):
            self.assertAlmostEqual(a["end"] - b["start"], 2 * sc.OVERLAP_S, delta=0.05)

    def test_dedupe_removes_the_shared_words(self):
        texts = ["الurethra جزء من الجسم", "جزء من الجسم ويمر في البروستاتا"]
        joined, log = sc.dedupe_join(texts)
        self.assertEqual(joined, "الurethra جزء من الجسم\nويمر في البروستاتا")
        self.assertEqual(log[0]["shared_words"], 3)

    def test_dedupe_keeps_text_when_nothing_is_shared(self):
        texts = ["اول جملة هنا", "تاني جملة مختلفة"]
        joined, log = sc.dedupe_join(texts)
        self.assertEqual(joined, "اول جملة هنا\nتاني جملة مختلفة")
        self.assertEqual(log[0]["shared_words"], 0)

    def test_dedupe_ignores_punctuation_and_diacritics(self):
        texts = ["ينتهي عند الفتحة،", "الفتحة. ثم يدخل"]
        joined, _ = sc.dedupe_join(texts, min_words=1)
        self.assertEqual(joined, "ينتهي عند الفتحة،\nثم يدخل")


if __name__ == "__main__":
    unittest.main()
