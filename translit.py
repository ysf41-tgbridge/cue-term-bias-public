#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""خرائط النقل الحرفي: من مصطلح إنجليزي إلى هيكل صامت عربي، وبالعكس من كلمة عربية.

قرار المستشار (design/term_pass_constraints_20261229.md): توليد مقابلات كتابة عربية
محتملة للمصطلحات الإنجليزية (فانكشن ↔ function، هايبوفانكشن ↔ hypofunction).

الطريقة: نُسقط الحركات الطويلة من الطرفين ونقارن **الهيكل الصامت** فقط.
هذا ليس حكمًا ولا استبدالًا؛ مجرد توليد مرشّحين. الاستبدال يحتاج شاهدًا صوتيًا
ومرشّحًا واحدًا واضحًا، وإلا يبقى النص raw ويُوسم needs_review.
"""
from __future__ import annotations

import re
import unicodedata

AR_DIACRITICS = re.compile(r'[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]')
NON_AR = re.compile(r'[^\u0621-\u064A]')
# الحركات الطويلة وأشباهها: تُسقَط من الهيكل
LONG_VOWELS = set('اويىأإآٱؤئ')
AR_NORM = str.maketrans({'ة': 'ه', 'ى': 'ي', 'أ': 'ا', 'إ': 'ا', 'آ': 'ا', 'ٱ': 'ا'})

# خريطة صوامت إنجليزية → عربية (نطق مصري)
EN_RULES = [
    ('ph', 'ف'), ('sh', 'ش'), ('ch', 'ش'), ('th', 'ث'), ('ck', 'ك'), ('qu', 'ك'),
    ('x', 'كس'), ('tion', 'شن'), ('sion', 'شن'),
]
EN_CONSONANTS = {
    'b': 'ب', 'p': 'ب', 't': 'ت', 'd': 'د', 'k': 'ك', 'c': 'ك', 'q': 'ك',
    'g': 'ج', 'j': 'ج', 'f': 'ف', 'v': 'ف', 's': 'س', 'z': 'ز', 'h': 'ه',
    'm': 'م', 'n': 'ن', 'l': 'ل', 'r': 'ر', 'w': 'و', 'y': 'ي',
}
EN_VOWELS = 'aeiou'


def ar_skeleton(token: str) -> str:
    """هيكل صامت لكلمة عربية: بلا تشكيل، بلا حركات طويلة، بلا حروف غير عربية."""
    s = unicodedata.normalize('NFKC', token)
    s = AR_DIACRITICS.sub('', s).replace('\u0640', '')
    s = NON_AR.sub('', s).translate(AR_NORM)
    # أداة التعريف تُسقَط قبل الهيكل (البروستاتا ↔ prostate)
    if s.startswith('ال') and len(s) > 4:
        s = s[2:]
    sk = ''.join(c for c in s if c not in LONG_VOWELS)
    out = []
    for c in sk:
        if not out or out[-1] != c:
            out.append(c)
    return ''.join(out)


def en_to_ar(term: str) -> str:
    """تحويل إنجليزي → عربية تقريبية (صوامت فقط تهمّ)."""
    t = term.lower()
    for a, b in EN_RULES:
        t = t.replace(a, b)
    out = []
    for ch in t:
        if ch in EN_CONSONANTS:
            out.append(EN_CONSONANTS[ch])
        elif ch in EN_VOWELS or ch in ' -\'':
            continue
        elif '\u0621' <= ch <= '\u064a':
            out.append(ch)
    s = ''.join(out)
    # صامت مكرر يُدمج
    dedup = []
    for c in s:
        if not dedup or dedup[-1] != c:
            dedup.append(c)
    return ''.join(dedup)


def en_skeleton(term: str) -> str:
    return en_to_ar(term)


def edit_distance_le1(a: str, b: str) -> bool:
    """هل المسافة ≤ ١؟ (استبدال/حذف/إضافة واحدة) — للمرشّحين فقط."""
    if abs(len(a) - len(b)) > 1:
        return False
    if a == b:
        return True
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        return len(diff) == 1
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


def build_index(terms) -> dict:
    """فهرس: هيكل صامت → قائمة مصطلحات المعجم."""
    idx: dict[str, list[str]] = {}
    for t in terms:
        sk = en_skeleton(t)
        if len(sk) >= 3:
            idx.setdefault(sk, []).append(t)
    return idx


def candidates(token: str, index: dict, strict: bool = True, min_skeleton: int = 4) -> list[str]:
    """مرشّحو كلمة عربية.

    strict=True (الافتراضي للمشروع التجريبي): تطابق هيكل تام فقط، وطول هيكل ٤ على الأقل.
    مسافة ١ على هيكل قصير تجعل أي كلمة عربية تطابق مصطلحًا لاتينيًا (دكتور ↔ adductor،
    تقريبا ↔ treppe)، وهذا يُفسد الـhotwords. strict=False للاستكشاف فقط.
    """
    sk = ar_skeleton(token)
    if len(sk) < min_skeleton:
        return []
    if sk in index:
        return list(index[sk])
    if strict:
        return []
    out = []
    for k, v in index.items():
        if edit_distance_le1(sk, k):
            out.extend(v)
    return sorted(set(out))
