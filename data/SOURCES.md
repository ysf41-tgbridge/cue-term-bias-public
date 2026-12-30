# Lexicon sources, licences, provenance

| file | source | licence | how it was obtained |
| --- | --- | --- | --- |
| `data/TA2.csv` | Terminologia Anatomica 2 (2019), via `github.com/Z-Anatomy/Models-of-human-anatomy` (master, `TA2.csv`, 1.5 MB) | FIPAT publishes TA2 for reuse with attribution; the Z-Anatomy repository keeps its own terms in its Z-LICENSE document. Attribution: Federative International Programme for Anatomical Terminology (FIPAT), Terminologia Anatomica, 2nd ed. | downloaded 2026-12-30 |
| `data/lexicon_ta2.tsv` | derived from `data/TA2.csv` by `data/build_lexicon.py` | as TA2 above | 17,812 distinct terms: the term, its singular/plural, its head noun, and each content word of a multiword term |
| `data/lexicon_fma.tsv` | Foundational Model of Anatomy, via `github.com/mhalle/fma-sqlite` (`csv/FMA-2017-04-01.csv`, 48 MB) | FMA is distributed by the University of Washington Structural Informatics Group under CC BY 3.0 | `data/build_fma.py`; 303,475 distinct terms. The 48 MB source CSV is **not** committed; rebuild it with the script. |
| `data/ar_50k.txt` | `github.com/hermitdave/FrequencyWords`, `content/2018/ar/ar_50k.txt` | CC BY-SA 4.0 | downloaded 2026-12-30 |
| `data/stoplist_ar.txt` | hand-written Egyptian/standard Arabic function words and lecture words | project file | written 2026-12-30 |

No personal data is in any of these files. The MeSH endpoint was probed and not used for the measured
arms; `data/fetch_mesh.py` and `data/fetch_mesh_all.py` are kept for a later variant.
