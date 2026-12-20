"""Odstranění diakritiky a převod úlohy na klasifikaci každého znaku.

Každý znak vstupu odpovídá právě jednomu znaku výstupu. Síť pro každý znak
volí jednu ze čtyř tříd:

    0 = KEEP   znak zůstane beze změny        (a -> a)
    1 = ACUTE  čárka                          (a -> á, e -> é, ...)
    2 = CARON  háček                          (c -> č, e -> ě, ...)
    3 = RING   kroužek                        (u -> ů)

Použití jako skript (vytvoří dvojice vstup/výstup do TSV pro kontrolu):
    python -m src.data.strip data/processed/val.txt > val_pairs.tsv
"""
from __future__ import annotations

import sys
import unicodedata

KEEP, ACUTE, CARON, RING = 0, 1, 2, 3
NUM_CLASSES = 4
CLASS_NAMES = ["keep", "acute", "caron", "ring"]

# Česká písmena s diakritikou: základní písmeno -> {třída: výsledné písmeno}
_LOWER = {
    "a": {ACUTE: "á"},
    "c": {CARON: "č"},
    "d": {CARON: "ď"},
    "e": {ACUTE: "é", CARON: "ě"},
    "i": {ACUTE: "í"},
    "n": {CARON: "ň"},
    "o": {ACUTE: "ó"},
    "r": {CARON: "ř"},
    "s": {CARON: "š"},
    "t": {CARON: "ť"},
    "u": {ACUTE: "ú", RING: "ů"},
    "y": {ACUTE: "ý"},
    "z": {CARON: "ž"},
}

# Úplná tabulka včetně velkých písmen.
APPLY: dict[str, dict[int, str]] = {}
for base, opts in _LOWER.items():
    APPLY[base] = dict(opts)
    APPLY[base.upper()] = {k: v.upper() for k, v in opts.items()}

# Opačný směr: písmeno s diakritikou -> (základ, třída)
DECOMPOSE: dict[str, tuple[str, int]] = {}
for base, opts in APPLY.items():
    for cls, ch in opts.items():
        DECOMPOSE[ch] = (base, cls)

#: Písmena, která mohou dostat diakritiku (na nich se počítá přesnost na znaky).
DIACRITIZABLE = frozenset(APPLY)
CZECH_DIACRITIC_CHARS = frozenset(DECOMPOSE)


def strip_char(ch: str) -> str:
    """Odstraní diakritiku z jednoho znaku, délka zůstává 1."""
    if ch in DECOMPOSE:
        return DECOMPOSE[ch][0]
    if ch.isascii():
        return ch
    decomposed = unicodedata.normalize("NFD", ch)
    base = "".join(c for c in decomposed if not unicodedata.combining(c))
    return base if len(base) == 1 else ch


def strip_diacritics(text: str) -> str:
    """Text bez diakritiky; zachovává délku (znak za znak)."""
    text = unicodedata.normalize("NFC", text)
    return "".join(strip_char(c) for c in text)


def char_label(ch: str) -> int:
    """Třída pro znak správného (diakritizovaného) textu."""
    return DECOMPOSE[ch][1] if ch in DECOMPOSE else KEEP


def text_labels(target: str) -> list[int]:
    return [char_label(c) for c in target]


def apply_label(ch: str, label: int) -> str:
    """Použije třídu na znak bez diakritiky; neplatná kombinace -> beze změny."""
    return APPLY.get(ch, {}).get(label, ch)


def apply_labels(text: str, labels) -> str:
    return "".join(apply_label(c, int(l)) for c, l in zip(text, labels))


def allowed_mask(ch: str) -> list[bool]:
    """Které třídy jsou pro daný vstupní znak přípustné (KEEP vždy)."""
    opts = APPLY.get(ch, {})
    return [True] + [c in opts for c in (ACUTE, CARON, RING)]


def make_pair(target: str) -> tuple[str, str]:
    """Ze správné věty vytvoří dvojici (vstup bez diakritiky, správný výstup)."""
    target = unicodedata.normalize("NFC", target)
    return strip_diacritics(target), target


if __name__ == "__main__":
    # sanity check: apply(strip(x), labels(x)) == x
    for line in open(sys.argv[1], encoding="utf-8") if len(sys.argv) > 1 else sys.stdin:
        tgt = line.rstrip("\n")
        src, tgt = make_pair(tgt)
        assert apply_labels(src, text_labels(tgt)) == tgt, tgt
        print(f"{src}\t{tgt}")
