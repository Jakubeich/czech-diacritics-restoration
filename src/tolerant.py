"""Tolerantní („spravedlivější“) vyhodnocení: které chyby nejsou skutečné chyby.

Přísná metrika počítá jako chybu každý rozdíl proti referenci. Náplava a kol. (2021)
ručně prošli chyby českého modelu a 44 % z nich nebyly chyby: buď byly správně obě
varianty (19 %), nebo model opravil chybu v datech (25 %). Tady se tyto dva případy
poznávají automaticky a konzervativně:

  dublet             obě podoby jsou spisovné podle Pravidel (milion/milión, sezona/sezóna…);
                     seznam je ruční a krátký
  chyba v referenci  slovo je v originále napsané úplně bez diakritiky, česká kontrola
                     pravopisu (macOS) ho odmítne a tvar od modelu uzná
                     („pujcky“ → „půjčky“, „neco“ → „něco“, „nechape“ → „nechápe“)

Ruční kontroly vzorků ukázaly, proč jsou pravidla tak úzká:
  * četnost slova v korpusu chyby nerozliší (vzácný správný tvar „kombinuji“ má v korpusu
    stejně výskytů jako překlep „pujcka“);
  * kontrola pravopisu nezná vlastní jména, zkratky („Úř. věst.“) a řadu správných tvarů
    (budicí, hodnoticím, kůlovou), proto se uznávají jen slova psaná malým písmenem (nebo
    na začátku věty) a jen ta, která v originále nemají žádnou diakritiku.
Pravidla jsou tedy konzervativní: část skutečných chyb v referenci („věčer“, „mela“)
zůstane počítána jako chyba modelu. Výsledky kontroly pravopisu se ukládají do
data/eval/spell_cs.json.gz, takže vyhodnocení jde zopakovat i bez macOS.
"""
from __future__ import annotations

import gzip
import json
import subprocess
from pathlib import Path

from src.data.strip import strip_diacritics

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "eval" / "spell_cs.json.gz"
SWIFT = ROOT / "tools" / "spellcheck_cs.swift"

# Dublety, které Pravidla českého pravopisu uvádějí jako rovnocenné (dlouhá × krátká samohláska).
DOUBLETS = [("milión", "milion"), ("sezón", "sezon"), ("balón", "balon"), ("pavilón", "pavilon"),
            ("vagón", "vagon"), ("salón", "salon"), ("citrón", "citron"), ("kupón", "kupon"),
            ("bonbón", "bonbon")]

_spell: dict[str, bool] | None = None


def spell() -> dict[str, bool]:
    global _spell
    if _spell is None:
        _spell = json.load(gzip.open(CACHE, "rt", encoding="utf-8")) if CACHE.exists() else {}
    return _spell


def prepare(words) -> None:
    """Zkontroluje pravopis slov, která ještě nejsou v cache (jedno volání Swiftu)."""
    s = spell()
    todo = sorted({w for w in words if w not in s})
    if not todo:
        return
    out = subprocess.run(["swift", str(SWIFT)], input="\n".join(todo) + "\n", capture_output=True,
                         text=True, check=True).stdout.split()
    assert len(out) == len(todo), "kontrola pravopisu vrátila jiný počet řádků"
    s.update({w: o == "1" for w, o in zip(todo, out)})
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(CACHE, "wt", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, sort_keys=True)


def canon(w: str) -> str:
    w = w.lower()
    for long, short in DOUBLETS:
        w = w.replace(long, short)
    return w


def excuse(ref: str, hyp: str, sentence: str = "", start: int = 0, end: int = 0) -> str | None:
    """Vrátí důvod, proč rozdíl ref ≠ hyp není skutečná chyba, jinak None (volat po prepare).

    Kontrola pravopisu nezná vlastní jména a zkratky, proto se „chyba v referenci“ uznává jen
    u slov psaných malým písmenem (nebo velkým na začátku věty), za kterými není tečka zkratky.
    """
    if canon(ref) == canon(hyp):
        return "dublet"
    if sentence:
        before = sentence[:start].rstrip()
        initial = not before or before[-1] in ".!?…:\"„“-–"
        if ref[0].isupper() and not initial:
            return None
        if sentence[end:end + 1] == "." and len(ref) <= 4:
            return None
    if strip_diacritics(ref) != ref:  # jen originál psaný úplně bez diakritiky
        return None
    s = spell()
    if s.get(ref) is False and s.get(hyp) is True:
        return "chyba v referenci"
    return None
