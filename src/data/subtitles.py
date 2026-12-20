"""Hovorová čeština z filmových titulků (OpenSubtitles 2018, korpus OPUS).

Wikipedie skoro neobsahuje 1. a 2. osobu, rozkazovací způsob ani hovorové tvary
(„napiš“, „můžem“, „dneska“, „promiň“), takže se je z ní sítě nenaučí. Titulky
jsou dialogy, proto je přidáváme do trénovacích dat (viz src/data/mix.py).

    # stáhne jen začátek souboru (~150 MB z 1,3 GB), pak čištění:
    curl -L --range 0-157286399 -o data/raw/opensubtitles-cs-head.txt.gz \\
        https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/mono/cs.txt.gz
    python -m src.data.subtitles

Soubor je jedna replika na řádek, titulky jednotlivých filmů jdou za sebou, ale
hranice filmů v něm nejsou. Proto pracujeme po blocích 400 po sobě jdoucích řádků
(přibližně úsek jednoho filmu):
  * blok zahodíme, pokud má málo diakritiky (titulky psané bez háčků a čárek
    by síť učily diakritiku vynechávat) nebo vypadá slovensky,
  * bloky se dělí na train/val/test (90/5/5) podle hashe, takže věty jednoho
    úseku filmu nejsou zároveň v trénovacích a testovacích datech,
  * 1–3 po sobě jdoucí repliky spojíme do jednoho vzorku, aby síť viděla víc
    kontextu (podobně jako v krátké zprávě).

Licence a citace: P. Lison, J. Tiedemann (2016): OpenSubtitles2016, LREC; data
z www.opensubtitles.org přes OPUS, jen pro výzkum a výuku.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
from pathlib import Path

from src.data.download import ALLOWED
from src.data.strip import CZECH_DIACRITIC_CHARS

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "opensubtitles-cs-head.txt.gz"
OUT = ROOT / "data" / "subtitles"

BLOCK = 400
MIN_DIAC_SHARE = 0.07     # Wikipedie: ~12 % písmen má diakritiku
TAG_RE = re.compile(r"<[^>]*>|\{[^}]*\}")
LEAD_RE = re.compile(r"^[\s\-–—'\"#*♪]+")
SPACE_RE = re.compile(r"\s+")
SK_RE = re.compile(r"\b(som|nie|sa|ako|čo|ste|sme|ktorý|môžem|teraz)\b", re.I)
CZ_RE = re.compile(r"\b(jsem|není|se|jako|co|jste|jsme|který|můžu|teď)\b", re.I)


def read_lines(path: Path):
    """Čte gzip po řádcích; soubor je useknutý, takže konec gzipu chybí."""
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        try:
            for line in f:
                yield line.rstrip("\n")
        except (EOFError, gzip.BadGzipFile):
            return


def clean_line(s: str) -> str | None:
    s = TAG_RE.sub("", s)
    s = LEAD_RE.sub("", s)
    s = SPACE_RE.sub(" ", s).strip()
    if len(s) < 8 or len(s) > 250 or len(s.split()) < 2:
        return None
    if any(c not in ALLOWED for c in s) or not any(c.islower() for c in s):
        return None
    return s


def diac_share(lines: list[str]) -> float:
    letters = diac = 0
    for s in lines:
        for c in s:
            if c.isalpha():
                letters += 1
                diac += c in CZECH_DIACRITIC_CHARS
    return diac / max(1, letters)


def looks_slovak(lines: list[str]) -> bool:
    text = " ".join(lines)
    return len(SK_RE.findall(text)) > 0.3 * max(1, len(CZ_RE.findall(text)))


def split_of(block_id: int) -> str:
    h = int(hashlib.md5(str(block_id).encode()).hexdigest(), 16) % 100
    return "test" if h < 5 else "val" if h < 10 else "train"


def join_lines(lines: list[str], rng: random.Random) -> list[str]:
    out, i = [], 0
    while i < len(lines):
        k = rng.choice((1, 2, 2, 3))
        sample = " ".join(lines[i : i + k])
        while len(sample) > 200 and k > 1:
            k -= 1
            sample = " ".join(lines[i : i + k])
        out.append(sample)
        i += k
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    seen: set[str] = set()
    stats = {"raw_lines": 0, "blocks": 0, "blocks_low_diacritics": 0, "blocks_slovak": 0, "clean_lines": 0}
    block: list[str] = []

    def flush(block_id: int) -> None:
        lines = [c for c in (clean_line(s) for s in block) if c]
        if not lines:
            return
        stats["blocks"] += 1
        if diac_share(lines) < MIN_DIAC_SHARE:
            stats["blocks_low_diacritics"] += 1
            return
        if looks_slovak(lines):
            stats["blocks_slovak"] += 1
            return
        stats["clean_lines"] += len(lines)
        for sample in join_lines(lines, rng):
            if sample not in seen:
                seen.add(sample)
                splits[split_of(block_id)].append(sample)

    for n, line in enumerate(read_lines(Path(args.raw))):
        stats["raw_lines"] += 1
        block.append(line)
        if len(block) == BLOCK:
            flush(n // BLOCK)
            block = []
    # poslední (useknutý) blok zahodíme

    OUT.mkdir(parents=True, exist_ok=True)
    for name, lines in splits.items():
        rng.shuffle(lines)
        (OUT / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        stats[name] = {"samples": len(lines), "avg_chars": round(sum(map(len, lines)) / max(1, len(lines)), 1)}
    stats["source"] = "OPUS OpenSubtitles v2018 mono/cs.txt.gz (začátek souboru)"
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
