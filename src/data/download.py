"""Stažení a vyčištění české Wikipedie, rozdělení na věty a na train/val/test.

Zdroj: dataset `wikimedia/wikipedia`, konfigurace `20231101.cs` na Hugging Face
(Parquet, licence CC BY-SA). Stahuje se jen zvolený počet souborů (shardů).

    python -m src.data.download --shards 1 --max-sentences 1200000

Výstup:
    data/raw/*.parquet                 stažené soubory (necommitovat)
    data/processed/{train,val,test}.txt  jedna správná věta na řádek
    data/processed/stats.json            statistiky datové sady

Rozdělení 90/5/5 probíhá podle článků (hash ID článku), aby se věty
ze stejného článku nedostaly zároveň do trénovací a testovací sady.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

import requests
from tqdm import tqdm

from src.data.strip import CZECH_DIACRITIC_CHARS, DIACRITIZABLE

HF_URL = ("https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/"
          "20231101.cs/train-{i:05d}-of-00004.parquet")
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

# Povolené znaky: ASCII, česká písmena s diakritikou a běžná typografie.
# Věty s jinými znaky (ö, ł, azbuka, ...) vyřadíme, aby úloha zůstala čistě česká.
ALLOWED = set(chr(c) for c in range(32, 127)) | CZECH_DIACRITIC_CHARS | set("„“”‚‘’–—…°§€×«»")

# Zkratky, za kterými tečka neukončuje větu.
ABBREV = {
    "tzv", "např", "atd", "apod", "resp", "tj", "tzn", "př", "n", "l", "r", "st",
    "sv", "č", "s", "mj", "aj", "vč", "popř", "cca", "min", "max", "km", "ing",
    "mudr", "judr", "phdr", "rndr", "doc", "prof", "mgr", "bc", "kpt", "gen",
    "plk", "por", "mjr", "pplk", "arch", "ul", "nám", "tel", "odd", "kap", "obr",
    "tab", "zejm", "přib", "pozn", "angl", "lat", "něm", "fr", "it", "řec", "hl",
    "m", "kč", "mil", "mld", "tis", "stol", "jr", "sr", "dr", "co", "inc", "ltd",
}

SPLIT_RE = re.compile(r"(?<=[.!?…])\s+(?=[\"„(]?[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ0-9])")
LAST_WORD_RE = re.compile(r"(\w+)\.$")


def download(shards: list[int]) -> list[Path]:
    RAW.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in shards:
        path = RAW / f"cswiki-{i:05d}.parquet"
        if not path.exists():
            url = HF_URL.format(i=i)
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                tmp = path.with_suffix(".part")
                with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True,
                                                desc=path.name) as bar:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
                tmp.rename(path)
        paths.append(path)
    return paths


def split_sentences(paragraph: str) -> list[str]:
    parts = SPLIT_RE.split(paragraph)
    out: list[str] = []
    buf = ""
    for p in parts:
        buf = f"{buf} {p}" if buf else p
        m = LAST_WORD_RE.search(buf)
        # tečka za zkratkou nebo za jedním písmenem/číslicí (iniciály, řadové číslovky)
        if m and (m.group(1).lower() in ABBREV or len(m.group(1)) == 1 or m.group(1).isdigit()):
            continue
        out.append(buf)
        buf = ""
    if buf:
        out.append(buf)
    return out


def clean_sentence(s: str) -> str | None:
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not (20 <= len(s) <= 300):
        return None
    if not s[-1] in ".!?" or s[0].islower():
        return None
    if any(c not in ALLOWED for c in s):
        return None
    if any(t in s for t in ("|", "=", "{", "}", "[", "]", "http", "www.", "<", ">", "\\")):
        return None
    words = s.split()
    if len(words) < 4:
        return None
    letters = sum(c.isalpha() for c in s)
    if letters / len(s) < 0.6:
        return None
    # věta musí obsahovat aspoň jedno písmeno, které může mít diakritiku
    if not any(c.lower() in DIACRITIZABLE for c in s):
        return None
    return s


def article_split(article_id: str, val: float, test: float) -> str:
    h = int(hashlib.md5(article_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < test:
        return "test"
    if h < test + val:
        return "val"
    return "train"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", type=int, nargs="+", default=[1], help="čísla shardů 0–3")
    ap.add_argument("--max-sentences", type=int, default=1_200_000, help="celkový počet vět")
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--test", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import pyarrow.parquet as pq

    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    seen: set[int] = set()
    n_articles = n_raw = 0
    for path in download(args.shards):
        pf = pq.ParquetFile(path)
        for batch in tqdm(pf.iter_batches(columns=["id", "text"], batch_size=2000),
                          total=pf.metadata.num_row_groups, desc=f"čištění {path.name}"):
            for art_id, text in zip(batch.column("id").to_pylist(), batch.column("text").to_pylist()):
                n_articles += 1
                which = article_split(art_id, args.val, args.test)
                for para in text.split("\n"):
                    para = para.strip()
                    if len(para) < 20:
                        continue
                    for sent in split_sentences(para):
                        n_raw += 1
                        s = clean_sentence(sent)
                        if s is None:
                            continue
                        h = hash(s)
                        if h in seen:
                            continue
                        seen.add(h)
                        splits[which].append(s)

    rng = random.Random(args.seed)
    total = sum(len(v) for v in splits.values())
    scale = min(1.0, args.max_sentences / total)
    OUT.mkdir(parents=True, exist_ok=True)
    stats: dict = {"source": "wikimedia/wikipedia 20231101.cs", "shards": args.shards,
                   "articles": n_articles, "raw_sentences": n_raw, "clean_sentences": total,
                   "splits": {}}
    for name, sents in splits.items():
        rng.shuffle(sents)
        sents = sents[: int(len(sents) * scale)]
        (OUT / f"{name}.txt").write_text("\n".join(sents) + "\n", encoding="utf-8")
        chars = Counter()
        n_chars = n_words = 0
        for s in sents:
            n_chars += len(s)
            n_words += len(s.split())
            chars.update(c for c in s if c in CZECH_DIACRITIC_CHARS or c.lower() in DIACRITIZABLE)
        diac = sum(v for k, v in chars.items() if k in CZECH_DIACRITIC_CHARS)
        stats["splits"][name] = {
            "sentences": len(sents), "chars": n_chars, "words": n_words,
            "avg_chars": round(n_chars / max(1, len(sents)), 1),
            "avg_words": round(n_words / max(1, len(sents)), 2),
            "diacritizable_chars": sum(chars.values()),
            "chars_with_diacritics": diac,
            "share_with_diacritics": round(diac / max(1, sum(chars.values())), 4),
        }
        print(f"{name}: {len(sents):,} vět")
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
