"""Testovací sady z dalších druhů textu (mimo Wikipedii a titulky).

Stáhne vzorky z volně dostupných českých korpusů, rozdělí je na věty, vyčistí
stejnými pravidly jako Wikipedii, vyhodí věty, které jsou v trénovacích datech,
a z každého zdroje vybere náhodně --n vět do data/domains/<zdroj>.txt.

    python -m src.data.domains --n 10000          # testovací sady
    python -m src.data.domains --train            # trénovací a validační data (fáze B)

Zdroje:
  zpravodajstvi  WMT News Crawl 2024 (čeština)       data.statmt.org/news-crawl
  web            FineWeb-2, ces_Latn (náhodné dokumenty) huggingface.co/datasets/HuggingFaceFW/fineweb-2
  parlament      Europarl v8 (OPUS)                   opus.nlpl.eu
  pravo          JRC-Acquis v3.0 (OPUS)               opus.nlpl.eu
  prednasky      TED2020 v1 (OPUS)                    opus.nlpl.eu
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import time
import unicodedata
import zlib
from pathlib import Path

import requests

from src.data.download import clean_sentence, split_sentences
from src.data.strip import CZECH_DIACRITIC_CHARS
from src.data.subtitles import diac_share, looks_slovak

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "domains"
RAW = OUT / "raw"

NEWS_URL = "https://data.statmt.org/news-crawl/cs/news.2024.cs.shuffled.deduped.gz"
OPUS = {
    "parlament": "https://object.pouta.csc.fi/OPUS-Europarl/v8/mono/cs.txt.gz",
    "pravo": "https://object.pouta.csc.fi/OPUS-JRC-Acquis/v3.0/mono/cs.txt.gz",
    "prednasky": "https://object.pouta.csc.fi/OPUS-TED2020/v1/mono/cs.txt.gz",
}
FINEWEB_ROWS = ("https://datasets-server.huggingface.co/rows?dataset=HuggingFaceFW/fineweb-2"
                "&config=ces_Latn&split=train&offset={offset}&length=100")
FINEWEB_TOTAL = 66_067_904
UA = {"User-Agent": "diacritics-nn-research/1.0"}


# ---------------------------------------------------------------- stažení
def fetch_file(url: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(".part")
        with requests.get(url, stream=True, timeout=60, headers=UA) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        tmp.rename(path)
    return path


def fetch_news(path: Path, max_lines: int) -> Path:
    """News Crawl je zamíchaný po větách: začátek souboru je náhodný vzorek."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    buf, lines = b"", []
    with requests.get(NEWS_URL, stream=True, timeout=60, headers=UA) as r:
        r.raise_for_status()
        for chunk in r.iter_content(1 << 20):
            buf += dec.decompress(chunk)
            *done, buf = buf.split(b"\n")
            lines += done
            if len(lines) >= max_lines:
                break
    path.write_text("\n".join(l.decode("utf-8", "replace") for l in lines[:max_lines]) + "\n",
                    encoding="utf-8")
    return path


def fetch_fineweb(path: Path, pages: int, seed: int) -> Path:
    """Náhodné dokumenty přes datasets-server API (100 dokumentů na dotaz).

    Stahuje pomalu a průběžně ukládá; když server dotazy opakovaně odmítá (429),
    skončí s tím, co už má (aspoň polovina stránek).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    rng = random.Random(seed)
    offsets = [rng.randrange(FINEWEB_TOTAL - 100) for _ in range(pages)]
    part = path.with_suffix(".part")
    done = sum(1 for _ in open(part, encoding="utf-8")) // 100 if part.exists() else 0
    with open(part, "a", encoding="utf-8") as out:
        for i in range(done, pages):
            url = FINEWEB_ROWS.format(offset=offsets[i])
            r = None
            for wait in (0, 30, 60, 120, 240, 300):
                time.sleep(wait)
                r = requests.get(url, timeout=60, headers=UA)
                if r.status_code == 200:
                    break
            if r.status_code != 200:
                if i < pages // 2:
                    r.raise_for_status()
                print(f"\n  server odmítá dotazy, končím po {i} stránkách")
                break
            rows = r.json()["rows"]
            rows += [{"row": {"text": "", "url": ""}}] * (100 - len(rows))  # pro počítání stránek
            for x in rows:
                out.write(json.dumps({"text": x["row"]["text"], "url": x["row"]["url"]}, ensure_ascii=False) + "\n")
            out.flush()
            time.sleep(1.5)
            print(f"  fineweb {i + 1}/{pages}", flush=True)
    with open(part, encoding="utf-8") as f, gzip.open(path, "wt", encoding="utf-8") as g:
        for line in f:
            if json.loads(line)["text"]:
                g.write(line)
    part.unlink()
    return path


# ---------------------------------------------------------------- čištění
def ok_sentence(s: str) -> str | None:
    s = clean_sentence(s)
    if s is None:
        return None
    words = s.split()
    # dlouhá věta úplně bez diakritiky je skoro jistě napsaná bez ní
    if len(words) >= 8 and not any(c in CZECH_DIACRITIC_CHARS for c in s):
        return None
    if looks_slovak([s]) and len(words) >= 5:
        return None
    return s


def sentences_from_lines(path: Path) -> list[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    out = []
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = unicodedata.normalize("NFC", line.strip())
            for x in split_sentences(line):
                if (c := ok_sentence(x)):
                    out.append(c)
    return out


def sentences_from_fineweb(path: Path, per_doc: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            text = unicodedata.normalize("NFC", json.loads(line)["text"])
            paras = [p.strip() for p in text.split("\n") if p.strip()]
            if diac_share(paras) < 0.04 or looks_slovak(paras):
                continue
            sents = [c for p in paras for x in split_sentences(p) if (c := ok_sentence(x))]
            out += rng.sample(sents, min(per_doc, len(sents)))
    return out


def training_hashes() -> set[int]:
    seen = set()
    for p in ["data/processed/train.txt", "data/processed/val.txt",
              "data/subtitles/train.txt", "data/subtitles/val.txt"]:
        with open(ROOT / p, encoding="utf-8") as f:
            for line in f:
                seen.add(hash(line.strip()))
    return seen


DIGITS_RE = re.compile(r"\d+")


def skeleton(s: str) -> str:
    """Věta bez čísel a velikosti písmen: šablonové věty (hlavně v právu) se liší jen čísly."""
    return DIGITS_RE.sub("0", s.lower())


def build_train(args) -> None:
    """Z ostatních vět stejných zdrojů udělá data/domains/train/<zdroj>.txt a val/<zdroj>.txt.

    Vyřadí věty, které jsou (i po záměně čísel) v testovacích sadách, a u webu celé dokumenty,
    ze kterých test pochází. Pro web se stáhne další, větší vzorek dokumentů.
    """
    raw = {
        "zpravodajstvi": RAW / "zpravodajstvi" / "news.2024.head.txt",
        "web": fetch_fineweb(RAW / "web" / "fineweb2-ces-train.jsonl.gz", args.fineweb_train_pages,
                             args.seed + 1),
        **{k: RAW / k / "cs.txt.gz" for k in OPUS},
    }
    test_urls = {json.loads(l)["url"] for l in gzip.open(RAW / "web" / "fineweb2-ces-sample.jsonl.gz", "rt")}
    held = set()
    for name in raw:
        held |= {skeleton(s) for s in (OUT / f"{name}.txt").read_text(encoding="utf-8").splitlines()}
    held |= {skeleton(s) for s in (ROOT / "data/processed/test.txt").read_text(encoding="utf-8").splitlines()}
    for d in ("train", "val"):
        (OUT / d).mkdir(exist_ok=True)
    stats = {}
    for name, path in raw.items():
        if name == "web":
            tmp = path.with_name("fineweb2-ces-train.filtered.jsonl.gz")
            with gzip.open(path, "rt", encoding="utf-8") as f, gzip.open(tmp, "wt", encoding="utf-8") as g:
                for line in f:
                    if json.loads(line)["url"] not in test_urls:
                        g.write(line)
            sents = sentences_from_fineweb(tmp, 30, args.seed)
        else:
            sents = sentences_from_lines(path)
        uniq = list(dict.fromkeys(sents))
        rest = [s for s in uniq if skeleton(s) not in held]
        random.Random(args.seed).shuffle(rest)
        val, train = rest[:args.val], rest[args.val:]
        (OUT / "val" / f"{name}.txt").write_text("\n".join(val) + "\n", encoding="utf-8")
        (OUT / "train" / f"{name}.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
        stats[name] = {"unique": len(uniq), "removed_overlap_with_test": len(uniq) - len(rest),
                       "val": len(val), "train": len(train)}
        print(name, stats[name], flush=True)
    (OUT / "train_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true", help="připravit trénovací/validační data")
    ap.add_argument("--fineweb-train-pages", type=int, default=300)
    ap.add_argument("--val", type=int, default=2000, help="validačních vět na zdroj")
    ap.add_argument("--n", type=int, default=10000, help="vět na zdroj")
    ap.add_argument("--news-lines", type=int, default=400_000)
    ap.add_argument("--fineweb-pages", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    if args.train:
        build_train(args)
        return

    print("stahuji…")
    raw = {
        "zpravodajstvi": fetch_news(RAW / "zpravodajstvi" / "news.2024.head.txt", args.news_lines),
        "web": fetch_fineweb(RAW / "web" / "fineweb2-ces-sample.jsonl.gz", args.fineweb_pages, args.seed),
        **{k: fetch_file(u, RAW / k / "cs.txt.gz") for k, u in OPUS.items()},
    }
    print("načítám trénovací data kvůli překryvu…")
    seen = training_hashes()

    stats = {}
    for name, path in raw.items():
        sents = (sentences_from_fineweb(path, 5, args.seed) if name == "web"
                 else sentences_from_lines(path))
        cleaned = len(sents)
        uniq = list(dict.fromkeys(sents))
        fresh = [s for s in uniq if hash(s) not in seen]
        pick = random.Random(args.seed).sample(fresh, min(args.n, len(fresh)))
        (OUT / f"{name}.txt").write_text("\n".join(pick) + "\n", encoding="utf-8")
        stats[name] = {"raw_file": str(path.relative_to(ROOT)), "raw_mb": round(path.stat().st_size / 1e6, 1),
                       "clean_sentences": cleaned, "unique": len(uniq),
                       "in_training_data": len(uniq) - len(fresh), "test_sentences": len(pick),
                       "avg_words": round(sum(len(s.split()) for s in pick) / max(1, len(pick)), 1)}
        print(name, stats[name], flush=True)
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
