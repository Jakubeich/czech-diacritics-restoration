"""Smíchá Wikipedii s titulky do data/mixed/ pro dotrénování sítí.

    python -m src.data.mix --wiki 300000 --subs 300000
    # 2. kolo (delší dotrénování na datech, která 1. kolo nevidělo):
    python -m src.data.mix --wiki 300000 --wiki-offset 600000 --subs 600000 --subs-offset 300000 --out data/mixed2
    # 3. kolo (fáze B): + zprávy, web, parlament, právo, přednášky (src/data/domains.py --train)
    python -m src.data.mix --wiki 180799 --wiki-offset 900000 --subs 300000 --subs-offset 900000 --val 3000 \
        --domains zpravodajstvi=200000,web=200000,parlament=150000,pravo=150000,prednasky=120000 --out data/mixed3

Z Wikipedie bereme věty, které původní trénink neviděl (od řádku --wiki-offset;
modely se učily na prvních 300 tis.), aby dotrénování zároveň přineslo nová
data i z původní domény a sítě „nezapomněly“ spisovný text. Validační sada je
napůl z obou zdrojů, takže výběr nejlepší epochy zohledňuje oba styly.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from src.data.dataset import read_sentences

ROOT = Path(__file__).resolve().parents[2]
WIKI = ROOT / "data" / "processed"
SUBS = ROOT / "data" / "subtitles"
OUT = ROOT / "data" / "mixed"
DOMAINS = ROOT / "data" / "domains"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wiki", type=int, default=300_000)
    ap.add_argument("--wiki-offset", type=int, default=300_000)
    ap.add_argument("--subs", type=int, default=300_000)
    ap.add_argument("--subs-offset", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--val", type=int, default=5_000, help="vět z každého zdroje do validace")
    ap.add_argument("--domains", default="", help="zdroj=počet,… z data/domains/train (validace: data/domains/val)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    wiki = read_sentences(WIKI / "train.txt", args.wiki_offset + args.wiki)[args.wiki_offset :]
    subs = read_sentences(SUBS / "train.txt", args.subs_offset + args.subs)[args.subs_offset :]
    train = wiki + subs
    val = read_sentences(WIKI / "val.txt", args.val) + read_sentences(SUBS / "val.txt", args.val)
    extra = {}
    for item in filter(None, args.domains.split(",")):
        name, n = item.split("=")
        part = read_sentences(DOMAINS / "train" / f"{name}.txt", int(n))
        extra[name] = len(part)
        train += part
        val += read_sentences(DOMAINS / "val" / f"{name}.txt")
    rng.shuffle(train)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (out / "val.txt").write_text("\n".join(val) + "\n", encoding="utf-8")
    stats = {"train": {"wiki": len(wiki), "subtitles": len(subs), **extra, "total": len(train)}, "val": len(val), **vars(args)}
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
