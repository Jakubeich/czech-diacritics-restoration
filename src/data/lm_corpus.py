"""Další text z Wikipedie pro slovní jazykový model (src/lm.py).

Sítě se učily jen z shardu 1; jazykový model je levný, takže mu dáme i ostatní tři
shardy české Wikipedie (≈ 600 MB). Aby výsledky na testu zůstaly férové:
  * bereme jen články, které article_split() přiřadí do trénovací části,
  * vyřadíme každou větu, která se doslova vyskytuje ve validační nebo testovací sadě.

    python -m src.data.lm_corpus --shards 0 2 3     # → data/lm/wiki_extra.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from src.data.download import article_split, clean_sentence, download, split_sentences

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "lm"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", type=int, nargs="+", default=[0, 2, 3])
    args = ap.parse_args()

    import pyarrow.parquet as pq

    held_out: set[str] = set()
    for name in ("val", "test"):
        with open(ROOT / "data/processed" / f"{name}.txt", encoding="utf-8") as f:
            held_out.update(line.rstrip("\n") for line in f)

    OUT.mkdir(parents=True, exist_ok=True)
    seen: set[int] = set()
    stats = {"shards": args.shards, "articles": 0, "articles_train": 0, "sentences": 0, "dropped_held_out": 0}
    with open(OUT / "wiki_extra.txt", "w", encoding="utf-8") as out:
        for path in download(args.shards):
            pf = pq.ParquetFile(path)
            for batch in tqdm(pf.iter_batches(columns=["id", "text"], batch_size=2000),
                              total=pf.metadata.num_row_groups, desc=f"čištění {path.name}"):
                for art_id, text in zip(batch.column("id").to_pylist(), batch.column("text").to_pylist()):
                    stats["articles"] += 1
                    if article_split(art_id, 0.05, 0.05) != "train":
                        continue
                    stats["articles_train"] += 1
                    for para in text.split("\n"):
                        para = para.strip()
                        if len(para) < 20:
                            continue
                        for sent in split_sentences(para):
                            s = clean_sentence(sent)
                            if s is None or hash(s) in seen:
                                continue
                            seen.add(hash(s))
                            if s in held_out:
                                stats["dropped_held_out"] += 1
                                continue
                            out.write(s + "\n")
                            stats["sentences"] += 1
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
