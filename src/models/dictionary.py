"""Model 0: slovník – pro každé slovo bez diakritiky nejčastější varianta z trénovacích dat.

Bez neuronové sítě, bez kontextu. Selhává u dvojic typu „byt/být“, „ze/že“,
protože vždy zvolí jen jednu (nejčastější) variantu. Neznámá slova nechá beze změny.

    python -m src.models.dictionary            # postaví slovník z data/processed/train.txt
"""
from __future__ import annotations

import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.data.strip import strip_diacritics

WORD_RE = re.compile(r"[^\W\d_]+")
ROOT = Path(__file__).resolve().parents[2]


class DictionaryModel:
    name = "dictionary"

    def __init__(self, table: dict[str, str] | None = None, counts: dict | None = None):
        self.table = table or {}
        self.counts = counts or {}  # stripped -> {varianta: počet} (pro rozbor chyb)

    @classmethod
    def fit(cls, sentences) -> "DictionaryModel":
        counts: dict[str, Counter] = defaultdict(Counter)
        for s in sentences:
            for w in WORD_RE.findall(s.lower()):
                counts[strip_diacritics(w)][w] += 1
        table = {k: c.most_common(1)[0][0] for k, c in counts.items()}
        return cls(table, {k: dict(c) for k, c in counts.items()})

    def _restore_word(self, m: re.Match) -> str:
        w = m.group(0)
        best = self.table.get(w.lower())
        if best is None or len(best) != len(w):
            return w
        return "".join(b.upper() if o.isupper() else b for o, b in zip(w, best))

    def restore(self, text: str) -> str:
        return WORD_RE.sub(self._restore_word, strip_diacritics(text))

    def restore_batch(self, texts: list[str]) -> list[str]:
        return [self.restore(t) for t in texts]

    def num_parameters(self) -> int:
        """Pro srovnání s NN: počet uložených položek slovníku."""
        return len(self.table)

    def save(self, path: str | Path) -> None:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump({"table": self.table, "counts": self.counts}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "DictionaryModel":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["table"], d.get("counts"))


if __name__ == "__main__":
    import argparse

    from src.data.dataset import read_sentences

    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "data/processed/train.txt"))
    ap.add_argument("--out", default=str(ROOT / "checkpoints/dictionary.json.gz"))
    args = ap.parse_args()
    model = DictionaryModel.fit(read_sentences(args.train))
    model.save(args.out)
    print(f"slovník: {len(model.table):,} tvarů → {args.out}")
