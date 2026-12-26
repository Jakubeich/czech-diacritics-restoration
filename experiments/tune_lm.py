"""Ladění váhy jazykového modelu λ na validačních sadách všech druhů textu.

    python -m experiments.tune_lm --model bilstm_mix3 --lams 0.6,0.8,1.0
    DIACRITICS_LM=checkpoints/jiny_lm.npz python -m experiments.tune_lm ...   # jiný jazykový model

Výsledky (klíč „síť|jazykový model|λ“) se přidávají do experiments/results/tune_lm.json;
„bigram_lm_round2.npz“ v nich je jazykový model 2. kola (Wikipedie + titulky), který je v historii gitu.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from src.data.dataset import read_sentences
from src.data.strip import strip_diacritics
from src.evaluate import word_accuracy
from src.predict import load_model

ROOT = Path(__file__).resolve().parents[1]
VAL = {"wiki": ROOT / "data/processed/val.txt", "titulky": ROOT / "data/subtitles/val.txt",
       **{k: ROOT / f"data/domains/val/{k}.txt"
          for k in ["zpravodajstvi", "web", "parlament", "pravo", "prednasky"]}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lams", default="0.4,0.6,0.8")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default=str(ROOT / "experiments/results/tune_lm.json"))
    args = ap.parse_args()
    data = {k: read_sentences(p, args.n) for k, p in VAL.items()}
    model = load_model(args.model, lexicon=True, lm=True)
    lm_file = os.environ.get("DIACRITICS_LM", "checkpoints/bigram_lm.npz")
    out = Path(args.out)
    res = json.loads(out.read_text()) if out.exists() else {}
    for lam in map(float, args.lams.split(",")):
        model.lm_weight = lam
        row, t = {}, time.time()
        for k, refs in data.items():
            hyps = model.restore_batch([strip_diacritics(s) for s in refs])
            row[k] = word_accuracy(refs, hyps)
        avg_w = sum(r["word_acc"] for r in row.values()) / len(row)
        avg_s = sum(r["sentence_acc"] for r in row.values()) / len(row)
        res[f"{args.model}|{lm_file}|{lam}"] = {"avg_word": avg_w, "avg_sentence": avg_s, **row}
        print(f"{args.model} {lm_file} λ={lam}: průměr slova {100*avg_w:.2f} %, věty {100*avg_s:.1f} %  "
              + "  ".join(f"{k} {100*r['word_acc']:.2f}/{100*r['sentence_acc']:.1f}" for k, r in row.items())
              + f"  ({time.time()-t:.0f} s)", flush=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
