"""Ladění rozhodčího RobeCzech (src/judge.py) na validačních sadách všech druhů textu.

    python -m experiments.tune_judge --score               # skóre sítě a RobeCzechu → mezipaměť
    python -m experiments.tune_judge                       # mřížka margin × μ z mezipaměti
    python -m experiments.tune_judge --compare             # co rozhodčí na testu opravil a zkazil

Skóre RobeCzechu na nastavení nezávisí, takže se počítají jen jednou (s největším marginem)
a mřížka je pak otázkou sekund. Výsledek: experiments/results/tune_judge.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

from experiments.tune_lm import VAL
from src.data.dataset import read_sentences
from src.data.strip import strip_diacritics
from src.evaluate import word_accuracy
from src.judge import Judge
from src.predict import load_model, split_chunks

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "experiments/results/hyps/judge_val"
WIDE = 12.0


def score(model_name: str, n: int, names: list[str]) -> None:
    model = load_model(model_name, lexicon=True, lm=True, lm_weight=0.8)
    judge = Judge(model.device, margin=WIDE)
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in names:
        t = time.time()
        refs = read_sentences(VAL[name], n)
        parts = [(i, c) for i, s in enumerate(refs) for c in split_chunks(strip_diacritics(s), model.max_len)]
        items = model.decode([c for _, c in parts])
        t1 = time.time()
        queries = judge.find(items, model.lm, model.lm_weight)
        judge.score(items, queries)
        with open(CACHE / f"{model_name}-{name}.pkl", "wb") as f:
            pickle.dump((refs, [i for i, _ in parts], items, queries), f)
        words = sum(len(it.spans) for it in items)
        print(f"{name}: vět {len(refs)}, slov {words}, nejistých {len(queries)} ({100*len(queries)/words:.1f} %), "
              f"síť {t1-t:.0f} s, RobeCzech {time.time()-t1:.0f} s", flush=True)


def apply(items, queries, margin: float, weight: float) -> list[str]:
    old = [(q, items[q.item].choice[q.pos]) for q in queries]
    for q in queries:
        ok = [v for v in range(len(q.ks)) if v == 0 or q.base[v] > -margin]
        items[q.item].choice[q.pos] = q.ks[max(ok, key=lambda v: q.base[v] + weight * q.bert[v])]
    out = [it.text() for it in items]
    for q, k in old:
        items[q.item].choice[q.pos] = k
    return out


def compare(base: str = "bilstm", new: str = "bilstm_mix3+robeczech") -> None:
    """Co rozhodčí na testu opravil a co zkazil (z uložených výstupů stress_test.py)."""
    from collections import Counter
    from experiments.stress_test import SETS, sample
    from src.evaluate import word_spans
    hyps, res = ROOT / "experiments/results/hyps/round3", {}
    fixed_all, broken_all = Counter(), Counter()
    for name in VAL:
        if not (hyps / new / f"{name}.txt").exists():
            continue
        refs = sample(SETS[name], 20000, 2026)
        A, B = ((hyps / m / f"{name}.txt").read_text(encoding="utf-8").split("\n") for m in (base, new))
        fixed, broken, other = Counter(), Counter(), 0
        for x, a, b in zip(refs, A, B):
            assert len(x) == len(a) == len(b)
            for i, j in word_spans(x):
                if a[i:j] != b[i:j]:
                    if b[i:j] == x[i:j]:
                        fixed[f"{a[i:j].lower()} → {b[i:j].lower()}"] += 1
                    elif a[i:j] == x[i:j]:
                        broken[f"{a[i:j].lower()} → {b[i:j].lower()}"] += 1
                    else:
                        other += 1
        res[name] = {"fixed": sum(fixed.values()), "broken": sum(broken.values()), "both_wrong": other}
        fixed_all += fixed
        broken_all += broken
        print(name, res[name])
    res["top_fixed"], res["top_broken"] = fixed_all.most_common(25), broken_all.most_common(25)
    print("opravil:", res["top_fixed"], "\nzkazil:", res["top_broken"])
    (ROOT / "experiments/results/robeczech_compare.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bilstm_mix3")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--compare", action="store_true", help="opravená a zkažená slova na testu")
    ap.add_argument("--sets", default=",".join(VAL))
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--margins", default="2,4,6,8,12")
    ap.add_argument("--weights", default="0,0.3,0.5,0.7,1,1.5")
    args = ap.parse_args()
    if args.compare:
        return compare()
    if args.score:
        return score(args.model, args.n, args.sets.split(","))
    res = {}
    data = {}
    for name in args.sets.split(","):
        with open(CACHE / f"{args.model}-{name}.pkl", "rb") as f:
            data[name] = pickle.load(f)
    for margin in map(float, args.margins.split(",")):
        for weight in map(float, args.weights.split(",")):
            if weight == 0 and res:
                continue
            row = {}
            for name, (refs, owner, items, queries) in data.items():
                hyps = [""] * len(refs)
                for i, s in zip(owner, apply(items, queries, margin, weight)):
                    hyps[i] += s
                row[name] = word_accuracy(refs, hyps)
            w = sum(r["word_acc"] for r in row.values()) / len(row)
            s = sum(r["sentence_acc"] for r in row.values()) / len(row)
            res[f"{args.model}|{margin}|{weight}"] = {"avg_word": w, "avg_sentence": s, **row}
            print(f"margin {margin:4.0f}  μ {weight:.1f}  slova {100*w:.2f}  věty {100*s:.2f}   " + "  ".join(
                f"{k} {100*r['word_acc']:.2f}/{100*r['sentence_acc']:.1f}" for k, r in row.items()), flush=True)
    out = ROOT / "experiments/results/tune_judge.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps({**old, **res}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
