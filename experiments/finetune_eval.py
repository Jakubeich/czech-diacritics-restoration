"""Srovnání modelů z Wikipedie s modely dotrénovanými na Wikipedii + titulcích.

    python experiments/finetune_eval.py

Vyhodnocuje na čtyřech sadách, žádná z nich se nepoužila k tréninku ani k výběru epochy:
  * wiki      testovací sada Wikipedie (data/processed/test.txt),
  * titulky   testovací úseky titulků (data/subtitles/test.txt, jiné úseky filmů než trénink),
  * neformalni, zpravy   vlastní věty mimo doménu (data/ood/).
Sítě se hodnotí i s omezeným dekódováním (+lex, viz NeuralRestorer). Navíc vypíše přesnost na vybraných hovorových slovech v testu titulků
(napiš, můžem, dneska …) a výstupy pro několik ukázkových zpráv.
Výsledek: experiments/results/finetune.json
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import read_sentences  # noqa: E402
from src.data.strip import strip_diacritics  # noqa: E402
from src.evaluate import WORD_RE, all_metrics  # noqa: E402
from src.predict import load_model, pick_device  # noqa: E402

# (název ve výsledcích, checkpoint, omezené dekódování na známé tvary)
RUNS = [("dictionary", "dictionary", False), ("dictionary_mix", "dictionary_mix", False),
        ("bilstm", "bilstm", False), ("bilstm_mix", "bilstm_mix", False), ("bilstm_mix+lex", "bilstm_mix", True),
        ("transformer", "transformer", False), ("transformer_mix", "transformer_mix", False),
        ("transformer_mix+lex", "transformer_mix", True)]
# 2. kolo (delší trénink na data/mixed2), pokud existuje
RUNS += [(f"{m}_mix2" + ("+lex" if lex else ""), f"{m}_mix2", lex)
         for m in ("bilstm", "transformer") for lex in (False, True)
         if (ROOT / f"checkpoints/{m}_mix2.pt").exists()]
# + slovní trigramový model (src/lm.py) při dekódování
RUNS += [(f"{m}_mix2+lm", f"{m}_mix2", "lm") for m in ("bilstm", "transformer")
         if (ROOT / "checkpoints/bigram_lm.npz").exists() and (ROOT / f"checkpoints/{m}_mix2.pt").exists()]
# 3. kolo (data/mixed3: + zprávy, web, parlament, právo, přednášky), pokud existuje
RUNS += [(f"{m}_mix3" + ("+" + lex if lex else ""), f"{m}_mix3", lex)
         for m in ("bilstm", "transformer") for lex in (False, "lex", "lm")
         if (ROOT / f"checkpoints/{m}_mix3.pt").exists()]
# + RobeCzech jako rozhodčí u nejistých slov (src/judge.py)
if (ROOT / "checkpoints/robeczech/model.safetensors").exists():
    RUNS += [("bilstm_mix3+lm+robeczech", "bilstm_mix3", "judge")]
# Vyladěno na validačních sadách 7 typů textu (experiments/tune_lm.py) pro jazykový model
# 3. kola. Pozn.: řádky …_mix2+lm ve finetune.json vznikly ještě se starším jazykovým modelem
# (jen Wikipedie + titulky) a vahou 0,6; s přepínačem --only-new se nepřepočítávají.
LM_WEIGHT = 0.8
# hovorová slova, která mají „spisovného“ dvojníka bez diakritiky / s jinou diakritikou
WATCH = ["napiš", "můžem", "můžeme", "dneska", "promiň", "nestíhám", "zavolej", "vrátím", "řekni",
         "počkej", "víš", "jdeš", "máš", "půjdem", "nemůžu", "díky", "pojď", "šel", "byl", "být"]
DEMO = [
    "ahoj, dneska nestiham, muzem se sejit az zitra vecer? napis kdy ti to vyhovuje",
    "Muzeme uz jit domu? Uz me boli nohy.",
    "Zavolej mi pak, jo? Musim ti neco rict.",
    "Promin, nestihnu to, prijdu asi o pul hodiny pozdeji.",
    "Myslim, ze se vrati ze skoly pozdeji. Rada mestske casti schvalila novou radu pravidel pro parkovani.",
]


def watch_accuracy(refs: list[str], hyps: list[str]) -> dict:
    ok, n = Counter(), Counter()
    for r, h in zip(refs, hyps):
        for m in WORD_RE.finditer(r):
            w = m.group(0).lower()
            if w in WATCH:
                n[w] += 1
                ok[w] += r[m.start():m.end()] == h[m.start():m.end()]
    return {w: {"n": n[w], "acc": ok[w] / n[w]} for w in WATCH if n[w]}


def main() -> None:
    device = pick_device("auto")
    sets = {
        "wiki": read_sentences(ROOT / "data/processed/test.txt"),
        "titulky": read_sentences(ROOT / "data/subtitles/test.txt", 20_000),
        **{p.stem: read_sentences(p) for p in sorted((ROOT / "data/ood").glob("*.txt"))},
    }
    names = [r[0] for r in RUNS]
    res: dict = {"sets": {k: len(v) for k, v in sets.items()}, "metrics": {}, "watch": {}, "demo": []}
    outputs: dict = {}
    out = ROOT / "experiments/results/finetune.json"
    # --only-new: přepočítat jen běhy, které ve výsledcích ještě nejsou
    old = json.loads(out.read_text()) if "--only-new" in sys.argv and out.exists() else None
    for name, ckpt, lex in RUNS:
        if old and name in old["metrics"]:
            res["metrics"][name], res["watch"][name] = old["metrics"][name], old["watch"][name]
            outputs[name] = [d[name] for d in old["demo"]]
            continue
        model = load_model(ckpt, device, lexicon=bool(lex), lm=lex in ("lm", "judge"), lm_weight=LM_WEIGHT,
                           judge=lex == "judge")
        res["metrics"][name] = {}
        for k, refs in sets.items():
            hyps = model.restore_batch([strip_diacritics(r) for r in refs])
            res["metrics"][name][k] = all_metrics(refs, hyps)
            if k == "titulky":
                res["watch"][name] = watch_accuracy(refs, hyps)
        outputs[name] = model.restore_batch(DEMO)
        print(name, json.dumps({k: round(v["word_acc"], 4) for k, v in res["metrics"][name].items()}))
    for i, src in enumerate(DEMO):
        res["demo"].append({"input": src, **{n: outputs[n][i] for n in names}})
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→", out)


if __name__ == "__main__":
    main()
