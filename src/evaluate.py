"""Vyhodnocení modelů na testovací sadě: metriky, rychlost, rozbor chyb a grafy.

    python -m src.evaluate                     # všechny modely, testovací sada
    python -m src.evaluate --models bilstm transformer --max-test 20000

Výstup do experiments/results/:
    metrics.json   přesnost na znaky/slova, velikost, rychlost, mimo doménu
    errors.json    nejčastější chyby, kontextové dvojice, vliv délky věty, ukázky
    *.png          grafy
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
WORD_RE = re.compile(r"[^\W\d_]+")

# Dvojice/trojice slov, kde o správné variantě rozhoduje kontext.
CONTEXT_PAIRS = ["byt", "sel", "pak", "ze", "dal", "rada", "tim", "nasi", "jeji", "mel",
                 "vyrobu", "zda", "byly", "dobe", "pri", "mira", "cele", "jiz", "uz", "vsak"]
LENGTH_BUCKETS = [(1, 10), (11, 20), (21, 30), (31, 40), (41, 1000)]


# ---------------------------------------------------------------- metriky
def char_accuracy(refs: list[str], hyps: list[str]) -> float:
    """Přesnost jen na písmenech, která mohou mít diakritiku."""
    from src.data.strip import DIACRITIZABLE, strip_char
    ok = n = 0
    for r, h in zip(refs, hyps):
        for rc, hc in zip(r, h):
            if strip_char(rc) in DIACRITIZABLE:
                n += 1
                ok += rc == hc
    return ok / max(1, n)


def word_spans(text: str):
    return [(m.start(), m.end()) for m in WORD_RE.finditer(text)]


def word_accuracy(refs: list[str], hyps: list[str]) -> dict:
    """Podíl slov, která jsou celá správně (hlavní metrika)."""
    ok = n = sent_ok = 0
    for r, h in zip(refs, hyps):
        all_ok = True
        for a, b in word_spans(r):
            n += 1
            good = r[a:b] == h[a:b]
            ok += good
            all_ok &= good
        sent_ok += all_ok
    return {"word_acc": ok / max(1, n), "words": n, "sentence_acc": sent_ok / max(1, len(refs))}


def all_metrics(refs, hyps) -> dict:
    return {"char_acc": char_accuracy(refs, hyps), **word_accuracy(refs, hyps)}


# ---------------------------------------------------------------- rozbor chyb
def error_analysis(refs, hyps, dict_counts: dict, sent_words: list[int]) -> dict:
    from src.data.strip import strip_diacritics
    wrong = Counter()
    cat_ok, cat_n = Counter(), Counter()
    pair_ok, pair_n = Counter(), Counter()
    pair_variants: dict[str, Counter] = defaultdict(Counter)
    len_ok, len_n = Counter(), Counter()
    for r, h, nw in zip(refs, hyps, sent_words):
        bucket = next(f"{a}–{b}" if b < 1000 else f"{a}+" for a, b in LENGTH_BUCKETS if a <= nw <= b)
        for a, b in word_spans(r):
            rw, hw = r[a:b], h[a:b]
            good = rw == hw
            key = strip_diacritics(rw.lower())
            variants = dict_counts.get(key)
            if variants is None:
                cat = "neznámé (OOV)"
            else:
                top = max(variants.values()) / sum(variants.values())
                cat = "víceznačné" if len(variants) > 1 and top < 0.95 else "jednoznačné"
            cat_n[cat] += 1
            cat_ok[cat] += good
            len_n[bucket] += 1
            len_ok[bucket] += good
            if key in CONTEXT_PAIRS:
                pair_n[key] += 1
                pair_ok[key] += good
                pair_variants[key][rw.lower()] += 1
            if not good:
                wrong[f"{rw} → {hw}"] += 1
    return {
        "top_errors": wrong.most_common(25),
        "by_category": {c: {"acc": cat_ok[c] / cat_n[c], "n": cat_n[c]} for c in cat_n},
        "context_pairs": {k: {"acc": pair_ok[k] / pair_n[k], "n": pair_n[k],
                              "variants": dict(pair_variants[k].most_common())}
                          for k in CONTEXT_PAIRS if pair_n[k]},
        "by_length": {f"{a}–{b}" if b < 1000 else f"{a}+":
                      {"acc": len_ok[k] / len_n[k], "n": len_n[k]}
                      for a, b in LENGTH_BUCKETS
                      if len_n[(k := (f"{a}–{b}" if b < 1000 else f"{a}+"))]},
    }


# ---------------------------------------------------------------- rychlost
def measure_speed(model, sentences: list[str], device_name: str) -> dict:
    import torch
    from src.predict import NeuralRestorer, load_model
    if isinstance(model, NeuralRestorer):
        model = load_model(model.name, device_name)
    model.restore_batch(sentences[:256])  # warm-up
    if device_name == "mps":
        torch.mps.synchronize()
    t = time.perf_counter()
    model.restore_batch(sentences)
    batch_s = time.perf_counter() - t
    single = sentences[:100]
    t = time.perf_counter()
    for s in single:
        model.restore(s)
    single_s = time.perf_counter() - t
    return {"device": device_name, "sent_per_s_batch": len(sentences) / batch_s,
            "latency_ms_single": 1000 * single_s / len(single)}


# ---------------------------------------------------------------- grafy
def plot_all(metrics: dict, errors: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"dictionary": "#9aa0a6", "bilstm": "#1f77b4", "transformer": "#d62728"}
    names = list(metrics["test"].keys())
    label = {"dictionary": "Slovník", "bilstm": "BiLSTM", "transformer": "Transformer"}

    # 1) křivky učení
    hist = {n: json.loads((RESULTS / f"{n}_history.json").read_text())
            for n in names if (RESULTS / f"{n}_history.json").exists()}
    if hist:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        for n, h in hist.items():
            ep = [e["epoch"] for e in h["epochs"]]
            c = colors.get(n, None)
            axes[0].plot(ep, [e["train_loss"] for e in h["epochs"]], "--o", color=c, label=f"{label.get(n, n)} train")
            axes[0].plot(ep, [e["val_loss"] for e in h["epochs"]], "-o", color=c, label=f"{label.get(n, n)} val")
            axes[1].plot(ep, [100 * e["train_char_acc"] for e in h["epochs"]], "--o", color=c, label=f"{label.get(n, n)} train")
            axes[1].plot(ep, [100 * e["val_char_acc"] for e in h["epochs"]], "-o", color=c, label=f"{label.get(n, n)} val")
            axes[2].plot(ep, [100 * e["val_word_acc"] for e in h["epochs"]], "-o", color=c, label=f"{label.get(n, n)} val")
        axes[0].set_title("Ztráta (cross-entropy)")
        axes[1].set_title("Přesnost na znaky [%]")
        axes[2].set_title("Přesnost na slova – validace [%]")
        for ax in axes:
            ax.set_xlabel("epocha")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(RESULTS / "training_curves.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4))
        for n, h in hist.items():
            st = h["steps"]
            if not st:
                continue
            xs = [s["step"] for s in st]
            ys = [s["loss"] for s in st]
            k = 20
            sm = [sum(ys[max(0, i - k):i + 1]) / len(ys[max(0, i - k):i + 1]) for i in range(len(ys))]
            ax.plot(xs, sm, color=colors.get(n), label=label.get(n, n))
        ax.set_yscale("log")
        ax.set_xlabel("krok")
        ax.set_ylabel("trénovací ztráta (klouzavý průměr)")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS / "training_loss_steps.png", dpi=150)
        plt.close(fig)

    # 2) srovnání modelů
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in [(axes[0], "char_acc", "Přesnost na znaky [%]"),
                           (axes[1], "word_acc", "Přesnost na slova [%]")]:
        vals = [100 * metrics["test"][n][key] for n in names]
        bars = ax.bar([label.get(n, n) for n in names], vals, color=[colors.get(n, "#555") for n in names])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", fontsize=9)
        ax.set_ylim(min(vals) - 3, 100.5)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison.png", dpi=150)
    plt.close(fig)

    # 3) vliv délky věty
    fig, ax = plt.subplots(figsize=(7, 4))
    for n in names:
        bl = errors[n]["by_length"]
        ax.plot(list(bl), [100 * v["acc"] for v in bl.values()], "-o", color=colors.get(n), label=label.get(n, n))
    ax.set_xlabel("délka věty [slov]")
    ax.set_ylabel("přesnost na slova [%]")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "length_effect.png", dpi=150)
    plt.close(fig)

    # 4) kontextové dvojice
    keys = [k for k in CONTEXT_PAIRS if all(k in errors[n]["context_pairs"] for n in names)
            and errors[names[0]]["context_pairs"][k]["n"] >= 20]
    if keys:
        fig, ax = plt.subplots(figsize=(12, 4))
        w = 0.8 / len(names)
        for i, n in enumerate(names):
            ax.bar([j + i * w for j in range(len(keys))],
                   [100 * errors[n]["context_pairs"][k]["acc"] for k in keys], w,
                   color=colors.get(n), label=label.get(n, n))
        ax.set_xticks([j + w * (len(names) - 1) / 2 for j in range(len(keys))])
        ax.set_xticklabels(["/".join(list(errors[names[0]]["context_pairs"][k]["variants"])[:3]) for k in keys],
                           rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("přesnost [%]")
        ax.set_title("Slova, jejichž varianta závisí na kontextu")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS / "context_pairs.png", dpi=150)
        plt.close(fig)

    # 5) kategorie slov
    cats = ["jednoznačné", "víceznačné", "neznámé (OOV)"]
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        ax.bar([j + i * w for j in range(3)],
               [100 * errors[n]["by_category"].get(c, {"acc": 0})["acc"] for c in cats], w,
               color=colors.get(n), label=label.get(n, n))
    ax.set_xticks([j + w * (len(names) - 1) / 2 for j in range(3)])
    ax.set_xticklabels(cats)
    ax.set_ylabel("přesnost na slova [%]")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "word_categories.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- hlavní běh
def main() -> None:
    from src.data.dataset import read_sentences
    from src.data.strip import strip_diacritics
    from src.models.dictionary import DictionaryModel
    from src.predict import NeuralRestorer, load_model, pick_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["dictionary", "bilstm", "transformer"])
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--max-test", type=int)
    ap.add_argument("--speed-sentences", type=int, default=2000)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    refs = read_sentences(ROOT / f"data/processed/{args.split}.txt", args.max_test)
    srcs = [strip_diacritics(r) for r in refs]
    sent_words = [len(WORD_RE.findall(r)) for r in refs]
    ood = {p.stem: read_sentences(p) for p in sorted((ROOT / "data/ood").glob("*.txt"))}
    dict_model = DictionaryModel.load(ROOT / "checkpoints/dictionary.json.gz")
    device = pick_device(args.device)

    metrics = {"split": args.split, "sentences": len(refs), "test": {}, "ood": {}, "size": {}, "speed": {}}
    errors: dict = {}
    outputs: dict[str, list[str]] = {}
    for name in args.models:
        model = dict_model if name == "dictionary" else load_model(name, device)
        t = time.perf_counter()
        hyps = model.restore_batch(srcs)
        dt = time.perf_counter() - t
        outputs[name] = hyps
        metrics["test"][name] = all_metrics(refs, hyps)
        metrics["test"][name]["eval_time_s"] = dt
        errors[name] = error_analysis(refs, hyps, dict_model.counts, sent_words)
        metrics["ood"][name] = {k: all_metrics(v, model.restore_batch([strip_diacritics(s) for s in v]))
                                for k, v in ood.items()}
        if isinstance(model, NeuralRestorer):
            metrics["size"][name] = {"parameters": model.num_parameters(),
                                     "file_mb": round((ROOT / f"checkpoints/{name}.pt").stat().st_size / 2**20, 2)}
        else:
            metrics["size"][name] = {"entries": model.num_parameters(),
                                     "file_mb": round((ROOT / "checkpoints/dictionary.json.gz").stat().st_size / 2**20, 2)}
        speed_s = srcs[: args.speed_sentences]
        metrics["speed"][name] = [measure_speed(model, speed_s, "cpu")]
        if isinstance(model, NeuralRestorer) and device.type != "cpu":
            metrics["speed"][name].append(measure_speed(model, speed_s, device.type))
        print(name, json.dumps(metrics["test"][name]), json.dumps(metrics["ood"][name]))

    # ukázky vět, kde se modely liší
    examples = []
    for i, r in enumerate(refs):
        outs = {n: outputs[n][i] for n in args.models}
        if len(set(outs.values())) > 1 and len(r) < 140:
            examples.append({"input": srcs[i], "reference": r, **outs})
        if len(examples) >= 15:
            break
    errors["examples"] = examples
    ood_examples = {}
    for k, v in ood.items():
        ood_examples[k] = []
        for s in v[:8]:
            src = strip_diacritics(s)
            ood_examples[k].append({"input": src, "reference": s,
                                    **{n: (dict_model if n == "dictionary" else load_model(n, device)).restore(src)
                                       for n in args.models}})
    errors["ood_examples"] = ood_examples

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / "errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_all(metrics, errors)
    print(f"výsledky uloženy do {RESULTS}")


if __name__ == "__main__":
    main()
