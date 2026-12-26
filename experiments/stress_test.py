"""Zátěžový test běžící aplikace: tisíce vět bez diakritiky přes HTTP API.

Náhodně vybere věty z testovacích dat (Wikipedie, titulky), odstraní diakritiku,
pošle je po dávkách na /restore (přes frontend nebo přímo backend) a spočítá,
kolik chyb model udělal a jakého druhu.

    python -m experiments.stress_test --n 20000 --url http://localhost:3000/restore
"""
from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from collections import Counter
from pathlib import Path

from src.data.strip import strip_diacritics
from src.evaluate import char_accuracy, word_spans
from src.tolerant import excuse, prepare

ROOT = Path(__file__).resolve().parents[1]
SETS = {
    "wiki": ROOT / "data/processed/test.txt",
    "titulky": ROOT / "data/subtitles/test.txt",
    "neformalni": ROOT / "data/ood/neformalni.txt",
    "zpravy": ROOT / "data/ood/zpravy.txt",
    # další druhy textu (python -m src.data.domains)
    "zpravodajstvi": ROOT / "data/domains/zpravodajstvi.txt",
    "web": ROOT / "data/domains/web.txt",
    "parlament": ROOT / "data/domains/parlament.txt",
    "pravo": ROOT / "data/domains/pravo.txt",
    "prednasky": ROOT / "data/domains/prednasky.txt",
}


def sample(path: Path, n: int, seed: int) -> list[str]:
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and len(l) < 4900]
    if n >= len(lines):
        return lines
    return random.Random(seed).sample(lines, n)


def call(url: str, text: str, model: str) -> dict:
    body = json.dumps({"text": text, "model": model}).encode()
    req = urllib.request.Request(url, body, {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def batches(lines: list[str], max_lines: int, max_chars: int = 4900):
    """Dávky pod limitem API (MAX_CHARS = 5000 znaků na požadavek)."""
    chunk, size = [], 0
    for s in lines:
        if chunk and (len(chunk) >= max_lines or size + len(s) + 1 > max_chars):
            yield chunk
            chunk, size = [], 0
        chunk.append(s)
        size += len(s) + 1
    if chunk:
        yield chunk


def kind(ref: str, hyp: str) -> str:
    src = strip_diacritics(ref)
    if hyp == src:
        return "chybí diakritika"
    if ref == src:
        return "diakritika navíc"
    return "špatná varianta"


def evaluate(refs: list[str], hyps: list[str]) -> dict:
    words = ok = need = need_ok = 0
    per_sent = Counter()
    kinds, names, wrong = Counter(), Counter(), Counter()
    bad_examples, excused, reasons = [], [], Counter()
    tol_errs_total = tol_sent_ok = 0
    prepare(w for r, h in zip(refs, hyps) for a, b in word_spans(r) if r[a:b] != h[a:b]
            for w in (r[a:b], h[a:b]))
    for r, h in zip(refs, hyps):
        errs = tol_errs = 0
        for i, (a, b) in enumerate(word_spans(r)):
            rw, hw = r[a:b], h[a:b]
            words += 1
            good = rw == hw
            ok += good
            if rw != strip_diacritics(rw):
                need += 1
                need_ok += good
            if not good:
                errs += 1
                kinds[kind(rw, hw)] += 1
                names["vlastní jméno (velké písmeno uvnitř věty)" if i > 0 and rw[0].isupper()
                      else "běžné slovo"] += 1
                wrong[f"{rw} → {hw}"] += 1
                why = excuse(rw, hw, r, a, b)
                if why:
                    reasons[why] += 1
                    excused.append({"why": why, "ref": rw, "hyp": hw, "sentence": r})
                else:
                    tol_errs += 1
        per_sent[min(errs, 4)] += 1
        tol_errs_total += tol_errs
        tol_sent_ok += tol_errs == 0
        if errs and len(bad_examples) < 15:
            bad_examples.append({"ref": r, "hyp": h})
    n = len(refs)
    base = sum(rw == strip_diacritics(rw) for r in refs for a, b in word_spans(r) for rw in [r[a:b]])
    return {
        "sentences": n,
        "words": words,
        "word_errors": words - ok,
        "word_acc": ok / words,
        "sentence_acc": per_sent[0] / n,
        "char_acc": char_accuracy(refs, hyps),
        "words_needing_diacritics": need,
        "acc_on_words_needing_diacritics": need_ok / max(1, need),
        "baseline_word_acc_without_model": base / words,
        "errors_per_1000_words": 1000 * (words - ok) / words,
        "tolerant": {"word_acc": 1 - tol_errs_total / words, "sentence_acc": tol_sent_ok / n,
                     "excused": dict(reasons), "word_errors": tol_errs_total},
        "sentences_by_error_count": {("4+" if k == 4 else str(k)): per_sent[k] for k in sorted(per_sent)},
        "error_kinds": dict(kinds.most_common()),
        "error_word_type": dict(names.most_common()),
        "top_errors": wrong.most_common(30),
        "examples": bad_examples,
        "excused_sample": random.Random(0).sample(excused, min(60, len(excused))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:3000/restore")
    ap.add_argument("--models", default="bilstm,transformer,dictionary")
    ap.add_argument("--n", type=int, default=20000, help="vět na sadu")
    ap.add_argument("--sets", default=",".join(SETS), help="které sady testovat")
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--hyps", default=str(ROOT / "experiments/results/hyps"), help="kam uložit výstupy modelu")
    ap.add_argument("--out", default=str(ROOT / "experiments/results/stress_test.json"))
    ap.add_argument("--local", action="store_true",
                    help="nevolat API, počítat přímo (GPU); model „bilstm_mix3+robeczech“ = s rozhodčím")
    ap.add_argument("--rescore", action="store_true", help="nevolat API, přepočítat z uložených výstupů")
    args = ap.parse_args()

    data = {k: sample(SETS[k], args.n, args.seed) for k in args.sets.split(",") if SETS[k].exists()}
    old = json.loads(Path(args.out).read_text(encoding="utf-8")) if args.rescore else None
    result = {"url": args.url, "n_per_set": args.n, "seed": args.seed, "runs": {}}
    for model in args.models.split(","):
        if args.local:
            from src.predict import load_model
            net = load_model(model.split("+")[0], lexicon=True, lm=True, lm_weight=0.8, judge="+robeczech" in model)
            result["url"] = f"přímo ({net.device})"
        for name, refs in data.items():
            hyps, server_ms = [], 0.0
            hyp_file = Path(args.hyps) / model / f"{name}.txt"
            t = time.perf_counter()
            if args.rescore:  # jen přepočítat metriky z dříve uložených výstupů
                prev = old["runs"].get(f"{model}/{name}", {})
                hyps = hyp_file.read_text(encoding="utf-8").split("\n")[:len(refs)]
                server_ms = prev.get("ms_per_sentence", 0) * len(refs)
            if args.local:
                hyps = net.restore_batch([strip_diacritics(s) for s in refs])
                server_ms = 1000 * (time.perf_counter() - t)
            for chunk in ([] if args.rescore or args.local else batches(refs, args.batch)):
                r = call(args.url, "\n".join(strip_diacritics(s) for s in chunk), model)
                out = r["text"].split("\n")
                assert len(out) == len(chunk)
                hyps += out
                server_ms += r["ms"]
            wall = time.perf_counter() - t
            if not args.rescore:
                hyp_file.parent.mkdir(parents=True, exist_ok=True)
                hyp_file.write_text("\n".join(hyps) + "\n", encoding="utf-8")
            m = evaluate(refs, hyps)
            m["wall_s"] = prev.get("wall_s") if args.rescore else round(wall, 1)
            m["ms_per_sentence"] = round(server_ms / len(refs), 2)
            result["runs"][f"{model}/{name}"] = m
            print(f"{model:11s} {name:10s} n={m['sentences']:6d}  slova {100*m['word_acc']:.2f} %  "
                  f"věty {100*m['sentence_acc']:.1f} %  chyb {m['word_errors']:5d} "
                  f"({m['errors_per_1000_words']:.1f}/1000 slov)  tolerantně {100*m['tolerant']['word_acc']:.2f} / "
                  f"{100*m['tolerant']['sentence_acc']:.1f} %  {m['ms_per_sentence']} ms/věta",
                  flush=True)
            Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
