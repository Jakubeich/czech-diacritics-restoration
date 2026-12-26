"""RobeCzech jako rozhodčí mezi skutečnými tvary slova (nápis/napiš, ji/jí, článku/článků).

Síť po znacích ani trigramový model nerozumějí větě. Kde je mezi známými tvary jen malý rozdíl
skóre (menší než `margin`), zeptáme se předtrénovaného českého modelu RobeCzech (Straka a kol.,
2021): slovo ve větě zamaskujeme a spočítáme log-pravděpodobnost každého tvaru podle celého
levého i pravého okolí. Vyhraje tvar s nejvyšším součtem

    skóre sítě + λ · jazykový model + μ · RobeCzech.

Tvar složený z více podslovních jednotek hodnotíme postupně (každou se znalostí předchozích).
Model (~500 MB, licence CC BY-NC-SA 4.0) se necommituje; stáhne ho  python -m src.judge --download
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch

from src.data.strip import apply_labels, text_labels

ROOT = Path(__file__).resolve().parents[1]
JUDGE_DIR = ROOT / "checkpoints" / "robeczech"
REPO, REVISION = "ufal/robeczech-base", "98c2170e7b81703dce391ed4c43ac31460a80b1c"
FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
         "vocab.json", "merges.txt", "LICENSE", "model.safetensors"]
MAX_VARIANTS = 6


@dataclass
class Item:
    """Jeden úsek textu po dekódování sítí a jazykovým modelem."""
    src: str
    out: str
    spans: list[tuple[int, int]]
    cands: list[list[tuple[str, float]]]
    choice: list[int]

    def text(self) -> str:
        pieces, last = [], 0
        for (a, b), pos, k in zip(self.spans, self.cands, self.choice):
            pieces.append(self.out[last:a] + apply_labels(self.src[a:b], text_labels(pos[k][0])))
            last = b
        return "".join(pieces) + self.out[last:]


@dataclass
class Query:
    """Nejisté slovo: soupeřící tvary, ztráta v základním skóre a skóre RobeCzechu."""
    item: int
    pos: int
    ks: list[int]          # ks[0] = tvar zvolený sítí a jazykovým modelem
    base: list[float]      # rozdíl základního skóre proti ks[0] (≤ ~0)
    bert: list[float]


class Judge:
    # margin a weight (μ) jsou vyladěné na validačních sadách 7 typů textu (experiments/tune_judge.py)
    def __init__(self, device: str | torch.device = "cpu", margin: float = 8.0, weight: float = 2.0,
                 path: Path = JUDGE_DIR):
        from transformers import AutoTokenizer, RobertaForMaskedLM
        from transformers.utils import logging
        logging.set_verbosity_error()
        logging.disable_progress_bar()
        self.device = torch.device(device)
        dtype = torch.float32 if self.device.type == "cpu" else torch.float16
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = RobertaForMaskedLM.from_pretrained(path, local_files_only=True, dtype=dtype).to(self.device).eval()
        self.margin, self.weight = margin, weight

    # -- která slova jsou nejistá -------------------------------------------------------------
    def find(self, items: list[Item], lm, lam: float) -> list[Query]:
        from src.lm import BOS
        queries = []
        for n, it in enumerate(items):
            words = [BOS, BOS] + [c[k][0] for c, k in zip(it.cands, it.choice)]
            for i, pos in enumerate(it.cands):
                if len(pos) < 2:
                    continue
                cur, j = it.choice[i], i + 2

                def score(k: int) -> float:
                    w = words[:j] + [pos[k][0]] + words[j + 1:j + 3]
                    return pos[k][1] + lam * sum(lm.logp3(w[t - 2], w[t - 1], w[t]) for t in range(j, len(w)))

                ref = score(cur)
                alt = sorted(((score(k) - ref, k) for k in range(len(pos)) if k != cur), reverse=True)
                alt = [(d, k) for d, k in alt if d > -self.margin][:MAX_VARIANTS - 1]
                if alt:
                    queries.append(Query(n, i, [cur] + [k for _, k in alt], [0.0] + [d for d, _ in alt], []))
        return queries

    # -- skóre RobeCzechu ---------------------------------------------------------------------
    @torch.no_grad()
    def score(self, items: list[Item], queries: list[Query], budget: int = 6000) -> None:
        texts = [it.text() for it in items]
        t, seg = self.tok, []
        for q in queries:  # levý kontext, varianty, pravý kontext (hranice slov = hranice podslov)
            it, s = items[q.item], texts[q.item]
            a, b = it.spans[q.pos]
            sp = int(a > 0 and s[a - 1] == " ")
            forms = [apply_labels(it.src[a:b], text_labels(it.cands[q.pos][k][0])) for k in q.ks]
            seg += [s[:a - sp], s[b:]] + [" " * sp + f for f in forms]
        enc = iter(t(seg, add_special_tokens=False).input_ids) if seg else iter(())
        rows: dict[tuple, int] = {}
        need = []  # (dotaz, varianta, řádek, pozice, id podslova)
        for qi, q in enumerate(queries):
            left, right = next(enc)[-250:], next(enc)[:240]
            q.bert = [0.0] * len(q.ks)
            for vi in range(len(q.ks)):
                c = next(enc)
                for i, x in enumerate(c):
                    ids = (t.cls_token_id, *left, *c[:i], *[t.mask_token_id] * (len(c) - i), *right, t.sep_token_id)
                    need.append((qi, vi, rows.setdefault(ids, len(rows)), 1 + len(left) + i, x))
        by_row: dict[int, list] = {}
        for x in need:
            by_row.setdefault(x[2], []).append(x)
        seqs = list(rows)
        order = sorted(range(len(seqs)), key=lambda r: len(seqs[r]))
        while order:
            n, k = len(seqs[order[0]]), 1
            while k < len(order) and (k + 1) * len(seqs[order[k]]) <= budget:
                k += 1
            part, order = order[:k], order[k:]
            n = len(seqs[part[-1]])
            ids = torch.tensor([seqs[r] + (t.pad_token_id,) * (n - len(seqs[r])) for r in part], device=self.device)
            h = self.model.roberta(ids, attention_mask=(ids != t.pad_token_id).long()).last_hidden_state
            want = [(j, x) for j, r in enumerate(part) for x in by_row[r]]
            jj = torch.tensor([j for j, _ in want], device=self.device)
            pp = torch.tensor([x[3] for _, x in want], device=self.device)
            xx = torch.tensor([x[4] for _, x in want], device=self.device)
            lp = self.model.lm_head(h[jj, pp]).float().log_softmax(-1).gather(1, xx[:, None])[:, 0].tolist()
            for (_, x), v in zip(want, lp):
                queries[x[0]].bert[x[1]] += v

    def decide(self, items: list[Item], lm, lam: float) -> int:
        """Upraví item.choice; vrátí počet změněných slov."""
        queries = self.find(items, lm, lam)
        self.score(items, queries)
        changed = 0
        for q in queries:
            best = max(range(len(q.ks)), key=lambda v: q.base[v] + self.weight * q.bert[v])
            changed += best != 0
            items[q.item].choice[q.pos] = q.ks[best]
        return changed


def download() -> None:
    import requests
    JUDGE_DIR.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if (JUDGE_DIR / f).exists():
            continue
        with requests.get(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{f}", stream=True, timeout=60) as r:
            r.raise_for_status()
            tmp = JUDGE_DIR / (f + ".part")
            with open(tmp, "wb") as out:
                for chunk in r.iter_content(1 << 20):
                    out.write(chunk)
            tmp.rename(JUDGE_DIR / f)
        print("staženo", f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="stáhnout RobeCzech (~500 MB) do checkpoints/robeczech")
    if ap.parse_args().download:
        download()
