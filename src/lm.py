"""Slovní bigramový jazykový model pro výběr mezi víceznačnými tvary (ji/jí, pomoci/pomocí).

Síť vidí kontext jen jako znaky; u slov, která existují ve více tvarech, pomáhá vědět,
jak často po sobě dvojice slov v textu následují. Model se postaví z trénovacích dat
(Wikipedie + titulky) a při dekódování se Viterbiho algoritmem vybere posloupnost
tvarů s nejvyšším součtem: skóre sítě + λ · log P(slovo | předchozí slovo).

    python -m src.lm --build            # → checkpoints/bigram_lm.npz
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LM_PATH = ROOT / "checkpoints" / "bigram_lm.npz"
TOKEN_RE = re.compile(r"[^\W\d_]+")
SHIFT = 24  # id slova < 2^24
T = 21      # trigramový klíč: 3 × 21 bitů (id slova < 2^21)
BOS = "<s>"
UNK = "<unk>"


class BigramLM:
    def __init__(self, vocab: list[str], uni: np.ndarray, keys: np.ndarray, counts: np.ndarray,
                 tkeys: np.ndarray | None = None, tcounts: np.ndarray | None = None):
        self.vocab = vocab
        self.ids = {w: i for i, w in enumerate(vocab)}
        self.uni = uni
        self.keys = keys
        self.counts = counts
        self.total = float(uni.sum())
        self.tkeys, self.tcounts = tkeys, tcounts
        self.order = 3 if tkeys is not None else 2

    # -- stavba -----------------------------------------------------------------------------
    @classmethod
    def build(cls, files: list[tuple[Path, int | None]], min_bigram: int = 2,
              min_trigram: int = 2, min_word: int = 2) -> "BigramLM":
        # 1. průchod: slova s četností < min_word dostanou společné id <unk>, aby slovník
        #    zůstal pod 2^21 slov (trigramový klíč) i pro velký korpus
        from collections import Counter
        wc: Counter = Counter()
        for path, limit in files:
            with open(path, encoding="utf-8") as f:
                for n, line in enumerate(f):
                    if limit is not None and n >= limit:
                        break
                    wc.update(TOKEN_RE.findall(line.lower()))
        known = {w for w, c in wc.items() if c >= min_word}
        print(f"  slov celkem {len(wc):,}, s četností ≥ {min_word}: {len(known):,}")
        del wc
        ids: dict[str, int] = {BOS: 0, UNK: 1}
        uni: list[int] = [0, 0]
        def merge(ch, min_count):
            k = np.concatenate([a for a, _ in ch])
            c = np.concatenate([b for _, b in ch])
            k, inv = np.unique(k, return_inverse=True)
            c = np.bincount(inv, weights=c).astype(np.int64)
            keep = c >= min_count
            return k[keep], c[keep]

        chunks: list = []
        buf: list[int] = []
        tchunks: list = []
        tbuf: list[int] = []
        for path, limit in files:
            with open(path, encoding="utf-8") as f:
                for n, line in enumerate(f):
                    if limit is not None and n >= limit:
                        break
                    prev = pprev = 0
                    uni[0] += 1
                    for w in TOKEN_RE.findall(line.lower()):
                        if w not in known:
                            w = UNK
                        i = ids.get(w)
                        if i is None:
                            i = ids[w] = len(uni)
                            uni.append(0)
                        uni[i] += 1
                        buf.append((prev << SHIFT) | i)
                        tbuf.append((pprev << (2 * T)) | (prev << T) | i)
                        pprev, prev = prev, i
                    if len(buf) > 5_000_000:
                        chunks.append(np.unique(np.asarray(buf, dtype=np.int64), return_counts=True))
                        tchunks.append(np.unique(np.asarray(tbuf, dtype=np.int64), return_counts=True))
                        buf, tbuf = [], []
                        # průběžné slučování drží paměť na úrovni počtu různých n-gramů
                        for ch in (chunks, tchunks):
                            if len(ch) >= 8:
                                ch[:] = [merge(ch, 1)]
            print(f"  {path.name}: slov ve slovníku {len(uni):,}")
        chunks.append(np.unique(np.asarray(buf, dtype=np.int64), return_counts=True))
        tchunks.append(np.unique(np.asarray(tbuf, dtype=np.int64), return_counts=True))
        assert len(uni) < 2 ** T
        keys, counts = merge(chunks, min_bigram)
        tkeys, tcounts = merge(tchunks, min_trigram)
        counts, tcounts = counts.astype(np.int32), tcounts.astype(np.int32)
        vocab = [None] * len(uni)
        for w, i in ids.items():
            vocab[i] = w
        return cls(vocab, np.asarray(uni, dtype=np.int64), keys, counts, tkeys, tcounts).prune_vocab()

    def prune_vocab(self, min_count: int = 2) -> "BigramLM":
        """Vyřadí slova s jediným výskytem (v bigramech ≥ 2 stejně nejsou) a přečísluje id."""
        keep = self.uni >= min_count
        keep[0] = True
        new_id = np.cumsum(keep) - 1
        m = (1 << SHIFT) - 1
        keys = (new_id[self.keys >> SHIFT] << SHIFT) | new_id[self.keys & m]
        o = np.argsort(keys)
        t = (1 << T) - 1
        tk = ((new_id[self.tkeys >> (2 * T)] << (2 * T)) | (new_id[(self.tkeys >> T) & t] << T)
              | new_id[self.tkeys & t])
        to = np.argsort(tk)
        vocab = [w for w, k in zip(self.vocab, keep) if k]
        # celkový počet slov (jmenovatel unigramu) zůstává podle původních dat
        lm = BigramLM(vocab, self.uni[keep], keys[o], self.counts[o], tk[to], self.tcounts[to])
        lm.total = self.total
        return lm

    def save(self, path: Path = LM_PATH) -> None:
        # klíče jsou seřazené: rozdíly sousedních hodnot jsou malá čísla a komprimují se
        # mnohem lépe (soubor se tak vejde pod limit GitHubu 100 MB)
        # Navíc každé pole převedeme na nejmenší postačující typ a „přerovnáme bajty“
        # (nejdřív všechny 1. bajty, pak 2. …): zlib pak komprimuje asi o čtvrtinu lépe.
        arrays = {"uni": self.uni, "dkeys": np.diff(self.keys, prepend=0), "counts": self.counts,
                  "dtkeys": np.diff(self.tkeys, prepend=0), "tcounts": self.tcounts}
        packed = {}
        for name, a in arrays.items():
            a = np.asarray(a)
            dt = next(t for t in (np.uint8, np.uint16, np.uint32, np.uint64) if a.max(initial=0) <= np.iinfo(t).max)
            assert a.min(initial=0) >= 0
            packed[f"{name}__{np.dtype(dt).name}"] = np.ascontiguousarray(
                a.astype(dt).view(np.uint8).reshape(-1, np.dtype(dt).itemsize).T)
        np.savez_compressed(path, vocab=np.frombuffer("\n".join(self.vocab).encode(), dtype=np.uint8),
                            total=np.asarray(self.total), **packed)

    @classmethod
    def load(cls, path: Path = LM_PATH) -> "BigramLM":
        z = dict(np.load(path))
        for key in [k for k in z if "__" in k]:  # pole s přerovnanými bajty (viz save)
            name, dt = key.split("__")
            z[name] = np.ascontiguousarray(z.pop(key).T).view(dt).reshape(-1).astype(
                np.int32 if name.endswith("counts") else np.int64)
        vocab = (z["vocab"].tobytes().decode().split("\n") if z["vocab"].dtype == np.uint8
                 else json.loads(str(z["vocab"])))
        keys = np.cumsum(z["dkeys"]) if "dkeys" in z else z["keys"]
        tkeys = np.cumsum(z["dtkeys"]) if "dtkeys" in z else z.get("tkeys")
        lm = cls(vocab, z["uni"], keys, z["counts"], tkeys, z["tcounts"] if "tcounts" in z else None)
        if "total" in z:
            lm.total = float(z["total"])
        return lm

    # -- dotazy -----------------------------------------------------------------------------
    def bigram(self, a: int, b: int) -> int:
        k = (a << SHIFT) | b
        j = int(np.searchsorted(self.keys, k))
        return int(self.counts[j]) if j < len(self.keys) and self.keys[j] == k else 0

    def trigram(self, a: int, b: int, c: int) -> int:
        k = (a << (2 * T)) | (b << T) | c
        j = int(np.searchsorted(self.tkeys, k))
        return int(self.tcounts[j]) if j < len(self.tkeys) and self.tkeys[j] == k else 0

    def logp3(self, pprev: str, prev: str, word: str) -> float:
        """log P(word | pprev prev), „stupid backoff“ na bigram."""
        if self.tkeys is not None:
            a, b, c = self.ids.get(pprev), self.ids.get(prev), self.ids.get(word)
            if a is not None and b is not None and c is not None:
                n = self.trigram(a, b, c)
                # kontext (<s>, <s>) = začátek věty; bigramy s počtem 1 jsou vyřazené
                den = self.uni[0] if a == b == 0 else self.bigram(a, b)
                if n and den >= n:
                    return math.log(n / den)
            return math.log(0.4) + self.logp(prev, word)
        return self.logp(prev, word)

    def logp(self, prev: str, word: str) -> float:
        """log P(word | prev), „stupid backoff“ na unigram."""
        a, b = self.ids.get(prev), self.ids.get(word)
        if b is None:
            return math.log(0.4 * 0.5 / self.total)
        if a is not None:
            c = self.bigram(a, b)
            if c:
                return math.log(c / self.uni[a])
        return math.log(0.4 * self.uni[b] / self.total)


def viterbi(cands: list[list[tuple[str, float]]], lm: BigramLM, lam: float) -> list[int]:
    """cands[i] = [(tvar malými písmeny, skóre sítě), …]; vrátí index vybraného tvaru na každé pozici."""
    if not cands:
        return []
    if lm.order == 3:
        return viterbi3(cands, lm, lam)
    prev_words = [BOS]
    score = [0.0]
    back: list[list[int]] = []
    for pos in cands:
        new_score, ptr = [], []
        for w, net in pos:
            best, arg = -math.inf, 0
            for j, pw in enumerate(prev_words):
                s = score[j] + lam * lm.logp(pw, w)
                if s > best:
                    best, arg = s, j
            new_score.append(best + net)
            ptr.append(arg)
        back.append(ptr)
        score = new_score
        prev_words = [w for w, _ in pos]
    k = max(range(len(score)), key=score.__getitem__)
    path = [k]
    for ptr in reversed(back[1:]):
        k = ptr[k]
        path.append(k)
    return path[::-1]


def viterbi3(cands, lm: BigramLM, lam: float) -> list[int]:
    """Viterbi druhého řádu: stav = (tvar na pozici i-1, tvar na pozici i)."""
    # stav: (index předchozího, index aktuálního) → (skóre, zpětný ukazatel = předchozí stav)
    states = {(-1, k): (lam * lm.logp3(BOS, BOS, w) + net, None) for k, (w, net) in enumerate(cands[0])}
    hist = [states]
    prev_words = [BOS]
    for i in range(1, len(cands)):
        new = {}
        for (j0, j1), (sc, _) in states.items():
            w0 = prev_words[j0] if j0 >= 0 else BOS
            w1 = cands[i - 1][j1][0]
            for k, (w, net) in enumerate(cands[i]):
                s = sc + lam * lm.logp3(w0, w1, w) + net
                if (j1, k) not in new or s > new[(j1, k)][0]:
                    new[(j1, k)] = (s, (j0, j1))
        prev_words = [w for w, _ in cands[i - 1]]
        states = new
        hist.append(states)
    st = max(states, key=lambda x: states[x][0])
    path = []
    for i in range(len(cands) - 1, -1, -1):
        path.append(st[1])
        st = hist[i][st][1]
    return path[::-1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--subs", type=int, default=5_000_000, help="řádků titulků (výchozí: všechny)")
    ap.add_argument("--min-trigram", type=int, default=2)
    ap.add_argument("--domains", action="store_true",
                    help="přidat trénovací části zpráv, webu, parlamentu, práva a přednášek (data/domains/train)")
    ap.add_argument("--min-word", type=int, default=2, help="vyřadit slova s menší četností")
    ap.add_argument("--out", default=str(LM_PATH))
    args = ap.parse_args()
    if args.build:
        files = [(ROOT / "data/processed/train.txt", None), (ROOT / "data/subtitles/train.txt", args.subs)]
        extra = ROOT / "data/lm/wiki_extra.txt"  # src/data/lm_corpus.py: ostatní shardy Wikipedie
        if extra.exists():
            files.append((extra, None))
        if args.domains:
            files += [(p, None) for p in sorted((ROOT / "data/domains/train").glob("*.txt"))]
        lm = BigramLM.build(files, min_trigram=args.min_trigram, min_word=args.min_word)
        out = Path(args.out)
        lm.save(out)
        print(f"slov {len(lm.vocab):,}, bigramů {len(lm.keys):,}, trigramů {len(lm.tkeys):,} → {out} "
              f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
