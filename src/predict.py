"""Použití natrénovaného modelu na libovolný text.

    python -m src.predict --model transformer "Prilis zlutoucky kun upel dabelske ody."
    echo "Dobry den, jak se mate?" | python -m src.predict --model bilstm
"""
from __future__ import annotations

import argparse
import os
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import CharVocab, collate
from src.data.strip import apply_labels, strip_diacritics, text_labels
from src.judge import Item, Judge
from src.models.bilstm import BiLSTMTagger
from src.models.dictionary import DictionaryModel
from src.models.transformer import TransformerTagger

# oneDNN (mkldnn) na Apple Silicon u LSTM na CPU padá s „could not create a primitive“;
# výchozí CPU implementace PyTorche funguje spolehlivě.
if sys.platform == "darwin":
    torch.backends.mkldnn.enabled = False

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints"
ARCHS = {"bilstm": BiLSTMTagger, "transformer": TransformerTagger}
LEXICON = CKPT / "lexicon.json.gz"
WORD_RE = re.compile(r"[^\W\d_]+")


def build_lexicon(dictionary: DictionaryModel, min_count: int = 2) -> dict[str, list[str]]:
    """Tvar bez diakritiky → seznam skutečných tvarů s diakritikou (z trénovacích dat).

    Tvary, které se v datech objevily jen jednou, vynecháme (často překlepy).
    """
    lex = {}
    for stripped, variants in dictionary.counts.items():
        keep = [w for w, c in variants.items() if c >= min_count]
        if keep:
            lex[stripped] = keep
    return lex


def load_lexicon() -> dict[str, frozenset[str]] | None:
    if not LEXICON.exists():
        return None
    with gzip.open(LEXICON, "rt", encoding="utf-8") as f:
        return {k: frozenset(v) for k, v in json.load(f).items()}


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def split_chunks(text: str, max_len: int) -> list[str]:
    """Rozdělí dlouhý text na kusy ≤ max_len, ideálně za mezerou/koncem věty."""
    chunks = []
    while len(text) > max_len:
        cut = max(text.rfind(". ", 0, max_len), text.rfind("\n", 0, max_len))
        if cut < max_len // 2:
            cut = text.rfind(" ", 0, max_len)
        if cut <= 0:
            cut = max_len - 1
        chunks.append(text[: cut + 1])
        text = text[cut + 1 :]
    chunks.append(text)
    return chunks


class NeuralRestorer:
    """Obal kolem sítě: text → text s diakritikou."""

    def __init__(self, model: torch.nn.Module, vocab: CharVocab, device: torch.device,
                 max_len: int = 256, lexicon: dict[str, frozenset[str]] | None = None,
                 lm=None, lm_weight: float = 0.5, extra: list[torch.nn.Module] | None = None,
                 judge: Judge | None = None):
        self.model = model.to(device).eval()
        self.vocab = vocab
        self.device = device
        self.max_len = max_len
        self.name = model.name
        self.allowed = vocab.allowed_matrix().to(device)
        # Omezené dekódování: síť rozhoduje o každém znaku zvlášť, takže může složit
        # neexistující slovo (čárka z „nápis“ + háček z „napiš“ = „nápiš“). Pokud
        # výsledné slovo není ve slovníku tvarů, vybereme ze známých tvarů toho slova
        # ten, kterému síť dává nejvyšší součet log-pravděpodobností.
        self.lexicon = lexicon
        # Slovní bigramový model (src/lm.py): mezi známými tvary víceznačných slov vybírá
        # Viterbiho algoritmem i podle sousedních slov (ji/jí, pomoci/pomocí).
        self.lm, self.lm_weight = lm, lm_weight
        # RobeCzech (src/judge.py) rozhoduje tam, kde si síť s jazykovým modelem nejsou jisté.
        self.judge = judge
        # Ansámbl: log-pravděpodobnosti dalších sítí se zprůměrují s hlavní sítí.
        self.extra = [m.to(device).eval() for m in (extra or [])]
        if self.extra:
            self.name = "+".join([model.name] + [m.name for m in self.extra])

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def predict_logprobs(self, ids: torch.Tensor) -> torch.Tensor:
        mask = ~self.allowed[ids]
        # neplatné kombinace (např. „a“ + háček) zakážeme
        logp = self.model(ids).float().masked_fill(mask, float("-inf")).log_softmax(-1)
        for m in self.extra:
            logp = logp + m(ids).float().masked_fill(mask, float("-inf")).log_softmax(-1)
        return logp / (1 + len(self.extra))

    def predict_labels(self, ids: torch.Tensor) -> torch.Tensor:
        return self.predict_logprobs(ids).argmax(-1)

    def _constrain(self, src: str, labels: list[int], logp) -> str:
        out = apply_labels(src, labels)
        if not self.lexicon:
            return out
        pieces, last = [], 0
        for m in WORD_RE.finditer(src):
            a, b = m.span()
            word = out[a:b].lower()
            variants = self.lexicon.get(src[a:b].lower())
            if variants and word not in variants:
                cand = [v for v in variants if len(v) == b - a]
                if cand:
                    best = max(cand, key=lambda v: sum(logp[a + i][l] for i, l in enumerate(text_labels(v))))
                    fixed = apply_labels(src[a:b], text_labels(best))
                    pieces.append(out[last:a] + fixed)
                    last = b
        pieces.append(out[last:])
        return "".join(pieces)

    def _decode_lm(self, src: str, out: str, logp) -> Item:
        from src.lm import viterbi
        spans, cands = [], []
        for m in WORD_RE.finditer(src):
            a, b = m.span()
            variants = [v for v in self.lexicon.get(src[a:b].lower(), ()) if len(v) == b - a]
            if not variants:
                variants = [out[a:b].lower()]
            scored = [(v, sum(logp[a + i][l] for i, l in enumerate(text_labels(v)))) for v in variants]
            top = max(sc for _, sc in scored)
            scored = [(v, sc) for v, sc in scored if sc > top - 20] if len(scored) > 1 else scored
            spans.append((a, b))
            cands.append(scored)
        return Item(src, out, spans, cands, viterbi(cands, self.lm, self.lm_weight))

    def decode(self, sources: list[str], batch_size: int = 256) -> list[str] | list[Item]:
        """Úseky bez diakritiky → texty; s jazykovým modelem → Item (kandidáti a zvolené tvary)."""
        order = sorted((k for k, s in enumerate(sources) if s), key=lambda k: len(sources[k]))
        items = self.lexicon and self.lm is not None
        done: list = [Item("", "", [], [], []) if items else "" for _ in sources]
        for b in range(0, len(order), batch_size):
            idx = order[b : b + batch_size]
            batch = [(np.asarray(self.vocab.encode(sources[k]), dtype=np.int64),
                      np.zeros(len(sources[k]), dtype=np.int64)) for k in idx]
            ids, _ = collate(batch)
            logp = self.predict_logprobs(ids.to(self.device))
            labels = logp.argmax(-1).cpu().tolist()
            logp = logp.cpu().tolist() if self.lexicon else None
            for j, (k, lab) in enumerate(zip(idx, labels)):
                src = sources[k]
                lab = lab[: len(src)]
                if items:
                    done[k] = self._decode_lm(src, apply_labels(src, lab), logp[j])
                else:
                    done[k] = self._constrain(src, lab, logp[j]) if logp else apply_labels(src, lab)
        return done

    def restore_batch(self, texts: list[str], batch_size: int = 256) -> list[str]:
        pieces: list[tuple[int, str]] = []
        for i, t in enumerate(texts):
            for c in split_chunks(strip_diacritics(t), self.max_len):
                pieces.append((i, c))
        done = self.decode([c for _, c in pieces], batch_size)
        if self.lexicon and self.lm is not None:
            if self.judge is not None:
                self.judge.decide(done, self.lm, self.lm_weight)
            done = [it.text() for it in done]
        out = [""] * len(texts)
        for (i, _), r in zip(pieces, done):
            out[i] += r
        return out

    def restore(self, text: str) -> str:
        return self.restore_batch([text])[0]


_LM = None


def _load_lm():
    """(jazykový model, rozšířený lexikon); obojí je velké, sdílí to všechny načtené sítě.

    Lexikon známých tvarů rozšíříme o všechna slova jazykového modelu (≥ 2 výskyty v celé
    Wikipedii a titulcích): víc jmen a vzácných tvarů má pak šanci být vybráno.
    """
    global _LM
    if _LM is None:
        from src.lm import LM_PATH, BigramLM
        lm = BigramLM.load(Path(os.environ.get("DIACRITICS_LM", LM_PATH)))
        lex: dict[str, set[str]] = {k: set(v) for k, v in (load_lexicon() or {}).items()}
        for w in lm.vocab[1:]:
            lex.setdefault(strip_diacritics(w), set()).add(w)
        _LM = lm, {k: frozenset(v) for k, v in lex.items()}
    return _LM


def load_model(name: str, device: str | torch.device = "auto", lexicon: bool = False,
               lm: bool = False, lm_weight: float = 0.5, ensemble: list[str] | None = None,
               judge: bool = False):
    """Načte model podle jména (dictionary, bilstm, transformer, příp. s příponou _mix) nebo cesty k checkpointu."""
    if name.startswith("dictionary"):
        return DictionaryModel.load(CKPT / f"{name}.json.gz")
    path = Path(name) if name.endswith(".pt") else CKPT / f"{name}.pt"
    dev = device if isinstance(device, torch.device) else pick_device(device)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = ARCHS[ck["arch"]](**ck["config"])
    model.load_state_dict(ck["state_dict"])
    extra = []
    for other in ensemble or []:
        ck2 = torch.load(CKPT / f"{other}.pt", map_location="cpu", weights_only=False)
        assert ck2["vocab"] == ck["vocab"], "ansámbl vyžaduje stejný slovník znaků"
        m2 = ARCHS[ck2["arch"]](**ck2["config"])
        m2.load_state_dict(ck2["state_dict"])
        extra.append(m2)
    bigram, lex = None, load_lexicon() if lexicon else None
    if lm:
        bigram, lex = _load_lm()
    return NeuralRestorer(model, CharVocab.from_dict(ck["vocab"]), dev, ck.get("max_len", 256),
                          lexicon=lex, lm=bigram, lm_weight=lm_weight,
                          extra=extra, judge=Judge(dev) if judge else None)


def main() -> None:
    ap = argparse.ArgumentParser(description="Doplnění diakritiky do textu.")
    ap.add_argument("text", nargs="*", help="text (jinak se čte ze stdin)")
    ap.add_argument("--model", default="transformer")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lexicon", action="store_true", help="omezené dekódování na známé tvary slov")
    ap.add_argument("--lm", action="store_true", help="+ slovní trigramový model (checkpoints/bigram_lm.npz)")
    ap.add_argument("--judge", action="store_true",
                    help="+ RobeCzech jako rozhodčí u nejistých slov (zapne i --lm; viz src/judge.py)")
    args = ap.parse_args()
    model = load_model(args.model, args.device, args.lexicon, lm=args.lm or args.judge, lm_weight=0.8, judge=args.judge)
    text = " ".join(args.text) if args.text else sys.stdin.read()
    lines = text.split("\n")
    print("\n".join(model.restore_batch(lines)))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--build-lexicon"]:
        # python -m src.predict --build-lexicon   (z checkpoints/dictionary_mix.json.gz)
        lex = build_lexicon(DictionaryModel.load(CKPT / "dictionary_mix.json.gz"))
        with gzip.open(LEXICON, "wt", encoding="utf-8") as f:
            json.dump(lex, f, ensure_ascii=False)
        print(f"lexikon: {len(lex):,} tvarů bez diakritiky → {LEXICON}")
    else:
        main()
