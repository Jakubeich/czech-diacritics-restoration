"""Použití natrénovaného modelu na libovolný text.

    python -m src.predict --model transformer "Prilis zlutoucky kun upel dabelske ody."
    echo "Dobry den, jak se mate?" | python -m src.predict --model bilstm
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import CharVocab, collate
from src.data.strip import apply_labels, strip_diacritics, text_labels
from src.models.bilstm import BiLSTMTagger
from src.models.dictionary import DictionaryModel
from src.models.transformer import TransformerTagger

# oneDNN (mkldnn) na Apple Silicon u LSTM na CPU padá s „could not create a primitive“;
# výchozí CPU implementace PyTorche funguje spolehlivě.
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
                 max_len: int = 256, lexicon: dict[str, frozenset[str]] | None = None):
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

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def predict_logprobs(self, ids: torch.Tensor) -> torch.Tensor:
        logits = self.model(ids).float()
        # neplatné kombinace (např. „a“ + háček) zakážeme
        logits = logits.masked_fill(~self.allowed[ids], float("-inf"))
        return logits.log_softmax(-1)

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

    def restore_batch(self, texts: list[str], batch_size: int = 256) -> list[str]:
        pieces: list[tuple[int, str]] = []
        for i, t in enumerate(texts):
            for c in split_chunks(strip_diacritics(t), self.max_len):
                pieces.append((i, c))
        order = sorted(range(len(pieces)), key=lambda k: len(pieces[k][1]))
        restored = [""] * len(pieces)
        for b in range(0, len(order), batch_size):
            idx = order[b : b + batch_size]
            batch = [(np.asarray(self.vocab.encode(pieces[k][1]), dtype=np.int64),
                      np.zeros(len(pieces[k][1]), dtype=np.int64)) for k in idx]
            ids, _ = collate(batch)
            logp = self.predict_logprobs(ids.to(self.device))
            labels = logp.argmax(-1).cpu().tolist()
            logp = logp.cpu().tolist() if self.lexicon else None
            for j, (k, lab) in enumerate(zip(idx, labels)):
                src = pieces[k][1]
                lab = lab[: len(src)]
                restored[k] = self._constrain(src, lab, logp[j]) if logp else apply_labels(src, lab)
        out = [""] * len(texts)
        for (i, _), r in zip(pieces, restored):
            out[i] += r
        return out

    def restore(self, text: str) -> str:
        return self.restore_batch([text])[0]


def load_model(name: str, device: str | torch.device = "auto", lexicon: bool = False):
    """Načte model podle jména (dictionary, bilstm, transformer, příp. s příponou _mix) nebo cesty k checkpointu."""
    if name.startswith("dictionary"):
        return DictionaryModel.load(CKPT / f"{name}.json.gz")
    path = Path(name) if name.endswith(".pt") else CKPT / f"{name}.pt"
    dev = device if isinstance(device, torch.device) else pick_device(device)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = ARCHS[ck["arch"]](**ck["config"])
    model.load_state_dict(ck["state_dict"])
    return NeuralRestorer(model, CharVocab.from_dict(ck["vocab"]), dev, ck.get("max_len", 256),
                          lexicon=load_lexicon() if lexicon else None)


def main() -> None:
    ap = argparse.ArgumentParser(description="Doplnění diakritiky do textu.")
    ap.add_argument("text", nargs="*", help="text (jinak se čte ze stdin)")
    ap.add_argument("--model", default="transformer")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lexicon", action="store_true", help="omezené dekódování na známé tvary slov")
    args = ap.parse_args()
    model = load_model(args.model, args.device, args.lexicon)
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
