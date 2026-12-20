"""Kódování znaků a PyTorch Dataset pro klasifikaci každého znaku."""
from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from src.data.strip import APPLY, NUM_CLASSES, make_pair, text_labels

PAD, UNK = 0, 1
IGNORE = -100  # label pro padding, cross-entropy ho ignoruje


class CharVocab:
    """Slovník znaků vstupu (text bez diakritiky)."""

    def __init__(self, chars: list[str]):
        self.itos = ["<pad>", "<unk>"] + list(chars)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def build(cls, sentences, min_freq: int = 20) -> "CharVocab":
        cnt = Counter()
        for s in sentences:
            cnt.update(make_pair(s)[0])
        chars = sorted(c for c, n in cnt.items() if n >= min_freq)
        return cls(chars)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(c, UNK) for c in text]

    def allowed_matrix(self) -> torch.Tensor:
        """Bool matice [V, NUM_CLASSES]: které třídy jsou pro daný znak přípustné."""
        m = torch.zeros(len(self), NUM_CLASSES, dtype=torch.bool)
        m[:, 0] = True
        for i, c in enumerate(self.itos):
            for cls in APPLY.get(c, {}):
                m[i, cls] = True
        return m

    def to_dict(self) -> dict:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, d: dict) -> "CharVocab":
        v = cls([])
        v.itos = list(d["itos"])
        v.stoi = {c: i for i, c in enumerate(v.itos)}
        return v


def read_sentences(path: str | Path, limit: int | None = None) -> list[str]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                out.append(line)
                if limit and len(out) >= limit:
                    break
    return out


class DiacriticsDataset(Dataset):
    """Věty předem zakódované do numpy polí (rychlé a úsporné)."""

    def __init__(self, sentences: list[str], vocab: CharVocab, max_len: int = 256):
        self.inputs: list[np.ndarray] = []
        self.labels: list[np.ndarray] = []
        for s in sentences:
            src, tgt = make_pair(s[:max_len])
            self.inputs.append(np.asarray(vocab.encode(src), dtype=np.int16))
            self.labels.append(np.asarray(text_labels(tgt), dtype=np.int8))
        self.lengths = [len(x) for x in self.inputs]

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, i):
        return self.inputs[i], self.labels[i]


PAD_MULTIPLE = 32  # délky zarovnáme na násobky → málo různých tvarů tenzorů (rychlejší GPU)


def collate(batch, multiple: int = PAD_MULTIPLE):
    n = max(len(x) for x, _ in batch)
    n = ((n + multiple - 1) // multiple) * multiple
    ids = torch.full((len(batch), n), PAD, dtype=torch.long)
    labels = torch.full((len(batch), n), IGNORE, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, : len(x)] = torch.from_numpy(x.astype(np.int64))
        labels[i, : len(y)] = torch.from_numpy(y.astype(np.int64))
    return ids, labels


class BucketSampler(Sampler):
    """Dávky z vět podobné délky → méně paddingu, rychlejší trénink."""

    def __init__(self, lengths, batch_size: int, shuffle: bool = True, seed: int = 0):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = random.Random(seed)

    def __iter__(self):
        idx = list(range(len(self.lengths)))
        if self.shuffle:
            self.rng.shuffle(idx)
        chunk = self.batch_size * 100
        batches = []
        for i in range(0, len(idx), chunk):
            part = sorted(idx[i : i + chunk], key=lambda j: self.lengths[j])
            batches += [part[k : k + self.batch_size] for k in range(0, len(part), self.batch_size)]
        if self.shuffle:
            self.rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size
