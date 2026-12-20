"""Model 1: BiLSTM po znacích.

    znaky → Embedding(V, d_emb) → 2× obousměrná LSTM → Dropout → Linear(2h, 4)

Obousměrná LSTM vidí pro každý znak kontext vlevo i vpravo (celou větu),
takže se může rozhodnout podle okolních slov („Chci byt/být doma“).

Implementační poznámka: místo `pack_padded_sequence` (na Apple GPU/MPS velmi
pomalé) má každá vrstva dvě jednosměrné LSTM. Zpětná LSTM dostane každou větu
otočenou podle její skutečné délky, takže padding na konci výsledky neovlivní.
Výsledek je matematicky shodný se standardní obousměrnou LSTM.
"""
from __future__ import annotations

import torch
from torch import nn

from src.data.dataset import PAD
from src.data.strip import NUM_CLASSES


def reverse_padded(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Otočí každou sekvenci v dávce v rámci její délky; padding zůstane na konci."""
    B, T = x.shape[:2]
    idx = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
    rev = lengths.unsqueeze(1) - 1 - idx
    rev = torch.where(rev >= 0, rev, idx)
    return x.gather(1, rev.unsqueeze(-1).expand_as(x))


class BiLSTMLayer(nn.Module):
    def __init__(self, d_in: int, hidden: int):
        super().__init__()
        self.fwd = nn.LSTM(d_in, hidden, batch_first=True)
        self.bwd = nn.LSTM(d_in, hidden, batch_first=True)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        h_f, _ = self.fwd(x)
        h_b, _ = self.bwd(reverse_padded(x, lengths))
        return torch.cat([h_f, reverse_padded(h_b, lengths)], dim=-1)


class BiLSTMTagger(nn.Module):
    name = "bilstm"

    def __init__(self, vocab_size: int, emb_dim: int = 128, hidden: int = 256,
                 layers: int = 2, dropout: float = 0.25):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, emb_dim=emb_dim, hidden=hidden,
                           layers=layers, dropout=dropout)
        self.embed = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.emb_drop = nn.Dropout(dropout / 2)
        self.layers = nn.ModuleList(
            BiLSTMLayer(emb_dim if i == 0 else 2 * hidden, hidden) for i in range(layers))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, NUM_CLASSES)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids [B, T] → logits [B, T, 4]"""
        lengths = (ids != PAD).sum(1)
        h = self.emb_drop(self.embed(ids))
        for i, layer in enumerate(self.layers):
            h = layer(h, lengths)
            if i < len(self.layers) - 1:
                h = self.drop(h)
        return self.out(self.drop(h))
