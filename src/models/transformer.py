"""Model 2: Transformer encoder po znacích.

    znaky → Embedding(V, d) · √d (+ Conv1d, jádro 5) + sinusová poziční kódování
          → N× [Pre-LN self-attention (h hlav) + feed-forward (GELU)]
          → LayerNorm → Linear(d, 4)

Self-attention dovoluje každému znaku přímo „podívat se“ na libovolný jiný
znak věty, bez sekvenčního průchodu jako u LSTM. Výpočet je plně paralelní.

Konvoluční vstup (conv=5) dává každému znaku lokální kontext ±2 znaky už před
první vrstvou. Bez něj trénink na M2 uvízl na plató „rozhoduj jen podle
aktuálního znaku“ (val. přesnost slov 53,8 % po 5 epochách) – model se z
absolutních sinusových pozic nedokázal naučit hledat sousední znaky.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from src.data.dataset import PAD
from src.data.strip import NUM_CLASSES


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)]


class TransformerTagger(nn.Module):
    name = "transformer"

    def __init__(self, vocab_size: int, d_model: int = 256, heads: int = 8, layers: int = 6,
                 ff: int = 1024, dropout: float = 0.1, max_len: int = 2048, conv: int = 5):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, d_model=d_model, heads=heads,
                           layers=layers, ff=ff, dropout=dropout, max_len=max_len, conv=conv)
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        # embedding se násobí √d, proto inicializace se std = 1/√d
        nn.init.normal_(self.embed.weight, std=d_model ** -0.5)
        with torch.no_grad():
            self.embed.weight[PAD].zero_()
        # volitelný konvoluční vstup: lokální kontext ±conv//2 znaků hned od 1. vrstvy
        self.conv = nn.Conv1d(d_model, d_model, conv, padding=conv // 2) if conv else None
        self.pos = SinusoidalPositionalEncoding(d_model, max_len)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, NUM_CLASSES)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids [B, T] → logits [B, T, 4]"""
        pad_mask = ids == PAD
        x = self.embed(ids) * math.sqrt(self.d_model)
        if self.conv is not None:
            x = x + self.conv(x.transpose(1, 2)).transpose(1, 2).masked_fill(pad_mask.unsqueeze(-1), 0)
        x = self.drop(self.pos(x))
        h = self.encoder(x, src_key_padding_mask=pad_mask)
        return self.out(self.norm(h))
