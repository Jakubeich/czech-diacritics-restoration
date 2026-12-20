"""Krátký experiment: proč Transformer bez konvolučního vstupu uvízl na plató.

Tři varianty Transformeru (4 vrstvy, d = 256) trénujeme 300 kroků na stejných
dávkách (40 000 trénovacích vět, dávka 128, AdamW 5e-4, warmup 100 kroků, fp16)
a porovnáme průměrnou trénovací ztrátu po 50 krocích:

  base     – embedding · √d + sinusové pozice (původní architektura)
  conv5    – navíc Conv1d s jádrem 5 nad vnořeními (finální architektura)
  noscale  – bez násobení √d

    python experiments/transformer_ablation.py   # → experiments/results/transformer_ablation.json
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import BucketSampler, CharVocab, DiacriticsDataset, collate, read_sentences  # noqa: E402
from src.models.transformer import TransformerTagger  # noqa: E402
from src.predict import pick_device  # noqa: E402

STEPS, WINDOW = 300, 50


def main() -> None:
    dev = pick_device().type
    vocab = CharVocab.from_dict(json.loads((ROOT / "checkpoints/vocab.json").read_text()))
    ds = DiacriticsDataset(read_sentences(ROOT / "data/processed/train.txt", 40000), vocab, 256)
    batches = [collate([ds[i] for i in b]) for b in list(BucketSampler(ds.lengths, 128, seed=1))[:STEPS]]
    amp = dev == "mps" or dev == "cuda"
    res = {}
    for name, kw, scale in [("base", dict(conv=0), True), ("conv5", dict(conv=5), True), ("noscale", dict(conv=0), False)]:
        torch.manual_seed(0)
        m = TransformerTagger(len(vocab), layers=4, **kw).to(dev)
        if not scale:
            m.d_model = 1  # √1 = 1 → embedding se nenásobí
        opt = torch.optim.AdamW(m.parameters(), 5e-4, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
        scaler = torch.amp.GradScaler(dev, enabled=amp)
        losses = []
        for ids, y in batches:
            ids, y = ids.to(dev), y.to(dev)
            with torch.autocast(dev, dtype=torch.float16, enabled=amp):
                out = m(ids)
            loss = torch.nn.functional.cross_entropy(out.float().reshape(-1, 4), y.reshape(-1), ignore_index=-100)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        res[name] = [round(sum(losses[k:k + WINDOW]) / WINDOW, 3) for k in range(0, STEPS, WINDOW)]
        print(name, res[name], flush=True)
    out = ROOT / "experiments/results/transformer_ablation.json"
    out.write_text(json.dumps({"window": WINDOW, "steps": STEPS, "device": dev, "loss": res}, indent=1))
    print("uloženo:", out)


if __name__ == "__main__":
    main()
