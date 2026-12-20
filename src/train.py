"""Trénování neuronových sítí (BiLSTM, Transformer) pro doplňování diakritiky.

    python -m src.train --model bilstm
    python -m src.train --model transformer --epochs 8 --lr 5e-4
    # dotrénování existujícího modelu na jiných datech (viz src/data/mix.py):
    python -m src.train --model bilstm --init checkpoints/bilstm.pt --data-dir data/mixed --tag mix --lr 1e-3

Ztráta: cross-entropy přes všechny znaky (padding ignorován).
Optimalizátor: AdamW, learning rate s lineárním warmupem a kosinovým poklesem.
Regularizace: dropout, weight decay, ořez gradientu, early stopping podle
přesnosti na slova na validační sadě. Ukládá se nejlepší checkpoint.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import IGNORE, BucketSampler, CharVocab, DiacriticsDataset, collate, read_sentences
from src.data.strip import DIACRITIZABLE, apply_labels
from src.evaluate import word_accuracy
from src.models.bilstm import BiLSTMTagger
from src.models.transformer import TransformerTagger
from src.predict import pick_device

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
CKPT = ROOT / "checkpoints"
RESULTS = ROOT / "experiments" / "results"

DEFAULTS = {
    "bilstm": dict(lr=2e-3, batch_size=128),
    "transformer": dict(lr=5e-4, batch_size=128),
}


def build_model(name: str, vocab_size: int, args) -> nn.Module:
    if name == "bilstm":
        return BiLSTMTagger(vocab_size, emb_dim=args.emb_dim, hidden=args.hidden,
                            layers=args.layers, dropout=args.dropout)
    return TransformerTagger(vocab_size, d_model=args.d_model, heads=args.heads,
                             layers=args.layers, ff=args.ff, dropout=args.dropout,
                             conv=args.conv)


def lr_lambda(warmup: int, total: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p))
    return f


@torch.no_grad()
def validate(model, loader, sentences_src, vocab, diac_ids, device, loss_fn):
    model.eval()
    tot_loss = tot_tokens = correct = n_diac = 0
    preds_text: list[str] = []
    for ids, labels in loader:
        ids, labels = ids.to(device), labels.to(device)
        logits = model(ids)
        loss = loss_fn(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
        n_tok = (labels != IGNORE).sum().item()
        tot_loss += loss.item() * n_tok
        tot_tokens += n_tok
        pred = logits.argmax(-1)
        m = diac_ids[ids]
        correct += ((pred == labels) & m).sum().item()
        n_diac += m.sum().item()
        preds_text += [row for row in pred.cpu().tolist()]
    # přesnost na slova: dekódujeme predikce do textu
    hyp = [apply_labels(s, p[: len(s)]) for s, p in zip(sentences_src[0], preds_text)]
    return {
        "val_loss": tot_loss / tot_tokens,
        "val_char_acc": correct / n_diac,
        "val_word_acc": word_accuracy(sentences_src[1], hyp)["word_acc"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["bilstm", "transformer"], required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--max-train", type=int, help="omezit počet trénovacích vět")
    ap.add_argument("--max-val", type=int, default=20000)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--max-minutes", type=float, help="časový limit tréninku")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true", help="smíšená přesnost fp16 (GPU)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="", help="přípona názvu checkpointu")
    ap.add_argument("--data-dir", default=str(DATA), help="složka s train.txt a val.txt")
    ap.add_argument("--init", help="checkpoint, ze kterého se pokračuje (dotrénování); architektura se bere z něj")
    # architektura
    ap.add_argument("--emb-dim", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--dropout", type=float)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--conv", type=int, default=5, help="jádro konvolučního vstupu Transformeru (0 = bez)")
    args = ap.parse_args()

    d = DEFAULTS[args.model]
    args.lr = args.lr or d["lr"]
    args.batch_size = args.batch_size or d["batch_size"]
    args.layers = args.layers or (2 if args.model == "bilstm" else 6)
    args.dropout = args.dropout if args.dropout is not None else (0.25 if args.model == "bilstm" else 0.1)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    run = args.model + (f"_{args.tag}" if args.tag else "")
    print(f"zařízení: {device}, běh: {run}")

    data_dir = Path(args.data_dir)
    train_s = read_sentences(data_dir / "train.txt", args.max_train)
    val_s = read_sentences(data_dir / "val.txt", args.max_val)
    vocab_path = CKPT / "vocab.json"
    if vocab_path.exists():
        vocab = CharVocab.from_dict(json.loads(vocab_path.read_text(encoding="utf-8")))
    else:
        vocab = CharVocab.build(train_s)
        CKPT.mkdir(exist_ok=True)
        vocab_path.write_text(json.dumps(vocab.to_dict(), ensure_ascii=False), encoding="utf-8")
    print(f"vět: train {len(train_s):,}, val {len(val_s):,}; znaků ve slovníku: {len(vocab)}")

    train_ds = DiacriticsDataset(train_s, vocab, args.max_len)
    val_ds = DiacriticsDataset(val_s, vocab, args.max_len)
    from src.data.strip import strip_diacritics
    val_sorted = sorted(range(len(val_s)), key=lambda i: val_ds.lengths[i])
    val_tgt = [val_s[i][: args.max_len] for i in val_sorted]
    val_src = ([strip_diacritics(t) for t in val_tgt], val_tgt)
    val_loader = DataLoader(torch.utils.data.Subset(val_ds, val_sorted), batch_size=256,
                            collate_fn=collate, shuffle=False)
    train_loader = DataLoader(train_ds, batch_sampler=BucketSampler(train_ds.lengths, args.batch_size, seed=args.seed),
                              collate_fn=collate, num_workers=0)

    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        assert ck["arch"] == args.model, f"checkpoint je {ck['arch']}, ne {args.model}"
        assert ck["vocab"] == vocab.to_dict(), "checkpoint má jiný slovník znaků"
        from src.predict import ARCHS
        model = ARCHS[args.model](**ck["config"])
        model.load_state_dict(ck["state_dict"])
        print(f"pokračuji z {args.init} (epocha {ck.get('epoch')}, val {ck.get('val')})")
    else:
        model = build_model(args.model, len(vocab), args)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parametrů: {n_params:,}")
    diac_ids = torch.tensor([c in DIACRITIZABLE for c in vocab.itos], device=device)

    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2 or "embed" in n]
    decay = [p for n, p in model.named_parameters() if not (p.ndim < 2 or "embed" in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    total_steps = args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(args.warmup, total_steps))
    loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE)
    use_amp = args.amp and device.type in ("cuda", "mps")
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    history = {"run": run, "model": args.model, "params": n_params, "args": vars(args),
               "epochs": [], "steps": []}
    best, bad, step = -1.0, 0, 0
    t_start = time.monotonic()
    stop = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.monotonic()
        run_loss = run_tok = run_corr = run_diac = 0.0
        bar = tqdm(train_loader, desc=f"epocha {epoch}", mininterval=5)
        for ids, labels in bar:
            ids, labels = ids.to(device), labels.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(ids).float()
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            with torch.no_grad():
                n_tok = (labels != IGNORE).sum().item()
                m = diac_ids[ids]
                run_loss += loss.item() * n_tok
                run_tok += n_tok
                run_corr += ((logits.argmax(-1) == labels) & m).sum().item()
                run_diac += m.sum().item()
            if step % 100 == 0:
                history["steps"].append({"step": step, "loss": round(loss.item(), 5),
                                         "lr": sched.get_last_lr()[0]})
                bar.set_postfix(loss=f"{run_loss / run_tok:.4f}", acc=f"{run_corr / run_diac:.4f}")
            if args.max_minutes and time.monotonic() - t_start > args.max_minutes * 60:
                stop = True
                break
        metrics = validate(model, val_loader, val_src, vocab, diac_ids, device, loss_fn)
        rec = {"epoch": epoch, "step": step, "train_loss": run_loss / run_tok,
               "train_char_acc": run_corr / run_diac, **metrics,
               "lr": sched.get_last_lr()[0], "epoch_time_s": round(time.monotonic() - t0, 1)}
        history["epochs"].append(rec)
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}))

        if metrics["val_word_acc"] > best:
            best, bad = metrics["val_word_acc"], 0
            torch.save({"arch": args.model, "config": model.config, "state_dict": model.state_dict(),
                        "vocab": vocab.to_dict(), "max_len": args.max_len, "epoch": epoch,
                        "val": metrics}, CKPT / f"{run}.pt")
            print(f"  ✓ uložen nejlepší model (val word acc {best:.4f})")
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping")
                stop = True
        history["best_val_word_acc"] = best
        history["train_time_s"] = round(time.monotonic() - t_start, 1)
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"{run}_history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        if stop:
            break


if __name__ == "__main__":
    main()
