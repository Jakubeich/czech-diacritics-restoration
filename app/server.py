"""Backend webové ukázky: FastAPI server s endpointem /restore.

    uvicorn app.server:app --port 8000
    # nebo: python -m app.server

Uživatelské rozhraní je samostatná Next.js aplikace ve složce frontend/,
která sem volání přeposílá (viz frontend/next.config.ts).

POST /restore  {"text": "Prilis zlutoucky kun", "model": "transformer"}
→ {"text": "Příliš žluťoučký kůň", "model": "transformer", "ms": 3.1, "changed": [0, 2, ...]}
"""
from __future__ import annotations

import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import RedirectResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.data.strip import strip_diacritics  # noqa: E402
from src.predict import load_model  # noqa: E402

MODELS = ["transformer", "bilstm", "dictionary"]
LABELS = {"transformer": "Transformer", "bilstm": "BiLSTM", "dictionary": "Slovník (baseline)"}
# Aplikace používá modely dotrénované na Wikipedii + titulcích (…_mix), sítě navíc
# s omezeným dekódováním na známé tvary slov. Když dotrénované modely chybí,
# použijí se původní (jen Wikipedie).
DEVICE = os.environ.get("DIACRITICS_DEVICE", "cpu")
MAX_CHARS = 5000
CKPT = ROOT / "checkpoints"

app = FastAPI(title="Doplňování diakritiky", version="1.2")


LM_WEIGHT = 0.6  # stejná váha jako v experiments/finetune_eval.py


def decoding(m: str) -> str:
    """Způsob dekódování sítě: „lm“ = známé tvary + slovní trigramový model, „lex“ = jen známé tvary."""
    if m == "dictionary" or not (CKPT / "lexicon.json.gz").exists():
        return ""
    return "lm" if (CKPT / "bigram_lm.npz").exists() else "lex"


def checkpoint(m: str) -> tuple[str, str] | None:
    """(název checkpointu, způsob dekódování) pro model m, nebo None, pokud chybí."""
    ext = ".json.gz" if m == "dictionary" else ".pt"
    # nejnovější kolo dotrénování má přednost (mix2 = delší trénink, mix = 1. kolo)
    for name in (f"{m}_mix2", f"{m}_mix", m):
        if (CKPT / f"{name}{ext}").exists():
            return name, decoding(m)
    return None


def available() -> list[str]:
    return [m for m in MODELS if checkpoint(m)]


def accuracies() -> dict[str, float]:
    """Přesnost na slova (test Wikipedie) přesně té varianty, kterou aplikace používá."""
    out: dict[str, float] = {}
    path = ROOT / "experiments/results/metrics.json"
    if path.exists():
        out = {m: v["word_acc"] for m, v in json.loads(path.read_text())["test"].items()}
    path = ROOT / "experiments/results/finetune.json"
    if path.exists():
        ft = json.loads(path.read_text())["metrics"]
        for m in MODELS:
            ck = checkpoint(m)
            key = ck and ck[0] + (f"+{ck[1]}" if ck[1] else "")
            if key in ft:
                out[m] = ft[key]["wiki"]["word_acc"]
    return out


def best_model() -> str:
    """Nejlepší dostupný model podle přesnosti na slova."""
    acc, avail = accuracies(), available()
    ranked = sorted((m for m in avail if m in acc), key=lambda m: -acc[m])
    return ranked[0] if ranked else avail[0]


@lru_cache(maxsize=None)
def get_model(name: str):
    ck, mode = checkpoint(name)
    return load_model(ck, DEVICE, lexicon=bool(mode), lm=mode == "lm", lm_weight=LM_WEIGHT)


class RestoreRequest(BaseModel):
    text: str = Field(..., max_length=MAX_CHARS)
    model: str | None = None


@app.get("/api/models")
def models():
    acc = accuracies()
    return {"default": best_model(),
            "models": [{"id": m, "label": LABELS[m], "word_acc": acc.get(m),
                        "checkpoint": checkpoint(m)[0]} for m in available()]}


@app.post("/restore")
def restore(req: RestoreRequest):
    name = req.model or best_model()
    if name not in available():
        raise HTTPException(400, f"neznámý model: {name}")
    model = get_model(name)
    t = time.perf_counter()
    lines = req.text.split("\n")
    out = "\n".join(model.restore_batch(lines))
    ms = (time.perf_counter() - t) * 1000
    stripped = strip_diacritics(req.text)
    changed = [i for i, (a, b) in enumerate(zip(stripped, out)) if a != b]
    return {"text": out, "model": name, "ms": round(ms, 1), "changed": changed}


@app.on_event("startup")
def warmup() -> None:
    for m in available():
        get_model(m).restore("Dobry den")


FRONTEND_URL = os.environ.get("FRONTEND_URL", "http://localhost:3000")


@app.get("/", include_in_schema=False)
def index():
    """Stránka je v Next.js frontendu; samotný backend přesměruje tam."""
    return RedirectResponse(FRONTEND_URL)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
