"""Backend webové ukázky: FastAPI server s endpointem /restore.

    uvicorn app.server:app --port 8000
    # nebo: python -m app.server

Uživatelské rozhraní je samostatná Next.js aplikace ve složce frontend/,
která sem volání přeposílá (viz frontend/next.config.ts).

GET /api/suggest → {"text": "náhodná věta bez diakritiky"} (návrh do prázdného pole)

POST /restore  {"text": "Prilis zlutoucky kun", "model": "transformer"}
→ {"text": "Příliš žluťoučký kůň", "model": "transformer", "ms": 3.1, "changed": [0, 2, ...]}
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import RedirectResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.data.strip import strip_diacritics  # noqa: E402
from src.judge import JUDGE_DIR  # noqa: E402
from src.predict import load_model  # noqa: E402

# „robeczech“ = BiLSTM + jazykový model + RobeCzech jako rozhodčí u nejistých slov (src/judge.py);
# nabízí se, jen když je stažený (python -m src.judge --download) a je nainstalovaná knihovna transformers
MODELS = ["robeczech", "bilstm", "transformer", "dictionary"]
LABELS = {"robeczech": "BiLSTM + RobeCzech", "transformer": "Transformer", "bilstm": "BiLSTM", "dictionary": "Slovník (baseline)"}
# Aplikace používá modely dotrénované na Wikipedii + titulcích (…_mix), sítě navíc
# s omezeným dekódováním na známé tvary slov. Když dotrénované modely chybí,
# použijí se původní (jen Wikipedie).
DEVICE = os.environ.get("DIACRITICS_DEVICE", "cpu")
MAX_CHARS = 5000
CKPT = ROOT / "checkpoints"

app = FastAPI(title="Doplňování diakritiky", version="1.2")


LM_WEIGHT = 0.8  # vyladěno na validačních sadách 7 typů textu (experiments/tune_lm.py)


def decoding(m: str) -> str:
    """Způsob dekódování sítě: „lm“ = známé tvary + slovní trigramový model, „lex“ = jen známé tvary."""
    if m == "dictionary" or not (CKPT / "lexicon.json.gz").exists():
        return ""
    return "lm" if (CKPT / "bigram_lm.npz").exists() else "lex"


def checkpoint(m: str) -> tuple[str, str] | None:
    """(název checkpointu, způsob dekódování) pro model m, nebo None, pokud chybí."""
    if m == "robeczech":
        ck = checkpoint("bilstm")
        ready = (JUDGE_DIR / "model.safetensors").exists() and find_spec("transformers") is not None
        return (ck[0], "lm+robeczech") if ready and ck and ck[1] == "lm" else None
    ext = ".json.gz" if m == "dictionary" else ".pt"
    # nejnovější kolo dotrénování má přednost (mix3 = + zprávy, web, parlament, právo,
    # přednášky; mix2 = delší trénink na Wikipedii + titulcích; mix = 1. kolo)
    for name in (f"{m}_mix3", f"{m}_mix2", f"{m}_mix", m):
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
    return load_model(ck, DEVICE, lexicon=bool(mode), lm=mode.startswith("lm"), lm_weight=LM_WEIGHT,
                      judge=mode.endswith("robeczech"))


class RestoreRequest(BaseModel):
    text: str = Field(..., max_length=MAX_CHARS)
    model: str | None = None


@app.get("/api/models")
def models():
    acc = accuracies()
    return {"default": best_model(),
            "models": [{"id": m, "label": LABELS[m], "word_acc": acc.get(m),
                        "checkpoint": checkpoint(m)[0]} for m in available()]}


# Návrhy vět do prázdného pole: souvětí z testovacích sad (sítě je při tréninku neviděly).
SUGGEST_FILES = ["data/processed/test.txt", "data/domains/zpravodajstvi.txt", "data/domains/prednasky.txt",
                 "data/ood/zpravy.txt", "data/ood/neformalni.txt"]
SENTENCE_RE = re.compile(r"[A-ZÁ-Ž][^\"„“()\[\]:;/|–0-9]*[.?!]")


@lru_cache(maxsize=None)
def suggestions() -> list[list[str]]:
    """Vhodné věty bez diakritiky po zdrojích: celé, 50–140 znaků, s čárkou a aspoň 5 znaky s diakritikou."""
    sources = []
    for name in SUGGEST_FILES:
        path = ROOT / name
        if not path.exists():  # test Wikipedie se necommituje
            continue
        found = []
        for line in path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if 50 <= len(s) <= 140 and "," in s and SENTENCE_RE.fullmatch(s):
                plain = strip_diacritics(s)
                if sum(a != b for a, b in zip(s, plain)) >= 5:
                    found.append(plain)
        if found:
            sources.append(found)
    return sources


@app.get("/api/suggest")
def suggest():
    """Náhodná věta bez diakritiky (text = null, když nejsou žádná data)."""
    sources = suggestions()
    if not sources:
        return {"text": None}
    # nejdřív zdroj, pak věta, aby velké sady nepřehlušily malé; vlastní věty (pár kusů) jen občas
    source = random.choices(sources, weights=[min(len(s), 200) for s in sources])[0]
    return {"text": random.choice(source)}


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
    suggestions()
    for m in available():
        get_model(m).restore("Potkal jsem ji a napis mi.")


FRONTEND_URL = os.environ.get("FRONTEND_URL", "http://localhost:3000")


@app.get("/", include_in_schema=False)
def index():
    """Stránka je v Next.js frontendu; samotný backend přesměruje tam."""
    return RedirectResponse(FRONTEND_URL)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
