#!/usr/bin/env bash
# Celý experiment: data → slovník → BiLSTM → Transformer → vyhodnocení → dotrénování (titulky, další typy textu)
# → jazykový model → dokumentace (PDF). Test přes REST API: experiments/stress_test.py (potřebuje běžící aplikaci).
# Hotové kroky (existující checkpoint) se přeskočí; pro nový trénink smažte checkpoints/*.pt.
# Lokálně (Apple M2) trénujeme na podmnožině 300 tis. vět; v Colabu jde vynechat --max-train.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
[ -f data/processed/train.txt ] || $PY -m src.data.download --shards 1 --max-sentences 1200000
[ -f checkpoints/dictionary.json.gz ] || $PY -m src.models.dictionary
[ -f checkpoints/bilstm.pt ] || $PY -u -m src.train --model bilstm --max-train 300000 --epochs 5 --amp --max-minutes 120 > experiments/logs/bilstm.log 2>&1
[ -f checkpoints/transformer.pt ] || $PY -u -m src.train --model transformer --layers 4 --max-train 300000 --epochs 5 --amp --max-minutes 150 > experiments/logs/transformer.log 2>&1
$PY -u -m src.evaluate > experiments/logs/evaluate.log 2>&1
# dotrénování na hovorovém textu (filmové titulky, viz src/data/subtitles.py)
SUBS=data/raw/opensubtitles-cs-head.txt.gz
[ -f $SUBS ] || curl -L --range 0-157286399 -o $SUBS https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/mono/cs.txt.gz
[ -f data/subtitles/train.txt ] || $PY -m src.data.subtitles
[ -f data/mixed/train.txt ] || $PY -m src.data.mix
if [ ! -f checkpoints/dictionary_mix.json.gz ]; then
  cat data/processed/train.txt <(head -1000000 data/subtitles/train.txt) > data/mixed/dict_train.txt
  $PY -m src.models.dictionary --train data/mixed/dict_train.txt --out checkpoints/dictionary_mix.json.gz
  rm data/mixed/dict_train.txt
fi
[ -f checkpoints/lexicon.json.gz ] || $PY -m src.predict --build-lexicon
[ -f checkpoints/bilstm_mix.pt ] || $PY -u -m src.train --model bilstm --init checkpoints/bilstm.pt --data-dir data/mixed --tag mix --lr 1e-3 --warmup 300 --epochs 3 --amp --max-minutes 65 > experiments/logs/bilstm_mix.log 2>&1
[ -f checkpoints/transformer_mix.pt ] || $PY -u -m src.train --model transformer --init checkpoints/transformer.pt --data-dir data/mixed --tag mix --lr 2.5e-4 --warmup 300 --epochs 2 --amp --max-minutes 100 > experiments/logs/transformer_mix.log 2>&1
# 2. kolo: delší dotrénování na datech, která 1. kolo nevidělo
[ -f data/mixed2/train.txt ] || $PY -m src.data.mix --wiki 300000 --wiki-offset 600000 --subs 600000 --subs-offset 300000 --out data/mixed2
[ -f checkpoints/bilstm_mix2.pt ] || $PY -u -m src.train --model bilstm --init checkpoints/bilstm_mix.pt --data-dir data/mixed2 --tag mix2 --lr 7e-4 --warmup 300 --epochs 3 --amp --max-minutes 110 > experiments/logs/bilstm_mix2.log 2>&1
[ -f checkpoints/transformer_mix2.pt ] || $PY -u -m src.train --model transformer --init checkpoints/transformer_mix.pt --data-dir data/mixed2 --tag mix2 --lr 2e-4 --warmup 300 --epochs 2 --amp --max-minutes 150 > experiments/logs/transformer_mix2.log 2>&1
# 3. kolo: dalších pět typů textu (zprávy, web, parlament, právo, přednášky; src/data/domains.py)
[ -f data/domains/stats.json ] || $PY -m src.data.domains --n 10000
[ -f data/domains/train_stats.json ] || $PY -m src.data.domains --train
[ -f data/mixed3/train.txt ] || $PY -m src.data.mix --wiki 180799 --wiki-offset 900000 --subs 300000 --subs-offset 900000 --val 3000 \
  --domains zpravodajstvi=200000,web=200000,parlament=150000,pravo=150000,prednasky=120000 --out data/mixed3
[ -f checkpoints/bilstm_mix3.pt ] || $PY -u -m src.train --model bilstm --init checkpoints/bilstm_mix2.pt --data-dir data/mixed3 --tag mix3 --lr 7e-4 --warmup 300 --epochs 2 --amp --max-minutes 130 > experiments/logs/bilstm_mix3.log 2>&1
[ -f checkpoints/transformer_mix3.pt ] || $PY -u -m src.train --model transformer --init checkpoints/transformer_mix2.pt --data-dir data/mixed3 --tag mix3 --lr 2e-4 --warmup 300 --epochs 1 --amp --max-minutes 200 > experiments/logs/transformer_mix3.log 2>&1
# slovní jazykový model pro dekódování (Wikipedie, titulky a trénovací části nových zdrojů)
[ -f data/lm/wiki_extra.txt ] || $PY -m src.data.lm_corpus --shards 0 2 3
[ -f checkpoints/bigram_lm.npz ] || $PY -m src.lm --build --domains
# RobeCzech jako rozhodčí (volitelné, ~500 MB; potřebuje pip install -e ".[judge]")
if [ "${WITH_JUDGE:-}" ]; then
  $PY -m src.judge --download
  $PY -m experiments.tune_judge --score && $PY -m experiments.tune_judge
fi
$PY -u experiments/finetune_eval.py > experiments/logs/finetune_eval.log 2>&1
[ "${SKIP_DOCS:-}" ] || $PY docs/build_docs.py
