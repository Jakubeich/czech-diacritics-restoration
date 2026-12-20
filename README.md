# Neuronová síť pro automatické doplňování diakritiky v českém textu

Semestrální projekt do předmětu **Neuronové sítě**. Síť dostane český text bez diakritiky
(`Prilis zlutoucky kun upel dabelske ody.`) a doplní háčky, čárky a kroužky
(`Příliš žluťoučký kůň úpěl ďábelské ódy.`).

Úloha je formulována jako **klasifikace každého znaku** do 4 tříd
(beze změny / čárka / háček / kroužek). Délka textu se nemění, takže stačí encoder
a lineární klasifikátor nad každou pozicí.

| # | Model | Popis |
|---|-------|-------|
| 0 | Slovník | nejčastější varianta slova z trénovacích dat (bez NN, bez kontextu) |
| 1 | BiLSTM | embedding → 2× obousměrná LSTM (256/směr) → lineární klasifikátor |
| 2 | Transformer | embedding + Conv1d (jádro 5) + sinusové pozice → 4× Pre-LN encoder (d=256, 8 hlav) → klasifikátor |

## Výsledky

Testovací sada: 59 955 vět z české Wikipedie (936 250 slov), oddělená od trénovacích dat podle článků.
Sítě byly trénovány na 300 000 větách po dobu 5 epoch (Apple M2); slovník používá celou trénovací sadu (1,08 M vět).

| model | znaky [%] | **slova [%]** | věty [%] | parametrů | věty/s CPU | latence CPU |
|---|---:|---:|---:|---:|---:|---:|
| 0 Slovník | 98,78 | 95,92 | 57,6 | (636 540 slov) | 44 018 | 0,02 ms |
| 1 BiLSTM | **99,37** | **97,74** | **73,2** | 2 382 468 | 466 | 10,5 ms |
| 2 Transformer | 98,93 | 96,13 | 59,8 | 3 514 372 | 244 | 4,2 ms |

Přesnost na znaky se počítá jen na písmenech, která mohou mít diakritiku. BiLSTM má o 45 % méně chybných slov
než slovník; největší přínos je u víceznačných slov (*ze/že* 64 → 99 %) a slov mimo slovník (56 → 83 %).
Transformer bez konvolučního vstupu uvízl na triviálním řešení (53,8 % slov), proto má konvoluci na vstupu
(viz kap. 6.1 dokumentace a `experiments/transformer_ablation.py`).

### Dotrénování na hovorovém textu

Modely z Wikipedie chybovaly v hovorových zprávách (*napiš → nápis*, *můžem → mužem*, *dneska → dneška*), protože
Wikipedie skoro neobsahuje 1. a 2. osobu ani hovorové tvary. Sítě jsme proto dotrénovali na směsi 300 000 nových
vět Wikipedie a 300 000 vzorků z českých filmových titulků (OpenSubtitles 2018, OPUS) a přidali omezené dekódování:
když síť složí neexistující tvar, vybere se nejpravděpodobnější tvar, který se v trénovacích datech vyskytl.
Přesnost na slova [%]:

| model | Wikipedie | titulky | neformální zprávy | zprávy |
|---|---:|---:|---:|---:|
| Slovník (Wikipedie) | 95,92 | 91,58 | 93,10 | 96,42 |
| Slovník (Wiki + titulky) | 95,79 | 96,78 | 98,43 | 96,18 |
| BiLSTM (Wikipedie) | 97,74 | 92,19 | 92,16 | 97,37 |
| BiLSTM dotrénovaný + omezení | 98,21 | 98,35 | 99,37 | 99,05 |
| **BiLSTM 2. kolo + omezení** | **98,25** | **98,56** | **99,37** | **99,05** |
| Transformer (Wikipedie) | 96,13 | 89,31 | 89,97 | 95,47 |
| Transformer dotrénovaný + omezení | 97,33 | 97,71 | 99,06 | 97,85 |
| Transformer 2. kolo + omezení | 97,55 | 98,13 | 99,37 | 98,33 |

Ve 2. kole sítě pokračovaly z dotrénovaných modelů na dalších 600 000 vzorcích titulků a 300 000 větách
Wikipedie (`data/mixed2`).

### Slovní jazykový model při dekódování

Polovina zbývajících chyb jsou víceznačná slova (*ji/jí*, *pomoci/pomocí*, *řadu/řádu*), o kterých rozhoduje
sousední slovo. Ke skóre sítě proto přidáváme slovní trigramový model (`src/lm.py`) z celé české Wikipedie
(všechny 4 shardy, bez validačních a testovacích článků) a všech titulků; Viterbiho algoritmus vybere
posloupnost známých tvarů s nejvyšším součtem *skóre sítě + 0,6 · log P(slovo | dvě předchozí)*.
Síť se nemění. Přesnost na slova / **podíl vět bez jediné chyby** [%]:

| model | Wikipedie | titulky | neformální zprávy | zprávy |
|---|---:|---:|---:|---:|
| BiLSTM (Wikipedie) | 97,74 / 73,2 | 92,19 / 46,5 | 92,16 / 50,0 | 97,37 / 77,5 |
| BiLSTM 2. kolo + známé tvary | 98,25 / 78,3 | 98,56 / 87,4 | 99,37 / 95,0 | 99,05 / 90,0 |
| **BiLSTM 2. kolo + jazykový model** | **98,76 / 84,0** | **99,14 / 92,5** | **99,69 / 97,5** | **99,76 / 97,5** |
| Transformer 2. kolo + jazykový model | 98,52 / 81,2 | 99,06 / 91,9 | 99,69 / 97,5 | 99,52 / 95,0 |

Webová aplikace používá modely z 2. kola s jazykovým modelem. Podrobnosti jsou v kap. 7.5 dokumentace.

Podrobnosti, grafy a rozbor chyb jsou v [docs/dokumentace.pdf](docs/dokumentace.pdf).

## Instalace

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[notebook]"
```

## Stažení dat

Zpracovaná trénovací a testovací data (Wikipedie, titulky a směsi pro dotrénování, ≈ 560 MB po rozbalení)
jsou kvůli velikosti v příloze [release `data-v1`](https://github.com/Jakubeich/czech-diacritics-restoration/releases/tag/data-v1),
ne přímo v repu. Rozbalte je v kořeni repa:

```bash
gh release download data-v1 -R Jakubeich/czech-diacritics-restoration
tar -xzf diacritics-data.tar.gz
```

S nimi lze přeskočit stahování a přípravu dat v krocích níže a rovnou trénovat nebo vyhodnocovat.

## Celý experiment

```bash
./experiments/run_all.sh
```

nebo po krocích:

```bash
python -m src.data.download --shards 1 --max-sentences 1200000   # Wikipedie → data/processed/
python -m src.models.dictionary                                  # model 0
python -m src.train --model bilstm --max-train 300000 --epochs 5 --amp
python -m src.train --model transformer --layers 4 --max-train 300000 --epochs 5 --amp
python -m src.evaluate                                           # metriky, rozbor chyb, grafy
# dotrénování na hovorovém textu (titulky: viz hlavička src/data/subtitles.py, stáhne se ~150 MB)
python -m src.data.subtitles && python -m src.data.mix
python -m src.models.dictionary --train <wiki+titulky.txt> --out checkpoints/dictionary_mix.json.gz
python -m src.predict --build-lexicon                            # lexikon pro omezené dekódování
python -m src.train --model bilstm --init checkpoints/bilstm.pt --data-dir data/mixed --tag mix --lr 1e-3 --warmup 300 --epochs 3 --amp
python -m src.train --model transformer --init checkpoints/transformer.pt --data-dir data/mixed --tag mix --lr 2.5e-4 --warmup 300 --epochs 2 --amp
# 2. kolo (delší dotrénování na nových datech)
python -m src.data.mix --wiki 300000 --wiki-offset 600000 --subs 600000 --subs-offset 300000 --out data/mixed2
python -m src.train --model bilstm --init checkpoints/bilstm_mix.pt --data-dir data/mixed2 --tag mix2 --lr 7e-4 --warmup 300 --epochs 3 --amp
python -m src.train --model transformer --init checkpoints/transformer_mix.pt --data-dir data/mixed2 --tag mix2 --lr 2e-4 --warmup 300 --epochs 2 --amp --max-minutes 150
# slovní jazykový model: ostatní 3 shardy Wikipedie (~740 MB) + stavba modelu
python -m src.data.lm_corpus --shards 0 2 3 && python -m src.lm --build
python experiments/finetune_eval.py                              # srovnání před/po
python docs/build_docs.py                                        # dokumentace (HTML → PDF)
```

Bez `--max-train` se trénuje na celé trénovací sadě (≈1,08 M vět). Na GPU v Google Colabu
k tomu slouží [notebooks/colab_train.ipynb](notebooks/colab_train.ipynb).

## Použití modelu

```bash
python -m src.predict --model bilstm_mix2 --lm "napis mi, az budes doma"
echo "Ze by to byl uz konec?" | python -m src.predict --model bilstm
```

```python
from src.predict import load_model
model = load_model("transformer", "cpu")
model.restore("Prilis zlutoucky kun upel dabelske ody.")
```

## Webová ukázka

Backend (FastAPI, `app/server.py`) počítá predikce, frontend (Next.js + React + TypeScript + Tailwind CSS + shadcn/ui, `frontend/`)
je uživatelské rozhraní. Spouštějí se ve dvou terminálech:

```bash
uvicorn app.server:app --port 8000
```

```bash
cd frontend && npm install && npm run dev
```

Pak otevřít <http://localhost:3000>. Next.js přeposílá `/restore` a `/api/models` na backend
(adresu lze změnit proměnnou `BACKEND_URL`, výchozí `http://127.0.0.1:8000`).
API: `POST /restore` s JSON `{"text": "...", "model": "transformer"}`, dokumentace API na `/docs`.
Produkční verze frontendu: `npm run build && npm run start`.
Další komponenty shadcn/ui se přidávají příkazem `npx shadcn@latest add <název>` (ve složce `frontend/`).

## Struktura

```
data/raw/                 stažený Parquet (necommitovat)
data/processed/           train/val/test.txt (jedna věta na řádek), stats.json
data/ood/                 vlastní věty mimo doménu (zprávy, neformální zprávy)
src/data/download.py      stažení, čištění, dělení na věty, rozdělení 90/5/5 podle článků
src/data/strip.py         odstranění diakritiky, třídy znaků
src/data/dataset.py       slovník znaků, PyTorch Dataset, dávkování podle délky
src/models/               dictionary.py, bilstm.py, transformer.py
src/train.py              trénink (AdamW, warmup + cosine, early stopping, fp16)
src/evaluate.py           metriky, rychlost, rozbor chyb, grafy
src/predict.py            použití modelu na libovolný text
src/lm.py                 slovní trigramový model a Viterbiho dekódování
src/data/lm_corpus.py     další text Wikipedie pro jazykový model
checkpoints/              natrénované modely
experiments/results/      metrics.json, errors.json, *_history.json, grafy
experiments/logs/         logy tréninku
notebooks/analysis.ipynb  grafy a rozbor chyb
app/server.py             backend webové ukázky (FastAPI)
frontend/                 frontend webové ukázky (Next.js, React, TypeScript, Tailwind CSS, shadcn/ui)
docs/                     dokumentace (LaTeX → PDF)
```

## Data a licence

Trénovací text pochází z české Wikipedie (dataset `wikimedia/wikipedia`, verze 20231101.cs,
licence CC BY-SA 4.0). Hovorový text pochází z českých filmových titulků OpenSubtitles 2018 z korpusu OPUS
(P. Lison a J. Tiedemann, 2016). Věty mimo doménu v `data/ood/` jsou vlastní.
