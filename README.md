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
| BiLSTM 3. kolo + nový jazykový model (kap. 7.7) | 98,82 / 84,6 | 99,15 / 92,6 | 99,69 / 97,5 | 99,52 / 95,0 |

Podrobnosti jsou v kap. 7.6 dokumentace.

### Sedm typů textu a 3. kolo

Abychom věděli, jak model funguje i mimo Wikipedii a titulky, přidali jsme pět testovacích sad po 10 000 vět:
zpravodajství (WMT News Crawl 2024), web (FineWeb-2), parlament (Europarl), právo (JRC-Acquis) a přednášky (TED2020).
Testuje se přes REST API webové aplikace (`experiments/stress_test.py`). Ze stejných zdrojů jsme stáhli další text
(bez vět shodných s testem), sítě dotrénovali na směsi 1,3 mil. vět (`data/mixed3`) a znovu postavili jazykový model
(1,24 mil. slov, 18,5 mil. trigramů; váha λ = 0,8 vyladěná na validaci, `experiments/tune_lm.py`).
Přesnost na slova / **podíl vět bez jediné chyby** [%] (20 000 vět Wikipedie a titulků, 10 000 vět ostatních sad;
v obou kolech tytéž věty):

| model | Wikipedie | titulky | zprávy | web | parlament | právo | přednášky |
|---|---:|---:|---:|---:|---:|---:|---:|
| Slovník (Wiki + titulky) | 95,83 / 56,9 | 96,88 / 73,8 | 95,63 / 54,6 | 95,02 / 51,9 | 95,73 / 47,9 | 94,38 / 38,1 | 96,19 / 63,8 |
| BiLSTM 2. kolo + starší jazykový model | 98,76 / 84,1 | 99,17 / 92,5 | 98,57 / 81,5 | 98,14 / 78,2 | 98,95 / 82,8 | 98,38 / 76,2 | 98,83 / 86,6 |
| Transformer 2. kolo + starší jazykový model | 98,54 / 81,3 | 99,09 / 91,8 | 98,28 / 78,5 | 97,78 / 74,9 | 98,58 / 78,0 | 98,02 / 71,5 | 98,54 / 83,6 |
| Transformer 3. kolo + nový jazykový model | 98,57 / 81,8 | 99,09 / 91,8 | 98,67 / 82,8 | 98,25 / 79,7 | 99,16 / 86,4 | 99,13 / 86,1 | 98,76 / 85,7 |
| **BiLSTM 3. kolo + nový jazykový model** | **98,84 / 85,0** | **99,19 / 92,7** | **98,96 / 86,3** | **98,55 / 82,5** | **99,39 / 89,7** | **99,30 / 88,6** | **99,02 / 88,6** |
| BiLSTM 3. kolo, tolerantní měření | 98,88 / 85,6 | 99,27 / 93,1 | 99,00 / 86,8 | 98,64 / 83,1 | 99,39 / 89,8 | 99,31 / 88,7 | 99,05 / 88,9 |

Tolerantní měření (`src/tolerant.py`) nepočítá jako chyby pravopisné dublety (*sezona/sezóna*) a chyby v referenčním textu
(reference bez diakritiky, kterou kontrola pravopisu neuzná, např. *servitky* místo *servítky*); zvedne přesnost jen
o desetiny bodu, takže zbývající chyby jsou skutečné. Jsou to hlavně tvary, o kterých rozhoduje význam věty:
*ji/jí*, *jejich/jejích*, *článku/článků*, *považuji/považují* a vlastní jména. Pro srovnání: nejlepší publikovaný
systém pro češtinu (doladěný BERT, Náplava a kol. 2021) má na Wikipedii 99,22 % slov. 98 % bezchybných vět by při
15–20 slovech na větu vyžadovalo asi 99,9 % slov.

Podrobnosti jsou v kap. 7.7 dokumentace.

### RobeCzech jako rozhodčí

Síť po znacích ani trigramový model nerozumějí větě (*napis kdy ti to vyhovuje* → *nápis* místo *napiš*). U nejistých
slov se proto ptáme předtrénovaného českého modelu [RobeCzech](https://huggingface.co/ufal/robeczech-base)
(ÚFAL, 125 mil. parametrů, `src/judge.py`): slovo zamaskujeme a model podle celé věty ohodnotí jeho skutečné tvary.
Hranice nejistoty a váha jsou vyladěné na validaci (`experiments/tune_judge.py`). Slova / věty bez chyby [%] na
stejném testu jako výše:

| model | Wikipedie | titulky | zprávy | web | parlament | právo | přednášky |
|---|---:|---:|---:|---:|---:|---:|---:|
| BiLSTM 3. kolo + jazykový model | 98,84 / 85,0 | 99,19 / 92,7 | 98,96 / 86,3 | 98,55 / 82,5 | 99,39 / 89,7 | 99,30 / 88,6 | 99,02 / 88,6 |
| **+ RobeCzech jako rozhodčí** | **99,15 / 88,8** | **99,22 / 93,0** | **99,37 / 91,4** | **98,94 / 87,2** | **99,64 / 93,8** | **99,53 / 92,2** | **99,33 / 92,1** |
| + RobeCzech, tolerantní měření | 99,20 / 89,4 | 99,31 / 93,5 | 99,41 / 91,8 | 99,04 / 87,9 | 99,64 / 93,8 | 99,54 / 92,3 | 99,37 / 92,5 |

Celkem opravil 5 061 slov a 1 502 zkazil. Medián doby na větu na CPU stoupl z 9 na 44 ms. RobeCzech mohl část Wikipedie
a webu vidět při svém předtrénování; zprávy z roku 2024 ne, a zlepšení je tam stejně výrazné.

Model se necommituje. Bez něj aplikace funguje dál a nabídne samotný BiLSTM; s ním je výchozí volbou „BiLSTM + RobeCzech“:

```bash
pip install -e ".[judge]"
python -m src.judge --download        # ~500 MB → checkpoints/robeczech/
python -m src.predict --model bilstm_mix3 --judge "napis kdy ti to vyhovuje"
```

Podrobnosti jsou v kap. 7.8 dokumentace.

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
# 3. kolo: dalších pět typů textu (zprávy, web, parlament, právo, přednášky; stáhne se ~200 MB)
python -m src.data.domains --n 10000                             # testovací sady → data/domains/*.txt
python -m src.data.domains --train                               # trénovací a validační data → data/domains/train, val
python -m src.data.mix --wiki 180799 --wiki-offset 900000 --subs 300000 --subs-offset 900000 --val 3000 \
  --domains zpravodajstvi=200000,web=200000,parlament=150000,pravo=150000,prednasky=120000 --out data/mixed3
python -m src.train --model bilstm --init checkpoints/bilstm_mix2.pt --data-dir data/mixed3 --tag mix3 --lr 7e-4 --warmup 300 --epochs 2 --amp
python -m src.train --model transformer --init checkpoints/transformer_mix2.pt --data-dir data/mixed3 --tag mix3 --lr 2e-4 --warmup 300 --epochs 1 --amp --max-minutes 200
python -m src.lm --build --domains                               # jazykový model i z nových zdrojů
python -m experiments.tune_lm --model bilstm_mix3 --lams 0.6,0.8,1.0   # váha jazykového modelu
python experiments/finetune_eval.py                              # srovnání před/po
# test 7 typů textu přes REST API (běžící backend + frontend), přísně i tolerantně
python -m experiments.stress_test --n 20000 --out experiments/results/round3_all.json --hyps experiments/results/hyps/round3
python docs/build_docs.py                                        # dokumentace (HTML → PDF)
```

Bez `--max-train` se trénuje na celé trénovací sadě (≈1,08 M vět). Na GPU v Google Colabu
k tomu slouží [notebooks/colab_train.ipynb](notebooks/colab_train.ipynb).

## Použití modelu

```bash
python -m src.predict --model bilstm_mix3 --lm "napis mi, az budes doma"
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

Pak otevřít <http://localhost:3000>. Next.js přeposílá `/restore`, `/api/models` a `/api/suggest` na backend
(adresu lze změnit proměnnou `BACKEND_URL`, výchozí `http://127.0.0.1:8000`).
Prázdné pole nabídne šedě náhodné souvětí bez diakritiky z testovacích dat; klávesa Tab (nebo kliknutí na nápovědu) ho vloží.
API: `POST /restore` s JSON `{"text": "...", "model": "transformer"}`, `GET /api/suggest` (náhodná věta), dokumentace API na `/docs`.
Produkční verze frontendu: `npm run build && npm run start`.
Další komponenty shadcn/ui se přidávají příkazem `npx shadcn@latest add <název>` (ve složce `frontend/`).

### Nasazení na server

Na serveru s Dockerem běží backend a frontend jako dva kontejnery (`deploy/docker-compose.yml`) s omezenou pamětí a procesorem.

**Z GitHubu:** Actions → *Nasadit na server* → *Run workflow*. Nasadí se poslední commit z větve `main`. Server novou verzi sestaví,
spustí a vyzkouší na jedné větě; když nefunguje, vrátí předchozí. Celé to trvá asi 5 minut, web je při výměně zhruba minutu nedostupný.

**Z počítače** (nasadí poslední commit):

```bash
SSH_OPTS="-i ~/.ssh/klic" deploy/deploy.sh root@server
```

**Příprava nového serveru** (jednou, a znovu po změně `docker-compose.yml` nebo `server-deploy.sh`): nahraje nasazovací skript a soubory,
které nejsou v gitu, tedy `checkpoints/robeczech/` (`python -m src.judge --download`) a `data/processed/test.txt`:

```bash
SSH_OPTS="-i ~/.ssh/klic" deploy/deploy.sh --setup root@server
```

Ven nevede žádný port. Návštěvníky přivádí reverzní proxy (např. Caddy) ve společné Docker síti `proxy`
(`docker network create proxy`), která přeposílá doménu na `diakritika-web:3000`.

Action potřebuje v Secrets `DEPLOY_HOST`, `DEPLOY_URL` (veřejná adresa), `DEPLOY_KNOWN_HOSTS` a `DEPLOY_SSH_KEY`. Klíč má na serveru
v `authorized_keys` předponu `restrict,command="/usr/local/bin/diakritika-deploy"`, takže umí jen nasazovat.

## Struktura

```
data/raw/                 stažený Parquet (necommitovat)
data/processed/           train/val/test.txt (jedna věta na řádek), stats.json
data/ood/                 vlastní věty mimo doménu (zprávy, neformální zprávy)
data/domains/             testovací sady dalších pěti typů textu (po 10 000 vět), stats.json
src/data/download.py      stažení, čištění, dělení na věty, rozdělení 90/5/5 podle článků
src/data/strip.py         odstranění diakritiky, třídy znaků
src/data/dataset.py       slovník znaků, PyTorch Dataset, dávkování podle délky
src/models/               dictionary.py, bilstm.py, transformer.py
src/train.py              trénink (AdamW, warmup + cosine, early stopping, fp16)
src/evaluate.py           metriky, rychlost, rozbor chyb, grafy
src/predict.py            použití modelu na libovolný text
src/lm.py                 slovní trigramový model a Viterbiho dekódování
src/data/lm_corpus.py     další text Wikipedie pro jazykový model
src/data/domains.py       stažení a příprava zpráv, webu, parlamentu, práva a přednášek
src/data/mix.py           směsi dat pro dotrénování
src/judge.py              RobeCzech jako rozhodčí u nejistých slov
src/tolerant.py           tolerantní měření (pravopisné dublety, chyby v referenci)
tools/spellcheck_cs.swift kontrola pravopisu macOS (pro tolerantní měření)
experiments/stress_test.py  test přes REST API na 7 typech textu
experiments/tune_lm.py    ladění váhy jazykového modelu
experiments/tune_judge.py ladění rozhodčího, co opravil a zkazil
checkpoints/              natrénované modely
experiments/results/      metrics.json, errors.json, *_history.json, grafy
experiments/logs/         logy tréninku
notebooks/analysis.ipynb  grafy a rozbor chyb
app/server.py             backend webové ukázky (FastAPI)
frontend/                 frontend webové ukázky (Next.js, React, TypeScript, Tailwind CSS, shadcn/ui)
deploy/                   nasazení ukázky na server (Docker), spouští ho .github/workflows/deploy.yml
docs/                     dokumentace (build_docs.py → HTML → PDF)
```

## Data a licence

Trénovací text pochází z české Wikipedie (dataset `wikimedia/wikipedia`, verze 20231101.cs,
licence CC BY-SA 4.0). Hovorový text pochází z českých filmových titulků OpenSubtitles 2018 z korpusu OPUS
(P. Lison a J. Tiedemann, 2016). Věty mimo doménu v `data/ood/` jsou vlastní.

Další typy textu v `data/domains/` (3. kolo): zpravodajství z WMT News Crawl 2024 (pro výzkumné účely),
web z FineWeb-2 (`ces_Latn`, ODC-By 1.0, podmínky Common Crawl), parlament z Europarl v8, právo z JRC-Acquis 3.0
(© Evropská unie, opakované použití povoleno s uvedením zdroje) a přednášky z TED2020 (CC BY-NC-ND 4.0);
Europarl, JRC-Acquis a TED2020 pocházejí z korpusu OPUS (J. Tiedemann, 2012).

Model RobeCzech (M. Straka a kol., 2021) má licenci CC BY-NC-SA 4.0 (jen nekomerční použití) a není součástí repozitáře.
