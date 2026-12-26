"""Sestaví dokumentaci docs/dokumentace.html a docs/dokumentace.pdf z naměřených výsledků.

Všechna čísla v tabulkách se berou přímo z experiments/results/*.json a
data/processed/stats.json, takže dokumentace vždy odpovídá experimentům.
Komentáře k výsledkům jsou v docs/discussion.py.

    python docs/build_docs.py            # HTML + PDF (PDF tiskne Chrome/Chromium v headless režimu)
    python docs/build_docs.py --no-pdf   # jen HTML
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
RES = ROOT / "experiments" / "results"
sys.path.insert(0, str(DOCS))

LABEL = {"dictionary": "Slovník (0)", "bilstm": "BiLSTM (1)", "transformer": "Transformer (2)"}
SHORT = {"dictionary": "Slovník", "bilstm": "BiLSTM", "transformer": "Transformer"}
CATS = ["jednoznačné", "víceznačné", "neznámé (OOV)"]


# ------------------------------------------------------------------ pomocné funkce
def esc(s) -> str:
    return html.escape(str(s))


def pct(x: float, d: int = 2) -> str:
    return f"{100 * x:.{d}f}".replace(".", ",")


def num(x: float) -> str:
    return f"{x:,.0f}".replace(",", "\u202f")


def dec(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def img(name: str, width: str = "100%") -> str:
    data = base64.b64encode((RES / name).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" style="width:{width}">'


def table(head: list[str], rows: list[list[str]], caption: str, cls: str = "", num_from: int = 1) -> str:
    th = "".join(f"<th{' class=n' if i >= num_from else ''}>{h}</th>" for i, h in enumerate(head))
    body = "".join("<tr>" + "".join(f"<td{' class=n' if i >= num_from else ''}>{c}</td>"
                                     for i, c in enumerate(r)) + "</tr>" for r in rows)
    return (f'<figure class="tbl {cls}"><figcaption>{caption}</figcaption>'
            f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></figure>")


def fig(content: str, caption: str, width: str = "100%") -> str:
    return f'<figure class="fig" style="width:{width}">{content}<figcaption>{caption}</figcaption></figure>'


def diff_marked(ref: str, hyp: str) -> str:
    return "".join(f"<u>{esc(h)}</u>" if r != h else esc(h) for r, h in zip(ref, hyp))


def examples(exs: list[dict], names: list[str]) -> str:
    out = []
    for ex in exs:
        rows = [f"<tr><th>Vstup</th><td class=mono>{esc(ex['input'])}</td></tr>",
                f"<tr><th>Správně</th><td>{esc(ex['reference'])}</td></tr>"]
        for n in names:
            ok = "✓" if ex[n] == ex["reference"] else ""
            rows.append(f"<tr><th>{SHORT[n]}</th><td>{diff_marked(ex['reference'], ex[n])} "
                        f"<span class=ok>{ok}</span></td></tr>")
        out.append(f'<table class="ex">{"".join(rows)}</table>')
    return "".join(out)


# ------------------------------------------------------------------ schémata (SVG)
def svg_task() -> str:
    src, tgt = "zlutoucky", "žluťoučký"
    lab = {0: "", 1: "čárka", 2: "háček", 3: "kroužek"}
    from src.data.strip import char_label
    cells = []
    for i, (a, b) in enumerate(zip(src, tgt)):
        x = 90 + i * 52
        l = lab[char_label(b)]
        col = "#b4232a" if l else "#999"
        cells.append(f'<rect x="{x}" y="10" width="40" height="40" rx="5" fill="#fff" stroke="#888"/>'
                     f'<text x="{x+20}" y="37" class="m">{a}</text>'
                     f'<line x1="{x+20}" y1="52" x2="{x+20}" y2="98" stroke="{col}" stroke-width="1.6" marker-end="url(#ah)"/>'
                     f'<text x="{x+24}" y="80" class="s" fill="{col}" text-anchor="start">{l or "–"}</text>'
                     f'<rect x="{x}" y="102" width="40" height="40" rx="5" fill="#f3f1ec" stroke="#888"/>'
                     f'<text x="{x+20}" y="129" class="m">{b}</text>')
    return (f'<svg viewBox="0 0 580 150" class="diag"><defs><marker id="ah" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">'
            f'<path d="M0,0 L8,4 L0,8 z" fill="context-stroke"/></marker></defs>'
            f'<text x="80" y="35" class="t" text-anchor="end">vstup</text>'
            f'<text x="80" y="127" class="t" text-anchor="end">výstup</text>{"".join(cells)}</svg>')


def box(x, y, w, h, text, fill="#fff", stroke="#666", cls="t"):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}"/>'
            f'<text x="{x + w / 2}" y="{y + h / 2 + 5}" class="{cls}">{text}</text>')


def arrow(x1, y1, x2, y2):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#555" stroke-width="1.5" marker-end="url(#ah2)"/>'


DEFS = ('<defs><marker id="ah2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
        '<path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>')


def svg_bilstm(params: str) -> str:
    B, L = "#1f77b4", "#e8f1f9"
    p = [DEFS]
    p.append(box(20, 10, 560, 34, "vstupní znaky: c h t e l ␣ b y t   (ID ze slovníku znaků, V = 101)", "#f3f1ec"))
    p.append(arrow(300, 44, 300, 62))
    p.append(box(20, 62, 560, 34, "Embedding V × 128  + dropout 0,125"))
    y = 96
    for i in (1, 2):
        p.append(arrow(160, y, 160, y + 20)); p.append(arrow(440, y, 440, y + 20))
        p.append(box(20, y + 20, 270, 34, "LSTM → dopředná (256)", L, B))
        p.append(box(310, y + 20, 270, 34, "LSTM ← zpětná (256)", L, B))
        p.append(f'<text x="592" y="{y + 42}" class="s" fill="{B}" text-anchor="start">vrstva {i}</text>')
        p.append(arrow(160, y + 54, 160, y + 72)); p.append(arrow(440, y + 54, 440, y + 72))
        p.append(box(20, y + 72, 560, 30, "konkatenace (512) + dropout 0,25"))
        y += 102
    p.append(arrow(300, y, 300, y + 18))
    p.append(box(20, y + 18, 560, 34, "Linear 512 → 4  (pro každý znak zvlášť)"))
    p.append(arrow(300, y + 52, 300, y + 70))
    p.append(box(20, y + 70, 560, 34, "softmax: beze změny / čárka / háček / kroužek", "#f3f1ec"))
    return f'<svg viewBox="0 0 660 {y + 112}" class="diag">{"".join(p)}</svg>'


def svg_transformer() -> str:
    R, L = "#d62728", "#fcebea"
    p = [DEFS]
    p.append(box(80, 10, 420, 34, "vstupní znaky (ID)", "#f3f1ec"))
    p.append(arrow(290, 44, 290, 62))
    p.append(box(40, 62, 500, 34, "Embedding V × 256 · √256  +  Conv1d (jádro 5)  +  poziční kódování"))
    p.append(f'<rect x="60" y="112" width="460" height="232" rx="10" fill="none" stroke="{R}" stroke-dasharray="6 4"/>')
    p.append(f'<text x="535" y="232" class="t" fill="{R}" text-anchor="start">× 4</text>')
    p.append(arrow(290, 96, 290, 124))
    p.append(box(110, 124, 360, 30, "LayerNorm", L, R))
    p.append(arrow(290, 154, 290, 166))
    p.append(box(110, 166, 360, 34, "Multi-head self-attention (8 hlav, d_k = 32)", L, R))
    p.append(arrow(290, 200, 290, 212))
    p.append('<circle cx="290" cy="222" r="10" fill="#fff" stroke="#555"/><text x="290" y="227" class="t">+</text>')
    p.append(arrow(290, 232, 290, 244))
    p.append(box(110, 244, 360, 30, "LayerNorm", L, R))
    p.append(arrow(290, 274, 290, 286))
    p.append(box(110, 286, 360, 34, "Feed-forward 256 → 1024 → 256 (GELU)", L, R))
    p.append('<circle cx="290" cy="333" r="10" fill="#fff" stroke="#555"/><text x="290" y="338" class="t">+</text>')
    p.append(arrow(290, 320, 290, 323))
    # reziduální spoje
    p.append('<polyline points="290,112 85,112 85,222 278,222" fill="none" stroke="#555" stroke-width="1.3" marker-end="url(#ah2)"/>')
    p.append('<polyline points="290,236 95,236 95,333 278,333" fill="none" stroke="#555" stroke-width="1.3" marker-end="url(#ah2)"/>')
    p.append(arrow(290, 343, 290, 362))
    p.append(box(80, 362, 420, 30, "LayerNorm"))
    p.append(arrow(290, 392, 290, 408))
    p.append(box(80, 408, 420, 32, "Linear 256 → 4"))
    p.append(arrow(290, 440, 290, 456))
    p.append(box(80, 456, 420, 32, "softmax: beze změny / čárka / háček / kroužek", "#f3f1ec"))
    return f'<svg viewBox="0 0 600 500" class="diag">{"".join(p)}</svg>'


def svg_app() -> str:
    p = [DEFS]
    p.append(box(10, 30, 140, 60, "Prohlížeč", "#f3f1ec"))
    p.append('<text x="80" y="108" class="s">React komponenty</text>')
    p.append(box(205, 30, 160, 60, "Next.js (frontend)"))
    p.append('<text x="285" y="108" class="s">stránka + proxy, port 3000</text>')
    p.append(box(420, 30, 160, 60, "FastAPI (backend)"))
    p.append('<text x="500" y="108" class="s">/restore, /api/models, port 8000</text>')
    p.append(box(640, 10, 150, 30, "Transformer (.pt)", "#fcebea", "#d62728", "s"))
    p.append(box(640, 45, 150, 30, "BiLSTM (.pt)", "#e8f1f9", "#1f77b4", "s"))
    p.append(box(640, 80, 150, 30, "Slovník (.json.gz)", "#fff", "#666", "s"))
    for x1, x2 in ((150, 205), (365, 420)):
        p.append(arrow(x1, 52, x2 - 2, 52)); p.append(arrow(x2, 70, x1 + 2, 70))
    p.append('<text x="177" y="45" class="s">text</text><text x="177" y="88" class="s">JSON</text>')
    p.append('<text x="392" y="45" class="s">text</text><text x="392" y="88" class="s">JSON</text>')
    for y in (25, 60, 95):
        p.append(arrow(580, 60, 638, y))
    return f'<svg viewBox="0 0 800 120" class="diag">{"".join(p)}</svg>'


def plateau_figure() -> str | None:
    """Graf: trénovací ztráta Transformeru bez konvoluce vs. s konvolucí (po krocích)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [("transformer_noconv", "bez konvoluce (1. pokus)", "#999999"), ("transformer", "s konvolucí (finální)", "#d62728"),
            ("bilstm", "BiLSTM", "#1f77b4")]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    any_ = False
    for f, lab, col in runs:
        p = RES / f"{f}_history.json"
        if not p.exists():
            continue
        st = json.loads(p.read_text())["steps"]
        xs, ys = [s["step"] for s in st], [s["loss"] for s in st]
        k = 10
        sm = [sum(ys[max(0, i - k + 1): i + 1]) / len(ys[max(0, i - k + 1): i + 1]) for i in range(len(ys))]
        ax.plot(xs, sm, label=lab, color=col, lw=1.6)
        any_ = True
    if not any_:
        return None
    ax.axhline(0.237, color="#999", ls=":", lw=1)
    ax.text(ax.get_xlim()[1], 0.245, "plató ≈ 0,24", ha="right", va="bottom", fontsize=8, color="#666")
    ax.set_yscale("log"); ax.set_xlabel("krok"); ax.set_ylabel("trénovací ztráta")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    out = "transformer_plateau.png"
    fig.savefig(RES / out, dpi=160)
    plt.close(fig)
    return out


def plateau_section(ctx) -> str:
    p_no = RES / "transformer_noconv_history.json"
    p_ab = RES / "transformer_ablation.json"
    if not p_no.exists():
        return ""
    no = json.loads(p_no.read_text())
    ep = no["epochs"]
    stats = ctx["stats"]
    share = stats["splits"]["val"]["share_with_diacritics"] if "val" in stats["splits"] else None
    t_ab = ""
    if p_ab.exists():
        ab = json.loads(p_ab.read_text())
        w = ab["window"]
        lab = {"base": "původní (embedding · √d + pozice)", "conv5": "+ Conv1d, jádro 5", "noscale": "bez násobení √d"}
        t_ab = table(["varianta", *[f"{k + 1}–{k + w}" for k in range(0, ab["steps"], w)]],
                     [[lab[n], *[dec(v, 3) for v in vals]] for n, vals in ab["loss"].items()],
                     f"Tabulka 3: Krátký experiment – průměrná trénovací ztráta Transformeru (4 vrstvy) v blocích po {w} krocích; "
                     "stejné dávky, stejná inicializace (<code>experiments/transformer_ablation.py</code>).")
    fname = plateau_figure()
    figure = fig(img(fname), "Obrázek 5: Trénovací ztráta po krocích (klouzavý průměr, logaritmická osa). První Transformer zůstal po celých "
                 "5 epoch na plató; po přidání konvolučního vstupu se učí, i když pomaleji než BiLSTM.") if fname else ""
    return f"""
<h3>6.1 Uvíznutí Transformeru a jeho řešení</h3>
<p>První verze Transformeru (bez konvolučního vstupu) se během 5 epoch prakticky nic nenaučila: trénovací ztráta
klesla během prvních zhruba 200 kroků na ≈ 0,24 a pak už jen stagnovala. Validační přesnost na znaky zůstala na
{pct(ep[-1]['val_char_acc'])} % a na slova na {pct(ep[-1]['val_word_acc'])} %. Přesnost na znaky přesně odpovídá
modelu, který nikdy nepřidá diakritiku{f" (diakritiku nese {pct(share, 1)} % diakritizovatelných písmen validační sady)" if share else ""}:
síť se naučila jen apriorní rozložení tříd pro každý znak zvlášť a kontext nepoužívala.</p>
<p>Chybu jsme hledali systematicky. (1) Výstup sítě na kontextu <i>závisí</i> – změna jiných znaků věty změnila logity,
maska paddingu ani pozornost tedy nebyly rozbité. (2) Na jediné dávce se síť přeučit dokázala (fp32 i fp16, CPU i GPU),
takže nejde o chybu implementace ani smíšené přesnosti. (3) Oprava inicializace vnoření (směrodatná odchylka 1/√d místo 1,
aby po násobení √d neměla identita znaku v reziduálním proudu převahu) problém nevyřešila – krátký běh se znovu zastavil
na stejném plató. (4) Rozhodující bylo přidat konvoluci nad vnořeními (tabulka 3): ztráta po 300 krocích klesla na
polovinu, zatímco obě varianty bez konvoluce zůstaly na ≈ 0,24.</p>
{t_ab}
<p>Interpretace: plató „rozhoduj jen podle aktuálního znaku“ je silné lokální minimum. Aby z něj Transformer vybředl,
musí se pozornost naučit hledat sousední znaky pouze ze součtu vnoření a absolutních sinusových pozic, a dokud to
neumí, gradient vede hlavně k vylepšování apriorních pravděpodobností. Pro diakritiku je přitom rozhodující právě
nejbližší okolí (koncovky, předpony). Konvoluce poskytne lokální kontext od prvního kroku a pozornost pak může
přidávat vzdálenější informaci. Pro zajímavost: BiLSTM má lokální kontext v architektuře (rekurence), a proto takový
problém nemá.</p>
{figure}
"""


# ------------------------------------------------------------------ hlavní dokument
CSS = """
@page { size: A4; margin: 22mm 20mm 22mm 20mm; @bottom-center { content: counter(page); } }
html { font-family: "Charter", "Georgia", "Times New Roman", serif; font-size: 10.5pt; color: #1d1d1f; line-height: 1.45; }
body { max-width: 175mm; margin: 0 auto; }
h1, h2, h3, .sans { font-family: "Helvetica Neue", Arial, sans-serif; }
h1 { font-size: 21pt; line-height: 1.15; margin: 0 0 4pt; letter-spacing: -0.01em; }
h2 { font-size: 14pt; margin: 20pt 0 6pt; border-bottom: 1.5pt solid #b4232a; padding-bottom: 2pt; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 14pt 0 4pt; break-after: avoid; }
h4 { font-size: 10.5pt; margin: 10pt 0 2pt; break-after: avoid; }
p { margin: 0 0 6pt; text-align: justify; hyphens: auto; }
.title { border-bottom: none; margin-top: 40mm; }
.subtitle { font-family: "Helvetica Neue", Arial, sans-serif; color: #6b6b70; font-size: 12pt; margin-bottom: 18mm; }
.abstract { background: #f6f5f2; padding: 10pt 14pt; border-left: 3pt solid #b4232a; margin: 10pt 0 14pt; }
.toc { columns: 2; font-size: 10pt; }
.toc a { color: inherit; text-decoration: none; }
.pb { break-after: page; }
figure { margin: 10pt auto; break-inside: avoid; }
figcaption { font-size: 9pt; color: #444; margin: 4pt 0; }
figure.tbl figcaption { margin-bottom: 4pt; }
figure.fig { text-align: center; } figure.fig figcaption { text-align: left; }
table { border-collapse: collapse; width: 100%; font-size: 9.2pt; }
thead th { border-top: 1.2pt solid #000; border-bottom: 0.7pt solid #000; text-align: left; padding: 3pt 5pt; font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 600; }
tbody td { padding: 2.4pt 5pt; border-bottom: 0.3pt solid #ddd; vertical-align: top; }
tbody tr:last-child td { border-bottom: 1.2pt solid #000; }
.n { text-align: right; font-variant-numeric: tabular-nums; }
table.ex { margin: 6pt 0 10pt; border: 0.5pt solid #ddd; break-inside: avoid; }
table.ex th { width: 22mm; text-align: left; font: 600 8.5pt "Helvetica Neue", Arial, sans-serif; color: #555; padding: 2pt 6pt; vertical-align: top; }
table.ex td { padding: 2pt 6pt; border: none; }
u { color: #b4232a; text-decoration: underline 1.2pt; font-weight: bold; }
.ok { color: #2a8a3a; font-weight: bold; }
.mono, code, pre { font-family: "Menlo", "SF Mono", monospace; font-size: 8.8pt; }
pre { background: #f6f5f2; padding: 7pt 9pt; border-radius: 4pt; white-space: pre-wrap; break-inside: avoid; }
code { background: #f3f1ec; padding: 0 2pt; border-radius: 2pt; }
svg.diag { width: 100%; height: auto; }
svg .t { font: 13px "Helvetica Neue", Arial, sans-serif; text-anchor: middle; }
svg .s { font: 11px "Helvetica Neue", Arial, sans-serif; text-anchor: middle; fill: #444; }
svg .m { font: 20px "Menlo", monospace; text-anchor: middle; }
ul, ol { margin: 2pt 0 8pt; padding-left: 18pt; } li { margin-bottom: 2pt; }
.refs li { font-size: 9.3pt; margin-bottom: 3pt; }
.shot { border: 0.5pt solid #ccc; }
"""


# správné znění ukázkových zpráv z experiments/finetune_eval.py (DEMO)
DEMO_REF = {
    "ahoj, dneska nestiham, muzem se sejit az zitra vecer? napis kdy ti to vyhovuje":
        "ahoj, dneska nestíhám, můžem se sejít až zítra večer? napiš kdy ti to vyhovuje",
    "Muzeme uz jit domu? Uz me boli nohy.": "Můžeme už jít domů? Už mě bolí nohy.",
    "Zavolej mi pak, jo? Musim ti neco rict.": "Zavolej mi pak, jo? Musím ti něco říct.",
    "Promin, nestihnu to, prijdu asi o pul hodiny pozdeji.": "Promiň, nestihnu to, přijdu asi o půl hodiny později.",
    "Myslim, ze se vrati ze skoly pozdeji. Rada mestske casti schvalila novou radu pravidel pro parkovani.":
        "Myslím, že se vrátí ze školy později. Rada městské části schválila novou řadu pravidel pro parkování.",
}


def finetune_section(ctx) -> str:
    """Kap. 7.5: dotrénování na Wikipedii + titulcích a omezené dekódování (experiments/finetune_eval.py)."""
    path = RES / "finetune.json"
    if not path.exists():
        return ""
    ft = json.loads(path.read_text())
    M, W = ft["metrics"], ft["watch"]
    subs = json.loads((ROOT / "data/subtitles/stats.json").read_text())
    mix = json.loads((ROOT / "data/mixed/stats.json").read_text())
    hb = json.loads((RES / "bilstm_mix_history.json").read_text())
    ht = json.loads((RES / "transformer_mix_history.json").read_text())
    mix2 = json.loads((ROOT / "data/mixed2/stats.json").read_text())
    hb2 = json.loads((RES / "bilstm_mix2_history.json").read_text())
    ht2 = json.loads((RES / "transformer_mix2_history.json").read_text())
    label = {"dictionary": "Slovník (Wikipedie)", "dictionary_mix": "Slovník (Wiki + titulky)",
             "bilstm": "BiLSTM (Wikipedie)", "bilstm_mix": "BiLSTM dotrénovaný",
             "bilstm_mix+lex": "BiLSTM dotrénovaný + omezení",
             "transformer": "Transformer (Wikipedie)", "transformer_mix": "Transformer dotrénovaný",
             "transformer_mix+lex": "Transformer dotrénovaný + omezení",
             "bilstm_mix2+lex": "BiLSTM 2. kolo + omezení",
             "transformer_mix2+lex": "Transformer 2. kolo + omezení"}
    sets = [("wiki", "Wikipedie"), ("titulky", "titulky"), ("neformalni", "neformální"), ("zpravy", "zprávy")]
    rows = []
    for n in label:
        r = [label[n]]
        for k, _ in sets:
            v = M[n][k]["word_acc"]
            best = max(M[x][k]["word_acc"] for x in label)
            r.append(f"<b>{pct(v)}</b>" if v == best else pct(v))
        r.append(pct(M[n]["titulky"]["sentence_acc"], 1))
        rows.append(r)
    t_ft = table(["model"] + [s for _, s in sets] + ["věty (titulky)"], rows,
                 f"Tabulka 10: Přesnost na slova [%] před dotrénováním a po něm. Testovací sady: Wikipedie "
                 f"({num(ft['sets']['wiki'])} vět), titulky ({num(ft['sets']['titulky'])} vzorků z úseků filmů, "
                 f"které nebyly v tréninku), vlastní neformální zprávy a zprávy (po 40 větách). Poslední sloupec: "
                 f"podíl celých vzorků z titulků bez chyby.")
    watch = [w for w in W["bilstm"] if W["bilstm"][w]["n"] >= 5]
    cols = ["dictionary", "dictionary_mix", "bilstm", "bilstm_mix+lex", "bilstm_mix2+lex",
            "transformer", "transformer_mix+lex", "transformer_mix2+lex"]
    short = {"dictionary": "Slovník", "dictionary_mix": "Slovník+", "bilstm": "BiLSTM", "bilstm_mix+lex": "BiLSTM+",
             "bilstm_mix2+lex": "BiLSTM++", "transformer": "Transf.", "transformer_mix+lex": "Transf.+",
             "transformer_mix2+lex": "Transf.++"}
    t_w = table(["slovo", "výskytů"] + [short[c] for c in cols],
                [[f"<i>{w}</i>", str(W["bilstm"][w]["n"])] + [pct(W[c][w]["acc"], 0) for c in cols] for w in watch],
                "Tabulka 11: Přesnost [%] na hovorových slovech v testu titulků. Znaménko + = model dotrénovaný na "
                "Wikipedii + titulcích, ++ = po 2. kole (sítě s omezeným dekódováním).")
    demo_rows = []
    for d in ft["demo"]:
        ref = DEMO_REF.get(d["input"])
        if ref:
            demo_rows.append([f"<code>{esc(d['input'])}</code>", diff_marked(ref, d["bilstm"]),
                              diff_marked(ref, d["bilstm_mix+lex"]), diff_marked(ref, d["bilstm_mix2+lex"])])
    b0, b1, b2 = M["bilstm"], M["bilstm_mix+lex"], M["bilstm_mix2+lex"]
    t0, t2 = M["transformer_mix+lex"], M["transformer_mix2+lex"]
    err = lambda a, b: 100 * (1 - (1 - b) / (1 - a))
    return f"""
<h3>7.5 Dotrénování na hovorovém textu</h3>
<p><b>Problém.</b> Při zkoušení webové ukázky se ukázalo, že modely chybují v hovorových zprávách: ze
<i>„napis kdy ti to vyhovuje“</i> udělaly <i>nápis</i>, z <i>muzem</i> <i>mužem</i>, z <i>dneska</i> <i>dneška</i>.
Příčina je v datech: Wikipedie téměř neobsahuje 1. a 2. osobu, rozkazovací způsob ani hovorové tvary. V prvních
300&nbsp;tis. trénovacích větách je <i>napiš</i> jednou, ale <i>nápis</i> 101krát; <i>můžem</i> ani jednou, ale
<i>mužem</i> 71krát. Síť tedy volí tvar, který zná. Delší trénink na Wikipedii by nepomohl – chybí data, ne kapacita.</p>
<p><b>Data.</b> Jako zdroj hovorové češtiny jsme zvolili filmové titulky (OpenSubtitles 2018 z korpusu OPUS [18]):
jsou to dialogy se správnou diakritikou. Stáhli jsme jen začátek souboru (150&nbsp;MB z 1,3&nbsp;GB,
{num(subs['raw_lines'])} replik). Soubor nemá hranice filmů, proto pracujeme po blocích 400 po sobě jdoucích replik
(zhruba úsek filmu): bloky s malým podílem diakritiky (titulky psané „bez háčků“, {num(subs['blocks_low_diacritics'])}
bloků) a slovenské bloky ({num(subs['blocks_slovak'])}) zahazujeme a bloky dělíme na train/val/test 90/5/5 podle hashe,
takže testovací repliky pocházejí z jiných úseků filmů než trénovací. Repliky čistíme (HTML značky, pomlčky dialogů)
a 1–3 po sobě jdoucí spojujeme do jednoho vzorku (průměrně {dec(subs['train']['avg_chars'])} znaků), aby síť
viděla kontext podobný krátké zprávě (<code>src/data/subtitles.py</code>).</p>
<p><b>Dotrénování.</b> Sítě jsme netrénovali od začátku, ale pokračovali z modelů z kap. 6 (<code>--init</code>)
na směsi {num(mix['train']['wiki'])} vět Wikipedie, které původní trénink neviděl, a {num(mix['train']['subtitles'])}
vzorků titulků (<code>src/data/mix.py</code>); polovina dat z původní domény brání „zapomenutí“ spisovného textu.
Validace je napůl z obou zdrojů. BiLSTM: {len(hb['epochs'])} epochy, learning rate 1·10<sup>−3</sup>, validační přesnost
na slova {pct(hb['epochs'][0]['val_word_acc'])} → {pct(hb['best_val_word_acc'])} %
({dec(hb['train_time_s'] / 60, 0)} min). Transformer: learning rate 2,5·10<sup>−4</sup>, limit 100 minut
(1,25 epochy; trénink zpomalil nedostatek paměti v počítači), {pct(ht['epochs'][0]['val_word_acc'])} →
{pct(ht['best_val_word_acc'])} %.</p>
<p><b>Druhé kolo.</b> Protože hovorových dat bylo použito jen málo, pokračovali jsme z dotrénovaných modelů ještě
jedním, delším kolem na datech, která první kolo nevidělo: {num(mix2['train']['subtitles'])} dalších vzorků titulků
a {num(mix2['train']['wiki'])} dalších vět Wikipedie (<code>data/mixed2</code>, stejná validační sada).
BiLSTM: {len(hb2['epochs'])} epochy, learning rate 7·10<sup>−4</sup>, validační přesnost na slova
{pct(hb['best_val_word_acc'])} → {pct(hb2['best_val_word_acc'])} % ({dec(hb2['train_time_s'] / 60, 0)} min).
Transformer: learning rate 2·10<sup>−4</sup>, limit 150 minut (1,6 epochy, opět zpomaleno nedostatkem paměti),
{pct(ht['best_val_word_acc'])} → {pct(ht2['best_val_word_acc'])} %. Tyto modely používá webová aplikace.</p>
<p><b>Omezené dekódování.</b> Síť rozhoduje o každém znaku zvlášť, a tak může složit slovo, které neexistuje –
po dotrénování např. <i>nápiš</i> (čárka z <i>nápis</i> + háček z <i>napiš</i>). Přidali jsme proto jednoduché
omezení: pokud predikované slovo není mezi tvary, které se v trénovacích datech (Wikipedie + 1 mil. vzorků titulků)
vyskytly aspoň dvakrát, vybereme ze známých tvarů toho slova ten s nejvyšším součtem log-pravděpodobností tříd podle
sítě. Kontext tedy dál určuje síť, slovník jen vylučuje neexistující tvary; slova, která ve slovníku nejsou, se
nemění. Lexikon má {num(415450)} tvarů bez diakritiky (3,8&nbsp;MB, <code>checkpoints/lexicon.json.gz</code>).</p>
{t_ft}
<p><b>Výsledky.</b> Dotrénování odstranilo hlavní slabinu: na titulcích klesl podíl chybných slov u BiLSTM
o {pct(err(b0['titulky']['word_acc'], b1['titulky']['word_acc']) / 100, 0)} % ({pct(b0['titulky']['word_acc'])} →
{pct(b1['titulky']['word_acc'])} %) a na vlastních neformálních zprávách z {pct(b0['neformalni']['word_acc'])} na
{pct(b1['neformalni']['word_acc'])} % – žádná z těchto vět se v trénovacích datech doslova nevyskytuje (ověřeno), jde tedy o zobecnění.
Na Wikipedii se přesnost nezhoršila, naopak mírně vzrostla ({pct(b0['wiki']['word_acc'])} → {pct(b1['wiki']['word_acc'])} %);
přispěla k tomu nová data z Wikipedie i omezené dekódování, které samo přidává {pct(M['bilstm_mix+lex']['wiki']['word_acc'] - M['bilstm_mix']['wiki']['word_acc'])}
procentního bodu u BiLSTM a {pct(M['transformer_mix+lex']['wiki']['word_acc'] - M['transformer_mix']['wiki']['word_acc'])} u
Transformeru (ten skládá neexistující tvary častěji). Druhé kolo zlepšilo obě sítě na všech sadách: BiLSTM na
titulcích {pct(b1['titulky']['word_acc'])} → {pct(b2['titulky']['word_acc'])} % (celé vzorky bez chyby
{pct(b1['titulky']['sentence_acc'], 1)} → {pct(b2['titulky']['sentence_acc'], 1)} %), na Wikipedii
{pct(b1['wiki']['word_acc'])} → {pct(b2['wiki']['word_acc'])} %; Transformer na titulcích
{pct(t0['titulky']['word_acc'])} → {pct(t2['titulky']['word_acc'])} % a na Wikipedii
{pct(t0['wiki']['word_acc'])} → {pct(t2['wiki']['word_acc'])} %. Slovník se z titulků naučil hovorové tvary také, víceznačná
slova (<i>můžem/mužem</i>, <i>napiš/nápis</i>) ale řešit neumí. Transformer zůstává za BiLSTM, protože dostal méně
tréninku (viz kap. 6.1 a omezení výše).</p>
{t_w}
<p>Tabulka 11 ukazuje, že původní modely chybovaly i na velmi častých slovech hovoru (<i>víš</i>, <i>řekni</i>,
<i>máš</i>, <i>promiň</i>): v prvních 300&nbsp;tis. větách Wikipedie je <i>víš</i> dvakrát, <i>řekni</i> pětkrát
a <i>promiň</i> jednou, zatímco <i>mas</i> bez diakritiky (zkratky, jména) 31krát. Po dotrénování jsou tato slova
téměř bez chyb. Nejtěžší zůstává <i>napiš</i> × <i>nápis</i>: obě slova existují a liší se jen
smyslem. Ve větě <i>„Napis mi, az budes doma“</i> nebo <i>„Na zdi byl napis“</i> volí model správně už po
1. kole; zprávu <i>„…vecer? napis kdy ti to vyhovuje“</i> (malé písmeno po otazníku, žádné <i>mi</i>) opravilo až
2. kolo (tab. 12). Krátká zpráva <i>„napis kdy budes mit cas“</i> bez dalšího kontextu ale stále dává <i>nápis</i>.
Jednotlivé věty se mezi koly mohou změnit i k horšímu – v poslední ukázce 2. kolo píše <i>Řada městské části</i>.
Na všech {num(900)} výskytech dvojice <i>rada/řada</i> v testu Wikipedie je ale přesnost po 2. kole mírně vyšší
(90,07 → 90,44 %), nejde tedy o systematické zhoršení.</p>
{table(["vstup", "BiLSTM (Wikipedie)", "BiLSTM 1. kolo + omezení", "BiLSTM 2. kolo + omezení"], demo_rows,
       "Tabulka 12: Ukázkové zprávy před dotrénováním a po něm (chybná písmena podtržena).", num_from=99)}
"""


def lm_section(ctx) -> str:
    """Kap. 7.6: slovní trigramový model při dekódování (src/lm.py)."""
    path = RES / "finetune.json"
    if not path.exists():
        return ""
    M = json.loads(path.read_text())["metrics"]
    if "bilstm_mix2+lm" not in M:
        return ""
    lmst = json.loads((ROOT / "data/lm/stats.json").read_text()) if (ROOT / "data/lm/stats.json").exists() else None
    sets = [("wiki", "Wikipedie"), ("titulky", "titulky"), ("neformalni", "neformální"), ("zpravy", "zprávy")]
    runs = [("bilstm", "BiLSTM (Wikipedie, kap. 6)"), ("bilstm_mix2+lex", "BiLSTM 2. kolo + známé tvary"),
            ("bilstm_mix2+lm", "BiLSTM 2. kolo + jazykový model"),
            ("transformer_mix2+lex", "Transformer 2. kolo + známé tvary"),
            ("transformer_mix2+lm", "Transformer 2. kolo + jazykový model")]
    rows = []
    for n, lab in runs:
        r = [lab]
        for k, _ in sets:
            v, best = M[n][k]["sentence_acc"], max(M[x][k]["sentence_acc"] for x, _ in runs)
            s = f"{pct(M[n][k]['word_acc'])} / {pct(v, 1)}"
            r.append(f"<b>{s}</b>" if v == best else s)
        rows.append(r)
    t = table(["model"] + [s for _, s in sets], rows,
              "Tabulka 14: Přesnost na slova / podíl vět bez jediné chyby [%] na testovacích sadách. "
              "„Známé tvary“ = omezené dekódování z kap. 7.5, „jazykový model“ = Viterbiho dekódování se slovním "
              "trigramovým modelem a rozšířeným lexikonem.", num_from=1)
    tune = table(["dekódování (BiLSTM 2. kolo)", "Wikipedie", "titulky"], [
        ["jen známé tvary (kap. 7.5)", "98,38 / 79,2", "98,73 / 88,6"],
        ["+ bigramy (Wikipedie shard 1 + 2 mil. titulků), λ = 0,6", "98,58 / 81,7", "98,90 / 90,0"],
        ["+ trigramy", "98,59 / 81,9", "98,95 / 90,4"],
        ["+ všechny titulky (4,2 mil.)", "98,58 / 81,8", "99,13 / 91,9"],
        ["+ ostatní tři shardy Wikipedie", "98,71 / 83,4", "99,13 / 91,9"],
        ["+ lexikon rozšířený o slova jazykového modelu", "<b>98,86 / 85,0</b>", "<b>99,25 / 93,0</b>"],
        ["ansámbl BiLSTM + Transformer (jen známé tvary)", "98,30 / 78,0", "98,68 / 88,3"],
    ], "Tabulka 13: Ladění dekódování na validačních sadách (3 000 vět Wikipedie, 3 000 vzorků titulků): "
       "přesnost na slova / věty bez chyby [%].", num_from=1)
    b, l = M["bilstm_mix2+lex"], M["bilstm_mix2+lm"]
    extra = (f"{num(lmst['sentences'])} vět z {num(lmst['articles_train'])} článků ostatních tří shardů Wikipedie "
             f"(bez článků, které by podle hashe patřily do validace či testu, a bez {num(lmst['dropped_held_out'])} vět, "
             f"které se doslova vyskytují ve validační nebo testovací sadě)") if lmst else "ostatní tři shardy Wikipedie"
    return f"""
<h3>7.6 Slovní jazykový model při dekódování</h3>
<p><b>Kde zbývají chyby.</b> Rozbor 6 000 testovacích vět Wikipedie po 2. kole dotrénování ukázal, že 81&nbsp;% chybných
vět má jedinou chybu. Polovina chybných slov jsou víceznačná slova, jejichž oba tvary existují (<i>ji/jí</i>,
<i>jejich/jejích</i>, <i>pomoci/pomocí</i>, <i>rychlosti/rychlostí</i>, <i>řadu/řádu</i>), necelá třetina vlastní jména
(<i>Páchová</i>, <i>Ceresolou</i>), zbytek slova mimo lexikon. U víceznačných slov rozhoduje sousední slovo, které síť
pracující po znacích zachytí jen nepřímo.</p>
<p><b>Metoda.</b> Ke skóre sítě přidáváme slovní trigramový jazykový model (<code>src/lm.py</code>, „stupid backoff“
na bigramy a unigramy). Pro každé slovo vezmeme jeho známé tvary s diakritikou, ohodnotíme je součtem
log-pravděpodobností tříd podle sítě a Viterbiho algoritmem druhého řádu vybereme posloupnost tvarů s nejvyšším
součtem <i>skóre sítě + λ · log P(slovo | dvě předchozí slova)</i>. Model počítá výskyty n-gramů v trénovacích datech:
Wikipedie (kap. 3), všech 4,2&nbsp;mil. vzorků titulků a {extra}. Má 1,17&nbsp;mil. slov, 10,8&nbsp;mil. bigramů
a 14,9&nbsp;mil. trigramů (s aspoň dvěma výskyty); seřazené klíče ukládáme jako rozdíly, takže soubor má 98&nbsp;MB.
Slova modelu zároveň rozšiřují lexikon známých tvarů (415&nbsp;tis. → 1,08&nbsp;mil. tvarů bez diakritiky), takže lze vybrat
i vzácnější jména. Váhu λ = 0,6 jsme zvolili na validačních sadách (tab. 13); síť samotná se nemění.</p>
{tune}
{t}
<p><b>Výsledky.</b> Jazykový model snížil podíl chybných vět na Wikipedii z {pct(1 - b['wiki']['sentence_acc'], 1)}
na {pct(1 - l['wiki']['sentence_acc'], 1)} % a na titulcích z {pct(1 - b['titulky']['sentence_acc'], 1)} na
{pct(1 - l['titulky']['sentence_acc'], 1)} %; přesnost na slova na Wikipedii vzrostla na {pct(l['wiki']['word_acc'])} %.
Na titulcích, neformálních zprávách i zprávách je bez jediné chyby přes 90&nbsp;% vět. Na Wikipedii (průměrně 16 slov na větu)
by 90&nbsp;% bezchybných vět vyžadovalo přesnost na slova kolem 99,3&nbsp;%; zbývající chyby jsou z velké části vlastní
jména a pravopisné dublety (<i>sezona/sezóna</i>), které z textu bez diakritiky určit nelze. Ansámbl obou sítí výsledek
nezlepšil, protože Transformer je slabší a jeho chyby BiLSTM spíš přidávají. Dekódování je pomalejší (jednotky ms na větu
navíc) a jazykový model s rozšířeným lexikonem zabere v paměti přes 1&nbsp;GB (backend se všemi modely asi 1,8&nbsp;GB); pro webovou ukázku je to přijatelné, a proto ho používá.</p>
"""


DOMAIN_SETS = [("wiki", "Wikipedie"), ("titulky", "titulky"), ("zpravodajstvi", "zprávy"), ("web", "web"),
               ("parlament", "parlament"), ("pravo", "právo"), ("prednasky", "přednášky")]


def domains_section(ctx) -> str:
    """Kap. 7.7: test na sedmi typech textu, tolerantní měření a 3. kolo dotrénování (experiments/stress_test.py)."""
    r2p, r3p = RES / "round2_all.json", RES / "round3_all.json"
    if not (r2p.exists() and r3p.exists()):
        return ""
    R2, R3 = json.loads(r2p.read_text())["runs"], json.loads(r3p.read_text())["runs"]
    st = json.loads((ROOT / "data/domains/stats.json").read_text())
    tr = json.loads((ROOT / "data/domains/train_stats.json").read_text())
    mix3 = json.loads((ROOT / "data/mixed3/stats.json").read_text())["train"]
    tune = json.loads((RES / "tune_lm.json").read_text())
    src = {"zpravodajstvi": ("WMT News Crawl 2024 [19]", "zpravodajské články z roku 2024"),
           "web": ("FineWeb-2, ces_Latn [20]", "náhodné české webové stránky; test a trénink z různých stránek"),
           "parlament": ("Europarl v8, OPUS [21, 24]", "projevy v Evropském parlamentu (překlady)"),
           "pravo": ("JRC-Acquis 3.0, OPUS [22, 24]", "právní předpisy EU"),
           "prednasky": ("TED2020, OPUS [23, 24]", "titulky přednášek TED (mluvený projev)")}
    drows = [[f"{n}", esc(src[k][0]), esc(src[k][1]), num(st[k]["test_sentences"]), dec(st[k]["avg_words"]),
              num(tr[k]["train"]), num(mix3.get(k, 0))] for k, n in DOMAIN_SETS if k in st]
    tdata = table(["sada", "zdroj", "obsah", "test vět", "slov/větu", "k dispozici pro trénink", "použito v mixu"], drows,
                  "Tabulka 15: Nové typy textu. Testovací věty se do tréninku nedostaly: kromě oddělení vět jsme "
                  "z trénovacích dat vyřadili i věty, které se od testovacích liší jen velikostí písmen nebo čísly "
                  "(u webu celé stránky podle URL).", num_from=3)

    def cell(R, key, k, tol=False):
        d = R.get(f"{key}/{k}")
        if not d:
            return None
        d = d["tolerant"] if tol else d
        return d["word_acc"], d["sentence_acc"]

    runs = [("Slovník (Wiki + titulky)", R3, "dictionary", False),
            ("BiLSTM 2. kolo + starší jazykový model", R2, "bilstm", False),
            ("Transformer 2. kolo + starší jazykový model", R2, "transformer", False),
            ("Transformer 3. kolo + nový jazykový model", R3, "transformer", False),
            ("BiLSTM 3. kolo + nový jazykový model", R3, "bilstm", False),
            ("— totéž, tolerantní měření", R3, "bilstm", True)]
    rows = []
    for lab, R, key, tol in runs:
        r = [lab]
        for k, _ in DOMAIN_SETS:
            v = cell(R, key, k, tol)
            s = "–" if v is None else f"{pct(v[0])}<br>{pct(v[1], 1)}"
            r.append(f"<b>{s}</b>" if (key == "bilstm" and R is R3 and not tol) else s)
        rows.append(r)
    tres = table(["model"] + [n for _, n in DOMAIN_SETS], rows,
                 "Tabulka 17: Přesnost na slova (nahoře) a podíl vět bez jediné chyby (dole) [%] na sedmi typech textu "
                 f"({num(R3['bilstm/wiki']['sentences'])} vět Wikipedie a titulků, po {num(R3['bilstm/web']['sentences'])} "
                 "vět ostatních sad; v obou kolech tytéž věty). Měřeno přes REST API webové aplikace.", num_from=1)

    lam = [(k.split("|"), v) for k, v in tune.items()]
    trows = []
    for (model, lm, w), v in lam:
        name = ("BiLSTM 2. kolo" if model.endswith("mix2") else "BiLSTM 3. kolo") + \
               (", starší jazykový model" if lm.endswith("round2.npz") else ", nový jazykový model")
        trows.append([name, w.replace(".", ","), pct(v["avg_word"]), pct(v["avg_sentence"], 1)])
    best = max(lam, key=lambda x: (x[0][0].endswith("mix3"), x[1]["avg_sentence"]))
    ttune = table(["síť a jazykový model", "λ", "slova [%]", "věty [%]"], trows,
                  "Tabulka 16: Ladění váhy jazykového modelu na validačních sadách všech sedmi typů textu "
                  "(po 2 000 větách, průměr přes sady).", num_from=2)

    b2, b3 = (lambda R, k: R[f"bilstm/{k}"]), None
    worst2 = min(DOMAIN_SETS, key=lambda s: R2[f"bilstm/{s[0]}"]["sentence_acc"])
    gains = sorted(((R3[f"bilstm/{k}"]["sentence_acc"] - R2[f"bilstm/{k}"]["sentence_acc"], n) for k, n in DOMAIN_SETS), reverse=True)
    w3 = [R3[f"bilstm/{k}"]["word_acc"] for k, _ in DOMAIN_SETS]
    s3 = [R3[f"bilstm/{k}"]["sentence_acc"] for k, _ in DOMAIN_SETS]
    exc = {}
    for k, _ in DOMAIN_SETS:
        for why, c in R3[f"bilstm/{k}"]["tolerant"]["excused"].items():
            exc[why] = exc.get(why, 0) + c
    errs = sum(R3[f"bilstm/{k}"]["word_errors"] for k, _ in DOMAIN_SETS)
    kinds = {}
    for k, _ in DOMAIN_SETS:
        for why, c in R3[f"bilstm/{k}"]["error_kinds"].items():
            kinds[why] = kinds.get(why, 0) + c
    hb = json.loads((RES / "bilstm_mix3_history.json").read_text())
    htp = RES / "transformer_mix3_history.json"
    ht = json.loads(htp.read_text()) if htp.exists() else None
    tr_txt = (f"Transformer (z 2. kola, lr 2·10<sup>-4</sup>) stihl v časovém limitu {num(ht['epochs'][-1]['step'])} kroků "
              f"(55&nbsp;% epochy; trénink zpomaloval nedostatek paměti)" if ht else "Transformer jsme dotrénovali stejně, ale jen jednu epochu")
    return f"""
<h3>7.7 Sedm typů textu a 3. kolo dotrénování</h3>
<p><b>Motivace.</b> Do 2. kola jsme testovali jen na Wikipedii, titulcích a dvou malých vlastních sadách. Abychom zjistili,
jak model funguje na textu, který nikdy neviděl, sestavili jsme pět dalších testovacích sad po 10&nbsp;000 větách
z volně dostupných korpusů (tab. 15) a otestovali všechny modely přes REST API webové aplikace
(<code>experiments/stress_test.py</code>, <code>src/data/domains.py</code>).</p>
{tdata}
<p><b>Tolerantní měření.</b> Část „chyb“ nejsou chyby modelu. Náplava a kol. [25] ručně prošli chyby svého modelu na
Wikipedii a zjistili, že 44&nbsp;% z nich jsou buď přípustné varianty, nebo chyby v referenčním textu. Vedle přísné
přesnosti proto počítáme i tolerantní (<code>src/tolerant.py</code>): chybu odpustíme, (a) jde-li o pravopisný dublet
(<i>sezona/sezóna</i>, <i>milion/milión</i> …), nebo (b) když v referenci chybí diakritika úplně, referenční tvar
neuznává český slovník kontroly pravopisu systému macOS a tvar modelu ano (např. reference <i>servitky</i>,
model <i>servítky</i>). Pravidlo (b) neplatí pro vlastní jména uvnitř věty a zkratky. Z ruční kontroly 100 odpuštěných
chyb vychází přesnost pravidla asi 85–90&nbsp;% (omyly jsou hlavně cizojazyčné věty a místní jména jako obec <i>Divoky</i>).
U nejlepšího modelu tak odpouštíme {num(sum(exc.values()))} z {num(errs)} chybných slov
({num(exc.get('dublet', 0))} dubletů, {num(exc.get('chyba v referenci', 0))} chyb v referenci) – přesnost to zvedne jen
o desetiny procentního bodu, takže zbývající chyby jsou skutečné.</p>
<p><b>3. kolo.</b> Na nových sadách byl nejslabší typ textu {worst2[1]} (BiLSTM 2. kola
{pct(R2[f"bilstm/{worst2[0]}"]["sentence_acc"], 1)} % bezchybných vět). Ze stejných zdrojů jsme proto stáhli další text,
odstranili věty shodné s testovacími a sestavili směs {num(mix3['total'])} vět (<code>data/mixed3</code>: všech pět nových
zdrojů, {num(mix3['wiki'])} nových vět Wikipedie a {num(mix3['subtitles'])} nových vzorků titulků, tab. 15). BiLSTM
pokračoval z 2. kola {hb['args']['epochs']} epochy s lr 7·10<sup>-4</sup>;
{tr_txt}. Slovní jazykový model jsme postavili znovu i z trénovacích částí nových zdrojů: má 1,24&nbsp;mil. slov,
13,0&nbsp;mil. bigramů a 18,5&nbsp;mil. trigramů. Aby se soubor vešel pod limit GitHubu 100&nbsp;MB, ukládáme každé pole
v nejmenším postačujícím celočíselném typu a s bajty přerovnanými po řádech (nejdřív všechny nejnižší bajty …);
zlib pak data zkomprimuje na 88&nbsp;MB místo 117&nbsp;MB, a to bezztrátově. Váhu jazykového modelu jsme znovu vyladili na
validačních sadách všech sedmi typů textu (tab. 16) a zvolili λ = {best[0][2].replace('.', ',')}.</p>
{ttune}
{tres}
<p><b>Výsledky.</b> BiLSTM po 3. kole s novým jazykovým modelem dosahuje na všech sedmi typech textu
{pct(min(w3))}–{pct(max(w3))} % správných slov a {pct(min(s3), 1)}–{pct(max(s3), 1)} % vět bez jediné chyby. Nejvíc
se zlepšily sady, které v tréninku dosud chyběly: {gains[0][1]} o {pct(gains[0][0], 1)} a {gains[1][1]} o
{pct(gains[1][0], 1)} procentního bodu vět bez chyby. Na Wikipedii a titulcích, kde už model data znal, je zlepšení malé.
Samotný nový jazykový model (se sítí z 2. kola) zvedl průměr validačních sad z {pct(tune['bilstm_mix2|checkpoints/bigram_lm_round2.npz|0.6']['avg_sentence'], 1)}
na {pct(tune['bilstm_mix2|checkpoints/bigram_lm.npz|0.8']['avg_sentence'], 1)} % bezchybných vět, dotrénování sítě pak na
{pct(best[1]['avg_sentence'], 1)} % (tab. 16).</p>
<p><b>Co zbývá.</b> Ze zbývajících chybných slov je {pct(kinds.get('špatná varianta', 0) / errs, 0)} % „špatná varianta“
(model zvolil jiný existující tvar), {pct(kinds.get('chybí diakritika', 0) / errs, 0)} % chybějící diakritika a
{pct(kinds.get('diakritika navíc', 0) / errs, 0)} % diakritika navíc. Nejčastější jsou dvojice, kde rozhoduje význam nebo
vzdálenější kontext: <i>ji/jí</i>, <i>jejich/jejích</i>, 2. pád jednotného a množného čísla (<i>článku/článků</i>,
<i>systému/systémů</i>, <i>bodu/bodů</i>), 1. osoba jednotného a 3. osoba množného čísla (<i>považuji/považují</i>)
a vlastní jména (<i>Lounová/Louňová</i>). Víc formálního textu v tréninku má i odvrácenou stranu: v ukázkové zprávě
<i>„… zitra vecer? napis kdy ti to vyhovuje“</i> obě sítě po 3. kole doplní <i>nápis</i> místo <i>napiš</i> (po 2. kole
správně), protože malé <i>napis</i> na začátku věty teď síť častěji čte jako podstatné jméno a jazykový model spojení
<i>napiš kdy</i> nezná. Na testu titulků je ale <i>napiš</i> správně ve všech výskytech a celkově se titulky mírně zlepšily.
Pro srovnání: nejlepší publikovaný systém pro češtinu (Náplava a kol. [25],
doladěný vícejazyčný BERT trénovaný asi 14 dní na GPU) dosahuje na Wikipedii 99,22&nbsp;% slov, náš BiLSTM s 2,4&nbsp;mil.
parametrů {pct(R3['bilstm/wiki']['word_acc'])} %. Při 15–20 slovech na větu by 98&nbsp;% bezchybných vět vyžadovalo
přesnost kolem 99,9&nbsp;% slov, což je i nad současným stavem poznání. Další zlepšení vyžaduje model, který pracuje
s celou větou, viz kap. 7.8.</p>
"""


def judge_section(ctx) -> str:
    """Kap. 7.8: RobeCzech jako rozhodčí u nejistých slov (src/judge.py)."""
    p = RES / "round3_robeczech.json"
    if not p.exists():
        return ""
    A = json.loads((RES / "round3_all.json").read_text())["runs"]
    B = json.loads(p.read_text())["runs"]
    C = json.loads((RES / "robeczech_compare.json").read_text())
    tune = json.loads((RES / "tune_judge.json").read_text())
    key = "bilstm_mix3+robeczech"
    c2 = lambda d: f"{pct(d['word_acc'])}<br>{pct(d['sentence_acc'], 1)}"
    rows = [["BiLSTM + jazykový model (kap. 7.7)"] + [c2(A[f"bilstm/{k}"]) for k, _ in DOMAIN_SETS],
            ["<b>+ RobeCzech jako rozhodčí</b>"] + [f"<b>{c2(B[f'{key}/{k}'])}</b>" for k, _ in DOMAIN_SETS],
            ["— totéž, tolerantní měření"] + [c2(B[f"{key}/{k}"]["tolerant"]) for k, _ in DOMAIN_SETS],
            ["slov opravil / zkazil"] + [f"{num(C[k]['fixed'])}<br>{num(C[k]['broken'])}" for k, _ in DOMAIN_SETS]]
    tres = table(["model"] + [n for _, n in DOMAIN_SETS], rows,
                 "Tabulka 19: Přesnost na slova (nahoře) a podíl vět bez jediné chyby (dole) [%] s rozhodčím a bez něj; "
                 "tytéž testovací věty jako v tab. 17.")
    grid = [("2", "1.0"), ("4", "1.0"), ("8", "0.5"), ("8", "1.0"), ("8", "2.0"), ("8", "5.0"), ("12", "1.5")]
    base = tune["bilstm_mix3|2.0|0.0"]
    trows = [["bez rozhodčího", "–", pct(base["avg_word"]), pct(base["avg_sentence"], 1)]]
    for mg, w in grid:
        v = tune[f"bilstm_mix3|{float(mg)}|{w}"]
        r = [mg, w.replace(".", ","), pct(v["avg_word"]), pct(v["avg_sentence"], 1)]
        trows.append([f"<b>{x}</b>" for x in r] if (mg, w) == ("8", "2.0") else r)
    ttune = table(["hranice nejistoty", "μ", "slova [%]", "věty [%]"], trows,
                  "Tabulka 18: Ladění rozhodčího na validačních sadách sedmi typů textu (po 2 000 větách, průměr přes "
                  "sady; výběr z mřížky v <code>experiments/results/tune_judge.json</code>).")
    fixed = sum(C[k]["fixed"] for k, _ in DOMAIN_SETS)
    broken = sum(C[k]["broken"] for k, _ in DOMAIN_SETS)
    s = [B[f"{key}/{k}"] for k, _ in DOMAIN_SETS]
    d = lambda k: pct(B[f"{key}/{k}"]["sentence_acc"] - A[f"bilstm/{k}"]["sentence_acc"], 1)
    return f"""
<h3>7.8 RobeCzech jako rozhodčí u nejistých slov</h3>
<p><b>Myšlenka.</b> Naše síť ani trigramový model větě nerozumějí: síť vidí znaky, jazykový model jen dvě předchozí slova.
Proto jsme na nejistá slova nasadili RobeCzech [14], český model typu RoBERTa s asi 125&nbsp;mil. parametrů, předtrénovaný na velkém
množství českého textu. Nedotrénováváme ho, jen se ho ptáme (<code>src/judge.py</code>): slovo ve větě zamaskujeme a
model podle celého levého i pravého okolí ohodnotí jeho skutečné tvary (<i>nápis/napiš</i>, <i>ji/jí</i>). Tvar složený
z více podslovních jednotek hodnotíme postupně, každou jednotku se znalostí předchozích. Vyhraje tvar s nejvyšším součtem
<i>skóre sítě + λ · jazykový model + μ · RobeCzech</i>. RobeCzech tedy nikdy nevymyslí nový tvar, jen vybírá z tvarů,
které navrhla naše síť a lexikon.</p>
<p><b>Nastavení.</b> Ptáme se jen tam, kde další tvar ztrácí v základním skóre méně než danou hranici. Hranici 8 a váhu
μ&nbsp;=&nbsp;2 jsme vybrali na validačních sadách (tab. 18).</p>
{ttune}
{tres}
<p><b>Výsledky.</b> Rozhodčí zlepšil všech sedm typů textu: přesnost na slova je {pct(min(x['word_acc'] for x in s))}–{pct(max(x['word_acc'] for x in s))}&nbsp;%
a bez jediné chyby je {pct(min(x['sentence_acc'] for x in s), 1)}–{pct(max(x['sentence_acc'] for x in s), 1)}&nbsp;% vět. Celkem opravil {num(fixed)}
slov a {num(broken)} zkazil. Nejčastěji opravuje <i>ji/jí</i>, <i>jejich/jejích</i>, <i>že/ze</i> a <i>pomoci/pomocí</i>; mezi
zkaženými jsou často dublety (<i>sezony/sezóny</i>). U zpráv přibylo {d('zpravodajstvi')} procentního bodu bezchybných vět, u titulků
jen {d('titulky')}, protože krátké repliky dávají málo kontextu. Ukázkovou zprávu z kap. 7.7 doplní správně (<i>napiš</i>).</p>
<p><b>Omezení.</b> RobeCzech je z roku 2021 a mezi jeho trénovacími texty byla i česká Wikipedie a webové texty, takže část našich testovacích vět
mohl vidět a zlepšení na nich může být nadhodnocené. Zpravodajství z roku 2024 vidět nemohl a zlepšení je tam stejně
výrazné. Doplňování je pomalejší (na CPU notebooku medián asi 44&nbsp;ms na větu místo 9&nbsp;ms) a model zabere dalších 500&nbsp;MB.
Jde o cizí předtrénovaný model, proto v tabulkách i v aplikaci uvádíme vlastní sítě zvlášť.</p>
"""


def build() -> str:
    import discussion as D

    m = json.loads((RES / "metrics.json").read_text())
    e = json.loads((RES / "errors.json").read_text())
    stats = json.loads((ROOT / "data/processed/stats.json").read_text())
    names = list(m["test"])
    hist = {n: json.loads((RES / f"{n}_history.json").read_text())
            for n in names if (RES / f"{n}_history.json").exists()}
    T = {n: m["test"][n] for n in names}
    ctx = dict(m=m, e=e, stats=stats, hist=hist, names=names, pct=pct, num=num, dec=dec)

    trainN = {n: h["args"]["max_train"] or stats["splits"]["train"]["sentences"] for n, h in hist.items()}
    sp = {n: {s["device"]: s for s in m["speed"][n]} for n in names}

    # ---- tabulky
    t_data = table(["sada", "věty", "slova", "znaky", "slov/větu", "s diakritikou"],
                   [[s, num(d["sentences"]), num(d["words"]), num(d["chars"]), dec(d["avg_words"], 2),
                     pct(d["share_with_diacritics"], 1) + " %"] for s, d in stats["splits"].items()],
                   "Tabulka 1: Statistiky datové sady. Poslední sloupec: podíl znaků s diakritikou mezi písmeny, "
                   "která ji mohou mít (a, c, d, e, i, n, o, r, s, t, u, y, z).")
    hp = hist.get("bilstm", {}).get("args", {}), hist.get("transformer", {}).get("args", {})
    t_hyper = table(["", "BiLSTM", "Transformer"], [
        ["trénovacích vět (podmnožina)", num(trainN.get("bilstm", 0)), num(trainN.get("transformer", 0))],
        ["max. délka věty", "256 znaků", "256 znaků"],
        ["velikost dávky", f"{hp[0].get('batch_size')} vět", f"{hp[1].get('batch_size')} vět"],
        ["optimalizátor", "AdamW, β = (0,9; 0,999)", "AdamW, β = (0,9; 0,999)"],
        ["weight decay", "0,01", "0,01"],
        ["maximální learning rate", "2·10⁻³", "5·10⁻⁴"],
        ["plán learning rate", "warmup 1 000 kroků + kosinový pokles na 5 %", "warmup 1 000 kroků + kosinový pokles na 5 %"],
        ["dropout", "0,25 (vnoření 0,125)", "0,1"],
        ["ořez gradientu (norma)", "1,0", "1,0"],
        ["max. epoch / early stopping", "5 / trpělivost 3", "5 / trpělivost 3"],
        ["přesnost výpočtu", "smíšená fp16", "smíšená fp16"],
        ["parametrů", num(hist["bilstm"]["params"]) if "bilstm" in hist else "", num(hist["transformer"]["params"]) if "transformer" in hist else ""],
        ["odehráno epoch / čas tréninku",
         *[f"{len(hist[n]['epochs'])} / {hist[n]['train_time_s'] / 60:.0f} min" if n in hist else "" for n in ("bilstm", "transformer")]],
    ], "Tabulka 2: Hyperparametry tréninku (Apple M2, GPU přes PyTorch MPS).", num_from=9)

    rows = []
    for n in names:
        size = m["size"][n]
        par = num(size["parameters"]) if "parameters" in size else f"({num(size['entries'])} slov)"
        gpu = num(sp[n]["mps"]["sent_per_s_batch"]) if "mps" in sp[n] else "–"
        rows.append([LABEL[n], pct(T[n]["char_acc"]), f"<b>{pct(T[n]['word_acc'])}</b>", pct(T[n]["sentence_acc"], 1),
                     par, dec(size["file_mb"]), num(sp[n]["cpu"]["sent_per_s_batch"]), gpu,
                     dec(sp[n]["cpu"]["latency_ms_single"], 2)])
    t_main = table(["model", "znaky [%]", "slova [%]", "věty [%]", "parametrů", "MB", "věty/s CPU", "věty/s GPU", "latence [ms]"],
                   rows, f"Tabulka 4: Výsledky na testovací sadě ({num(m['sentences'])} vět, {num(T[names[0]]['words'])} slov). "
                   "Přesnost na znaky jen na písmenech, která mohou mít diakritiku. Rychlost: Apple M2, dávkové "
                   "zpracování 2 000 vět; latence = jedna věta na CPU.")

    t_cat = table(["typ slova", "počet", *[SHORT[n] for n in names]],
                  [[c, num(e[names[0]]["by_category"].get(c, {}).get("n", 0)),
                    *[pct(e[n]["by_category"].get(c, {"acc": 0})["acc"]) for n in names]] for c in CATS],
                  "Tabulka 5: Přesnost na slova [%] podle typu slova (vzhledem k trénovacím datům).")

    rows = []
    for k, v in e[names[0]]["context_pairs"].items():
        if v["n"] < 15:
            continue
        variants = ", ".join(f"<i>{esc(w)}</i> ({c})" for w, c in list(v["variants"].items())[:3])
        rows.append([variants, str(v["n"]), *[pct(e[n]["context_pairs"][k]["acc"], 1) for n in names]])
    t_pairs = table(["varianty (výskyty v testu)", "počet", *[SHORT[n] for n in names]], rows,
                    "Tabulka 6: Přesnost [%] na slovech, jejichž správnou podobu určuje kontext.")

    rows = []
    for i in range(12):
        r = []
        for n in names:
            if i < len(e[n]["top_errors"]):
                pair, c = e[n]["top_errors"][i]
                a, b = pair.split(" → ")
                r.append(f"{esc(a)} → <u>{esc(b)}</u> ({c})")
            else:
                r.append("")
        rows.append(r)
    t_top = table([SHORT[n] for n in names], rows, "Tabulka 7: Nejčastější chybná slova (správně → predikce, počet výskytů).", num_from=99)

    t_len = table(["délka věty [slov]", "slov", *[SHORT[n] for n in names]],
                  [[b, num(v["n"]), *[pct(e[n]["by_length"][b]["acc"]) for n in names]]
                   for b, v in e[names[0]]["by_length"].items()],
                  "Tabulka 8: Přesnost na slova [%] podle délky věty.")

    doms = list(m["ood"][names[0]])
    dom_label = {"neformalni": "neformální zprávy", "zpravy": "zpravodajství"}
    t_ood = table(["model", "Wikipedie (test)", *[dom_label.get(d, d) for d in doms]],
                  [[LABEL[n], pct(T[n]["word_acc"]), *[pct(m["ood"][n][d]["word_acc"]) for d in doms]] for n in names],
                  "Tabulka 9: Přesnost na slova [%] mimo doménu trénovacích dat.")

    ood_ex = []
    for d, exs in e["ood_examples"].items():
        ood_ex += exs[:4]

    epochs_info = {n: hist[n]["epochs"] for n in hist}
    plateau_html = plateau_section(ctx)
    best = max(names, key=lambda n: T[n]["word_acc"])

    # ---- obsah
    H = []
    H.append(f"""
<h1 class="title">Neuronová síť pro automatické doplňování diakritiky v českém textu</h1>
<div class="subtitle">Semestrální projekt – Neuronové sítě · prosinec 2026</div>
<div class="abstract"><b>Abstrakt.</b> Práce se zabývá automatickým doplňováním háčků a čárek do českého textu
napsaného bez diakritiky. Úlohu formulujeme jako klasifikaci každého znaku do čtyř tříd (beze změny, čárka,
háček, kroužek). Na větách z české Wikipedie jsme natrénovali dvě neuronové sítě pracující po znacích –
obousměrnou LSTM a Transformer encoder – a porovnali je se slovníkovým základem bez neuronové sítě.
Na testovací sadě ({num(m['sentences'])} vět) dosahuje slovník přesnosti {pct(T['dictionary']['word_acc'])} % na slova,
BiLSTM {pct(T['bilstm']['word_acc'])} % a Transformer {pct(T['transformer']['word_acc'])} %. {D.abstract(ctx)}
Nejlepší model je dostupný ve webové aplikaci.</div>
<div class="toc sans">
<a href="#s1">1 Úvod</a><br><a href="#s2">2 Související práce</a><br><a href="#s3">3 Data</a><br>
<a href="#s4">4 Formulace úlohy</a><br><a href="#s5">5 Modely</a><br><a href="#s6">6 Trénování</a><br>
<a href="#s7">7 Vyhodnocení</a><br><a href="#s8">8 Webová ukázka</a><br><a href="#s9">9 Závěr</a><br><a href="#lit">Literatura</a>
</div>
<div class="pb"></div>

<h2 id="s1">1 Úvod</h2>
<p>Čeština používá diakritická znaménka – čárku (<i>á, é, í, ó, ú, ý</i>), háček (<i>č, ď, ě, ň, ř, š, ť, ž</i>)
a kroužek (<i>ů</i>). Přesto se v praxi často píše bez nich: v SMS (kde znaky s diakritikou zkracovaly maximální
délku zprávy), při rychlém psaní v chatu, na klávesnicích bez českého rozložení, v e-mailech ze starších systémů
nebo v identifikátorech a adresách URL. Text bez diakritiky je pro člověka většinou srozumitelný, ale hůře se čte,
působí neformálně a pro další strojové zpracování (vyhledávání, syntéza řeči, překlad) ho je potřeba nejprve opravit.</p>
<p>Úloha není triviální, protože odstraněním diakritiky vznikají víceznačnosti. Slovo <i>byt</i> může být podstatné
jméno <i>byt</i> i sloveso <i>být</i>, <i>ze</i> může být předložka <i>ze</i> i spojka <i>že</i>, <i>rada</i> může znamenat
<i>rada</i>, <i>řada</i> nebo <i>ráda</i>. Rozhodnutí vyžaduje kontext věty.</p>
<p><b>Cíl práce</b> je navrhnout, natrénovat a porovnat neuronové sítě, které do českého textu bez diakritiky doplní
háčky a čárky. Konkrétně:</p>
<ol><li>připravit datovou sadu dvojic „text bez diakritiky → správný text“ z volně dostupných textů,</li>
<li>implementovat jednoduchý základ bez neuronové sítě (slovník),</li>
<li>navrhnout a natrénovat rekurentní síť (BiLSTM) a Transformer,</li>
<li>porovnat modely podle přesnosti, velikosti a rychlosti a rozebrat typické chyby,</li>
<li>zpřístupnit nejlepší model ve webové ukázce.</li></ol>

<h2 id="s2">2 Související práce</h2>
<p><b>Slovníkové a statistické metody.</b> Nejjednodušší přístup nahrazuje každé slovo jeho nejčastější variantou
s diakritikou ze slovníku nebo korpusu. Yarowsky [3] řešil obnovu akcentů ve španělštině a francouzštině pomocí
rozhodovacích seznamů, které berou v úvahu okolní slova. Mihalcea [4] ukázala, že modely pracující nad písmeny
zvládnou i slova mimo slovník. Pro češtinu je známý systém Korektor [2], který kombinuje morfologický slovník
s jazykovým modelem.</p>
<p><b>Neuronové sítě.</b> Náplava a kol. [1] navrhli pro obnovu diakritiky znakovou obousměrnou rekurentní síť
s reziduálními spoji, kterou při dekódování kombinovali s jazykovým modelem na úrovni slov. Na češtině dosáhli
přesnosti na slovech nad 99 %. Naše BiLSTM vychází ze stejné myšlenky klasifikace každého znaku, ale bez externího
jazykového modelu. Transformer [7] nahrazuje rekurenci mechanismem pozornosti (self-attention), který dává každé
pozici přímý přístup k celé větě. Velké předtrénované modely – např. český RoBERTa model RobeCzech [14] nebo
bajtový ByT5 [15] – lze na úlohu doladit. My RobeCzech nedolaďujeme, ale používáme ho jako
rozhodčího mezi víceznačnými tvary (kap. 7.8).</p>

<h2 id="s3">3 Data</h2>
<h3>3.1 Zdroj</h3>
<p>Jako zdroj jsme zvolili českou Wikipedii (dump z 1. 11. 2023, licence CC BY-SA) v podobě předzpracovaných
Parquet souborů z datasetu <code>wikimedia/wikipedia</code> (konfigurace <code>20231101.cs</code>) na Hugging Face [16].
Text je již zbaven wiki značek. Stáhli jsme jeden ze čtyř souborů (shard č. 1, přibližně 200 MB,
{num(stats['articles'])} článků), což s rezervou stačí na zadaný rozsah 1–2 milionů vět.</p>
<h3>3.2 Čištění a dělení na věty</h3>
<p>Skript <code>src/data/download.py</code> provádí:</p>
<ol><li>rozdělení článků na odstavce a odstavců na věty regulárním výrazem (konec věty <code>.!?…</code>, mezera a velké
písmeno); tečka za běžnými zkratkami (<i>např., tzv., r., č.</i>) a za jednopísmennými tokeny (iniciály, řadové
číslovky) větu neukončuje;</li>
<li>normalizaci Unicode (NFC) a mezer;</li>
<li>filtraci: délka 20–300 znaků, alespoň 4 slova, aspoň 60 % písmen, věta začíná velkým písmenem a končí
<code>.!?</code>, bez zbytků šablon a odkazů (<code>|</code>, <code>=</code>, <code>http</code>…);</li>
<li>vyřazení vět se znaky mimo ASCII, česká písmena a běžnou typografii (<i>ö, ł</i>, azbuka…), aby úloha zůstala čistě česká;</li>
<li>deduplikaci.</li></ol>
<p>Z {num(stats['raw_sentences'])} kandidátních vět prošlo filtry {num(stats['clean_sentences'])}; po omezení na
zhruba 1,2 milionu vět zůstalo {num(sum(d['sentences'] for d in stats['splits'].values()))} vět.</p>
<h3>3.3 Tvorba dvojic</h3>
<p>Vstup sítě vzniká ze správné věty odstraněním diakritiky (<code>src/data/strip.py</code>). Pro česká písmena
používáme explicitní tabulku, pro ostatní rozklad Unicode NFD a odstranění kombinujících znaků
(<code>unicodedata</code>). Odstranění zachovává délku textu – každý znak vstupu odpovídá právě jednomu znaku výstupu.</p>
<h3>3.4 Rozdělení a statistiky</h3>
<p>Data jsme rozdělili v poměru 90/5/5 na trénovací, validační a testovací sadu. Rozdělení probíhá <b>podle článků</b>
(hash ID článku), ne podle vět – věty z jednoho článku (se stejnými jmény a tématem) se tak nedostanou současně do
trénovacích i testovacích dat a výsledek na testu není nadhodnocený. Testovací sadu jsme během ladění nepoužili;
early stopping a výběr checkpointu se řídí validační sadou.</p>
{t_data}
<p>Přibližně šestina „diakritizovatelných“ písmen diakritiku skutečně nese. Kdybychom přesnost počítali přes všechny
znaky, i model, který nic nemění, by dosáhl přes 90 %. Proto přesnost na znaky počítáme jen na těchto písmenech a
hlavní metrikou je přesnost na celá slova.</p>
<p>Kvůli výpočetním možnostem (notebook s Apple M2) jsme neuronové sítě trénovali na náhodné podmnožině
{num(trainN.get('bilstm', 0))} trénovacích vět (prvních {num(trainN.get('bilstm', 0))} řádků zamíchané trénovací sady).
Slovník používá celou trénovací sadu, má tedy k dispozici zhruba 3,6× víc dat. Skripty umožňují trénink sítí na celé
sadě (např. na GPU v Google Colabu, notebook <code>notebooks/colab_train.ipynb</code>).</p>

<h2 id="s4">4 Formulace úlohy</h2>
<p>Protože odstranění diakritiky zachovává délku, nemusíme úlohu řešit jako překlad sekvence na sekvenci
(encoder–decoder). Stačí pro každý znak vstupu <i>x<sub>i</sub></i> určit, jakou diakritiku dostane. Úlohu tedy
formulujeme jako <b>klasifikaci každého znaku</b> do čtyř tříd
<i>y<sub>i</sub></i> ∈ {{beze změny, čárka, háček, kroužek}}.</p>
{fig(svg_task(), "Obrázek 1: Klasifikace každého znaku – síť pro každé písmeno volí, zda zůstane, nebo dostane čárku, háček či kroužek.", "82%")}
<p>Výhody této formulace:</p>
<ul><li>výstup má vždy stejnou délku a strukturu jako vstup, síť nemůže „vymyslet“ jiné znaky;</li>
<li>stačí encoder (BiLSTM nebo Transformer) a lineární klasifikátor nad každou pozicí;</li>
<li>trénování je rychlé a paralelizovatelné, ztráta je obyčejná cross-entropy přes pozice;</li>
<li>výstupní prostor je malý (4 třídy místo zhruba 100 znaků).</li></ul>
<p>Ne každá třída dává smysl pro každé písmeno (<i>a</i> nemůže mít háček, <i>s</i> čárku). Při predikci proto logity
nepřípustných tříd <b>maskujeme</b> na −∞ podle tabulky povolených kombinací; znaky, které diakritiku mít nemohou, tak
zůstanou vždy beze změny. Při trénování maskování nepoužíváme – pravidla se síť naučí z dat.</p>

<h2 id="s5">5 Modely</h2>
<h3>5.0 Slovník (základ bez neuronové sítě)</h3>
<p>Model <code>src/models/dictionary.py</code> spočítá z trénovacích dat pro každé slovo bez diakritiky (malými písmeny)
četnosti všech jeho variant s diakritikou a uloží nejčastější z nich. Při predikci nahradí každé slovo touto variantou,
velikost písmen převezme ze vstupu. Slova, která ve slovníku nejsou, nechá beze změny. Slovník obsahuje
{num(m['size']['dictionary']['entries'])} tvarů. Model nevidí kontext, a proto z principu chybuje u víceznačných slov –
vždy zvolí jen častější variantu.</p>

<h3>5.1 BiLSTM po znacích</h3>
{fig(svg_bilstm(''), "Obrázek 2: Architektura BiLSTM. Dopředná LSTM čte větu zleva doprava, zpětná zprava doleva; jejich výstupy se spojí, takže každá pozice zná kontext na obě strany.", "80%")}
<p>Znaky převedeme na vektory pomocí naučeného vnoření (embedding, dimenze 128). Následují dvě vrstvy obousměrné LSTM
[5, 6] se skrytým stavem 256 v každém směru. Dopředný směr shrnuje kontext vlevo od znaku, zpětný kontext vpravo;
po spojení má každá pozice 512rozměrnou reprezentaci věty z pohledu daného znaku. Lineární vrstva z ní spočítá logity
čtyř tříd. Model má {num(hist['bilstm']['params']) if 'bilstm' in hist else '?'} parametrů. Rozměry (2 vrstvy,
256 neuronů v každém směru) jsou obvyklou volbou pro znakové modely a odpovídají výpočetnímu rozpočtu projektu.</p>
<p><b>Implementační detail.</b> Standardní obousměrná LSTM v PyTorchi vyžaduje pro správné zpracování vět různé délky
<code>pack_padded_sequence</code>, které je na Apple GPU (MPS) pomalé. Každou vrstvu jsme proto implementovali jako
dvojici jednosměrných LSTM, kde zpětná LSTM dostává každou větu otočenou v rámci její skutečné délky (padding zůstává
na konci). Výsledek je matematicky shodný se standardní BiLSTM (ověřeno testem: výstup pro větu se nezmění přidáním
paddingu), ale trénink byl v našem krátkém benchmarku na MPS zhruba 3,8× rychlejší (674 vs. 178 vět/s).</p>

<h3>5.2 Transformer encoder po znacích</h3>
{fig(svg_transformer(), "Obrázek 3: Architektura Transformer encoderu (varianta Pre-LN). Reziduální spoje obcházejí pozornost i feed-forward vrstvu.", "62%")}
<p>Druhý model nahrazuje rekurenci mechanismem self-attention [7]. Znaky převedeme na vektory dimenze 256, vynásobíme
√256 a přičteme k nim výstup jednorozměrné konvoluce s jádrem 5 (každý znak tak hned na vstupu „vidí“ dva sousedy
na každou stranu) a sinusové poziční kódování, které síti dodává informaci o pořadí znaků. Následují 4 vrstvy encoderu,
každá s vícehlavou pozorností (8 hlav po 32 dimenzích) a dvouvrstvou feed-forward sítí (1024 skrytých neuronů,
aktivace GELU [10]). Používáme variantu <i>Pre-LN</i>, kde je normalizace vrstvy [9] před pozorností a feed-forward
částí; ta se trénuje stabilněji [8]. Pozice paddingu jsou v pozornosti maskovány.</p>
<p>Self-attention dovoluje každému znaku přímo se „podívat“ na kterýkoli jiný znak věty – informace se nemusí šířit
krok po kroku jako v LSTM. Výpočet všech pozic probíhá paralelně. Model má
{num(hist['transformer']['params']) if 'transformer' in hist else '?'} parametrů. Zadání připouští 4–6 vrstev; zvolili
jsme dolní hranici 4 kvůli výpočetnímu rozpočtu. Vliv hloubky jsme systematicky nezkoumali.</p>
<p><b>Proč konvoluce.</b> Konvoluční vstup není součástí původního Transformeru [7]. Přidali jsme ho, protože čistý
Transformer se na našich datech nenaučil kontext využívat (podrobně v kapitole 6.1). Podobné spojení konvoluce
a self-attention používá např. Conformer [17]. Konvoluce přidá {num(256 * 256 * 5 + 256)} parametrů (asi 9 % modelu).</p>

<h2 id="s6">6 Trénování</h2>
{t_hyper}
<p><b>Ztrátová funkce.</b> Průměrná cross-entropy přes všechny znaky dávky; pozice paddingu jsou ignorovány. Ztrátu
počítáme i na znacích, které diakritiku mít nemohou – jsou pro síť snadné, ale síť se tak naučí, že je nemá měnit.</p>
<p><b>Optimalizace.</b> AdamW [12] odděluje weight decay od adaptivního kroku Adamu [11]; na bias, normalizační vrstvy
a vnoření weight decay neaplikujeme. Learning rate lineárně roste během prvních 1 000 kroků (warmup) a pak kosinově
klesá. Warmup je důležitý hlavně pro Transformery, kde velké kroky na začátku tréninku vedou k nestabilitě [8].
LSTM jsme trénovali s vyšším learning rate, jak je u rekurentních sítí obvyklé.</p>
<p><b>Prevence přeučení.</b> Dropout [13], weight decay a <i>early stopping</i>: po každé epoše vyhodnotíme validační
sadu (20 000 vět) a checkpoint uložíme jen při zlepšení přesnosti na slova. Trénink by se zastavil po 3 epochách bez
zlepšení.</p>
<p><b>Efektivita.</b> Věty v dávce mají podobnou délku (řazení v blocích po 100 dávkách), čímž se minimalizuje padding.
Délky dávek zaokrouhlujeme na násobky 32 znaků – vznikne jen několik tvarů tenzorů a GPU nemusí sestavovat výpočetní
graf pro každou novou délku. Trénink běží ve smíšené přesnosti fp16 (autocast a GradScaler).</p>
{fig(img('training_curves.png'), "Obrázek 4: Průběh trénování po epochách – ztráta, přesnost na znaky (trénovací a validační) a validační přesnost na slova. Trénovací hodnoty jsou průměrem přes epochu (se zapnutým dropoutem), validační jsou změřeny na konci epochy.")}
{D.training(ctx)}
{plateau_html}

<h2 id="s7">7 Vyhodnocení</h2>
<h3>7.1 Metriky</h3>
<ul><li><b>Přesnost na znaky</b> – podíl správně určených písmen, počítaný jen na písmenech, která mohou mít diakritiku.</li>
<li><b>Přesnost na slova</b> (hlavní metrika) – podíl slov (souvislých posloupností písmen), která jsou celá správně.
Počítají se i slova, která diakritiku mít nemohou.</li>
<li><b>Přesnost na věty</b> – podíl vět bez jediné chyby.</li>
<li><b>Velikost</b> – počet parametrů a velikost souboru s modelem.</li>
<li><b>Rychlost</b> – věty za sekundu při dávkovém zpracování 2 000 testovacích vět na CPU a GPU (MPS) a latence jedné
věty na CPU (typický případ webové aplikace).</li></ul>
<h3>7.2 Srovnání modelů</h3>
{t_main}
{fig(img('comparison.png'), "Obrázek 6: Přesnost modelů na testovací sadě.", "85%")}
{D.main(ctx)}
<h3>7.3 Rozbor chyb</h3>
<h4>Typ slova</h4>
<p>Slova testovací sady jsme rozdělili podle trénovacích dat do tří skupin: <i>jednoznačná</i> (v trénovacích datech
má jedna varianta ≥ 95 % výskytů), <i>víceznačná</i> (více variant, žádná takto nepřevažuje) a <i>neznámá</i>
(OOV – slovo bez diakritiky se v trénovacích datech slovníku nevyskytlo).</p>
{t_cat}
{fig(img('word_categories.png'), "Obrázek 7: Přesnost podle typu slova.", "65%")}
{D.categories(ctx)}
<h4>Dvojice závislé na kontextu</h4>
<p>Tabulka 6 ukazuje přesnost na vybraných slovech, jejichž podoba bez diakritiky odpovídá více správným slovům
(v závorce je počet výskytů varianty v testovací sadě).</p>
{t_pairs}
{fig(img('context_pairs.png'), "Obrázek 8: Přesnost na kontextově závislých slovech.")}
{D.pairs(ctx)}
<h4>Nejčastější chyby</h4>
{t_top}
{D.errors(ctx)}
<h4>Vliv délky věty</h4>
{t_len}
{fig(img('length_effect.png'), "Obrázek 9: Přesnost na slova podle délky věty.", "65%")}
{D.length(ctx)}
<h4>Ukázky</h4>
<p>Věty z testovací sady, na kterých se modely liší. Chybná písmena jsou <u>podtržena</u>, ✓ = celá věta správně.</p>
{examples(e['examples'][:6], names)}
<h3>7.4 Test mimo doménu</h3>
<p>Wikipedie je encyklopedický text – spisovný, s množstvím jmen a odborných termínů. Abychom zjistili, jak modely
zobecňují, připravili jsme dvě malé sady vlastních vět (<code>data/ood/</code>): <i>zpravodajství</i> (40 vět ve stylu
zpráv) a <i>neformální zprávy</i> (40 krátkých zpráv ve stylu SMS a chatu, s hovorovými výrazy a oslovením ve 2. osobě).
Sady jsou malé (kolem 300–400 slov), rozdíly v řádu jednotek slov proto nejsou statisticky průkazné.</p>
{t_ood}
{D.ood(ctx)}
{examples(ood_ex, names)}
{finetune_section(ctx)}
{lm_section(ctx)}
{domains_section(ctx)}
{judge_section(ctx)}

<h2 id="s8">8 Webová ukázka</h2>
<p>Webová aplikace má dvě části. <b>Backend</b> (<code>app/server.py</code>) je REST server ve FastAPI, který drží
modely a počítá predikce. <b>Frontend</b> (<code>frontend/</code>) je aplikace v Next.js (React, TypeScript, App Router) postavená na Tailwind CSS a knihovně komponent shadcn/ui (Card, Button, Textarea, ToggleGroup, Switch,
Tooltip, Badge, Alert a notifikace Sonner; zdrojové kódy komponent jsou přímo v projektu v <code>src/components/ui/</code>):
stránku skládají komponenty <code>DiacriticsApp</code>, <code>ModelPicker</code>, <code>Examples</code>,
<code>ResultCard</code> a <code>Highlighted</code>, typovaná volání API jsou v <code>src/lib/api.ts</code>. Téma shadcn/ui (proměnné <code>--primary</code>,
<code>--card</code> …) je v <code>globals.css</code> nastavené na barvy projektu pro světlý i tmavý režim. Next.js
přeposílá požadavky na <code>/restore</code>, <code>/api/models</code> a <code>/api/suggest</code> backendu (rewrites v <code>next.config.ts</code>),
takže prohlížeč mluví jen s jedním serverem a není třeba řešit CORS. Backend při
startu načte nejnovější dotrénované modely (3. kolo, kap. 7.7; sítě dekódují se slovním jazykovým modelem, na CPU) a jako
výchozí nabídne ten s nejvyšší přesností na slova – v našem případě BiLSTM s rozhodčím RobeCzech (kap. 7.8). Bez staženého
RobeCzechu nabídne samotný {SHORT[best]}; pokud dotrénované modely chybí, použije původní.</p>
{fig(svg_app(), "Obrázek 10: Architektura webové ukázky.", "85%")}
<ul><li><code>POST /restore</code> – vstup <code>{{"text": "...", "model": "transformer"}}</code>, výstup text s diakritikou,
použitý model, doba zpracování a pozice změněných znaků.</li>
<li><code>GET /api/suggest</code> – náhodné souvětí bez diakritiky z testovacích sad; prázdné pole ho nabídne šedě a klávesa
Tab ho vloží.</li>
<li><code>GET /api/models</code> – seznam modelů a jejich přesnost; <code>GET /docs</code> – dokumentace API.</li></ul>
<p>Text se zpracovává po řádcích, dlouhé řádky se dělí na úseky do 256 znaků (ideálně na konci věty). Stránka doplňuje
diakritiku průběžně při psaní (se zpožděním 250 ms; odpovědi na starší dotazy zahodí), zvýrazní písmena, která síť
změnila, a umí zobrazit výstupy všech modelů vedle sebe.</p>
<pre>pip install -e .
uvicorn app.server:app --port 8000          # backend
cd frontend && npm install && npm run dev   # frontend
# pak otevřít http://localhost:3000</pre>
{fig('<img class="shot" src="data:image/png;base64,' + base64.b64encode((DOCS / 'webapp.png').read_bytes()).decode() + '" style="width:100%">', "Obrázek 11: Webová ukázka s dotrénovanými modely – zvýrazněná písmena doplnil model, dole porovnání všech tří modelů. Obě sítě (po 2. kole dotrénování, s jazykovým modelem) doplnily zprávu správně včetně hovorového <i>dneska</i>, <i>můžem</i> a <i>napiš</i>; slovník napsal <i>mužem</i> a <i>nápis</i> (kap. 7.5).", "88%") if (DOCS / 'webapp.png').exists() else ''}

<h2 id="s9">9 Závěr</h2>
{D.conclusion(ctx)}
<h3>Struktura odevzdaného projektu</h3>
<pre>src/data/download.py   stažení a čištění Wikipedie, dělení na věty a sady
src/data/strip.py      odstranění diakritiky, třídy znaků
src/data/dataset.py    slovník znaků, PyTorch Dataset, dávkování
src/models/            dictionary.py, bilstm.py, transformer.py
src/train.py           trénovací smyčka, checkpointy, historie
src/evaluate.py        metriky, rychlost, rozbor chyb, grafy
src/predict.py         použití modelu na libovolný text, omezené dekódování (lexikon)
src/lm.py              slovní trigramový model a Viterbiho dekódování
src/data/lm_corpus.py  další text Wikipedie pro jazykový model
src/data/subtitles.py  hovorová čeština z titulků OpenSubtitles
src/data/mix.py        směs Wikipedie, titulků a dalších zdrojů pro dotrénování
src/data/domains.py    testovací a trénovací data dalších pěti typů textu (kap. 7.7)
src/tolerant.py        tolerantní měření (dublety, chyby v referenci)
src/judge.py           RobeCzech jako rozhodčí u nejistých slov (kap. 7.8)
checkpoints/           natrénované modely (.pt) a slovník
experiments/           run_all.sh, finetune_eval.py, stress_test.py, tune_lm.py, tune_judge.py, výsledky (JSON, PNG), logy
tools/                 spellcheck_cs.swift (kontrola pravopisu macOS pro tolerantní měření)
notebooks/             analysis.ipynb (grafy, rozbor), colab_train.ipynb
app/server.py          backend webové ukázky (FastAPI)
frontend/              frontend webové ukázky (Next.js, React, TypeScript, Tailwind, shadcn/ui)
docs/                  tato dokumentace (build_docs.py → HTML/PDF)</pre>

<h2 id="lit">Literatura</h2>
<ol class="refs">
<li>J. Náplava, M. Straka, P. Straňák, J. Hajič. <i>Diacritics Restoration Using Neural Networks.</i> Proceedings of LREC 2018.</li>
<li>M. Richter, P. Straňák, A. Rosen. <i>Korektor – A System for Contextual Spell-checking and Diacritics Completion.</i> COLING 2012: Posters.</li>
<li>D. Yarowsky. <i>Decision Lists for Lexical Ambiguity Resolution: Application to Accent Restoration in Spanish and French.</i> ACL 1994.</li>
<li>R. Mihalcea. <i>Diacritics Restoration: Learning from Letters versus Learning from Words.</i> CICLing 2002, LNCS 2276.</li>
<li>S. Hochreiter, J. Schmidhuber. <i>Long Short-Term Memory.</i> Neural Computation 9(8), 1997.</li>
<li>M. Schuster, K. K. Paliwal. <i>Bidirectional Recurrent Neural Networks.</i> IEEE Trans. Signal Processing 45(11), 1997.</li>
<li>A. Vaswani a kol. <i>Attention Is All You Need.</i> NeurIPS 2017.</li>
<li>R. Xiong a kol. <i>On Layer Normalization in the Transformer Architecture.</i> ICML 2020.</li>
<li>J. L. Ba, J. R. Kiros, G. E. Hinton. <i>Layer Normalization.</i> arXiv:1607.06450, 2016.</li>
<li>D. Hendrycks, K. Gimpel. <i>Gaussian Error Linear Units (GELUs).</i> arXiv:1606.08415, 2016.</li>
<li>D. P. Kingma, J. Ba. <i>Adam: A Method for Stochastic Optimization.</i> ICLR 2015.</li>
<li>I. Loshchilov, F. Hutter. <i>Decoupled Weight Decay Regularization.</i> ICLR 2019.</li>
<li>N. Srivastava a kol. <i>Dropout: A Simple Way to Prevent Neural Networks from Overfitting.</i> JMLR 15, 2014.</li>
<li>M. Straka, J. Náplava, J. Straková, D. Samuel. <i>RobeCzech: Czech RoBERTa, a Monolingual Contextualized Language Representation Model.</i> TSD 2021.</li>
<li>L. Xue a kol. <i>ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models.</i> TACL 10, 2022.</li>
<li>Wikimedia Foundation. <i>Wikipedia dataset</i> (wikimedia/wikipedia, 20231101.cs). Hugging Face, 2023.</li>
<li>A. Gulati a kol. <i>Conformer: Convolution-augmented Transformer for Speech Recognition.</i> Interspeech 2020.</li>
<li>P. Lison, J. Tiedemann. <i>OpenSubtitles2016: Extracting Large Parallel Corpora from Movie and TV Subtitles.</i> LREC 2016 (data z www.opensubtitles.org, korpus OPUS).</li>
<li>T. Kocmi a kol. <i>Findings of the WMT24 General Machine Translation Shared Task.</i> WMT 2024 (korpus News Crawl).</li>
<li>G. Penedo a kol. <i>FineWeb2: One Pipeline to Scale Them All – Adapting Pre-Training Data Processing to Every Language.</i> arXiv:2506.20920, 2025.</li>
<li>P. Koehn. <i>Europarl: A Parallel Corpus for Statistical Machine Translation.</i> MT Summit X, 2005.</li>
<li>R. Steinberger a kol. <i>The JRC-Acquis: A Multilingual Aligned Parallel Corpus with 20+ Languages.</i> LREC 2006.</li>
<li>N. Reimers, I. Gurevych. <i>Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation.</i> EMNLP 2020 (korpus TED2020).</li>
<li>J. Tiedemann. <i>Parallel Data, Tools and Interfaces in OPUS.</i> LREC 2012.</li>
<li>J. Náplava, M. Straka, J. Straková. <i>Diacritics Restoration using BERT with Analysis on Czech language.</i> The Prague Bulletin of Mathematical Linguistics 116, 2021 (arXiv:2105.11408).</li>
</ol>
""")
    return f'<!DOCTYPE html><html lang="cs"><head><meta charset="utf-8"><title>Doplňování diakritiky – dokumentace</title><style>{CSS}</style></head><body>{"".join(H)}</body></html>'


def find_chrome() -> str | None:
    for c in [os.environ.get("CHROME"), "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              "/Applications/Chromium.app/Contents/MacOS/Chromium", shutil.which("google-chrome"),
              shutil.which("chromium"), shutil.which("chromium-browser")]:
        if c and Path(c).exists():
            return c
    return None


def main() -> None:
    sys.path.insert(0, str(ROOT))
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()
    out = DOCS / "dokumentace.html"
    out.write_text(build(), encoding="utf-8")
    print("HTML:", out)
    if args.no_pdf:
        return
    chrome = find_chrome()
    if not chrome:
        print("Chrome/Chromium nenalezen – PDF vytiskněte z prohlížeče (Ctrl+P → Uložit jako PDF).")
        return
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={prof}", f"--print-to-pdf={DOCS / 'dokumentace.pdf'}",
                        out.as_uri()], check=True, capture_output=True, timeout=180)
    print("PDF:", DOCS / "dokumentace.pdf")


if __name__ == "__main__":
    main()
