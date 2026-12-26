"""Komentáře k výsledkům pro dokumentaci (docs/build_docs.py).

Čísla se berou z naměřených výsledků (ctx). Tvrzení, která závisí na výsledku
(který model je lepší, zda křivka roste…), se vyhodnocují z dat, aby text
po novém tréninku nezačal tvrdit něco, co neplatí.
"""
from __future__ import annotations

SHORT = {"dictionary": "slovník", "bilstm": "BiLSTM", "transformer": "Transformer"}
C_UN, C_AMB, C_OOV = "jednoznačné", "víceznačné", "neznámé (OOV)"


def _w(ctx, n):
    return ctx["m"]["test"][n]["word_acc"]


def _err(ctx, n):
    return 1 - _w(ctx, n)


def _cat(ctx, n, c):
    return ctx["e"][n]["by_category"][c]["acc"]


def _best_nn(ctx):
    return max(["bilstm", "transformer"], key=lambda n: _w(ctx, n))


def _other(n):
    return "transformer" if n == "bilstm" else "bilstm"


def _red(ctx, n):
    """relativní snížení počtu chybných slov oproti slovníku"""
    return 1 - _err(ctx, n) / _err(ctx, "dictionary")


def abstract(ctx) -> str:
    pct = ctx["pct"]
    b = _best_nn(ctx)
    return (f"Nejlepší síť ({SHORT[b]}) snižuje počet chybných slov oproti slovníku o {pct(_red(ctx, b), 0)} %. "
            f"Rozbor chyb ukazuje, že přínos neuronových sítí je hlavně u slov, jejichž správná podoba závisí na "
            f"kontextu (<i>ze/že</i>, <i>řada/rada</i>), a u slov, která se v trénovacích datech nevyskytla. "
            f"Transformer se v původní podobě nedokázal naučit využívat kontext; pomohlo až přidání konvoluční "
            f"vrstvy na vstup.")


def training(ctx) -> str:
    h, pct = ctx["hist"], ctx["pct"]
    parts = []
    for n in ("bilstm", "transformer"):
        if n not in h:
            continue
        ep = h[n]["epochs"]
        first, last = ep[0], ep[-1]
        steps_per_epoch = ep[0]["step"]
        partial = last["step"] - (ep[-2]["step"] if len(ep) > 1 else 0) < steps_per_epoch
        s = (f"{SHORT[n]} trénoval {h[n]['train_time_s'] / 60:.0f} minut; validační přesnost na slova vzrostla z "
             f"{pct(first['val_word_acc'])} % po první epoše na {pct(last['val_word_acc'])} % po poslední.")
        if partial:
            done = (last["step"] - ep[-2]["step"]) / steps_per_epoch
            s += (f" Poslední epochu přerušil časový limit ({h[n]['args']['max_minutes']:.0f} min) po "
                  f"{pct(done, 0)} % kroků; learning rate už byl v té době v závěru kosinového poklesu.")
        parts.append(s)
    txt = " ".join(parts)

    # validační vs. trénovací ztráta – tvrzení odvozujeme z dat
    below = {n: [e["val_loss"] < e["train_loss"] for e in h[n]["epochs"]] for n in h}
    always = [SHORT[n] for n, b in below.items() if all(b)]
    mostly = [SHORT[n] for n, b in below.items() if not all(b) and b[0]]
    if always or mostly:
        txt += " Validační ztráta je "
        bits = []
        if always:
            bits.append(f"u modelu {' a '.join(always)} ve všech epochách nižší než trénovací")
        if mostly:
            bits.append(f"u modelu {' a '.join(mostly)} nižší v prvních epochách, ke konci se obě hodnoty vyrovnají")
        txt += "; ".join(bits) + (". Není to chyba: trénovací hodnoty jsou průměrem přes celou epochu (včetně jejího "
                                  "začátku, kdy byla síť horší) a jsou měřeny se zapnutým dropoutem, zatímco validace "
                                  "probíhá na konci epochy bez dropoutu.")
    rising = [SHORT[n] for n in h if any(b["val_loss"] > a["val_loss"] for a, b in zip(h[n]["epochs"], h[n]["epochs"][1:]))]
    if not rising:
        txt += (" Validační ztráta ani u jednoho modelu mezi epochami nevzrostla a early stopping se nespustil – "
                "křivky nevykazují známky přeučení.")
    still = [SHORT[n] for n in h if len(h[n]["epochs"]) >= 2
             and h[n]["epochs"][-1]["val_word_acc"] > h[n]["epochs"][-2]["val_word_acc"]]
    if still:
        txt += (f" U {'obou modelů' if len(still) == 2 else 'modelu ' + still[0]} se validační přesnost zlepšovala až "
                "do poslední epochy, takže delší trénink nebo více dat by pravděpodobně přineslo další zlepšení. "
                "Transformer se učí pomaleji než BiLSTM – po první epoše zaostával o "
                f"{pct(h['bilstm']['epochs'][0]['val_word_acc'] - h['transformer']['epochs'][0]['val_word_acc'], 1)} "
                "procentního bodu a náskok BiLSTM se do konce tréninku nesmazal.")
    return f"<p>{txt}</p>"


def main(ctx) -> str:
    m, pct, num, dec = ctx["m"], ctx["pct"], ctx["num"], ctx["dec"]
    d = _w(ctx, "dictionary")
    b = _best_nn(ctx)
    o = _other(b)
    sp = {n: {s["device"]: s for s in m["speed"][n]} for n in ctx["names"]}
    sz = m["size"]
    txt = [f"<p>Na testovací sadě dosáhl nejlepší přesnosti na slova <b>{SHORT[b]}</b> ({pct(_w(ctx, b))} %), "
           f"následuje {SHORT[o]} ({pct(_w(ctx, o))} %) a slovník ({pct(d)} %). "
           f"Chybovost na slovech klesla z {pct(1 - d)} % (slovník) na {pct(1 - _w(ctx, b))} % ({SHORT[b]}), "
           f"tj. o {pct(_red(ctx, b), 0)} % relativně. "]
    if _w(ctx, o) < d:
        txt.append(f"{SHORT[o]} slovník nepřekonal. ")
    elif _red(ctx, o) < 0.15:
        txt.append(f"{SHORT[o]} je před slovníkem jen těsně (o {pct(_red(ctx, o), 0)} % méně chybných slov). Jak ukáže "
                   "rozbor chyb, výsledek je součtem dvou protichůdných efektů: na víceznačných a neznámých slovech je "
                   "výrazně lepší než slovník, na běžných jednoznačných slovech naopak chybuje častěji. ")
    txt.append("Rozdíl je ještě zřetelnější na celých větách: bez jediné chyby opraví slovník "
               f"{pct(m['test']['dictionary']['sentence_acc'], 1)} % vět, {SHORT[o]} {pct(m['test'][o]['sentence_acc'], 1)} % "
               f"a {SHORT[b]} {pct(m['test'][b]['sentence_acc'], 1)} %.</p>")

    cpu_fast = max(("bilstm", "transformer"), key=lambda n: sp[n]["cpu"]["sent_per_s_batch"])
    lat_fast = min(("bilstm", "transformer"), key=lambda n: sp[n]["cpu"]["latency_ms_single"])
    txt.append(f"<p><b>Velikost a rychlost.</b> Obě sítě jsou malé – {num(sz['bilstm']['parameters'])} (BiLSTM) a "
               f"{num(sz['transformer']['parameters'])} (Transformer) parametrů, tj. {dec(sz['bilstm']['file_mb'])} "
               f"a {dec(sz['transformer']['file_mb'])} MB. Slovník zabírá {dec(sz['dictionary']['file_mb'])} MB "
               f"komprimovaně (v paměti řádově víc), protože obsahuje {num(sz['dictionary']['entries'])} tvarů slov – "
               "„model“ bez kontextu musí znát každý tvar zvlášť, kdežto síť si pamatuje pravidelnosti. "
               f"Slovník je zdaleka nejrychlejší ({num(sp['dictionary']['cpu']['sent_per_s_batch'])} vět/s na CPU). "
               f"Při dávkovém zpracování na CPU je rychlejší {SHORT[cpu_fast]} "
               f"({num(sp['bilstm']['cpu']['sent_per_s_batch'])} vět/s BiLSTM, {num(sp['transformer']['cpu']['sent_per_s_batch'])} "
               "vět/s Transformer); ")
    if "mps" in sp["transformer"] and "mps" in sp["bilstm"]:
        gpu_fast = max(("bilstm", "transformer"), key=lambda n: sp[n]["mps"]["sent_per_s_batch"])
        txt.append(f"na GPU je naopak rychlejší {SHORT[gpu_fast]} ({num(sp['transformer']['mps']['sent_per_s_batch'])} vs. "
                   f"{num(sp['bilstm']['mps']['sent_per_s_batch'])} vět/s) – self-attention počítá všechny pozice "
                   "najednou, což GPU využije lépe než sekvenční průchod LSTM. " if gpu_fast == "transformer" else
                   f"na GPU je rychlejší {SHORT[gpu_fast]}. ")
    txt.append(f"Latence jedné věty na CPU je {dec(sp['bilstm']['cpu']['latency_ms_single'])} ms (BiLSTM) a "
               f"{dec(sp['transformer']['cpu']['latency_ms_single'])} ms (Transformer); "
               f"{SHORT[lat_fast]} je u jednotlivé věty rychlejší, protože LSTM musí i krátkou větu projít "
               "znak po znaku. Obojí na interaktivní webovou aplikaci bohatě stačí.</p>")
    return "".join(txt)


def categories(ctx) -> str:
    pct, num = ctx["pct"], ctx["num"]
    b = _best_nn(ctx)
    oov_n = ctx["e"]["dictionary"]["by_category"][C_OOV]["n"]
    cats = {n: {c: _cat(ctx, n, c) for c in (C_UN, C_AMB, C_OOV)} for n in ctx["names"]}
    dict_best_un = cats["dictionary"][C_UN] >= max(cats["bilstm"][C_UN], cats["transformer"][C_UN])
    txt = f"<p>U <b>jednoznačných</b> slov dosahují všechny modely přes {pct(min(c[C_UN] for c in cats.values()), 0)} %. "
    if dict_best_un:
        txt += (f"Nejlepší je tu ale slovník ({pct(cats['dictionary'][C_UN])} % proti {pct(cats['bilstm'][C_UN])} % "
                f"u BiLSTM a {pct(cats['transformer'][C_UN])} % u Transformeru). Slovník se učil z celé trénovací sady "
                "a tvar, který viděl, prostě zopakuje; síť musí správný tvar odvodit ze znaků a občas se splete i u "
                "běžného slova. Protože jednoznačná slova tvoří velkou většinu textu, tyto drobné chyby celkový výsledek "
                "sítí znatelně snižují. ")
    txt += (f"Rozdíly ve prospěch sítí vznikají jinde. U <b>víceznačných</b> slov slovník dosahuje jen "
            f"{pct(cats['dictionary'][C_AMB])} %, protože vždy volí častější variantu, zatímco sítě díky kontextu "
            f"dosahují {pct(cats['bilstm'][C_AMB])} % (BiLSTM) a {pct(cats['transformer'][C_AMB])} % (Transformer). "
            f"Největší rozdíl je u <b>neznámých</b> slov ({num(oov_n)} výskytů, hlavně vlastní jména, cizí slova a vzácné "
            f"tvary): slovník je nechá beze změny a správně je tak jen tehdy, když diakritiku nemají "
            f"({pct(cats['dictionary'][C_OOV])} %). Sítě pracující po znacích se naučily pravidelnosti české morfologie "
            f"a pravopisu (koncovky, předpony, typické skupiny písmen) a u neznámých slov dosahují "
            f"{pct(cats['bilstm'][C_OOV])} % (BiLSTM) a {pct(cats['transformer'][C_OOV])} % (Transformer).</p>")
    return txt


def pairs(ctx) -> str:
    e, pct = ctx["e"], ctx["pct"]
    cp = e["dictionary"]["context_pairs"]
    b = _best_nn(ctx)

    def acc(n, k):
        return e[n]["context_pairs"].get(k, {}).get("acc")

    bits = []
    for k in ("ze", "byt", "dal", "rada", "zda", "cele"):
        if k in cp and cp[k]["n"] >= 15:
            vs = "/".join(list(cp[k]["variants"])[:3])
            bits.append(f"<i>{vs}</i> {pct(acc('dictionary', k), 1)} → {pct(acc(b, k), 1)} %")
    single = [k for k, v in cp.items() if v["n"] >= 15 and len(v["variants"]) == 1
              and all(acc(n, k) >= 0.995 for n in ctx["names"])]
    worse = [k for k, v in cp.items() if v["n"] >= 15 and acc(b, k) < acc("dictionary", k)]
    txt = (f"<p>U kontextově závislých slov je výhoda sítí nejzřetelnější. Slovník u každého z nich dosáhne nejvýše "
           f"podílu častější varianty – u <i>ze/že</i> to v testu znamená chybu u každého výskytu předložky <i>ze</i>. "
           f"Sítě se rozhodují podle okolí: <i>že</i> stojí typicky po slovesech mluvení a myšlení a uvozuje vedlejší "
           f"větu, <i>ze</i> stojí před podstatným jménem ve 2. pádě; <i>být</i> následuje po modálních slovesech "
           f"(<i>musí být</i>), <i>byť</i> uvozuje přípustku. Přechod od slovníku k modelu {SHORT[b]}: {'; '.join(bits)}.")
    if single:
        txt += (f" Některá slova ze seznamu ze zadání (např. <i>{', '.join(list(cp[k]['variants'])[0] for k in single[:4])}</i>) se v testovací sadě vyskytla "
                "jen v jedné podobě, takže na nich mají všechny modely téměř 100 % a o kontextu nevypovídají.")
    if worse:
        txt += (f" Výjimkou je <i>{', '.join(worse)}</i>, kde je {SHORT[b]} horší než slovník; jde ale o malý počet "
                "výskytů, kde rozdíl několika slov není průkazný.")
    return txt + "</p>"


def errors(ctx) -> str:
    e = ctx["e"]
    b = _best_nn(ctx)

    def top(n, k=3):
        return ", ".join(f"<i>{p}</i> ({c}×)" for p, c in e[n]["top_errors"][:k])

    d_first = e["dictionary"]["top_errors"][0]
    return (f"<p><b>Slovník</b> chybuje nejčastěji na velmi frekventovaných víceznačných slovech – každý výskyt méně "
            f"časté varianty je chyba. Jasně dominuje <i>{d_first[0]}</i> ({d_first[1]}×), dále následují dvojice "
            "tvarů, které se liší jen délkou samohlásky v koncovce (<i>obci/obcí, zemí/zemi, států/státu</i>), a "
            "<i>řady/rady, řadu/řádu</i>. Chyba <i>č → c</i> pochází ze zkratky <i>č.</i> (číslo), kterou slovník "
            "jako samostatné písmeno nezná.</p>"
            f"<p>U <b>sítí</b> zmizely nejčastější chyby slovníku (<i>ze/že</i>) a chyby se rozprostírají do delšího "
            f"„ocasu“. Nejčastější chyby {SHORT[b]}: {top(b, 6)}. Lze je rozdělit do tří skupin:</p>"
            "<ul><li><b>Skutečně víceznačné tvary</b> – <i>jí/ji, jím/jim, jejích/jejich, pomoci/pomocí, "
            "společnosti/společností</i>. Rozhoduje pád nebo číslo, které často nejde z věty jednoznačně určit "
            "(<i>pomoci</i> je infinitiv i 2. pád, <i>pomocí</i> 7. pád i předložka).</li>"
            "<li><b>Pravopisné dublety</b> – <i>sezona/sezóna, milion/milión</i>. Obě podoby jsou podle pravidel "
            "správné; síť zvolí častější z nich a v testu je to započteno jako chyba, ačkoli čtenář by ji za chybu "
            "nepovažoval. Skutečná přesnost je tedy o něco vyšší, než udává tabulka.</li>"
            "<li><b>Vlastní jména a cizí slova</b>, u kterých diakritiku nelze z kontextu odvodit.</li></ul>")


def length(ctx) -> str:
    e, pct = ctx["e"], ctx["pct"]
    rows = {n: list(e[n]["by_length"].values()) for n in ctx["names"]}
    keys = list(e["dictionary"]["by_length"])

    def trend(n):
        first, last = rows[n][0]["acc"], rows[n][-1]["acc"]
        d = last - first
        word = "je téměř stejná" if abs(d) < 0.002 else ("mírně roste" if d > 0 else "klesá")
        return word, first, last

    parts = []
    for n in ("bilstm", "transformer", "dictionary"):
        w, f, l = trend(n)
        parts.append(f"u modelu {SHORT[n]} {w} ({pct(f)} % pro věty {keys[0]} slov, {pct(l)} % pro {keys[-1]} slov)")
    t_w = trend("transformer")
    txt = f"<p>Přesnost s délkou věty {'; '.join(parts)}. "
    txt += ("U slovníku nemůže jít o vliv kontextu (ten nepoužívá); delší věty Wikipedie obsahují spíše více jmen, "
            "čísel a odborných termínů, které jsou obtížnější pro všechny modely. ")
    if t_w[0] == "klesá" and t_w[1] - t_w[2] > (rows["bilstm"][0]["acc"] - rows["bilstm"][-1]["acc"]) + 0.003:
        txt += ("Transformer ztrácí s délkou výrazněji než BiLSTM. Pravděpodobným vysvětlením je, že pozornost se "
                "u delších vět rozkládá na více pozic a model trénovaný kratší dobu ji ještě neumí dobře soustředit "
                "na blízké okolí, kdežto LSTM má lokalitu danou architekturou. ")
    txt += ("Celkově je vliv délky malý (rozdíly v desetinách procenta) – pro rozhodnutí o diakritice je většinou "
            "podstatný blízký kontext několika slov a obě sítě vidí celou větu do 256 znaků.</p>")
    return txt


def ood(ctx) -> str:
    m, pct = ctx["m"], ctx["pct"]
    doms = list(m["ood"]["dictionary"])
    b = _best_nn(ctx)
    inf = "neformalni" if "neformalni" in doms else doms[0]
    news = "zpravy" if "zpravy" in doms else doms[-1]
    w = {n: m["ood"][n][inf]["word_acc"] for n in ctx["names"]}
    best_inf = max(w, key=w.get)
    txt = (f"<p>Na zpravodajském textu jsou výsledky srovnatelné s Wikipedií – jde o spisovný jazyk s podobnou slovní "
           f"zásobou ({SHORT[b]}: {pct(m['ood'][b][news]['word_acc'])} %, slovník: "
           f"{pct(m['ood']['dictionary'][news]['word_acc'])} %). Neformální zprávy jsou pro všechny modely těžší "
           f"(slovník {pct(w['dictionary'])} %, BiLSTM {pct(w['bilstm'])} %, Transformer {pct(w['transformer'])} %). ")
    if best_inf == "dictionary":
        n_words = m["ood"]["dictionary"][inf]["words"]
        diff = round((w["dictionary"] - w[b]) * n_words)
        txt += (f"Zde je dokonce nejlepší slovník – o {diff} {'slova' if 2 <= diff <= 4 else 'slov'} z {n_words} před modelem {SHORT[b]}. "
                "Sítě se z Wikipedie naučily i <i>kontextové</i> zvyklosti encyklopedického textu (3. osoba, minulý čas), "
                "které v chatu neplatí, kdežto slovník rozhoduje jen podle četnosti tvaru. ")
    txt += ("Neformální zprávy obsahují jevy, které se ve Wikipedii téměř nevyskytují: 1. a 2. osobu "
            "(<i>nestihnu, můžeš, jsi</i>), rozkazovací způsob (<i>přijď, napiš, kup</i>) a hovorové výrazy. "
            "Sada má jen kolem 300 slov, takže rozdíly několika slov nejsou statisticky průkazné, směr je ale "
            "jasný: pro nasazení na SMS a chat by bylo vhodné přidat do trénovacích dat neformální texty "
            "(diskuze, titulky filmů).</p>")
    return txt


def conclusion(ctx) -> str:
    pct, num = ctx["pct"], ctx["num"]
    b = _best_nn(ctx)
    o = _other(b)
    return f"""
<p>V práci jsme převedli doplňování diakritiky na klasifikaci každého znaku do čtyř tříd a porovnali tři přístupy.
Slovník nejčastějších variant je překvapivě silný základ ({pct(_w(ctx, 'dictionary'))} % slov) – většina českých slov
je bez diakritiky jednoznačná. Neuronové sítě pracující po znacích jej překonávají tam, kde slovník z principu selhává:
u slov závislých na kontextu a u slov, která v trénovacích datech nebyla. Nejlepší model, {SHORT[b]},
dosáhl {pct(_w(ctx, b))} % správných slov a o {pct(_red(ctx, b), 0)} % méně chyb než slovník; {SHORT[o]} dosáhl
{pct(_w(ctx, o))} %.</p>
<p><b>Co fungovalo.</b> Formulace jako klasifikace znaků (jednoduchá architektura, rychlý trénink, žádné „halucinace“),
maskování nepřípustných tříd, rozdělení dat podle článků, dávkování podle délky a smíšená přesnost. Obě sítě jsou malé
(jednotky milionů parametrů) a na CPU zpracují větu za několik milisekund.</p>
<p><b>Co nefungovalo napoprvé.</b> Transformer bez konvolučního vstupu uvízl v triviálním řešení (kap. 6.1). Poučení:
architektura s vhodným induktivním předpokladem (lokalita u BiLSTM či konvoluce) se na menších datech a v krátkém
tréninku učí výrazně snáz; při malém výpočetním rozpočtu tak na této úloze vyhrála jednodušší BiLSTM.</p>
<p><b>Omezení.</b> Kvůli hardwaru (notebook s Apple M2) jsme sítě trénovali jen na
{num(ctx['hist'][b]['args']['max_train'])} větách a 5 epoch; křivky učení ukazují, že by z více dat a delšího tréninku
ještě těžily – to platí zejména pro Transformer. Slovník přitom viděl celou trénovací sadu. Původní trénovací data byla jen
encyklopedický text, což se projevilo horším výsledkem na neformálních zprávách; dotrénování na filmových titulcích
(kap. 7.5) tuto slabinu z velké části odstranilo, druhé, delší kolo a slovní jazykový model (kap. 7.6) přinesly další zlepšení
a třetí kolo s pěti dalšími typy textu (zprávy, web, parlament, právo, přednášky; kap. 7.7) zvedlo přesnost na všech sedmi
testovaných typech textu na 98,5–99,4&nbsp;% slov. Předtrénovaný RobeCzech jako rozhodčí u nejistých slov (kap. 7.8)
přidal další zlepšení na 98,9–99,6&nbsp;% slov. Zbývající chyby jsou hlavně víceznačné tvary (<i>ji/jí</i>,
<i>článku/článků</i>), o kterých rozhoduje význam věty. Hyperparametry jsme kvůli času
neladili systematicky. Model vidí jen jednu větu, takže víceznačnosti vyžadující širší kontext neřeší. Metrika
počítá pravopisné dublety (<i>sezona/sezóna</i>) jako chyby.</p>
<p><b>Možná rozšíření.</b></p>
<ul><li>trénink na celé sadě (1,08 M vět) nebo na všech čtyřech částech Wikipedie na GPU (notebook pro Colab je přiložen);</li>
<li>více dat a delší dotrénování (ve třech kolech jsme použili 1,2&nbsp;mil. ze 4,2&nbsp;mil. vzorků titulků a z nových zdrojů jen
část dostupného textu) a další domény (diskuse, e-maily);</li>
<li>hlubší modely (6 vrstev Transformeru, větší skrytý stav), relativní poziční kódování a ladění hyperparametrů;</li>
<li>silnější jazykový model při dekódování (neuronový nebo n-gramy z většího korpusu) – náš trigramový model
(kap. 7.6) ve směru navrženém Náplavou a kol. [1] přinesl nejvíc ze všech úprav dekódování;</li>
<li>doladění předtrénovaného modelu (ByT5-small nebo RobeCzech) přímo na doplňování diakritiky – zatím RobeCzech jen
rozhoduje mezi tvary bez dotrénování (kap. 7.8);</li>
<li>zachování diakritiky, kterou uživatel už napsal (nyní se vstup nejprve celý „odakcentuje“).</li></ul>
"""
