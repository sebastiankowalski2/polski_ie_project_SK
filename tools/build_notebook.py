"""Generuje notebook Lab4_IE_NER_NEL_SK.ipynb (python tools/build_notebook.py).

Notebook korzysta z kodu w katalogu src/ (jeśli go nie ma obok, sam klonuje repozytorium) i wykonuje wszystkie
eksperymenty na żywo. Zasoby niedostępne w danym środowisku (Stanza, sieć do Wikidata) są sygnalizowane, a wtedy
używane są zapisane wyniki z reports/*.json z wyraźnym oznaczeniem źródła.
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# Przetwarzanie języka naturalnego (NLP) i modele generatywne

## Lab 4 – Automatyczna ekstrakcja informacji z polskojęzycznych tekstów: NER, NEL/NED i ekstrakcja relacji

Prowadzący: mgr inż. M. Krzywda

Autor: Sebastian Kowalski

Repozytorium: https://github.com/sebastiankowalski2/polski_ie_project_SK

Celem projektu jest system, który przekształca nieustrukturyzowany tekst w uporządkowane rekordy JSON/CSV. System:

1. rozpoznaje jednostki nazwane (PER, ORG, LOC, DATE, MONEY, PERCENT) trzema podejściami: **regułowym**, **spaCy** i **Stanza**,
2. łączy jednostki z obiektami **Wikidata** (generowanie kandydatów, rozróżnianie, QID, NIL),
3. wydobywa **relacje i zdarzenia** (typ, trigger, argumenty) z normalizacją dat i kwot,
4. udostępnia aplikację CLI do przetwarzania pojedynczych tekstów i zbiorów dokumentów,
5. porównuje metody (Precision / Recall / F1, Accuracy, Recall@k, czas, pamięć).

Kod źródłowy znajduje się w pakiecie `src/` repozytorium; notebook go **uruchamia i opisuje wyniki**. Ekstrakcja nie korzysta z generatywnych modeli językowych.
""")

md("""
## 1. Konfiguracja środowiska i importy

Notebook można uruchomić w katalogu repozytorium albo samodzielnie (wtedy sklonuje repozytorium). Potrzebne biblioteki: `spaCy` (model `pl_core_news_sm`), `Stanza` (model polski), `requests`, `pandas`, `matplotlib`, `psutil`.
Komórka poniżej instaluje brakujące elementy. Jeśli Stanza lub internet są niedostępne, odpowiednie eksperymenty zostaną oznaczone i oparte na zapisanych wynikach z `reports/`.
""")

code('''
import os, sys, json, subprocess, time, importlib.util
from pathlib import Path

REPO_URL = "https://github.com/sebastiankowalski2/polski_ie_project_SK"
if not Path("src/ner.py").exists():
    if Path("../src/ner.py").exists():
        os.chdir("..")
    else:
        subprocess.run(["git", "clone", "-q", REPO_URL, "polski_ie_project_SK"], check=True)
        os.chdir("polski_ie_project_SK")
sys.path.insert(0, os.getcwd())
print("Katalog roboczy:", os.getcwd())

SKIP_INSTALL = os.environ.get("NB_SKIP_INSTALL") == "1"   # do testów automatycznych; normalnie zostaw puste

def pip(*pkgs):
    if not SKIP_INSTALL:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)

for mod, pkg in [("requests", "requests"), ("spacy", "spacy"), ("stanza", "stanza"), ("psutil", "psutil"),
                 ("pandas", "pandas"), ("matplotlib", "matplotlib")]:
    if importlib.util.find_spec(mod) is None:
        pip(pkg)

import spacy
try:
    spacy.load("pl_core_news_sm")
except OSError:
    subprocess.run([sys.executable, "-m", "spacy", "download", "pl_core_news_sm"], check=False)

try:
    if SKIP_INSTALL:
        raise ImportError("pominięto (NB_SKIP_INSTALL=1)")
    import stanza
    if not Path.home().joinpath("stanza_resources", "pl").exists():
        stanza.download("pl", verbose=False)
except Exception as exc:  # brak sieci lub biblioteki
    print("Stanza niedostępna:", str(exc)[:120])

import pandas as pd
import matplotlib.pyplot as plt
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 90)
print("spaCy", spacy.__version__)
''')

md("""
## 2. Dane

### 2.1 Korpus i zbiór referencyjny

Zbiór zawiera **125 polskojęzycznych tekstów** (komunikaty firmowe, wiadomości gospodarcze i regionalne, instytucje, sport, kultura, nauka, teksty długie oraz podzbiór `hard`). Teksty są **autorskie (syntetyczne)** – pisane w stylu prasy i komunikatów, z fikcyjnymi nazwami firm i osób oraz kilkoma rzeczywistymi miastami, instytucjami i firmami. Taki dobór pozwala jednoznacznie opisać adnotacje, ale oznacza, że wyniki **nie są benchmarkiem na prawdziwej prasie** (patrz wnioski).

Wszystkie 125 tekstów ma ręcznie przygotowane adnotacje referencyjne, więc zbiór referencyjny przekracza wymagane 60 tekstów. Adnotacje zapisano w pliku źródłowym `data/source/corpus.txt` w postaci znaczników `[[TYP|tekst]]`, a **pozycje znakowe (start, end) wylicza automatycznie** skrypt `tools/build_dataset.py` – dzięki temu nie ma pomyłek w offsetach, a adnotacje nie pochodzą z żadnego ekstraktora. Zasady adnotacji opisuje `docs/annotation_guidelines.md`.

Podział: **walidacyjny** (50 tekstów, używany do strojenia reguł) i **testowy** (75 tekstów, używany do końcowej oceny).

Taksonomia: **PER** (osoby), **ORG** (organizacje, firmy, instytucje), **LOC** (lokalizacje), **DATE** (daty), **MONEY** (kwoty), **PERCENT** (wartości procentowe).
""")

code('''
r = subprocess.run([sys.executable, "tools/build_dataset.py"], capture_output=True, text=True)
print(r.stdout or r.stderr)

gold = [json.loads(l) for l in Path("data/gold.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
val = [d for d in gold if d["split"] == "val"]; test = [d for d in gold if d["split"] == "test"]
print(f"Dokumenty: {len(gold)} (walidacyjne: {len(val)}, testowe: {len(test)})")

rows = []
for d in gold:
    for e in d["entities"]:
        rows.append({"split": d["split"], "label": e["label"]})
dist = pd.DataFrame(rows).groupby(["label", "split"]).size().unstack(fill_value=0)
dist["razem"] = dist.sum(axis=1)
display(dist)
''')

md("""
### 2.2 Różnorodność tekstów i przykład adnotacji

Teksty różnią się długością (od jednego krótkiego zdania do kilku zdań) i domeną. Poniżej rozkład długości oraz przykładowy dokument z pozycjami encji.
""")

code('''
lens = [len(d["text"]) for d in gold]
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
axes[0].hist(lens, bins=20, color="#4c78a8"); axes[0].set_title("Długość tekstu [znaki]"); axes[0].set_xlabel("znaki"); axes[0].set_ylabel("liczba tekstów")
pd.Series([d["domain"] for d in gold]).value_counts().plot(kind="barh", ax=axes[1], color="#72b7b2"); axes[1].set_title("Domeny tekstów")
plt.tight_layout(); plt.show()

ex = next(d for d in gold if d["id"] == "doc_001")
print(ex["text"])
display(pd.DataFrame(ex["entities"]))
print("Zdarzenia gold:", json.dumps(ex["events"], ensure_ascii=False))
''')

md("""
## 3. Normalizacja dat, kwot i procentów

Moduł `src/normalize.py` zamienia wyrażenia z tekstu na wartości ustrukturyzowane: daty na ISO (`YYYY-MM-DD`, `YYYY-MM` lub `YYYY`), kwoty na liczbę i kod waluty (PLN, EUR, USD…), procenty na liczbę. Kwoty liczone są w arytmetyce dziesiętnej (`Decimal`), więc np. `1,1 mld zł` daje dokładnie `1100000000`. Gdy normalizacja nie jest jednoznaczna (np. data względna, kwartał, nieistniejąca data), funkcja zwraca `None` – **nic nie jest zgadywane**.
""")

code('''
from src.normalize import normalize_date, normalize_money, normalize_percent

demo = pd.DataFrame([
    ("DATE", "15 maja 2026 roku", normalize_date("15 maja 2026 roku")),
    ("DATE", "kwietniu 2026 roku", normalize_date("kwietniu 2026 roku")),
    ("DATE", "2025 roku", normalize_date("2025 roku")),
    ("DATE", "31.02.2026 (nieistniejąca)", normalize_date("31.02.2026")),
    ("DATE", "trzecim kwartale 2026 roku", normalize_date("trzecim kwartale 2026 roku")),
    ("MONEY", "2 miliony złotych", normalize_money("2 miliony złotych")),
    ("MONEY", "18,5 mln zł", normalize_money("18,5 mln zł")),
    ("MONEY", "9 120 zł", normalize_money("9 120 zł")),
    ("MONEY", "35 mln euro", normalize_money("35 mln euro")),
    ("MONEY", "1,1 mld zł", normalize_money("1,1 mld zł")),
    ("PERCENT", "4,2%", normalize_percent("4,2%")),
], columns=["typ", "tekst", "wynik normalizacji"])
display(demo)
''')

md("""
## 4. Ekstraktory NER

Zaimplementowano (moduł `src/ner.py`):

| Metoda | Opis |
|---|---|
| `rule` | **własny** ekstraktor regułowy: wyrażenia regularne (daty, kwoty, procenty), słowniki nazw własnych z odmianą (miasta, państwa, znane instytucje), lista najczęstszych imion, wzorce kontekstowe (słowa-wskaźniki „firma/spółka/klub…”, człony nazw instytucji, przyimki przed nazwami miejsc), rozstrzyganie nakładających się dopasowań wg priorytetu i długości |
| `spacy` | gotowy model `pl_core_news_sm` |
| `stanza` | model polski Stanza (tokenizacja, POS, lematyzacja, NER) |
| `spacy+rules` | hybryda: PER/ORG/LOC z spaCy, DATE/MONEY/PERCENT z reguł (modele polskie nie rozpoznają kwot i procentów) |
| `stanza+rules` | j.w. dla Stanza |

**Ujednolicenie etykiet.** Modele polskie zwracają etykiety korpusu NKJP (`persName`, `orgName`, `placeName`, `geogName`, `date`, `time`). Mapowanie: `persName→PER`, `orgName→ORG`, `placeName/geogName→LOC`, `date→DATE`; etykiety niewspierane (np. `time`) są pomijane. Pozycje znakowe pochodzą bezpośrednio z modeli (`start_char`, `end_char`).
""")

code('''
from src.ner import get_ner_many, map_label

for raw in ["persName", "orgName", "placeName", "geogName", "date", "time"]:
    print(f"{raw:10s} -> {map_label(raw)}")

text = "15 maja 2026 roku firma Comarch zainwestowała 2 miliony złotych w nowe biuro w Krakowie."
for method in ["rule", "spacy"]:
    ents = get_ner_many([text], method)[0]
    print(f"\\n{method}:")
    display(pd.DataFrame([e.to_dict() for e in ents])[["text", "label", "start", "end", "lemma"]])
''')

md("""
## 5. Porównanie metod NER (entity-level exact match)

Ocena uwzględnia **typ i dokładne granice** encji: predykcja jest poprawna tylko wtedy, gdy zgadzają się `start`, `end` i etykieta. Wszystkie metody oceniane są na **tych samych dokumentach** i **tym samym zestawie typów**:

* **Eksperyment A** – wspólny zbiór obsługiwanych typów: PER, ORG, LOC,
* **Eksperyment B** – DATE, MONEY, PERCENT (osobno).

Czas mierzony jest po załadowaniu modelu (ładowanie podane osobno), a pamięć jako RSS procesu po załadowaniu modelu. Jeśli którejś metody nie da się uruchomić w bieżącym środowisku (np. brak Stanza), użyty zostanie zapisany wynik z `reports/` z oznaczeniem źródła.
""")

code('''
from src.compare import load_gold, evaluate_model

MODELS = ["rule", "spacy", "spacy+rules", "stanza"]

def run_split(split):
    docs = load_gold("data/gold.jsonl", split)
    saved_path = Path(f"reports/ner_comparison_{split}.json")
    saved = json.loads(saved_path.read_text(encoding="utf-8")) if saved_path.exists() else None
    out = {}
    for m in MODELS:
        r = evaluate_model(m, docs)
        if r.get("available"):
            r.pop("_preds", None); r["source"] = "uruchomiono teraz"
        elif saved and saved["models"].get(m, {}).get("available"):
            r = dict(saved["models"][m]); r["source"] = f"zapisany wynik ({saved_path.name})"
        else:
            r["source"] = "niedostępny"
        out[m] = r
    return docs, out

docs_test, res_test = run_split("test")
docs_val, res_val = run_split("val")
for m, r in res_test.items():
    print(f"{m:12s} {r['source']}")
''')

md("""
### 5.1 Eksperyment A – PER + ORG + LOC (zbiór testowy)
""")

code('''
def ner_table(results, key):
    rows = []
    for m, r in results.items():
        if not r.get("available"):
            continue
        s = r[key]["micro"]
        rows.append({"model": m, "precision": s["precision"], "recall": s["recall"], "f1": s["f1"],
                     "TP": s["tp"], "FP": s["fp"], "FN": s["fn"], "źródło": r["source"]})
    return pd.DataFrame(rows).set_index("model")

tab_a = ner_table(res_test, "core")
display(tab_a.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}"}))

labels = ["PER", "ORG", "LOC"]
per_label = pd.DataFrame({m: {l: r["core"]["per_label"].get(l, {}).get("f1") for l in labels}
                          for m, r in res_test.items() if r.get("available")}).T
print("F1 per etykieta:"); display(per_label.style.format("{:.3f}"))

val_tab = ner_table(res_val, "core")[["precision", "recall", "f1"]]
print("Zbiór walidacyjny (używany do strojenia reguł):"); display(val_tab.style.format("{:.3f}"))
''')

code('''
fig, ax = plt.subplots(figsize=(9, 4.5))
per_label.plot(kind="bar", ax=ax, rot=0)
ax.set_ylabel("F1 (exact match)"); ax.set_ylim(0, 1.05); ax.set_title("PER / ORG / LOC – F1 per etykieta (zbiór testowy)")
ax.legend(title="etykieta"); plt.tight_layout(); plt.show()
''')

md("""
### 5.2 Eksperyment B – DATE + MONEY + PERCENT (zbiór testowy)

Modele polskie nie mają etykiet MONEY ani PERCENT, więc dla nich kwoty i procenty zawsze są pominięte (F1 = 0 dla tych etykiet). Dlatego dodano warianty hybrydowe (`*+rules`), w których wartości rozpoznają reguły.
""")

code('''
tab_b = ner_table(res_test, "values")
display(tab_b.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}"}))
vlabels = ["DATE", "MONEY", "PERCENT"]
per_label_b = pd.DataFrame({m: {l: r["values"]["per_label"].get(l, {}).get("f1", 0.0) for l in vlabels}
                            for m, r in res_test.items() if r.get("available")}).T
display(per_label_b.style.format("{:.3f}"))
''')

md("""
### 5.3 Typy błędów i przykłady

Błędy klasyfikowane są jako: `boundary` (dobry typ, złe granice), `type` (dobre granice, zły typ), `boundary+type`, `missed` (encja pominięta) i `spurious` (encja nadmiarowa).
""")

code('''
kinds = ["boundary", "type", "boundary+type", "missed", "spurious"]
err = pd.DataFrame({m: {k: r["errors_core"]["counts"].get(k, 0) for k in kinds}
                    for m, r in res_test.items() if r.get("available")}).T
display(err)
err.plot(kind="bar", stacked=True, figsize=(9, 4), rot=0, title="Błędy PER/ORG/LOC wg typu (zbiór testowy)")
plt.ylabel("liczba błędów"); plt.tight_layout(); plt.show()

for m, r in res_test.items():
    if not r.get("available"):
        continue
    print(f"\\n=== {m} ===")
    for kind, exs in r["errors_core"]["examples"].items():
        for x in exs[:2]:
            print(f"  {kind:14s}", {k: v for k, v in x.items()})
''')

md("""
Przykłady **poprawnie** rozpoznanych jednostek (zgodny typ i dokładne granice) – wielowyrazowych lub w formie odmienionej:
""")

code('''
rows = []
for method in ["rule", "spacy"]:
    for d, ents in zip(docs_test, get_ner_many([d["text"] for d in docs_test], method)):
        gold_set = {(e["start"], e["end"], e["label"]) for e in d["entities"]}
        for e in ents:
            if e.label in ("PER", "ORG", "LOC") and (e.start, e.end, e.label) in gold_set and (" " in e.text or e.text != (e.lemma or e.text)):
                rows.append({"model": method, "encja": e.text, "typ": e.label, "forma podstawowa": e.lemma})
ok = pd.DataFrame(rows).drop_duplicates()
display(ok.groupby("model").head(8).reset_index(drop=True))
''')

md("""
### 5.4 Wielowyrazowość, odmiana i nazwy spoza słowników – wynik wg domeny

Podzbiór `hard` zawiera teksty bez słów-wskaźników (np. „firma”, „spółka”), z rzadkimi imionami i nazwami spoza słowników – to miejsce, w którym metody oparte na słownikach i wzorcach powinny wypadać najsłabiej.
""")

code('''
dom = pd.DataFrame({m: {d: v["core_f1"] for d, v in r["by_domain"].items()}
                    for m, r in res_test.items() if r.get("available")})
dom["liczba tekstów"] = pd.Series({d: v["n_docs"] for d, v in next(iter(res_test.values()))["by_domain"].items()})
display(dom.style.format({m: "{:.2f}" for m in dom.columns if m != "liczba tekstów"}, na_rep="–"))
''')

md("""
### 5.5 Czas przetwarzania i zasoby

Pomiar dotyczy przetworzenia zbioru testowego (75 tekstów) na CPU, po załadowaniu modelu. **Każdą metodę mierzymy w osobnym procesie** (`python -m src.compare`), żeby czas ładowania i pamięć nie były zniekształcone przez modele wczytane wcześniej w sesji notebooka. Wartości zależą od sprzętu i obciążenia, więc interpretujemy **rzędy wielkości**, a nie dokładne liczby.
""")

code('''
import tempfile
rows = []
for m in MODELS:
    with tempfile.TemporaryDirectory() as tmp:
        out_json = Path(tmp) / "perf.json"
        subprocess.run([sys.executable, "-m", "src.compare", "--split", "test", "--models", m, "--output", str(out_json)],
                       capture_output=True, text=True)
        x = json.loads(out_json.read_text(encoding="utf-8"))["models"][m] if out_json.exists() else {}
    if x.get("available"):
        pomiar = "osobny proces"
    elif res_test[m].get("available"):
        x, pomiar = res_test[m], "bieżąca sesja/zapisany wynik (nieizolowany)"
    else:
        continue
    rows.append({"model": m, "ładowanie [s]": x["load_seconds"], "przetwarzanie [s]": x["process_seconds"], "dok./s": x["docs_per_second"],
                 "RSS po załadowaniu [MB]": x["rss_mb_after_load"], "pomiar": pomiar})
perf = pd.DataFrame(rows).set_index("model")
display(perf.style.format({"ładowanie [s]": "{:.2f}", "przetwarzanie [s]": "{:.3f}", "dok./s": "{:.1f}", "RSS po załadowaniu [MB]": "{:.0f}"}))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
perf["dok./s"].plot(kind="bar", ax=axes[0], logy=True, rot=0, color="#f58518"); axes[0].set_title("Przepustowość [dok./s], skala log.")
perf["RSS po załadowaniu [MB]"].plot(kind="bar", ax=axes[1], rot=0, color="#54a24b"); axes[1].set_title("Pamięć (RSS) po załadowaniu [MB]")
plt.tight_layout(); plt.show()
''')

md("""
## 6. Linkowanie encji z Wikidata (NEL/NED)

Moduł `src/linker.py` realizuje etapy:

1. **Generowanie kandydatów** – `wbsearchentities` dla formy powierzchniowej i formy podstawowej (lematu) wzmianki, w języku polskim i angielskim (nazwy kanoniczne i aliasy); lemat jest potrzebny, bo wyszukiwarka nie zna odmienionych form („Krakowie” → „Kraków”).
2. **Wzbogacenie kandydatów** – `wbgetentities`: etykiety, opisy, aliasy, `instance of` (P31) oraz liczba sitelinków (miara popularności).
3. **Rozróżnianie (NED)** – wynik kandydata łączy: dopasowanie nazwy/aliasu, **zgodność typu** z typem z NER (P31 + słowa kluczowe w opisie; kandydaci typu strona ujednoznaczniająca, nazwisko, film itp. są penalizowani), popularność, zgodność **domeny tematycznej kontekstu** z opisem (np. sport, motoryzacja, geografia) oraz nakładanie się słów kontekstu z opisem.
4. **Entity Linking** – przypisanie QID najlepszego kandydata.
5. **NIL** – zwracany, gdy najlepszy kandydat ma niezgodny typ, brak dokładnego dopasowania nazwy lub zbyt niską pewność. Błąd komunikacji (`ERROR`) to osobny status – nie jest mylony z NIL.

Komunikacja z API obejmuje: limit czasu, ponawianie z odczekaniem (HTTP 429/5xx, `maxlag`, `Retry-After`), przerwę między zapytaniami, cache na dysku (`.cache/wikidata.json`), obsługę niepoprawnych odpowiedzi i brakujących danych (encje bez opisu/etykiety w danym języku).

**Trzy strategie** do porównania: `first` (pierwszy wynik wyszukiwania dla formy z tekstu, baseline), `first_lemma` (pierwszy wynik dla formy podstawowej – pozwala oddzielić wpływ lematyzacji od wpływu kontekstu) i `context` (typ + kontekst + NIL).
""")

code('''
from src.linker import EntityLinker, WikidataClient, WikidataError

client = WikidataClient(cache_path=".cache/wikidata.json")
try:
    probe = client.search("Cracovia", "pl", 5)
    NET = True
    print("Dostęp do Wikidata: TAK. Przykład wbsearchentities('Cracovia'):")
    display(pd.DataFrame([{"id": x["id"], "label": x.get("label"), "description": x.get("description")} for x in probe]))
except WikidataError as exc:
    NET = False
    print("Dostęp do Wikidata: NIE (", str(exc)[:100], "). Eksperymenty NEL użyją zapisanych wyników z reports/nel_eval.json.")
''')

md("""
### 6.1 Nazwy wieloznaczne: Cracovia, Omega, Jaguar

Poniżej te same wzmianki w różnych kontekstach, linkowane obiema strategiami. Dla `first` kontekst nie ma znaczenia; dla `context` decydują typ i otoczenie. Przykład „Softlab” to nazwa fikcyjnej spółki z tekstu, która nie ma odpowiednika w Wikidata – poprawną decyzją byłby NIL, a w Wikidata istnieje inna firma o tej nazwie, co pokazuje trudność NIL.
""")

code('''
tests = [
    ("Cracovia", "ORG", "Klub Cracovia pokonał na własnym stadionie Wisłę Płock 2:1."),
    ("Omega", "ORG", "Zegarki Omega cieszą się popularnością wśród kolekcjonerów w Szwajcarii."),
    ("Jaguar", "ORG", "Marka Jaguar pokazała w Londynie koncepcyjny model samochodu elektrycznego."),
    ("Wisła", "LOC", "Rzeka Wisła przepływa przez Kraków i Warszawę."),
    ("Wisły", "ORG", "Kibice Wisły zebrali 120 tysięcy złotych na nowy sztandar klubu."),
    ("Softlab", "ORG", "Spółka Softlab zatrudni w Poznaniu 120 nowych programistów."),
]
if NET:
    rows = []
    for strategy in ("first", "first_lemma", "context"):
        lk = EntityLinker(client, strategy)
        for mention, label, ctx in tests:
            res = lk.link(mention, label, ctx, lemma={"Wisły": "Wisła"}.get(mention))
            top = res.candidates[0] if res.candidates else {}
            rows.append({"strategia": strategy, "wzmianka": mention, "typ": label, "status": res.status, "QID": res.qid,
                         "etykieta kandydata": (top.get("label") if res.qid else "—"),
                         "opis": (top.get("description") if res.qid else res.reason)})
    client.flush()
    display(pd.DataFrame(rows).sort_values(["wzmianka", "strategia"]))
else:
    print("Brak dostępu do Wikidata – komórka pominięta.")
''')

md("""
Dla nazw wieloznacznych ten sam napis występuje w innych znaczeniach, także takich, których NER nie oznaczyłby jako PER/ORG/LOC (zwierzę, litera alfabetu). Typ `ANY` oznacza **wzmiankę bez typu** – ograniczenie typu jest wtedy wyłączone i o sensie decyduje kontekst. Pokazuje to działanie sygnału kontekstowego w oderwaniu od typu.
""")

code('''
ambiguous = [
    ("Cracovia", "ORG", "Klub Cracovia pokonał na własnym stadionie Wisłę Płock 2:1."),
    ("Cracovia", "ANY", "Cracovia to łacińska nazwa miasta nad Wisłą."),
    ("Omega", "ORG", "Zegarki Omega cieszą się popularnością wśród kolekcjonerów."),
    ("Omega", "ANY", "Litera omega kończy alfabet grecki."),
    ("Jaguar", "ORG", "Marka Jaguar pokazała koncepcyjny model samochodu elektrycznego."),
    ("Jaguar", "ANY", "Jaguar polował w dżungli na kapibary, to drapieżny ssak."),
]
if NET:
    rows = []
    for strategy in ("first_lemma", "context"):
        lk = EntityLinker(client, strategy)
        for mention, label, ctx in ambiguous:
            res = lk.link(mention, label, ctx)
            top = res.candidates[0] if res.candidates else {}
            rows.append({"wzmianka": mention, "typ": label, "kontekst": ctx, "strategia": strategy, "status": res.status, "QID": res.qid,
                         "wybrany obiekt": (f"{top.get('label')} – {top.get('description')}" if res.qid else res.reason)})
    client.flush()
    display(pd.DataFrame(rows).sort_values(["wzmianka", "typ", "strategia"]))
else:
    print("Brak dostępu do Wikidata – komórka pominięta.")
''')

md("""
### 6.2 Ocena skuteczności linkowania

Zbiór `data/nel_gold.jsonl` zawiera wzmianki z ręcznie przypisanymi QID-ami lub **NIL** (obiekt nie istnieje w Wikidata – np. fikcyjne spółki). Rozróżniamy dwa tryby:

* **gold mentions** – linkowane są wzmianki z poprawnych adnotacji (izolowana jakość linkowania),
* **pipeline** – wzmianki pochodzą z automatycznego NER (tu: spaCy); wzmianka niewykryta lub z błędnymi granicami/typem jest błędem końcowym.

Metryki: **Accuracy** (NIL poprawny = trafienie), Accuracy dla wzmianek linkowalnych, **Recall@k** generowania kandydatów (czy poprawny QID jest wśród k kandydatów) oraz **NIL** (precision/recall/F1 decyzji o braku obiektu). Wzmianki niewykryte przez NER liczą się jako błąd Accuracy, ale nie są mylone z błędnym linkiem zamiast NIL.
""")

code('''
from src.eval_nel import load_links, evaluate, gold_fingerprint

links, skipped = load_links("data/nel_gold.jsonl", "all")
print(f"Wzmianek ocenianych: {len(links)}, pominięto nieoznaczonych: {skipped}; gold NIL: {sum(l['is_nil'] for l in links)}")

nel_report = None
if NET:
    nel_report = {"gold_sha1": gold_fingerprint(), "n_mentions": len(links), "skipped_unannotated": skipped, "ner_model": "spacy", "results": {}}
    for mode in ("gold", "pipeline"):
        for strategy in ("first", "first_lemma", "context"):
            nel_report["results"][f"{mode}/{strategy}"] = evaluate(links, EntityLinker(client, strategy), mode, "spacy")
    nel_report["api_stats"] = client.stats; client.flush()
    Path("reports/nel_eval.json").write_text(json.dumps(nel_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wyniki policzone teraz i zapisane do reports/nel_eval.json; statystyki API:", client.stats)
elif Path("reports/nel_eval.json").exists():
    saved_nel = json.loads(Path("reports/nel_eval.json").read_text(encoding="utf-8"))
    if saved_nel.get("gold_sha1") == gold_fingerprint():
        nel_report = saved_nel
        print("Brak sieci – wczytano zapisane wyniki reports/nel_eval.json (zgodne z bieżącym gold).")
    else:
        print("Brak sieci, a zapisane reports/nel_eval.json jest NIEAKTUALNE (inna wersja gold) – pomijam je, "
              "żeby nie pokazywać błędnych liczb. Uruchom notebook z dostępem do internetu.")
else:
    print("Brak sieci i brak zapisanych wyników NEL.")
''')

code('''
if nel_report:
    rows = []
    for k, r in nel_report["results"].items():
        rows.append({"tryb/strategia": k, "Accuracy": r["accuracy"], "Acc. (linkowalne)": r["accuracy_non_nil"],
                     "Recall@1": r["recall_at_k"]["1"], "Recall@3": r["recall_at_k"]["3"],
                     "Recall@5": r["recall_at_k"]["5"], "Recall@10": r["recall_at_k"]["10"],
                     "niewykryte przez NER": r.get("n_ner_miss", 0), "błędy API": r.get("n_api_errors", 0)})
    nel_tab = pd.DataFrame(rows).set_index("tryb/strategia")
    display(nel_tab.style.format("{:.3f}", subset=[c for c in nel_tab.columns if c not in ("niewykryte przez NER", "błędy API")]))

    nrows = []
    for k, r in nel_report["results"].items():
        n = r["nil"]
        nrows.append({"tryb/strategia": k, "gold NIL": r["n_gold_nil"], "NIL P": n["precision"], "NIL R": n["recall"], "NIL F1": n["f1"],
                      "fałszywy QID zamiast NIL": r["wrong_link_instead_of_nil"], "zbędny NIL (obiekt istnieje)": n["fp"]})
    display(pd.DataFrame(nrows).set_index("tryb/strategia").style.format("{:.3f}", subset=["NIL P", "NIL R", "NIL F1"]))

    nel_tab[["Accuracy", "Recall@1", "Recall@5"]].plot(kind="bar", figsize=(9, 4), rot=0, title="Linkowanie: first vs context")
    plt.ylim(0, 1.05); plt.tight_layout(); plt.show()
''')

md("""
### 6.3 Analiza błędów linkowania

Poniżej błędy trybu `gold` dla obu strategii (kandydaci pochodzą z odpowiedzi API). Typowe przyczyny: odmieniona forma bez lematu (`first` zwraca „Krakovec” dla „Krakowie”), brak wyników dla odmienionej formy (NIL zamiast QID), wybór niewłaściwego sensu przy nazwach wieloznacznych, oraz **fałszywe dopasowanie zamiast NIL**, gdy w Wikidata istnieje inny obiekt o tej samej nazwie.
""")

code('''
if nel_report:
    for k in ("gold/first", "gold/context"):
        print(f"\\n=== {k} ===")
        errs = nel_report["results"][k]["errors"]
        display(pd.DataFrame([{"wzmianka": e["mention"], "gold": e["gold"], "predykcja": e["pred"], "status": e["status"],
                               "powód": e["reason"], "top kandydat": " | ".join(map(str, e["top"][0])) if e["top"] else ""} for e in errs]))
''')

md("""
## 7. Ekstrakcja relacji i zdarzeń

Moduł `src/extraction.py` działa na spanach encji z wybranego ekstraktora NER:

* **Zdarzenia**: `INVESTMENT`, `OPENING`, `HIRING`, `ACQUISITION`. Trigger znajdowany jest wzorcem leksykalnym (np. `zainwestow*`, `otworzy*`, `zatrudni*`, `przej(ął|ęła)`; trigger nominalny „inwestycja” wymaga organizacji-podmiotu przed nim). Argumenty: `organization`, `amount`+`currency`, `location` (po przyimku „w/we/na/pod/koło…”, nie „z siedzibą w”), `date` (znormalizowana), a dodatkowo `target` (przejęcia) i `employees` (zatrudnienie).
* **Relacje**: `pracuje_w`, `jest_prezesem`, `ma_siedzibę_w`, `przejął`, `zainwestował_w` – tylko gdy występuje **wzorzec** (np. „PER pracuje w ORG”, „ORG z siedzibą w LOC”); samo współwystępowanie encji w zdaniu nie tworzy relacji.
* **Poziom zdania**: argumenty brane są z tego samego zdania co trigger; czego nie ma w zdaniu – `null` (nic nie jest domyślane; brak koreferencji).
""")

code('''
from src.extraction import extract_relations_events

text = "15 maja 2026 roku firma Comarch zainwestowała 2 miliony złotych w nowe biuro w Krakowie."
ents = [e.to_dict() for e in get_ner_many([text], "rule")[0]]
rels, evs = extract_relations_events(text, ents)
event = {k: v for k, v in evs[0].items() if k not in ("sentence", "trigger_span")}
print(json.dumps(event, ensure_ascii=False, indent=2))

for t in ["Anna Nowak pracuje w Comarch.",
          "Anna Nowak i Comarch pojawili się w Krakowie.",
          "Orlen otworzył nowe biuro.",
          "Spółka Zakłady Mięsne Dobrosław otworzyła zakład. Inwestycja kosztowała 18 mln zł 3 marca 2026 roku."]:
    e = [x.to_dict() for x in get_ner_many([t], "rule")[0]]
    r, v = extract_relations_events(t, e)
    print(f"\\n{t}\\n  relacje: {r}\\n  zdarzenia: {[{k: x for k, x in ev.items() if k not in ('sentence','trigger_span')} for ev in v]}")
''')

md("""
Powyższe przykłady pokazują: wynik zgodny z oczekiwanym rekordem z zadania; **relację** wykrytą tylko wtedy, gdy jest wzorzec; **`null`** dla brakujących argumentów; brak przenoszenia argumentów między zdaniami (kwota i data z drugiego zdania nie trafiają do zdarzenia z pierwszego).

### 7.1 Ocena względem adnotacji referencyjnych

Zdarzenia dopasowujemy po **typie i triggerze** (detekcja); wynik *strict* wymaga ponadto zgodności **wszystkich argumentów** (`null` = `null` liczy się jako poprawne). Dodatkowo podajemy trafność poszczególnych argumentów dla poprawnie wykrytych zdarzeń. Ocenę wykonano dwukrotnie: na encjach **gold** (izolowana jakość reguł) i na encjach z modeli NER (**propagacja błędów NER** do późniejszych etapów).
""")

code('''
from src.eval_ie import run as run_ie

saved_ie = json.loads(Path("reports/ie_eval_test.json").read_text(encoding="utf-8")) if Path("reports/ie_eval_test.json").exists() else None
ie = {}
for src_name in ["gold", "rule", "spacy+rules", "stanza+rules"]:
    try:
        res, _, _ = run_ie(docs_test, src_name); res["source"] = "uruchomiono teraz"; ie[src_name] = res
    except RuntimeError:
        if saved_ie and saved_ie["sources"].get(src_name, {}).get("available"):
            res = dict(saved_ie["sources"][src_name]); res["source"] = "zapisany wynik (ie_eval_test.json)"; ie[src_name] = res

n_ev = sum(len(d["events"]) for d in docs_test); n_rel = sum(len(d["relations"]) for d in docs_test)
print(f"Zbiór testowy: {n_ev} zdarzeń i {n_rel} relacji gold")
tab_ie = pd.DataFrame({s: {"zdarzenia: detekcja F1": r["events"]["detection"]["f1"], "zdarzenia: strict F1": r["events"]["strict"]["f1"],
                           "relacje P": r["relations"]["precision"], "relacje R": r["relations"]["recall"], "relacje F1": r["relations"]["f1"],
                           "źródło": r["source"]} for s, r in ie.items()}).T
tab_ie.index.name = "encje z"
display(tab_ie.style.format({c: "{:.3f}" for c in tab_ie.columns if c != "źródło"}))

args = ["organization", "target", "amount", "currency", "location", "date", "employees"]
display(pd.DataFrame({s: r["events"]["argument_accuracy"] for s, r in ie.items()}).T[args].style.format("{:.3f}", na_rep="–"))

strict = tab_ie["zdarzenia: strict F1"].astype(float)
strict.plot(kind="bar", rot=0, figsize=(7, 3.6), title="Zdarzenia (strict F1) w zależności od źródła encji", color="#b279a2")
plt.ylim(0, 1.05); plt.tight_layout(); plt.show()
''')

md("""
### 7.2 Przykłady błędów w ekstrakcji zdarzeń (encje gold)

Poniżej różnice między adnotacją a predykcją, gdy encje są poprawne – czyli błędy samych reguł i lematyzacji.
""")

code('''
from src.extraction import extract_relations_events
diffs = []
for d in docs_test:
    _, evs_p = extract_relations_events(d["text"], d["entities"])
    for g in d["events"]:
        p = next((x for x in evs_p if x["event_type"] == g["event_type"] and x["trigger"].casefold() == g["trigger"].casefold()), None)
        if p is None:
            diffs.append({"id": d["id"], "problem": "zdarzenie niewykryte", "gold": g["trigger"], "predykcja": None}); continue
        for a in ["organization", "target", "amount", "currency", "location", "date", "employees"]:
            if g.get(a) != p.get(a):
                diffs.append({"id": d["id"], "problem": f"argument: {a}", "gold": g.get(a), "predykcja": p.get(a), "tekst": d["text"][:90]})
display(pd.DataFrame(diffs))
''')

md("""
## 8. Aplikacja: przetwarzanie pojedynczych tekstów i zbiorów dokumentów

Aplikacja CLI (`extract.py` → `src/extract.py`) wczytuje `.txt`, `.json` i `.jsonl`, pozwala **przełączać ekstraktor NER parametrem `--model`** bez zmian w kodzie (`rule`, `spacy`, `stanza`, `transformers`, `spacy+rules`, `stanza+rules`), linkuje encje (`--link-strategy first|context`, pominięcie `--no-link`), wydobywa relacje i zdarzenia oraz zapisuje wynik do **JSON/JSONL/CSV**. Każdy rekord zawiera tekst źródłowy, encje z pozycjami, QID-y (lub NIL), relacje i zdarzenia. Zestawienie modeli generuje `python -m src.compare`.

Przykładowe uruchomienia (wsadowo – cały zbiór; oraz pojedynczy plik tekstowy):
""")

code('''
Path("results").mkdir(exist_ok=True)
Path("results/pojedynczy_tekst.txt").write_text(
    "15 maja 2026 roku firma Comarch zainwestowała 2 miliony złotych w nowe biuro w Krakowie. "
    "Anna Nowak pracuje w Comarch.", encoding="utf-8")

def cli(*args):
    r = subprocess.run([sys.executable, "extract.py", *args], capture_output=True, text=True)
    print("$ python extract.py", " ".join(args)); print(r.stdout.strip() or r.stderr.strip()[-400:]); print()

cli("--input", "data/documents.jsonl", "--output", "results/notebook_rule.jsonl", "--model", "rule", "--no-link")
cli("--input", "data/documents.jsonl", "--output", "results/notebook_spacy_rules.csv", "--model", "spacy+rules", "--no-link")
cli("--input", "results/pojedynczy_tekst.txt", "--output", "results/pojedynczy_tekst.json", "--model", "rule", "--no-link")
if NET:
    cli("--input", "data/documents.jsonl", "--output", "results/sample_context.jsonl", "--model", "spacy", "--link-strategy", "context")
    cli("--input", "data/documents.jsonl", "--output", "results/sample_first.jsonl", "--model", "spacy", "--link-strategy", "first")
''')

code('''
rec = json.loads(Path("results/pojedynczy_tekst.json").read_text(encoding="utf-8"))[0]
print(json.dumps({k: rec[k] for k in ("text", "ner_model", "entities", "relations", "events")}, ensure_ascii=False, indent=1)[:2200])
print("\\nFragment CSV:")
display(pd.read_csv("results/notebook_spacy_rules.csv").head(8))
''')

md("""
### 8.1 Przykład z linkowaniem (QID / NIL)

Jeżeli dostępna jest sieć, wynik z linkowaniem (strategia `context`) pokazuje przypisane QID-y, status i powód NIL.
""")

code('''
sample_path = Path("results/sample_context.jsonl")
if sample_path.exists():
    recs = [json.loads(l) for l in sample_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = []
    for rcd in recs[:12]:
        for e in rcd["entities"]:
            if e["label"] in ("PER", "ORG", "LOC"):
                rows.append({"doc": rcd["id"], "encja": e["text"], "typ": e["label"], "QID": e.get("qid"), "status": e.get("link_status"),
                             "powód": e.get("link_reason")})
    display(pd.DataFrame(rows).head(25))
else:
    print("Brak results/sample_context.jsonl (wymaga sieci). Plik jest generowany komendą:\\n"
          "python extract.py --input data/documents.jsonl --output results/sample_context.jsonl --model spacy --link-strategy context")
''')

md("""
## 9. Odpowiedzi na pytania badawcze

**1. Które podejście do NER osiąga najwyższą skuteczność?** Patrz tabela w pkt 5.1. Na tym korpusie najwyższy F1 dla PER/ORG/LOC uzyskał ekstraktor regułowy, następnie Stanza, a najniższy spaCy `pl_core_news_sm`. **Ostrzeżenie:** korpus napisano razem z regułami, więc przewaga reguł jest zawyżona (patrz wnioski); kolejność modeli ML (Stanza > spaCy) jest bardziej wiarygodnym wnioskiem.

**2. Reguły vs modele ML.** Reguły mają bardzo wysoką precyzję (nie „halucynują” encji) kosztem recallu: pomijają nazwy spoza słowników bez słów-wskaźników. Modele ML mają mniejszą precyzję (granice i typy) – szczególnie spaCy dla ORG.

**3. Nazwy wielowyrazowe, odmiana, nazwy spoza słowników.** Nazwy wielowyrazowe są głównym źródłem błędów granic (`boundary`) u modeli ML (np. dołączanie „w Łodzi” lub słowa „Spółka” do nazwy). Reguły radzą sobie z odmianą tylko dla form wypisanych w słowniku i wzorców przyimkowych; modele ML uogólniają odmianę, ale mylą typy nazw nieznanych (`type`). Wyniki wg domen (pkt 5.4) pokazują spadek jakości na podzbiorze `hard`.

**4. Granice i typy.** Modele nie zgadzają się ze zbiorem referencyjnym ani między sobą w wielu przypadkach (tabela błędów, pkt 5.3). Najczęstsze błędy: `boundary` (Stanza, spaCy), `type` (spaCy: ORG→PER) oraz `missed` (reguły).

**5. Czy kontekst poprawia NED?** Częściowo. Na wzmiankach gold Accuracy wynosi: `first` 0,258, `first_lemma` 0,839, `context` 0,903 (pkt 6.2). Większość przewagi nad `first` wynika więc z **lematyzacji** (wyszukiwarka nie znajduje odmienionych form, np. „Krakowie”). Kontekst i typ dokładają na tym zbiorze niewiele: poprawiają trzy wzmianki wieloznaczne (Cracovia ×2 → klub zamiast miasta Kraków, Omega → szwajcarska firma zamiast węgierskiego zespołu), ale pogarszają jedną („Berlin” → Berlin w New Hampshire). W pełnym procesie z NER spaCy `first_lemma` i `context` dają ten sam wynik (0,742). Przewagę kontekstu najlepiej widać w pkt 6.1: dla tych samych napisów wybiera inny sens zależnie od zdania (Omega: firma zegarków vs litera alfabetu greckiego; Jaguar: zwierzę vs producent samochodów), czego strategie `first*` nie potrafią. Przy 31 wzmiankach (w tym tylko kilku wieloznacznych) różnicy między `context` a `first_lemma` nie można uznać za statystycznie potwierdzoną.

**6. Kiedy NIL?** Gdy w Wikidata nie ma obiektu (fikcyjne spółki), gdy typ najlepszego kandydata nie zgadza się z typem wzmianki oraz gdy nazwa nie pasuje dokładnie do etykiety/aliasu. Najtrudniejszy przypadek to **inny, istniejący obiekt o tej samej nazwie** (np. „Softlab”; podobnie fikcyjna „Anna Nowak” z przykładu została powiązana z istniejącym obiektem Q88769) – system go wiąże zamiast zwrócić NIL, co widać w analizie błędów (pkt 6.3). Zbyt ostrożny NIL też się zdarza: dla „Kibice Wisły” (klub) `context` zwrócił NIL z powodu zbyt niskiej pewności.

**7. Wpływ błędów NER na relacje i zdarzenia.** Pkt 7.1: z encjami gold strict F1 zdarzeń jest najwyższy, a przy encjach z modeli spada – najmocniej tam, gdzie NER myli typ lub granice ORG (argument `organization`). Wykrycie samego zdarzenia (trigger) jest odporne na błędy NER, ale argumenty nie. Błędny span w NER uniemożliwia też późniejsze poprawne linkowanie (pkt 6.2, tryb `pipeline`).

**8. Czas i zasoby.** Pkt 5.5: ekstraktor regułowy jest o rzędy wielkości szybszy i lżejszy; spaCy przetwarza od około stu do kilkuset dokumentów na sekundę przy kilkuset MB RAM; Stanza jest o rząd wielkości wolniejsza na CPU (około 1–2 dok./s), zajmuje ponad 1 GB i ładuje się kilkadziesiąt sekund.
""")

md("""
## 10. Podsumowanie wymagań

| Wymaganie | Realizacja |
|---|---|
| Korpus ≥ 100 fragmentów o zróżnicowanej długości i strukturze | 125 tekstów (35–380 znaków, 10 domen), `data/documents.jsonl` |
| Taksonomia PER, ORG, LOC, DATE, MONEY, PERCENT | `docs/annotation_guidelines.md`, `data/source/corpus.txt` |
| Zbiór referencyjny ≥ 60 tekstów z pozycjami (start, end), podział walidacja/test | 125 tekstów, 50 val / 75 test, `data/gold.jsonl` |
| Metoda regułowa (re + słowniki) | `src/ner.py::rule_ner` |
| spaCy | `src/ner.py::spacy_ner_many` (`pl_core_news_sm`) |
| Stanza lub Transformers | Stanza (`stanza_ner_many`); Transformers dostępny opcjonalnie |
| Ujednolicenie etykiet | `map_label` (NKJP → PER/ORG/LOC/DATE) |
| P / R / F1, entity-level exact match | `src/evaluation.py`, pkt 5 |
| Eksperyment osobno dla DATE/MONEY/PERCENT | pkt 5.2 |
| Wikidata: kandydaci (nazwy, aliasy), NED, QID, NIL | `src/linker.py`, pkt 6 |
| Test nazw wieloznacznych (Cracovia, Omega, Jaguar) | pkt 6.1 |
| Dwie strategie linkowania, Accuracy, Recall@k, NIL | pkt 6.2 |
| gold mentions vs pipeline | pkt 6.2 (`gold/*` i `pipeline/*`) |
| Obsługa błędów HTTP, limitów, brakujących danych | `WikidataClient` (retry, 429, cache), testy w `tests/test_pipeline.py` |
| Relacje i zdarzenia (typ, trigger, argumenty, `null`) | `src/extraction.py`, pkt 7 |
| Normalizacja dat i kwot | `src/normalize.py`, pkt 3 |
| Aplikacja CLI: wczytywanie TXT/JSON/JSONL, wybór metody, eksport JSON/CSV | `extract.py`, pkt 8 |
| Porównanie modeli | `src/compare.py`, pkt 5 |
| Ocena relacji i zdarzeń względem adnotacji | `src/eval_ie.py`, pkt 7.1 |
| Czas i zasoby | pkt 5.5 |
| Brak generatywnych LLM w ekstrakcji | spełnione |
""")

md("""
## 11. Wnioski i ograniczenia

**Możliwości.**

* Najlepszy kompromis jakości i kosztu daje **hybryda**: model ML (Stanza lub spaCy) dla PER/ORG/LOC oraz reguły dla DATE/MONEY/PERCENT, ponieważ modele polskie nie rozpoznają kwot i procentów.
* Ekstraktor regułowy jest najszybszy i najlżejszy, ma wysoką precyzję i w pełni kontrolowalne zachowanie, ale jego recall zależy od słowników i wzorców.
* W linkowaniu większość poprawy względem naiwnego baseline’u daje **lematyzacja wzmianki**. Kontekst i typ encji poprawiają rozróżnianie nazw wieloznacznych (pkt 6.1) i dają mechanizm NIL, ale przewaga `context` nad `first_lemma` na 31 wzmiankach jest mała (0,903 vs 0,839 na gold, bez różnicy w pełnym procesie) i nie jest statystycznie potwierdzona (tabele w pkt 6.2).
* Zdarzenia są wykrywane niezawodnie (trigger), natomiast jakość argumentów zależy od jakości NER i lematyzacji.

**Ograniczenia.**

* **Korpus jest syntetyczny i mały** (125 tekstów, kilkadziesiąt encji na etykietę) oraz został napisany razem z regułami, dlatego wynik reguł (w szczególności F1 = 1,0 dla DATE/MONEY/PERCENT) jest **optymistyczny** i nie dowodzi przewagi nad modelami ML na prawdziwej prasie. Różnice rzędu kilku punktów F1 nie są istotne statystycznie. Zasady adnotacji (np. granice ORG) wpływają też na ocenę modeli ML – część ich błędów wynika z innej konwencji.
* **Ocena NEL** opiera się na 31 wzmiankach, więc jest bardzo niepewna. QID-y gold zostały przypisane na podstawie wyników API Wikidata i powinny być zweryfikowane (`python -m tools.annotate_links --verify`). Wyniki zależą od aktualnego stanu Wikidata.
* Linker traktuje typ z NER jako twarde ograniczenie (zły typ z NER przenosi się na linkowanie), sprawdza typ po bezpośrednim P31 i opisie (bez hierarchii `subclass of`), a wagi i próg NIL nie były strojone. Kandydaci dla bardzo popularnych nazw (np. „Berlin”) mogą nie zawierać właściwego obiektu w pierwszych 10 wynikach wyszukiwania.
* Lematyzacja potrzebna do argumentów `location` i zapytań do Wikidata pochodzi ze spaCy i bywa błędna (np. „Słupsko”, „Tarnowo”).
* Ekstrakcja relacji i zdarzeń jest regułowa: wąski zestaw konstrukcji, poziom zdania, brak koreferencji i analizy zależności; relacji w zbiorze testowym jest niewiele, więc ich metryki są niepewne.
* Czasy pochodzą z pojedynczych pomiarów na CPU.

**Możliwe rozszerzenia:** prawdziwy korpus prasowy z drugim anotatorem (zgodność adnotacji), model Transformers, rozszerzenie typów po hierarchii klas Wikidata (SPARQL), analiza zależności i koreferencja w zdarzeniach, strojenie wag NED na zbiorze walidacyjnym.
""")

nb["cells"] = cells
out = Path(__file__).resolve().parent.parent / "Lab4_IE_NER_NEL_SK.ipynb"
nbf.write(nb, out)
print("zapisano", out)
