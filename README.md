# Polski IE — NER, Wikidata NEL/NED, relacje i zdarzenia

System ekstrakcji informacji z polskich tekstów: rozpoznawanie jednostek (3 podejścia), linkowanie do Wikidata z obsługą NIL,
ekstrakcja relacji i zdarzeń, eksport do JSON/JSONL/CSV, ewaluacja i automatyczny raport.

## Instalacja
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download pl_core_news_sm
python -c "import stanza; stanza.download('pl')"       # opcjonalnie (ekstraktor stanza)
```

## Użycie
```bash
python extract.py --input data/documents.jsonl --output results.jsonl --model spacy          # NER + linkowanie + relacje/zdarzenia
python extract.py --input tekst.txt --output out.json --model rule --no-link                  # pojedynczy tekst, bez sieci
python extract.py --input data/documents.jsonl --output out.csv --model spacy+rules --link-strategy first
```
Metody NER (`--model`): `rule`, `spacy`, `stanza`, `transformers` (opcjonalny), `spacy+rules`, `stanza+rules`.
Linkowanie: `--link-strategy context|first`, `--nil-threshold`, `--cache` (odpowiedzi Wikidata zapisywane na dysku), `--offline`.

## Ewaluacja (pełny przebieg)
```bash
python tools/build_dataset.py                          # data/source/corpus.txt -> documents/gold/nel_gold (offsety liczone automatycznie)
python -m src.compare --split test --output reports/ner_comparison_test.json --models rule spacy spacy+rules stanza
python -m src.compare --split val  --output reports/ner_comparison_val.json  --models rule spacy spacy+rules stanza
python -m src.eval_ie --split test --output reports/ie_eval_test.json --sources gold rule spacy+rules
python -m tools.annotate_links                         # (internet) uzupełnij QID-y oznaczone '?' w gold linków
python -m tools.annotate_links --verify                # (internet) sprawdź, czy zapisane QID-y pasują do wzmianek
python -m src.eval_nel --ner-model spacy               # (internet) first vs context, gold vs pipeline, Recall@k, NIL
python tools/make_report.py                            # reports/report.md
python -m pytest -q
```

## Dane (`data/`)
* `source/corpus.txt` – **źródło prawdy**: 125 tekstów z adnotacjami inline `[[ORG|Comarch]]`, zdarzeniami (`@event`), relacjami (`@rel`) i linkami (`@link`).
* `documents.jsonl` (125 tekstów, 35–380 znaków, 10 domen), `gold.jsonl` (wszystkie 125 z adnotacjami; podział `val`=50 / `test`=75), `nel_gold.jsonl`.
* Zasady adnotacji: `docs/annotation_guidelines.md`. **Teksty są autorskie/syntetyczne** (nazwy firm i osób w większości fikcyjne), nie są korpusem prasowym.
  Podzbiór `hard` zawiera teksty bez słów-wskaźników i z nazwami spoza słowników.

## Co jest zaimplementowane
| Wymaganie | Gdzie |
|---|---|
| NER regułowy (re + słowniki + wzorce kontekstowe) | `src/ner.py::rule_ner` |
| spaCy / Stanza / Transformers, ujednolicenie etykiet (NKJP → PER/ORG/LOC/DATE) | `src/ner.py` |
| Metryki P/R/F1 exact match, analiza błędów | `src/evaluation.py`, `src/compare.py` |
| Wikidata: kandydaci, NED, QID, NIL, retry/429/cache | `src/linker.py` |
| Ewaluacja NEL: Accuracy, Recall@k, NIL, gold mentions vs pipeline | `src/eval_nel.py` |
| Normalizacja dat/kwot/procentów (`null`, gdy niejednoznaczne) | `src/normalize.py` |
| Relacje i zdarzenia (trigger + argumenty) | `src/extraction.py`, `src/eval_ie.py` |
| CLI, JSON/JSONL/CSV, batch | `src/extract.py`, `extract.py` |

## Notebook (do oddania)
`Lab4_IE_NER_NEL_SK.ipynb` (generowany przez `python tools/build_notebook.py`) uruchamia wszystkie eksperymenty na żywo i opisuje wyniki. Uruchom: *Run All* (potrzebny internet do Wikidata i do pobrania modeli; ok. kilku minut, Stanza ok. 1 minuty).

## Status i uczciwe ograniczenia
* **Zmierzone:** NER (rule, spaCy, spacy+rules, Stanza), relacje/zdarzenia (gold i encje z modeli), 23 testy jednostkowe. Wyniki: `reports/report.md`.
* **NEL:** wyniki w `reports/nel_eval.json` trzeba przeliczyć po poprawce gold (`python -m src.eval_nel`); raport oznacza nieaktualne wyniki. Zbiór to tylko 31 wzmianek. Przed oddaniem zweryfikuj QID-y: `python -m tools.annotate_links --verify`.
* **Nie uruchomiono:** model Transformers (opcjonalny w zadaniu).
* Teksty są syntetyczne, a reguły powstały razem z korpusem – wynik reguł jest optymistyczny (patrz `docs/conclusions.md`); zbiór jest mały.
* Lematyzacja (potrzebna do argumentów `location` i do zapytań Wikidata) pochodzi ze spaCy i bywa błędna („Słupsko”).
* Ekstrakcja relacji/zdarzeń: wąski zestaw konstrukcji, poziom zdania, brak koreferencji i dependency parsingu.
* Zgodnie z zadaniem nie używa się generatywnych modeli językowych do ekstrakcji.
