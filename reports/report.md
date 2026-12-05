# Raport porównawczy – ekstrakcja informacji z polskich tekstów

> Raport generowany automatycznie (`python tools/make_report.py`) z wyników zapisanych w `reports/*.json`. Wszystkie liczby pochodzą z uruchomień skryptów; brakujące eksperymenty są oznaczone.

## 1. NER – zbiór testowy (75 dokumentów), entity-level exact match

### Eksperyment A: PER + ORG + LOC (wspólny zbiór typów)

| Model | P | R | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| rule | 0.953 | 0.842 | 0.895 | 123 | 6 | 23 |
| spacy | 0.758 | 0.685 | 0.719 | 100 | 32 | 46 |
| spacy+rules | 0.758 | 0.685 | 0.719 | 100 | 32 | 46 |
| stanza | 0.865 | 0.836 | 0.850 | 122 | 19 | 24 |

F1 per etykieta:

| Model | LOC | ORG | PER |
|---|---|---|---|
| rule | 0.917 | 0.849 | 0.944 |
| spacy | 0.848 | 0.525 | 0.766 |
| spacy+rules | 0.848 | 0.525 | 0.766 |
| stanza | 0.879 | 0.786 | 0.947 |

### Eksperyment B: DATE + MONEY + PERCENT

| Model | P | R | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| rule | 1.000 | 1.000 | 1.000 | 54 | 0 | 0 |
| spacy | 0.840 | 0.389 | 0.532 | 21 | 4 | 33 |
| spacy+rules | 1.000 | 1.000 | 1.000 | 54 | 0 | 0 |
| stanza | 0.846 | 0.407 | 0.550 | 22 | 4 | 32 |

F1 per etykieta:

| Model | DATE | MONEY | PERCENT |
|---|---|---|---|
| rule | 1.000 | 1.000 | 1.000 |
| spacy | 0.840 | 0.000 | 0.000 |
| spacy+rules | 1.000 | 1.000 | 1.000 |
| stanza | 0.863 | 0.000 | 0.000 |

### Zbiór walidacyjny (50 dokumentów; używany do strojenia reguł) – PER/ORG/LOC

| Model | P | R | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| rule | 0.937 | 0.832 | 0.881 | 89 | 6 | 18 |
| spacy | 0.819 | 0.804 | 0.811 | 86 | 19 | 21 |
| spacy+rules | 0.819 | 0.804 | 0.811 | 86 | 19 | 21 |
| stanza | 0.916 | 0.916 | 0.916 | 98 | 9 | 9 |

### Wynik F1 (PER/ORG/LOC) wg domeny tekstu – zbiór testowy

| Model | ambiguity | business | culture | economy | geo | hard | long | news | science | sport |
|---|---|---|---|---|---|---|---|---|---|---|
| rule | 0.667 | 0.921 | 0.933 | 1.000 | 0.800 | 0.667 | 0.941 | 0.920 | 1.000 | 1.000 |
| spacy | 0.667 | 0.674 | 0.308 | 0.818 | 1.000 | 0.619 | 0.848 | 0.846 | 0.615 | 0.800 |
| spacy+rules | 0.667 | 0.674 | 0.308 | 0.818 | 1.000 | 0.619 | 0.848 | 0.846 | 0.615 | 0.800 |
| stanza | 1.000 | 0.945 | 0.308 | 0.818 | 1.000 | 0.727 | 0.882 | 0.906 | 0.769 | 0.800 |

### Czas i zasoby

| Model | ładowanie [s] | przetwarzanie [s] | dok./s | RSS po załadowaniu [MB] |
|---|---|---|---|---|
| rule | 0.00 | 0.012 | 6132.0 | 20 |
| spacy | 6.08 | 0.266 | 282.2 | 335 |
| spacy+rules | 0.00 | 0.253 | 296.7 | 341 |
| stanza | 16.04 | 36.149 | 2.1 | 1061 |

Uwaga: czasy z jednego uruchomienia na małym zbiorze (CPU); służą do porównania rzędów wielkości, nie jako benchmark.

### Typy błędów (PER/ORG/LOC, zbiór testowy)

| Model | boundary | type | boundary+type | missed | spurious |
|---|---|---|---|---|---|
| rule | 2 | 0 | 4 | 17 | 0 |
| spacy | 10 | 10 | 6 | 14 | 6 |
| spacy+rules | 10 | 10 | 6 | 14 | 6 |
| stanza | 11 | 1 | 2 | 3 | 5 |

Przykłady błędów:

**rule**

- `missed`: gold='Agrotech Podlasie', gold_label='ORG'
- `missed`: gold='Wisła', gold_label='LOC'
- `boundary+type`: pred='Marka Jaguar', pred_label='PER', gold='Jaguar', gold_label='ORG'
- `boundary+type`: pred='Fabryce', pred_label='LOC', gold='Fabryce Okien Panorama', gold_label='ORG'
- `boundary`: pred='Nowego', pred_label='LOC', gold='Nowego Sącza', gold_label='LOC'
- `boundary`: pred='Piotrkowie', pred_label='LOC', gold='Piotrkowie Trybunalskim', gold_label='LOC'

**spacy**

- `boundary`: pred='Spółka Zakłady Mięsne Dobrosław', pred_label='ORG', gold='Zakłady Mięsne Dobrosław', gold_label='ORG'
- `boundary`: pred='PKO Bank Polski w Łodzi', pred_label='ORG', gold='PKO Bank Polski', gold_label='ORG'
- `missed`: gold='Softlab', gold_label='ORG'
- `missed`: gold='InPost', gold_label='ORG'
- `type`: pred='Biomax', pred_label='PER', gold='Biomax', gold_label='ORG'
- `type`: pred='Agrotech Podlasie', pred_label='PER', gold='Agrotech Podlasie', gold_label='ORG'
- `boundary+type`: pred='Marka Jaguar', pred_label='PER', gold='Jaguar', gold_label='ORG'
- `boundary+type`: pred='Polska', pred_label='LOC', gold='Boehringer Polska', gold_label='ORG'
- `spurious`: pred='Nobla', pred_label='PER'
- `spurious`: pred='województwie małopolskim', pred_label='LOC'

**spacy+rules**

- `boundary`: pred='Spółka Zakłady Mięsne Dobrosław', pred_label='ORG', gold='Zakłady Mięsne Dobrosław', gold_label='ORG'
- `boundary`: pred='PKO Bank Polski w Łodzi', pred_label='ORG', gold='PKO Bank Polski', gold_label='ORG'
- `missed`: gold='Softlab', gold_label='ORG'
- `missed`: gold='InPost', gold_label='ORG'
- `type`: pred='Biomax', pred_label='PER', gold='Biomax', gold_label='ORG'
- `type`: pred='Agrotech Podlasie', pred_label='PER', gold='Agrotech Podlasie', gold_label='ORG'
- `boundary+type`: pred='Marka Jaguar', pred_label='PER', gold='Jaguar', gold_label='ORG'
- `boundary+type`: pred='Polska', pred_label='LOC', gold='Boehringer Polska', gold_label='ORG'
- `spurious`: pred='Nobla', pred_label='PER'
- `spurious`: pred='województwie małopolskim', pred_label='LOC'

**stanza**

- `boundary`: pred='Spółka Zakłady Mięsne Dobrosław', pred_label='ORG', gold='Zakłady Mięsne Dobrosław', gold_label='ORG'
- `boundary`: pred='PKO Bank Polski w Łodzi', pred_label='ORG', gold='PKO Bank Polski', gold_label='ORG'
- `spurious`: pred='województwie małopolskim', pred_label='LOC'
- `spurious`: pred='Maratończycy', pred_label='LOC'
- `missed`: gold='CD Projekt', gold_label='ORG'
- `missed`: gold='Nordic Pack', gold_label='ORG'
- `type`: pred='Dobre Kęsy', pred_label='LOC', gold='Dobre Kęsy', gold_label='ORG'
- `boundary+type`: pred='Sądu Okręgowego w Piotrkowie Trybunalskim', pred_label='ORG', gold='Piotrkowie Trybunalskim', gold_label='LOC'
- `boundary+type`: pred='Hotel Perła Bałtyku', pred_label='LOC', gold='Perła Bałtyku', gold_label='ORG'

## 2. Relacje i zdarzenia – zbiór testowy (19 zdarzeń, 7 relacji gold)

Źródło encji = skąd reguły biorą spany (`gold` – izolowana jakość reguł; pozostałe – propagacja błędów NER).

| Źródło encji | zdarzenia: detekcja F1 | zdarzenia: strict F1 | relacje P | relacje R | relacje F1 |
|---|---|---|---|---|---|
| gold | 1.000 | 0.895 | 0.429 | 0.429 | 0.429 |
| rule | 1.000 | 0.632 | 0.600 | 0.429 | 0.500 |
| spacy+rules | 0.973 | 0.216 | 0.250 | 0.143 | 0.182 |
| stanza+rules | 1.000 | 0.789 | 0.571 | 0.571 | 0.571 |

Trafność argumentów dla poprawnie wykrytych zdarzeń (null = null liczy się jako poprawne):

| Źródło encji | organization | target | amount | currency | location | date | employees |
|---|---|---|---|---|---|---|---|
| gold | 0.947 | 1.000 | 1.000 | 1.000 | 0.895 | 1.000 | 1.000 |
| rule | 0.684 | 1.000 | 1.000 | 1.000 | 0.895 | 1.000 | 1.000 |
| spacy+rules | 0.278 | 0.944 | 1.000 | 1.000 | 0.944 | 1.000 | 1.000 |
| stanza+rules | 0.842 | 1.000 | 1.000 | 1.000 | 0.895 | 1.000 | 1.000 |

## 3. Linkowanie encji (NEL/NED)

Wzmianek ocenianych: 31 (pominięto nieoznaczonych `?`: 0); model NER w trybie pipeline: `spacy`.

| Tryb/strategia | Accuracy | Acc. (bez NIL) | Recall@1 | Recall@5 | Recall@10 | NIL P | NIL R | NIL F1 | fałszywy QID zamiast NIL |
|---|---|---|---|---|---|---|---|---|---|
| gold/first | 0.194 | 0.160 | 0.160 | 0.160 | 0.160 | 0.182 | 0.333 | 0.235 | 4 |
| gold/context | 0.710 | 0.800 | 0.800 | 0.800 | 0.840 | 1.000 | 0.333 | 0.500 | 4 |
| pipeline/first | 0.129 | 0.160 | 0.160 | 0.160 | 0.160 | 0.000 | 0.000 | 0.000 | 6 |
| pipeline/context | 0.645 | 0.800 | 0.800 | 0.800 | 0.840 | 0.000 | 0.000 | 0.000 | 6 |

## 4. Wnioski i ograniczenia

**Zastrzeżenie nadrzędne.** Korpus (125 tekstów, w tym 75 testowych) jest autorski/syntetyczny i został napisany przez tę samą osobę (z asystą AI), która napisała reguły; reguły nie były strojone na zbiorze testowym (tylko na walidacyjnym), ale ich konwencje (np. nazwy z członami „firma/spółka”, lista najczęstszych imion) naturalnie pasują do stylu korpusu. Wynik ekstraktora regułowego (w szczególności F1 = 1,0 dla DATE/MONEY/PERCENT) jest więc **optymistyczny** i nie uprawnia do wniosku, że reguły są lepsze od modeli ML na prawdziwych tekstach prasowych. Zbiór jest mały (kilkadziesiąt encji na etykietę), więc różnice rzędu kilku punktów F1 nie są istotne statystycznie.

**NER (PER/ORG/LOC).** Na tym korpusie najlepszy był ekstraktor regułowy, przed spaCy `pl_core_news_sm`; Stanza nie została uruchomiona (brak dostępu do zasobów modelu w środowisku przygotowania – kod i mapowanie etykiet NKJP są gotowe: `python -m src.compare --models rule spacy stanza`). Różnica dotyczy głównie ORG: spaCy myli typ nazw firm spoza słownika (często PER), a jego granice bywają szersze niż w naszych zasadach adnotacji („PKO Bank Polski w Łodzi”, „Spółka Zakłady…”) – część jego kary to więc różnica konwencji adnotacji, a nie wyłącznie błąd modelu. Reguły nie radzą sobie z nazwami spoza słownika bez słowa-wskaźnika (Agrotech Podlasie, Drewmark), z nazwami klubów zawierającymi miasto („Lech Poznań”, „Dino Polska”) oraz z rzadkimi imionami; mają za to wysoką precyzję. Odmianę przez przypadki rozwiązują tylko dla wpisów słownikowych (jawne formy) i wzorców przyimkowych; spaCy radzi sobie z odmianą bez słownika, ale kosztem błędów typu.

**DATE/MONEY/PERCENT.** Modele spaCy/Stanza dla polskiego nie rozpoznają MONEY ani PERCENT (F1 = 0 dla tych etykiet), a DATE rozpoznają częściowo. Najpraktyczniejsza jest hybryda `spacy+rules` (ML dla PER/ORG/LOC, reguły dla wartości). Wzorce wartości są jednak dopasowane do formatów obecnych w korpusie (wyrażenia słowne, np. „dwa i pół miliona”, nie są obsługiwane).

**Czas i zasoby.** Ekstraktor regułowy przetwarza zbiór testowy w milisekundach i zajmuje kilkanaście MB; spaCy jest o rząd wielkości wolniejszy i zajmuje ok. 180 MB RSS (dokładne wartości w tabeli). Pomiary pochodzą z pojedynczego uruchomienia na CPU.

**Relacje i zdarzenia.** Z encjami gold wykrywanie zdarzeń (typ + trigger) jest bezbłędne na zbiorze testowym, a strict F1 jest nieco niższy (0,895): główne straty to forma argumentów (lemat lokalizacji z lematyzatora spaCy, np. „Słupsko”, „Tarnowo”; organizacja w przypadku zależnym). Przy encjach z NER strict F1 spada dalej (regułowy 0,632; `spacy+rules` 0,216 – bardzo mocno), bo błędny typ/granica ORG od razu psuje argument `organization` (to bezpośrednia odpowiedź na pytanie o wpływ błędów NER). Relacje (pracuje_w, jest_prezesem, ma_siedzibę_w, przejął) mają niski recall: obsługujemy tylko wąski zestaw konstrukcji, a zbiór zawiera mało przykładów (kilka relacji w teście), więc te liczby są bardzo niepewne. Reguły działają na poziomie zdania – informacje z sąsiednich zdań dają `null` (świadoma decyzja zgodna z wymaganiem „nie zgaduj”); nie ma koreferencji („spółka zatrudni…” bez nazwy ⇒ `organization: null`).

**Linkowanie (NEL/NED).** Implementacja obejmuje generowanie kandydatów (nazwa + lemat, pl/en, aliasy z `wbgetentities`), NED (dopasowanie nazwy/aliasów, zgodność typu na podstawie P31 i opisu, popularność wg liczby sitelinks, domena tematyczna kontekstu, nakładanie słów) oraz NIL (niezgodny typ, brak dokładnego dopasowania nazwy, niska pewność); błąd API daje status `ERROR`, nie NIL. **Skuteczność na Wikidata nie została zmierzona** (brak dostępu do sieci w środowisku przygotowania, a QID-y gold wymagają weryfikacji na żywo – patrz `tools/annotate_links.py`); sekcja 3 raportu uzupełni się po uruchomieniu `src.eval_nel`. Znane ograniczenia: (1) typ z NER jest ograniczeniem twardym – gdy NER przypisze zły typ (np. „Jaguar” zwierzę jako ORG), linker nie „naprawi” tego kontekstem; (2) typ sprawdzany jest po bezpośrednim P31 i słowach kluczowych w opisie, bez przechodzenia po hierarchii `subclass of` (można rozszerzyć o zapytania SPARQL); (3) heurystyka domen tematycznych jest ręcznie zbudowana i niewielka; (4) wagi i próg NIL nie były strojone na danych.

**Co ewentualnie dalej:** zastąpić/uzupełnić korpus rzeczywistymi tekstami (z uwzględnieniem licencji) i zaadnotować je z drugim anotatorem (miara zgodności); uruchomić Stanza oraz model Transformers; zweryfikować i rozszerzyć gold linków; rozszerzyć zdarzenia o koreferencję i parsowanie zależnościowe.

