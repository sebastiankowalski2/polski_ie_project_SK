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
| gold/first | 0.258 | 0.214 | 0.214 | 0.286 | 0.321 | 0.182 | 0.667 | 0.286 | 1 |
| gold/first_lemma | 0.839 | 0.857 | 0.857 | 0.964 | 1.000 | 1.000 | 0.667 | 0.800 | 1 |
| gold/context | 0.903 | 0.929 | 0.929 | 0.964 | 1.000 | 1.000 | 0.667 | 0.800 | 1 |
| pipeline/first | 0.194 | 0.214 | 0.214 | 0.214 | 0.214 | 0.000 | 0.000 | 0.000 | 0 |
| pipeline/first_lemma | 0.742 | 0.821 | 0.821 | 0.857 | 0.857 | 0.000 | 0.000 | 0.000 | 0 |
| pipeline/context | 0.742 | 0.821 | 0.821 | 0.821 | 0.857 | 0.000 | 0.000 | 0.000 | 0 |

## 4. Wnioski i ograniczenia

**Zastrzeżenie nadrzędne.** Korpus (125 tekstów, w tym 75 testowych) jest autorski/syntetyczny i został napisany razem z regułami (przez tego samego autora); reguły nie były strojone na zbiorze testowym (tylko na walidacyjnym), ale ich konwencje (np. nazwy z członami „firma/spółka”, lista najczęstszych imion) naturalnie pasują do stylu korpusu. Wynik ekstraktora regułowego (w szczególności F1 = 1,0 dla DATE/MONEY/PERCENT) jest więc **optymistyczny** i nie uprawnia do wniosku, że reguły są lepsze od modeli ML na prawdziwych tekstach prasowych. Zbiór jest mały (kilkadziesiąt encji na etykietę), więc różnice rzędu kilku punktów F1 nie są istotne statystycznie.

**NER (PER/ORG/LOC).** F1 na zbiorze testowym: ekstraktor regułowy 0,895, Stanza 0,850, spaCy `pl_core_news_sm` 0,719. Kolejność modeli ML (Stanza > spaCy) jest wiarygodniejsza niż przewaga reguł, które powstały razem z korpusem. Stanza ma najmniej pominięć (3 vs 14 u spaCy i 17 u reguł), ale najwięcej błędów granic (11), spaCy myli ponadto typy (ORG→PER, 10 przypadków). Część kary modeli ML wynika z różnicy konwencji adnotacji (granice typu „PKO Bank Polski w Łodzi”, „Spółka Zakłady…”), a nie wyłącznie z błędu modelu. Reguły nie radzą sobie z nazwami spoza słownika bez słowa-wskaźnika (Agrotech Podlasie), z nazwami klubów zawierającymi miasto i z rzadkimi imionami, ale mają wysoką precyzję (0,953). Odmianę rozwiązują tylko dla form wypisanych w słowniku i wzorców przyimkowych; modele ML uogólniają odmianę kosztem błędów typu lub granic.

**DATE/MONEY/PERCENT.** Modele spaCy/Stanza dla polskiego nie rozpoznają MONEY ani PERCENT (F1 = 0 dla tych etykiet), a DATE rozpoznają częściowo. Najpraktyczniejsza jest hybryda `spacy+rules` (ML dla PER/ORG/LOC, reguły dla wartości). Wzorce wartości są jednak dopasowane do formatów obecnych w korpusie (wyrażenia słowne, np. „dwa i pół miliona”, nie są obsługiwane).

**Czas i zasoby.** Rzędy wielkości na CPU: reguły tysiące dok./s i kilkadziesiąt MB RAM; spaCy od stu do kilkuset dok./s i kilkaset MB; Stanza ok. 1–2 dok./s, ponad 1 GB i kilkadziesiąt sekund ładowania. Dokładne wartości zależą od sprzętu i obciążenia (tabela w notebooku, pomiar każdej metody w osobnym procesie); pochodzą z pojedynczego uruchomienia.

**Relacje i zdarzenia.** Z encjami gold wykrywanie zdarzeń (typ + trigger) jest bezbłędne na zbiorze testowym, a strict F1 jest nieco niższy (0,895): główne straty to forma argumentów (lemat lokalizacji z lematyzatora spaCy, np. „Słupsko”, „Tarnowo”; organizacja w przypadku zależnym). Przy encjach z NER strict F1 spada dalej (regułowy 0,632; `spacy+rules` 0,216 – bardzo mocno), bo błędny typ/granica ORG od razu psuje argument `organization` (to bezpośrednia odpowiedź na pytanie o wpływ błędów NER). Relacje (pracuje_w, jest_prezesem, ma_siedzibę_w, przejął) mają niski recall: obsługujemy tylko wąski zestaw konstrukcji, a zbiór zawiera mało przykładów (kilka relacji w teście), więc te liczby są bardzo niepewne. Reguły działają na poziomie zdania – informacje z sąsiednich zdań dają `null` (świadoma decyzja zgodna z wymaganiem „nie zgaduj”); nie ma koreferencji („spółka zatrudni…” bez nazwy ⇒ `organization: null`).

**Linkowanie (NEL/NED).** Implementacja obejmuje generowanie kandydatów (nazwa + lemat, pl/en, aliasy z `wbgetentities`), NED (dopasowanie nazwy/aliasów, zgodność typu na podstawie P31 i opisu, popularność wg liczby sitelinks, domena tematyczna kontekstu, nakładanie słów) oraz NIL (niezgodny typ, brak dokładnego dopasowania nazwy, niska pewność); błąd API ma osobny status `ERROR`, a przejściowe błędy serwera (429, 5xx, `maxlag`, `cirrussearch-too-busy-error`) są ponawiane. Ocena obejmuje 31 wzmianek (w tym 3 gold NIL), więc liczby są bardzo niepewne. Na wzmiankach gold strategia `context` osiąga Accuracy 0,903 (Recall@1 0,93, Recall@10 1,0), a baseline `first` 0,258 (Recall@10 0,32). W pełnym procesie z NER spaCy wynik to odpowiednio 0,742 i 0,194; 7 z 31 wzmianek nie zostało wykrytych z dokładnymi granicami, co samo obniża wynik końcowy. Baseline `first` zawodzi głównie na formach odmienionych bez lematu („Krakowie” → wieś Krakovec, „Gdańsku”, „Poznaniu” → brak wyników) i na nazwach wieloznacznych (Cracovia → miasto Kraków, Jaguar → zwierzę, Omega → zespół muzyczny). Dodana strategia `first_lemma` (pierwszy wynik dla lematu) pokazuje, że większość tej różnicy wynika z lematyzacji: Accuracy 0,839 na gold i 0,742 w pełnym procesie. Przewaga `context` nad `first_lemma` jest mała (0,903 vs 0,839 na gold, brak różnicy w pełnym procesie): kontekst i typ poprawiają trzy wzmianki wieloznaczne (Cracovia ×2, Omega), ale pogarszają jedną („Berlin”), więc przy 31 wzmiankach nie można mówić o potwierdzonej przewadze. Wyraźnie widać ją natomiast w teście nazw wieloznacznych w różnych kontekstach (notebook, pkt 6.1), np. Omega: firma zegarków vs litera alfabetu greckiego. Decyzje NIL: `context` ma precision 1,0 i recall 0,67 (2 z 3 NIL), ale to tylko 3 wzmianki, a w trybie pipeline żadna z nich nie została wykryta przez NER, więc ocena NIL w tym trybie jest pusta. Pozostałe błędy `context` to „Softlab” (fikcyjna spółka, w Wikidata istnieje inny obiekt o tej nazwie – system go wiąże zamiast zwrócić NIL; podobnie fikcyjna „Anna Nowak” z przykładowych wyników została powiązana z istniejącym obiektem), „Jaguar” (wybrany producent zamiast marki) i „Berlin” (wybrane Berlin w New Hampshire – właściwe miasto nie znalazło się wśród czołowych kandydatów). Znane ograniczenia: (1) typ z NER jest ograniczeniem twardym – gdy NER przypisze zły typ, linker nie „naprawi” tego kontekstem (typ `ANY` wyłącza to ograniczenie w demonstracji nazw wieloznacznych); (2) typ sprawdzany jest po bezpośrednim P31 i słowach kluczowych w opisie, bez przechodzenia po hierarchii `subclass of` (można rozszerzyć o SPARQL); (3) heurystyka domen tematycznych jest ręczna i mała; (4) wagi i próg NIL nie były strojone.

**Co ewentualnie dalej:** zastąpić/uzupełnić korpus rzeczywistymi tekstami (z uwzględnieniem licencji) i zaadnotować je z drugim anotatorem (miara zgodności); uruchomić model Transformers; zweryfikować (`tools.annotate_links --verify`) i rozszerzyć gold linków; rozszerzyć zdarzenia o koreferencję i parsowanie zależnościowe.

