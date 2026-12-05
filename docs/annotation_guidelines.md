# Zasady adnotacji (zbiór `data/gold.jsonl`)

Offsety: indeksy znakowe Pythona, `[start, end)`. Adnotowane są tylko encje najbardziej zewnętrzne (bez zagnieżdżeń).

| Etykieta | Co oznaczamy | Czego NIE oznaczamy |
|---|---|---|
| PER | imię i nazwisko w formie występującej w tekście (np. „Joanny Krawczyk”) | tytułów i funkcji (prezes, prof., dr, minister) |
| ORG | firmy, instytucje, kluby, redakcje; oficjalne człony nazwy zostają w spanie („Uniwersytet Jagielloński”, „Ministerstwo Finansów”, „Fabryka Okien Panorama”) | opisowych określeń przed nazwą („firma”, „spółka”, „koncern”, „grupa”, „sieć”, „klub”, „producent”, „bank” pisane jako opis); form prawnych (S.A., sp. z o.o.); miejscowości po „w” – to osobne LOC („Bank Spółdzielczy w Kutnie”) |
| LOC | miejscowości, państwa, regiony, rzeki, jeziora, wyspy | przymiotników („małopolski”, „polski”), nazw wchodzących w skład ORG („Politechnika Gdańska” to ORG) |
| DATE | data/okres w formie występującej w tekście, łącznie z „roku/rok/r.” („15 maja 2026 roku”, „kwietniu 2026 roku”, „2025 roku”, „trzecim kwartale 2026 roku”) | przyimków („w”, „od”, „do”) i wyrażeń względnych („wczoraj”, „w czwartek”) |
| MONEY | liczba + ewentualny mnożnik + waluta („2 miliony złotych”, „18,5 mln zł”, „9 120 zł”) | – |
| PERCENT | liczba + „%”/„proc.”/„procent”/„punkty procentowe” | – |

Odmiana zostaje w spanie (nie lematyzujemy). Nazwa kanoniczna (lemat) występuje tylko w polach `@event`/`@rel`/`@link`.

## Zdarzenia (`events`)
Zdarzenie jest adnotowane na poziomie **zdania**: argumenty muszą wystąpić w tym samym zdaniu co trigger.
Argument niewymieniony w zdaniu ma wartość `null` (nawet jeśli pojawia się w sąsiednim zdaniu).
Typy: `INVESTMENT`, `OPENING`, `HIRING`, `ACQUISITION`. Lokalizacja = miejsce zdarzenia po przyimku „w/we/na”
(nie „z siedzibą w”). Organizacja i lokalizacja podawane w formie podstawowej (lemat). Daty: `YYYY-MM-DD`,
`YYYY-MM` lub `YYYY`, gdy tekst nie podaje precyzyjniej.

## Relacje (`relations`)
`pracuje_w`, `ma_siedzibę_w`, `jest_prezesem`, `przejął`. Samo współwystępowanie encji w zdaniu nie jest relacją.

## Linkowanie (`nel_gold.jsonl`)
`qid` = identyfikator Wikidata, `NIL` = brak obiektu w bazie (nazwy fikcyjne), `?` = do ręcznego uzupełnienia
(`python -m tools.annotate_links`). Wpisy `?` są pomijane w ocenie, a ich liczba jest raportowana.
Zanim cokolwiek zostanie zacytowane w raporcie, QID-y należy zweryfikować (`python -m tools.annotate_links --verify`).
