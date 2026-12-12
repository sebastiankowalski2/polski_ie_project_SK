"""Składa reports/report.md z plików JSON wygenerowanych przez src.compare, src.eval_ie i src.eval_nel.
Nie wpisuje żadnych liczb ręcznie; brakujące eksperymenty są oznaczane jako „nie uruchomiono”."""
from __future__ import annotations
import json, sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "reports"
sys.path.insert(0, str(R.parent))


def load(name):
    p = R / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def f3(x): return "–" if x is None else f"{x:.3f}"


def ner_table(rep, key):
    rows = ["| Model | P | R | F1 | TP | FP | FN |", "|---|---|---|---|---|---|---|"]
    for m, r in rep["models"].items():
        if not r.get("available"): rows.append(f"| {m} | niedostępny | | | | | |"); continue
        s = r[key]["micro"]
        rows.append(f"| {m} | {f3(s['precision'])} | {f3(s['recall'])} | {f3(s['f1'])} | {s['tp']} | {s['fp']} | {s['fn']} |")
    return "\n".join(rows)


def per_label(rep, key):
    labels = sorted({l for r in rep["models"].values() if r.get("available") for l in r[key]["per_label"]})
    rows = ["| Model | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    for m, r in rep["models"].items():
        if r.get("available"): rows.append(f"| {m} | " + " | ".join(f3(r[key]["per_label"].get(l, {}).get("f1")) for l in labels) + " |")
    return "\n".join(rows)


def main():
    out = ["# Raport porównawczy – ekstrakcja informacji z polskich tekstów\n",
           "> Raport generowany automatycznie (`python tools/make_report.py`) z wyników zapisanych w `reports/*.json`. "
           "Wszystkie liczby pochodzą z uruchomień skryptów; brakujące eksperymenty są oznaczone.\n"]
    test, val = load("ner_comparison_test.json"), load("ner_comparison_val.json")
    if test:
        out.append(f"## 1. NER – zbiór testowy ({test['n_docs']} dokumentów), entity-level exact match\n")
        out.append("### Eksperyment A: PER + ORG + LOC (wspólny zbiór typów)\n"); out.append(ner_table(test, "core") + "\n")
        out.append("F1 per etykieta:\n"); out.append(per_label(test, "core") + "\n")
        out.append("### Eksperyment B: DATE + MONEY + PERCENT\n"); out.append(ner_table(test, "values") + "\n")
        out.append("F1 per etykieta:\n"); out.append(per_label(test, "values") + "\n")
    if val:
        out.append(f"### Zbiór walidacyjny ({val['n_docs']} dokumentów; używany do strojenia reguł) – PER/ORG/LOC\n"); out.append(ner_table(val, "core") + "\n")
    if test:
        out.append("### Wynik F1 (PER/ORG/LOC) wg domeny tekstu – zbiór testowy\n")
        doms = sorted({d for r in test["models"].values() if r.get("available") for d in r["by_domain"]})
        out.append("| Model | " + " | ".join(doms) + " |\n|---|" + "---|" * len(doms))
        for m, r in test["models"].items():
            if r.get("available"): out.append(f"| {m} | " + " | ".join(f3(r["by_domain"].get(d, {}).get("core_f1")) if d in r["by_domain"] else "–" for d in doms) + " |")
        out.append("")
        out.append("### Czas i zasoby\n")
        out.append("| Model | ładowanie [s] | przetwarzanie [s] | dok./s | RSS po załadowaniu [MB] |\n|---|---|---|---|---|")
        for m, r in test["models"].items():
            if r.get("available"):
                out.append(f"| {m} | {r['load_seconds']:.2f} | {r['process_seconds']:.3f} | {r['docs_per_second']:.1f} | {f3(r['rss_mb_after_load']) if r['rss_mb_after_load'] is None else round(r['rss_mb_after_load'])} |")
        out.append("\nUwaga: czasy z jednego uruchomienia na małym zbiorze (CPU); służą do porównania rzędów wielkości, nie jako benchmark.\n")
        out.append("### Typy błędów (PER/ORG/LOC, zbiór testowy)\n")
        out.append("| Model | boundary | type | boundary+type | missed | spurious |\n|---|---|---|---|---|---|")
        for m, r in test["models"].items():
            if r.get("available"):
                c = r["errors_core"]["counts"]; out.append(f"| {m} | " + " | ".join(str(c.get(k, 0)) for k in ("boundary", "type", "boundary+type", "missed", "spurious")) + " |")
        out.append("\nPrzykłady błędów:\n")
        for m, r in test["models"].items():
            if not r.get("available"): continue
            out.append(f"**{m}**\n")
            for kind, exs in r["errors_core"]["examples"].items():
                for x in exs[:2]:
                    d = ", ".join(f"{k}={v!r}" for k, v in x.items())
                    out.append(f"- `{kind}`: {d}")
            out.append("")
    ie_t = load("ie_eval_test.json")
    if ie_t:
        out.append(f"## 2. Relacje i zdarzenia – zbiór testowy ({ie_t['n_gold_events']} zdarzeń, {ie_t['n_gold_relations']} relacji gold)\n")
        out.append("Źródło encji = skąd reguły biorą spany (`gold` – izolowana jakość reguł; pozostałe – propagacja błędów NER).\n")
        out.append("| Źródło encji | zdarzenia: detekcja F1 | zdarzenia: strict F1 | relacje P | relacje R | relacje F1 |\n|---|---|---|---|---|---|")
        for s, r in ie_t["sources"].items():
            if r.get("available"):
                e, rl = r["events"], r["relations"]
                out.append(f"| {s} | {f3(e['detection']['f1'])} | {f3(e['strict']['f1'])} | {f3(rl['precision'])} | {f3(rl['recall'])} | {f3(rl['f1'])} |")
        out.append("\nTrafność argumentów dla poprawnie wykrytych zdarzeń (null = null liczy się jako poprawne):\n")
        args = ["organization", "target", "amount", "currency", "location", "date", "employees"]
        out.append("| Źródło encji | " + " | ".join(args) + " |\n|---|" + "---|" * len(args))
        for s, r in ie_t["sources"].items():
            if r.get("available"): out.append(f"| {s} | " + " | ".join(f3(r["events"]["argument_accuracy"][a]) for a in args) + " |")
        out.append("")
    nel = load("nel_eval.json")
    out.append("## 3. Linkowanie encji (NEL/NED)\n")
    if nel:
        from src.eval_nel import gold_fingerprint
        if nel.get("gold_sha1") != gold_fingerprint(str(R.parent / "data" / "nel_gold.jsonl")):
            out.append("> **UWAGA: wyniki NEL są nieaktualne** – powstały dla innej wersji `data/nel_gold.jsonl`. Uruchom ponownie `python -m src.eval_nel` i `python tools/make_report.py`.\n")
        out.append(f"Wzmianek ocenianych: {nel['n_mentions']} (pominięto nieoznaczonych `?`: {nel['skipped_unannotated']}); model NER w trybie pipeline: `{nel['ner_model']}`.\n")
        out.append("| Tryb/strategia | Accuracy | Acc. (bez NIL) | Recall@1 | Recall@5 | Recall@10 | NIL P | NIL R | NIL F1 | fałszywy QID zamiast NIL |\n|---|---|---|---|---|---|---|---|---|---|")
        for k, r in nel["results"].items():
            n = r["nil"]
            out.append(f"| {k} | {f3(r['accuracy'])} | {f3(r['accuracy_non_nil'])} | {f3(r['recall_at_k']['1'])} | {f3(r['recall_at_k']['5'])} | {f3(r['recall_at_k']['10'])} | {f3(n['precision'])} | {f3(n['recall'])} | {f3(n['f1'])} | {r['wrong_link_instead_of_nil']} |")
        out.append("")
    else:
        out.append("**Nie uruchomiono.** Środowisko, w którym przygotowano repozytorium, nie miało dostępu do API Wikidata. "
                   "Uruchom lokalnie: `python -m tools.annotate_links` (uzupełnij QID-y), a następnie `python -m src.eval_nel` i `python tools/make_report.py`. "
                   "Logika linkera jest pokryta testami jednostkowymi na sfałszowanym API (`tests/test_pipeline.py`); testy nie są oceną skuteczności na Wikidata.\n")
    out.append("## 4. Wnioski i ograniczenia\n")
    concl = Path(__file__).resolve().parent.parent / "docs" / "conclusions.md"
    out.append(concl.read_text(encoding="utf-8") if concl.exists() else "_brak docs/conclusions.md_")
    (R / "report.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("zapisano reports/report.md")


if __name__ == "__main__":
    main()
