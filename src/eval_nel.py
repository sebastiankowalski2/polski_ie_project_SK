"""Ewaluacja NEL/NED. Wymaga dostępu do Wikidata (albo wypełnionego cache + --offline).

Tryby:
  gold     – wzmianki ze złotego standardu (izolowana jakość linkowania)
  pipeline – wzmianki z automatycznego NER; wzmianka niewykryta lub z błędnymi granicami/typem = błąd linkowania
Strategie: first (baseline), first_lemma (baseline z lematem), context (typ + kontekst + NIL). Zwracane: Accuracy, Recall@k (k=1,3,5,10), metryki NIL.
Wpisy `?` w data/nel_gold.jsonl (jeszcze nieoznaczone) są pomijane i raportowane.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

from .evaluation import linking_report, recall_at_k
from .extraction import entity_lemma
from .linker import EntityLinker, WikidataClient
from .ner import get_ner_many, preload


def gold_fingerprint(path: str = "data/nel_gold.jsonl") -> str:
    """Skrót SHA-1 pliku gold – pozwala wykryć wyniki policzone na starej wersji adnotacji."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")  # niezależnie od końców linii (Windows/Linux)
    return hashlib.sha1(data).hexdigest()


def load_links(path: str, split: str):
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if split == "all" or r["split"] == split]
    return [r for r in rows if not r["needs_annotation"]], sum(r["needs_annotation"] for r in rows)


def evaluate(links, linker: EntityLinker, mode: str, ner_model: str | None = None, ks=(1, 3, 5, 10)):
    predicted_ents = {}
    if mode == "pipeline":
        preload(ner_model)
        docs = sorted({l["doc_id"]: l["context"] for l in links}.items())
        for (doc_id, text), ents in zip(docs, get_ner_many([t for _, t in docs], ner_model)):
            predicted_ents[doc_id] = [e.to_dict() for e in ents]
    gold, pred, cand_lists, errors = [], [], [], []
    for l in links:
        gold.append(l["qid"])
        if mode == "gold":
            ent = {"text": l["mention"], "start": l["start"], "end": l["end"], "label": l["label"]}
        else:
            ent = next((e for e in predicted_ents[l["doc_id"]] if (e["start"], e["end"], e["label"]) == (l["start"], l["end"], l["label"])), None)
            if ent is None:  # NER nie znalazł wzmianki (zła granica/typ) => linkowanie niemożliwe
                pred.append("<NER-MISS>"); cand_lists.append([]); continue
        lemma = ent.get("lemma") or entity_lemma(ent, l["context"])
        res = linker.link(ent["text"], ent["label"], l["context"], lemma)
        pred.append(res.qid if res.status != "ERROR" else "<ERROR>")
        cand_lists.append([c["qid"] for c in res.candidates])
        if pred[-1] != l["qid"]:
            errors.append({"mention": l["mention"], "gold": l["qid"], "pred": res.qid, "status": res.status, "reason": res.reason,
                           "top": [(c["qid"], c["label"], c["description"]) for c in res.candidates[:3]]})
    rep = linking_report(gold, pred)
    rep["n_api_errors"] = sum(x == "<ERROR>" for x in pred)
    rep["n_ner_miss"] = sum(x == "<NER-MISS>" for x in pred)
    rep["recall_at_k"] = {str(k): recall_at_k(gold, cand_lists, k) for k in ks}
    rep["errors"] = errors[:15]
    return rep


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--links", default="data/nel_gold.jsonl")
    p.add_argument("--split", default="all", choices=["val", "test", "all"])
    p.add_argument("--ner-model", default="spacy")
    p.add_argument("--cache", default=".cache/wikidata.json")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--output", default="reports/nel_eval.json")
    a = p.parse_args(argv)
    links, skipped = load_links(a.links, a.split)
    client = WikidataClient(cache_path=a.cache, offline=a.offline)
    report = {"gold_sha1": gold_fingerprint(a.links), "n_mentions": len(links), "skipped_unannotated": skipped, "ner_model": a.ner_model, "results": {}}
    for mode in ("gold", "pipeline"):
        for strategy in ("first", "first_lemma", "context"):
            linker = EntityLinker(client, strategy)
            r = evaluate(links, linker, mode, a.ner_model)
            if r["n_api_errors"]:
                msg = f"{mode}/{strategy}: {r['n_api_errors']}/{len(links)} wzmianek z błędem API Wikidata"
                if r["n_api_errors"] == len(links):
                    raise SystemExit(f"{msg}. Brak dostępu do Wikidata (sieć/limity) – nie zapisuję wyników.")
                print("OSTRZEŻENIE:", msg, "– metryki zawyżają liczbę błędów")
            report["results"][f"{mode}/{strategy}"] = r
            print(f"{mode:8s} {strategy:8s} acc={r['accuracy']:.3f} acc(non-NIL)={r['accuracy_non_nil']:.3f} "
                  f"R@1={r['recall_at_k']['1']:.3f} R@5={r['recall_at_k']['5']:.3f} NIL-F1={r['nil']['f1']:.3f}")
    report["api_stats"] = client.stats
    client.flush()
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
