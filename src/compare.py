"""Porównanie ekstraktorów NER na tych samych dokumentach i wspólnym zestawie etykiet (exact match).

Eksperyment A: PER/ORG/LOC (wspólny zbiór obsługiwanych typów).  Eksperyment B: DATE/MONEY/PERCENT.
Czas mierzony jest po załadowaniu modelu (ładowanie raportowane osobno); pamięć = RSS procesu po załadowaniu/po przetwarzaniu.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path

from .ner import get_ner_many, preload, EXTRACTORS
from .evaluation import ner_scores, ner_error_analysis

CORE, VALUES = {"PER", "ORG", "LOC"}, {"DATE", "MONEY", "PERCENT"}


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        try:
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        except ImportError:
            return None


def load_gold(path: str, split: str | None = None):
    docs = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    return [d for d in docs if split in (None, "all") or d.get("split") == split]


def evaluate_model(model: str, docs: list[dict]) -> dict:
    texts = [d["text"] for d in docs]
    mem0 = rss_mb(); t0 = time.perf_counter()
    try: preload(model)
    except RuntimeError as exc: return {"available": False, "error": str(exc)}
    load_s = time.perf_counter() - t0; mem1 = rss_mb()
    t0 = time.perf_counter()
    preds = [[e.to_dict() for e in es] for es in get_ner_many(texts, model)]
    proc_s = time.perf_counter() - t0
    gold = [d["entities"] for d in docs]
    res = {"available": True, "n_docs": len(docs), "load_seconds": load_s, "process_seconds": proc_s,
           "docs_per_second": len(docs) / proc_s if proc_s else None,
           "chars_per_second": sum(map(len, texts)) / proc_s if proc_s else None,
           "rss_mb_after_load": mem1, "rss_mb_increase_load": (mem1 - mem0) if None not in (mem0, mem1) else None,
           "core": ner_scores(gold, preds, CORE), "values": ner_scores(gold, preds, VALUES),
           "errors_core": ner_error_analysis(gold, preds, texts, CORE), "errors_values": ner_error_analysis(gold, preds, texts, VALUES)}
    by_domain = {}
    for dom in sorted({d.get("domain") for d in docs}):
        idx = [i for i, d in enumerate(docs) if d.get("domain") == dom]
        by_domain[dom] = {"n_docs": len(idx), "core_f1": ner_scores([gold[i] for i in idx], [preds[i] for i in idx], CORE)["micro"]["f1"]}
    res["by_domain"] = by_domain
    res["_preds"] = preds
    return res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--gold", default="data/gold.jsonl")
    p.add_argument("--split", default="test", choices=["val", "test", "all"])
    p.add_argument("--models", nargs="+", default=["rule", "spacy", "spacy+rules", "stanza"])
    p.add_argument("--output", default="reports/ner_comparison.json")
    a = p.parse_args(argv)
    docs = load_gold(a.gold, a.split)
    report = {"split": a.split, "n_docs": len(docs), "models": {}}
    for m in a.models:
        r = evaluate_model(m, docs); r.pop("_preds", None)
        report["models"][m] = r
        if r["available"]:
            c, v = r["core"]["micro"], r["values"]["micro"]
            print(f"{m:14s} PER/ORG/LOC P={c['precision']:.3f} R={c['recall']:.3f} F1={c['f1']:.3f} | "
                  f"DATE/MONEY/PERCENT F1={v['f1']:.3f} | {r['process_seconds']:.2f}s")
        else: print(f"{m:14s} niedostępny: {r['error']}")
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
