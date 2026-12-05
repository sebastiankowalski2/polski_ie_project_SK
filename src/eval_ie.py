"""Ewaluacja relacji i zdarzeń: z encjami gold (izolowana jakość reguł) i z encjami z modeli NER (propagacja błędów)."""
from __future__ import annotations
import argparse, json
from pathlib import Path

from .compare import load_gold
from .ner import get_ner_many, preload
from .extraction import extract_relations_events
from .evaluation import relation_scores, event_scores


def run(docs, entity_source: str):
    if entity_source == "gold":
        ents = [d["entities"] for d in docs]
    else:
        preload(entity_source)
        ents = [[e.to_dict() for e in es] for es in get_ner_many([d["text"] for d in docs], entity_source)]
    rels, evs = [], []
    for d, e in zip(docs, ents):
        r, v = extract_relations_events(d["text"], e)
        rels.append(r); evs.append(v)
    return {"relations": relation_scores([d["relations"] for d in docs], rels),
            "events": event_scores([d["events"] for d in docs], evs)}, rels, evs


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--gold", default="data/gold.jsonl")
    p.add_argument("--split", default="test", choices=["val", "test", "all"])
    p.add_argument("--sources", nargs="+", default=["gold", "rule", "spacy+rules"])
    p.add_argument("--output", default="reports/ie_eval.json")
    a = p.parse_args(argv)
    docs = load_gold(a.gold, a.split)
    report = {"split": a.split, "n_docs": len(docs), "n_gold_events": sum(len(d["events"]) for d in docs),
              "n_gold_relations": sum(len(d["relations"]) for d in docs), "sources": {}}
    for src in a.sources:
        try: res, rels, evs = run(docs, src)
        except RuntimeError as exc: report["sources"][src] = {"available": False, "error": str(exc)}; continue
        errs = []
        for d, pr, pe in zip(docs, rels, evs):
            if d["events"] != [] or pe:
                gk = {(e["event_type"], e["trigger"].casefold()) for e in d["events"]}
                pk = {(e["event_type"], e["trigger"].casefold()) for e in pe}
                if gk != pk or any(e not in pe and False for e in d["events"]):
                    errs.append({"id": d["id"], "text": d["text"], "gold": d["events"], "pred": [{k: v for k, v in e.items() if k not in ("sentence", "trigger_span")} for e in pe]})
        res["available"] = True; res["detection_errors"] = errs[:8]
        report["sources"][src] = res
        ev = res["events"]
        print(f"{src:12s} zdarzenia: detekcja F1={ev['detection']['f1']:.3f} strict F1={ev['strict']['f1']:.3f} | relacje F1={res['relations']['f1']:.3f}")
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
