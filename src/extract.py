"""CLI: przetwarzanie pojedynczych tekstów i zbiorów dokumentów (TXT / JSON / JSONL -> JSON / JSONL / CSV)."""
from __future__ import annotations
import argparse, csv, json, sys, time
from pathlib import Path

from .ner import EXTRACTORS, get_ner_many, preload
from .linker import EntityLinker, WikidataClient
from .extraction import extract_relations_events, split_sentences, entity_lemma

LINKABLE = {"PER", "ORG", "LOC"}


def load_documents(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return [{"id": path.stem, "text": path.read_text(encoding="utf-8")}]
    if suffix == ".jsonl":
        return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else [data]
    raise ValueError("Obsługiwane wejścia: .txt, .json, .jsonl")


def sentence_of(text: str, start: int) -> str:
    for s0, s1 in split_sentences(text):
        if s0 <= start < s1: return text[s0:s1]
    return text


def process_many(docs: list[dict], model: str = "rule", linker: EntityLinker | None = None) -> list[dict]:
    """NER (wsadowo) -> linkowanie -> relacje i zdarzenia. Zwraca rekordy gotowe do eksportu."""
    ner = get_ner_many([d["text"] for d in docs], model)
    results = []
    t_start = time.perf_counter()
    for n, (doc, ents) in enumerate(zip(docs, ner), 1):
        if linker and n % 5 == 0:
            linker.client.flush()  # zapis cache co kilka dokumentów, żeby przerwanie nie traciło pobranych danych
        if linker and (n % 10 == 0 or n == len(docs)):
            print(f"  [{n}/{len(docs)}] {time.perf_counter() - t_start:.0f} s, zapytań do API: {linker.client.stats['requests']}, "
                  f"z cache: {linker.client.stats['cache_hits']}", file=sys.stderr, flush=True)
        text = doc["text"]
        entities = [e.to_dict() for e in ents]
        for e in entities:
            if e["label"] in LINKABLE: e["lemma"] = entity_lemma(e, text)
            if linker and e["label"] in LINKABLE:
                res = linker.link(e["text"], e["label"], text, e.get("lemma"))
                e["qid"], e["link_status"] = res.qid, res.status
                e["link_score"], e["link_reason"] = res.score, res.reason
                e["candidates"] = res.candidates[:5]
        relations, events = extract_relations_events(text, entities)
        results.append({"id": doc.get("id"), "text": text, "ner_model": model,
                        "entities": entities, "relations": relations, "events": events})
    return results


def write_results(results: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = out.suffix.lower()
    if suffix == ".json":
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    elif suffix == ".jsonl":
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
    elif suffix == ".csv":
        cols = ["doc_id", "record_type", "text", "label_or_type", "start", "end", "lemma", "qid", "link_status", "details"]
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
            for r in results:
                for e in r["entities"]:
                    w.writerow({"doc_id": r["id"], "record_type": "entity", "text": e["text"], "label_or_type": e["label"],
                                "start": e["start"], "end": e["end"], "lemma": e.get("lemma"), "qid": e.get("qid"),
                                "link_status": e.get("link_status"), "details": ""})
                for x in r["relations"]:
                    w.writerow({"doc_id": r["id"], "record_type": "relation", "text": x["subject"], "label_or_type": x["predicate"],
                                "details": json.dumps(x, ensure_ascii=False)})
                for x in r["events"]:
                    w.writerow({"doc_id": r["id"], "record_type": "event", "text": x["trigger"], "label_or_type": x["event_type"],
                                "details": json.dumps(x, ensure_ascii=False)})
    else:
        raise ValueError("Wyjście musi mieć rozszerzenie .json, .jsonl lub .csv")


def main(argv=None):
    p = argparse.ArgumentParser(description="Ekstrakcja informacji z polskich tekstów (NER, NEL/NED, relacje, zdarzenia)")
    p.add_argument("--input", required=True, help="plik .txt, .json lub .jsonl ({id,text})")
    p.add_argument("--output", required=True, help="plik wynikowy .json, .jsonl lub .csv")
    p.add_argument("--model", choices=list(EXTRACTORS), default="rule")
    p.add_argument("--no-link", action="store_true", help="pomiń linkowanie (bez zapytań sieciowych)")
    p.add_argument("--link-strategy", choices=["first", "first_lemma", "context"], default="context")
    p.add_argument("--nil-threshold", type=float, default=0.75)
    p.add_argument("--cache", default=".cache/wikidata.json", help="cache odpowiedzi Wikidata ('' = wyłączony)")
    p.add_argument("--offline", action="store_true", help="korzystaj wyłącznie z cache Wikidata")
    a = p.parse_args(argv)
    docs = load_documents(Path(a.input))
    linker = None
    if not a.no_link:
        client = WikidataClient(cache_path=a.cache or None, offline=a.offline)
        linker = EntityLinker(client, a.link_strategy, a.nil_threshold)
    try: preload(a.model)
    except RuntimeError as exc: sys.exit(f"Błąd: {exc}")
    t0 = time.perf_counter()
    results = process_many(docs, a.model, linker)
    elapsed = time.perf_counter() - t0
    if linker: linker.client.flush()
    write_results(results, Path(a.output))
    err = sum(e.get("link_status") == "ERROR" for r in results for e in r["entities"])
    print(f"Przetworzono {len(docs)} dokumentów ({a.model}) w {elapsed:.2f} s; zapisano: {a.output}"
          + (f"; błędy API Wikidata: {err}" if err else ""))


if __name__ == "__main__":
    main()
