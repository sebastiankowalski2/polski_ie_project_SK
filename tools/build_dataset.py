"""Buduje data/documents.jsonl, data/gold.jsonl i data/nel_gold.jsonl z data/source/corpus.txt.

Offsety znakowe [start, end) są liczone automatycznie ze znaczników [[TYP|tekst]], więc nie ma
ryzyka błędów w ręcznym liczeniu pozycji, a adnotacje nie pochodzą z żadnego ekstraktora.
Podział: co piąty dokument z indeksów {0,1} -> val, reszta -> test (deterministycznie).
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "source" / "corpus.txt"
LABELS = {"PER", "ORG", "LOC", "DATE", "MONEY", "PERCENT"}
MARK = re.compile(r"\[\[([A-Z]+)\|([^\]]+)\]\]")


def parse_text(marked: str):
    plain, ents, pos = [], [], 0
    cursor = 0
    for m in MARK.finditer(marked):
        plain.append(marked[cursor:m.start()])
        cur_len = sum(len(x) for x in plain)
        label, surface = m.group(1), m.group(2)
        assert label in LABELS, f"nieznana etykieta {label} w: {marked}"
        ents.append({"text": surface, "label": label, "start": cur_len, "end": cur_len + len(surface)})
        plain.append(surface)
        cursor = m.end()
    plain.append(marked[cursor:])
    text = "".join(plain)
    for e in ents:
        assert text[e["start"]:e["end"]] == e["text"], (e, text)
    assert "[[" not in text and "]]" not in text, f"niedomknięty znacznik: {marked}"
    return text, ents


def parse_event(line: str) -> dict:
    parts = [p.strip() for p in line.split("|")]
    ev = {"event_type": parts[0], "trigger": parts[1], "organization": None, "target": None,
          "amount": None, "currency": None, "location": None, "date": None, "employees": None}
    for kv in parts[2:]:
        k, v = [x.strip() for x in kv.split("=", 1)]
        if k == "org": ev["organization"] = v
        elif k == "target": ev["target"] = v
        elif k == "loc": ev["location"] = v
        elif k == "date": ev["date"] = v
        elif k == "emp": ev["employees"] = int(v)
        elif k == "amount":
            num, cur = v.split()
            ev["amount"], ev["currency"] = int(num), cur
        else:
            raise ValueError(f"nieznany klucz zdarzenia: {k}")
    return ev


def resolve_mention(mention: str, ents: list[dict], used: set[int]):
    for i, e in enumerate(ents):
        if i not in used and e["text"] == mention: return i
    stem = mention[:4].casefold()
    for i, e in enumerate(ents):
        if i not in used and e["label"] in {"PER", "ORG", "LOC"} and e["text"].casefold().startswith(stem): return i
    raise ValueError(f"nie znaleziono wzmianki {mention!r} wśród {[e['text'] for e in ents]}")


def main():
    blocks = [b for b in re.split(r"\n\s*\n", SRC.read_text(encoding="utf-8")) if b.strip()]
    docs, gold, links = [], [], []
    idx = 0
    for block in blocks:
        lines = [l for l in block.splitlines() if l.strip() and not l.startswith("# ")]
        if not lines or not lines[0].startswith("## "): continue
        domain = lines[0][3:].strip()
        text, ents = parse_text(lines[1])
        idx += 1
        doc_id = f"doc_{idx:03d}"
        split = "val" if (idx - 1) % 5 in (0, 1) else "test"
        rels, evs, used = [], [], set()
        for l in lines[2:]:
            if l.startswith("@event "): evs.append(parse_event(l[7:]))
            elif l.startswith("@rel "):
                s, p, o = [x.strip() for x in l[5:].split("|")]
                rels.append({"subject": s, "predicate": p, "object": o})
            elif l.startswith("@link "):
                mention, qid = [x.strip() for x in l[6:].split("|")]
                i = resolve_mention(mention, ents, used); used.add(i)
                e = ents[i]
                links.append({"doc_id": doc_id, "split": split, "mention": e["text"], "canonical": mention,
                              "label": e["label"], "start": e["start"], "end": e["end"],
                              "qid": None if qid == "NIL" else qid, "is_nil": qid == "NIL",
                              "needs_annotation": qid == "?", "context": text})
            else:
                raise ValueError(f"nieznana linia: {l}")
        docs.append({"id": doc_id, "text": text, "domain": domain})
        gold.append({"id": doc_id, "text": text, "domain": domain, "split": split, "entities": ents,
                     "relations": rels, "events": evs})
    assert len(docs) >= 100, f"za mało dokumentów: {len(docs)}"
    data = ROOT / "data"
    w = lambda name, rows: (data / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    w("documents.jsonl", [{"id": d["id"], "text": d["text"]} for d in docs])
    w("gold.jsonl", gold)
    w("nel_gold.jsonl", links)
    val = sum(g["split"] == "val" for g in gold)
    from collections import Counter
    c = Counter(e["label"] for g in gold for e in g["entities"])
    print(f"dokumentów: {len(docs)} (val={val}, test={len(docs)-val}); encje: {dict(c)}")
    print(f"zdarzeń: {sum(len(g['events']) for g in gold)}, relacji: {sum(len(g['relations']) for g in gold)}, "
          f"linków: {len(links)} (do uzupełnienia '?': {sum(l['needs_annotation'] for l in links)})")
    lens = [len(d['text']) for d in docs]
    print(f"długość tekstu: min={min(lens)} max={max(lens)} śr={sum(lens)/len(lens):.0f}")


if __name__ == "__main__":
    sys.exit(main())
