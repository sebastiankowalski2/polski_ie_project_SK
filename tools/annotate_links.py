"""Uzupełnianie i weryfikacja QID-ów w data/nel_gold.jsonl (wymaga internetu).

  python -m tools.annotate_links            # interaktywnie: dla wpisów '?' pokazuje kandydatów i pyta o QID / NIL / pomiń
  python -m tools.annotate_links --verify   # sprawdza, czy etykiety/opisy zapisanych QID-ów pasują do wzmianek
Wyniki zapisuje do data/source/corpus.txt (linie @link) – potem uruchom: python tools/build_dataset.py
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.linker import WikidataClient  # noqa: E402


def _verification_qids(rows):
    qids = set()
    invalid = []
    for row in rows:
        qid = row.get("qid")
        if qid is None or qid == "?":
            continue
        if not isinstance(qid, str) or not re.fullmatch(r"Q[1-9]\d*", qid):
            invalid.append(f"{row.get('canonical', '<brak nazwy')}: {qid!r}")
            continue
        qids.add(qid)
    if invalid:
        raise ValueError("Niepoprawne QID-y w nel_gold.jsonl: " + ", ".join(invalid))
    return sorted(qids)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--verify", action="store_true"); a = ap.parse_args()
    path = ROOT / "data" / "nel_gold.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    client = WikidataClient()
    corpus_path = ROOT / "data" / "source" / "corpus.txt"
    corpus = corpus_path.read_text(encoding="utf-8")
    if a.verify:
        qids = _verification_qids(rows)
        pending = sum(r.get("qid") == "?" for r in rows)
        if pending:
            print(f"Pominięto {pending} wpisów z '?', oczekujących na adnotację.")
        ents = client.get_entities(qids)
        for r in rows:
            if r.get("qid") is None or r["qid"] == "?": continue
            e = ents.get(r["qid"], {})
            label = e.get("labels", {}).get("pl", e.get("labels", {}).get("en", {})).get("value", "<BRAK>")
            desc = e.get("descriptions", {}).get("pl", e.get("descriptions", {}).get("en", {})).get("value", "")
            print(f"{r['canonical']:25s} {r['qid']:10s} -> {label} | {desc}")
        client.flush(); return
    for r in rows:
        if not r["needs_annotation"]: continue
        print(f"\n== {r['mention']} ({r['label']}) w: {r['context']}")
        for c in client.search(r["canonical"], "pl", 8):
            print(f"   {c['id']:10s} {c.get('label','')} – {c.get('description','')}")
        ans = input("QID / NIL / Enter=pomiń: ").strip()
        if not ans: continue
        pat = re.compile(r"(@link " + re.escape(r["canonical"]) + r" \| )\?")
        corpus, n = pat.subn(lambda m: m.group(1) + ans, corpus, count=1)
    corpus_path.write_text(corpus, encoding="utf-8"); client.flush()
    print("Zapisano. Uruchom: python tools/build_dataset.py")


if __name__ == "__main__":
    main()
