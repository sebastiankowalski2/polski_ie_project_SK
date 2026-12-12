"""Metryki: NER (entity-level exact match), linkowanie (Accuracy, Recall@k, NIL), relacje i zdarzenia."""
from __future__ import annotations
from collections import Counter


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def _spans(ents, labels=None):
    return {(e["start"], e["end"], e["label"]) for e in ents if labels is None or e["label"] in labels}


def ner_scores(gold_docs, pred_docs, labels=None) -> dict:
    """Exact match: zgodne muszą być typ ORAZ oba offsety. Zwraca micro P/R/F1 i wyniki per etykieta."""
    tp = fp = fn = 0
    per_label: dict[str, list[int]] = {}
    for gold, pred in zip(gold_docs, pred_docs):
        g, p = _spans(gold, labels), _spans(pred, labels)
        tp += len(g & p); fp += len(p - g); fn += len(g - p)
        for label in {x[2] for x in g | p}:
            gl = {x for x in g if x[2] == label}; pl = {x for x in p if x[2] == label}
            c = per_label.setdefault(label, [0, 0, 0])
            c[0] += len(gl & pl); c[1] += len(pl - gl); c[2] += len(gl - pl)
    return {"micro": _prf(tp, fp, fn), "per_label": {k: _prf(*v) for k, v in sorted(per_label.items())}}


def ner_error_analysis(gold_docs, pred_docs, texts, labels=None, max_examples=6) -> dict:
    """Klasyfikuje błędy: type (zły typ, dobre granice), boundary (dobry typ, złe granice),
    boundary+type, missed (FN bez nakładającej się predykcji), spurious (FP bez nakładającego się złotego standardu)."""
    counts: Counter = Counter(); examples: dict[str, list] = {}
    def add(kind, text, **kw):
        counts[kind] += 1
        examples.setdefault(kind, [])
        if len(examples[kind]) < max_examples: examples[kind].append(kw)
    for gold, pred, text in zip(gold_docs, pred_docs, texts):
        g, p = _spans(gold, labels), _spans(pred, labels)
        for ps in p - g:
            overlap = [gs for gs in g if ps[0] < gs[1] and gs[0] < ps[1]]
            if not overlap:
                add("spurious", text, pred=text[ps[0]:ps[1]], pred_label=ps[2]); continue
            gs = min(overlap, key=lambda x: abs(x[0] - ps[0]) + abs(x[1] - ps[1]))
            same_span = gs[:2] == ps[:2]
            kind = "type" if same_span else ("boundary" if gs[2] == ps[2] else "boundary+type")
            add(kind, text, pred=text[ps[0]:ps[1]], pred_label=ps[2], gold=text[gs[0]:gs[1]], gold_label=gs[2])
        for gs in g - p:
            if not any(ps[0] < gs[1] and gs[0] < ps[1] for ps in p):
                add("missed", text, gold=text[gs[0]:gs[1]], gold_label=gs[2])
    return {"counts": dict(counts), "examples": examples}


# ------------------------------------------------------------------ linkowanie
def linking_accuracy(gold_qids, predicted_qids) -> float:
    """Accuracy po wszystkich wzmiankach; None = NIL i poprawne NIL liczy się jako trafienie."""
    correct = sum(g == p for g, p in zip(gold_qids, predicted_qids))
    return correct / len(gold_qids) if gold_qids else 0.0


def recall_at_k(gold_qids, candidate_lists, k=5) -> float:
    """Odsetek wzmianek z QID w złotym standardzie (bez NIL), dla których QID jest wśród k pierwszych kandydatów."""
    pairs = [(g, c) for g, c in zip(gold_qids, candidate_lists) if g]
    return sum(g in c[:k] for g, c in pairs) / len(pairs) if pairs else 0.0


UNLINKED = {"<NER-MISS>", "<ERROR>"}  # znaczniki: wzmianka niewykryta przez NER / błąd API (to nie jest decyzja NIL ani QID)


def linking_report(gold_qids, predicted_qids) -> dict:
    n = len(gold_qids)
    non_nil = [(g, p) for g, p in zip(gold_qids, predicted_qids) if g is not None]
    tp = sum(g is None and p is None for g, p in zip(gold_qids, predicted_qids))       # poprawne NIL
    fp = sum(g is not None and p is None for g, p in zip(gold_qids, predicted_qids))   # niepotrzebne NIL
    fn = sum(g is None and p is not None and p not in UNLINKED for g, p in zip(gold_qids, predicted_qids))   # fałszywe QID zamiast NIL
    return {"n": n, "accuracy": linking_accuracy(gold_qids, predicted_qids),
            "accuracy_non_nil": sum(g == p for g, p in non_nil) / len(non_nil) if non_nil else 0.0,
            "n_gold_nil": sum(g is None for g in gold_qids), "nil": _prf(tp, fp, fn),
            "wrong_link_instead_of_nil": fn,
            "wrong_qid_on_linkable": sum(g is not None and p is not None and p not in UNLINKED and g != p for g, p in zip(gold_qids, predicted_qids)),
            "n_unlinked_nil_mentions": sum(g is None and p in UNLINKED for g, p in zip(gold_qids, predicted_qids))}


# ------------------------------------------------------------------ relacje i zdarzenia
EVENT_ARGS = ("organization", "target", "amount", "currency", "location", "date", "employees")


def _norm(v):
    return v.casefold().strip() if isinstance(v, str) else v


def relation_scores(gold_docs, pred_docs) -> dict:
    tp = fp = fn = 0
    for g, p in zip(gold_docs, pred_docs):
        gs = {(_norm(r["subject"]), r["predicate"], _norm(r["object"])) for r in g}
        ps = {(_norm(r["subject"]), r["predicate"], _norm(r["object"])) for r in p}
        tp += len(gs & ps); fp += len(ps - gs); fn += len(gs - ps)
    return _prf(tp, fp, fn)


def event_scores(gold_docs, pred_docs) -> dict:
    """Dopasowanie zdarzeń: typ + trigger (luźne). Strict = dodatkowo wszystkie argumenty identyczne (null = null).
    Dla sparowanych zdarzeń liczona jest też trafność poszczególnych argumentów (łącznie z poprawnym null)."""
    loose = [0, 0, 0]; strict = [0, 0, 0]
    arg_ok = Counter(); arg_n = Counter()
    for g_ev, p_ev in zip(gold_docs, pred_docs):
        used = set()
        loose_hits = strict_hits = 0
        for g in g_ev:
            match = None
            for i, p in enumerate(p_ev):
                if i in used: continue
                if p["event_type"] == g["event_type"] and _norm(p["trigger"]) == _norm(g["trigger"]):
                    match = i; break
            if match is None: continue
            used.add(match); loose_hits += 1
            p = p_ev[match]
            ok_all = True
            for a in EVENT_ARGS:
                arg_n[a] += 1
                good = _norm(g.get(a)) == _norm(p.get(a))
                arg_ok[a] += good; ok_all &= good
            strict_hits += ok_all
        loose[0] += loose_hits; loose[1] += len(p_ev) - loose_hits; loose[2] += len(g_ev) - loose_hits
        strict[0] += strict_hits; strict[1] += len(p_ev) - strict_hits; strict[2] += len(g_ev) - strict_hits
    return {"detection": _prf(*loose), "strict": _prf(*strict),
            "argument_accuracy": {a: (arg_ok[a] / arg_n[a] if arg_n[a] else None) for a in EVENT_ARGS},
            "n_matched": arg_n["organization"]}
