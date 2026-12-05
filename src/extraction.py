"""Regułowa ekstrakcja relacji i zdarzeń na podstawie spanów encji (NER) i wzorców składniowych.

Założenia (spójne z docs/annotation_guidelines.md):
* zdarzenie jest wykrywane na poziomie zdania; argument spoza zdania => null (nic nie jest „domyślane”),
* sama współwystępowalność encji nie tworzy relacji – wymagany jest wzorzec leksykalno-składniowy
  (np. „PER pracuje w ORG”, „ORG z siedzibą w LOC”),
* argumenty są brane z encji zwróconych przez wybrany ekstraktor NER, więc błędy NER propagują się dalej.
"""
from __future__ import annotations
import re
from .normalize import normalize_date, normalize_money, normalize_amount, normalize_percent  # noqa: F401 (re-export)

# ------------------------------------------------------------------ podział na zdania
_ABBREV = {"tys", "mln", "mld", "r", "prof", "dr", "ul", "al", "np", "tzw", "proc", "pkt", "godz", "zł", "ok", "im",
           "inż", "mgr", "ks", "gen", "sp", "o", "z", "s", "a", "nr", "św", "wg", "ww"}


def split_sentences(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in re.finditer(r"[.!?]+\s+(?=[A-ZĄĆĘŁŃÓŚŹŻ\"„(\d])", text):
        before = text[start:m.start()]
        last = re.findall(r"[\wąćęłńóśźż]+$", before)
        word = last[0].casefold() if last else ""
        if text[m.start()] == "." and (word in _ABBREV or (len(word) == 1 and word.isalpha())) :
            # skrót lub inicjał – nie kończy zdania, chyba że następne słowo jest typowym początkiem zdania z dużej litery po „r.”
            if not (word == "r" and re.match(r"\s+[A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]+\s+[a-ząćęłńóśźż]", text[m.end() - 1:])):
                continue
        spans.append((start, m.start() + 1)); start = m.end()
    if text[start:].strip(): spans.append((start, len(text.rstrip())))
    return spans


# ------------------------------------------------------------------ leksykon wyzwalaczy
VERBAL_TRIGGERS = {
    "INVESTMENT": r"\b(?:za)?inwestuj\w*|\b(?:za)?inwestowa\w*",
    "OPENING": r"\botworzy\w*|\botwier\w+|\botwiera\w*",
    "HIRING": r"\bzatrudni(?!on|eni)\w*",
    "ACQUISITION": r"\bprzej(?:ął|ęła|ęło|ęli|ęły|mie|muje|mują)\b|\bkupi\w*|\bnabył\w*|\bnabędzie\b",
}
NOMINAL_TRIGGERS = {"INVESTMENT": r"\binwestycj\w+"}  # tylko gdy przed triggerem stoi ORG (podmiot)
LOC_PREP = re.compile(r"(?:\bw|\bwe|\bna|\bpod|\bkoło|\bnad|\bprzy|\bobok|\bblisko)\s+$", re.I)
SEAT = re.compile(r"siedzib\w*\s+(?:w|we)\s+$", re.I)
PERSON_NOUNS = r"(?:osób\w*|osoby|pracownik\w*|programist\w*|specjalist\w*|kierowc\w*|pielęgniar\w*|inżynier\w*|lekarz\w*|nauczyciel\w*|sprzedawc\w*|ekspedient\w*|konsultant\w*|magazynier\w*|operator\w*|handlowc\w*)"
_SPACY_LEMMA = None
_DOC_CACHE: dict[str, object] = {}


def entity_lemma(ent: dict, text: str | None = None) -> str:
    """Forma podstawowa encji. Kolejność: lemat podany przez ekstraktor (np. kanoniczna nazwa ze słownika),
    lemat spaCy liczony w kontekście całego tekstu, a w ostateczności forma powierzchniowa."""
    global _SPACY_LEMMA
    if ent.get("lemma"): return ent["lemma"]
    if _SPACY_LEMMA is None:
        try:
            from .ner import _load_spacy
            _SPACY_LEMMA = _load_spacy()
        except Exception:
            _SPACY_LEMMA = False
    if not _SPACY_LEMMA or text is None: return ent["text"]
    if text not in _DOC_CACHE: _DOC_CACHE[text] = _SPACY_LEMMA(text)
    out, pos = [], ent["start"]
    for tok in _DOC_CACHE[text]:
        if tok.idx + len(tok.text) <= ent["start"] or tok.idx >= ent["end"]: continue
        out.append(text[pos:tok.idx]); pos = tok.idx
        lem = tok.lemma_ if tok.is_alpha and tok.lemma_ else tok.text
        if tok.text[:1].isupper() and lem[:1].islower(): lem = lem[:1].upper() + lem[1:]
        out.append(lem); pos = tok.idx + len(tok.text)
    out.append(text[pos:ent["end"]])
    return "".join(out) if out else ent["text"]


def _surface(ent: dict) -> str:
    return ent["text"]


def _mask(text: str, ents: list[dict]) -> str:
    chars = list(text)
    for e in ents:
        for i in range(e["start"], e["end"]): chars[i] = " "
    return "".join(chars)


def _nearest(cands: list[dict], pos: int):
    return min(cands, key=lambda e: abs(e["start"] - pos)) if cands else None


def _find_events(text: str, s0: int, s1: int, ents: list[dict]) -> list[dict]:
    sent = text[s0:s1]
    events: list[tuple[int, dict]] = []
    taken: set[str] = set()
    triggers: list[tuple[str, re.Match, bool]] = []
    for etype, pat in VERBAL_TRIGGERS.items():
        m = re.search(pat, sent, re.I)
        if m: triggers.append((etype, m, False))
    for etype, pat in NOMINAL_TRIGGERS.items():
        if etype in {t[0] for t in triggers}: continue
        m = re.search(pat, sent, re.I)
        if m and any(e["label"] == "ORG" and e["end"] <= s0 + m.start() for e in ents): triggers.append((etype, m, True))
    for etype, m, nominal in triggers:
        t_start, t_end = s0 + m.start(), s0 + m.end()
        orgs_before = [e for e in ents if e["label"] == "ORG" and e["end"] <= t_start]
        orgs_after = [e for e in ents if e["label"] == "ORG" and e["start"] >= t_end]
        org = orgs_before[-1] if orgs_before else None
        locs = [e for e in ents if e["label"] == "LOC" and e["start"] >= t_end
                and LOC_PREP.search(text[max(s0, e["start"] - 12):e["start"]]) and not SEAT.search(text[max(s0, e["start"] - 25):e["start"]])]
        loc = locs[0] if locs else None
        dates = [e for e in ents if e["label"] == "DATE"]
        date = _nearest(dates, t_start)
        moneys = [e for e in ents if e["label"] == "MONEY"]
        money = _nearest(moneys, t_start)
        amount, currency = normalize_money(money["text"]) if money else (None, None)
        ev = {"event_type": etype, "trigger": m.group(0),
              "organization": _surface(org) if org else None,
              "amount": amount, "currency": currency,
              "location": entity_lemma(loc, text) if loc else None,
              "date": normalize_date(date["text"]) if date else None,
              "sentence": [s0, s1], "trigger_span": [t_start, t_end]}
        if etype == "ACQUISITION":
            tgt = orgs_after[0] if orgs_after else None
            ev["target"] = _surface(tgt) if tgt else None
        if etype == "HIRING":
            masked = _mask(text, ents)[t_end:s1]
            nm = re.search(rf"(\d[\d ]*?)\s+(?:\w+\s+){{0,2}}?{PERSON_NOUNS}", masked, re.I)
            ev["employees"] = int(nm.group(1).replace(" ", "")) if nm else None
        events.append((t_start, ev))
    return [e for _, e in sorted(events, key=lambda x: x[0])]


_EMPLOY_CUE = re.compile(r"(?:pracuj\w*|pracował\w*|pracę\s+w|kieruj\w*|zatrudnion\w*\s+(?:jest\s+)?w|została\s+\w+(?:\s+\w+)?\s+w|,\s*(?:\w+\s+){1,2}w)\s*$"
                         r"|(?:pracuj\w*|pracował\w*|kieruj\w*)", re.I)
_PRESIDENT_CUE = re.compile(r"(?:jest|został\w*)\s+(?:wybran\w+\s+na\s+)?prezes\w*\s*$", re.I)


def _find_relations(text: str, s0: int, s1: int, ents: list[dict], events: list[dict]) -> list[dict]:
    rels = []
    sent_ents = sorted(ents, key=lambda e: e["start"])
    for i, per in enumerate(sent_ents):
        if per["label"] != "PER": continue
        nxt = next((e for e in sent_ents[i + 1:] if e["label"] in ("ORG", "PER")), None)
        if nxt is None or nxt["label"] != "ORG": continue
        between = text[per["end"]:nxt["start"]]
        if len(between) > 70 or any(e["label"] in ("PER", "DATE", "MONEY") and per["end"] <= e["start"] < nxt["start"] for e in sent_ents): continue
        if _PRESIDENT_CUE.search(between):
            rels.append({"subject": _surface(per), "predicate": "jest_prezesem", "object": entity_lemma(nxt, text)})
        elif _EMPLOY_CUE.search(between):
            rels.append({"subject": _surface(per), "predicate": "pracuje_w", "object": entity_lemma(nxt, text)})
    # „… w którym pracuje PER” – podmiot relacji to ostatnia ORG przed zdaniem podrzędnym
    for m in re.finditer(r"(?:w\s+którym|w\s+której|gdzie)\s+pracuj\w*\s+", text[s0:s1]):
        pos = s0 + m.end()
        per = next((e for e in sent_ents if e["label"] == "PER" and e["start"] == pos), None)
        orgs = [e for e in sent_ents if e["label"] == "ORG" and e["end"] <= s0 + m.start()]
        if per and orgs: rels.append({"subject": _surface(per), "predicate": "pracuje_w", "object": entity_lemma(orgs[-1], text)})
    # ORG z siedzibą w LOC
    for org in (e for e in sent_ents if e["label"] == "ORG"):
        for loc in (e for e in sent_ents if e["label"] == "LOC" and e["start"] > org["end"]):
            if re.fullmatch(r"\s+z\s+siedzib\w+\s+(?:w|we)\s+", text[org["end"]:loc["start"]], re.I):
                rels.append({"subject": _surface(org), "predicate": "ma_siedzibę_w", "object": entity_lemma(loc, text)})
    for ev in events:
        if ev["event_type"] == "ACQUISITION" and ev.get("organization") and ev.get("target"):
            rels.append({"subject": ev["organization"], "predicate": "przejął", "object": ev["target"]})
        if ev["event_type"] == "INVESTMENT" and ev.get("organization") and ev["trigger"].lower().startswith(("zainwest", "inwest")):
            t_end = ev["trigger_span"][1]
            tgt = next((e for e in sent_ents if e["label"] == "ORG" and e["start"] >= t_end
                        and re.fullmatch(r"\s*w\s+", text[t_end:e["start"]], re.I)), None)
            if tgt: rels.append({"subject": ev["organization"], "predicate": "zainwestował_w", "object": entity_lemma(tgt, text)})
    uniq, seen = [], set()
    for r in rels:
        k = (r["subject"], r["predicate"], r["object"])
        if k not in seen: seen.add(k); uniq.append(r)
    return uniq


def extract_relations_events(text: str, entities: list[dict]) -> tuple[list[dict], list[dict]]:
    relations, events = [], []
    for s0, s1 in split_sentences(text):
        sent_ents = [e for e in entities if e["start"] >= s0 and e["end"] <= s1]
        evs = _find_events(text, s0, s1, sent_ents)
        events.extend(evs)
        relations.extend(_find_relations(text, s0, s1, sent_ents, evs))
    return relations, events


def extract_events(text: str, entities: list[dict]):  # zgodność wsteczna
    return extract_relations_events(text, entities)
