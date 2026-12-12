import json
from pathlib import Path

import pytest

from src.normalize import normalize_date, normalize_money, normalize_percent
from src.ner import rule_ner, map_label
from src.evaluation import ner_scores, linking_report, recall_at_k, event_scores, relation_scores
from src.extraction import extract_relations_events, split_sentences
from src.linker import EntityLinker, WikidataClient, WikidataError
from tools.annotate_links import _verification_qids

ROOT = Path(__file__).resolve().parent.parent


# ---------- normalizacja
def test_normalize_date():
    assert normalize_date("15 maja 2026 roku") == "2026-05-15"
    assert normalize_date("kwietniu 2026 roku") == "2026-04"
    assert normalize_date("2025 roku") == "2025"
    assert normalize_date("poniedziałek 4 maja 2026 roku") == "2026-05-04"
    assert normalize_date("31.02.2026") is None            # niepoprawna data -> None, nie zgadujemy
    assert normalize_date("trzecim kwartale 2026 roku") is None


def test_normalize_money_and_percent():
    assert normalize_money("2 miliony złotych") == (2_000_000, "PLN")
    assert normalize_money("18,5 mln zł") == (18_500_000, "PLN")
    assert normalize_money("9 120 zł") == (9120, "PLN")
    assert normalize_money("35 mln euro") == (35_000_000, "EUR")
    assert normalize_money("1,1 mld zł") == (1_100_000_000, "PLN")   # bez błędów zmiennoprzecinkowych
    assert normalize_percent("8,5%") == 8.5


# ---------- NER regułowy
def test_rule_offsets_and_types():
    text = "Anna Nowak pracuje w Comarch w Krakowie 5 maja 2026 roku za 3 mln zł (7%)."
    got = {(e.text, e.label) for e in rule_ner(text)}
    assert {("Anna Nowak", "PER"), ("Comarch", "ORG"), ("Krakowie", "LOC"), ("5 maja 2026 roku", "DATE"),
            ("3 mln zł", "MONEY"), ("7%", "PERCENT")} <= got
    assert all(text[e.start:e.end] == e.text for e in rule_ner(text))


def test_label_mapping_nkjp():
    assert map_label("persName") == "PER" and map_label("placeName") == "LOC" and map_label("geogName") == "LOC"
    assert map_label("orgName") == "ORG" and map_label("time") is None and map_label("MISC") is None


def test_exact_match_requires_type_and_boundaries():
    g = [[{"start": 0, "end": 3, "label": "PER"}]]
    assert ner_scores(g, [[{"start": 0, "end": 3, "label": "PER"}]])["micro"]["f1"] == 1.0
    assert ner_scores(g, [[{"start": 0, "end": 3, "label": "ORG"}]])["micro"]["f1"] == 0.0
    assert ner_scores(g, [[{"start": 0, "end": 4, "label": "PER"}]])["micro"]["f1"] == 0.0


# ---------- relacje i zdarzenia
def _run(text):
    return extract_relations_events(text, [e.to_dict() for e in rule_ner(text)])


def test_task_example_event():
    _, events = _run("15 maja 2026 roku firma Comarch zainwestowała 2 miliony złotych w nowe biuro w Krakowie.")
    ev = events[0]
    assert (ev["event_type"], ev["trigger"], ev["organization"], ev["amount"], ev["currency"], ev["location"], ev["date"]) == \
           ("INVESTMENT", "zainwestowała", "Comarch", 2_000_000, "PLN", "Kraków", "2026-05-15")


def test_missing_arguments_are_null():
    _, events = _run("Orlen otworzył nowe biuro.")
    assert events[0]["event_type"] == "OPENING"
    assert events[0]["location"] is None and events[0]["date"] is None and events[0]["amount"] is None


def test_cooccurrence_is_not_a_relation():
    rels, _ = _run("Anna Nowak i Comarch pojawili się w Krakowie.")
    assert rels == []
    rels, _ = _run("Anna Nowak pracuje w Comarch.")
    assert rels == [{"subject": "Anna Nowak", "predicate": "pracuje_w", "object": "Comarch"}]


def test_arguments_do_not_cross_sentences():
    _, events = _run("Spółka Zakłady Mięsne Dobrosław otworzyła zakład. Inwestycja kosztowała 18 mln zł 3 marca 2026 roku.")
    assert len(events) == 1 and events[0]["amount"] is None and events[0]["date"] is None


def test_sentence_split_keeps_abbreviations():
    t = "Wydano 5 mln zł, tys. osób. Prof. Jan Kowalski mówił. Koniec."
    assert [t[a:b] for a, b in split_sentences(t)] == ["Wydano 5 mln zł, tys. osób.", "Prof. Jan Kowalski mówił.", "Koniec."]


def test_event_metrics():
    g = [[{"event_type": "OPENING", "trigger": "otworzył", "organization": "A", "location": None}]]
    p = [[{"event_type": "OPENING", "trigger": "otworzył", "organization": "A", "location": "Kraków"}]]
    r = event_scores(g, p)
    assert r["detection"]["f1"] == 1.0 and r["strict"]["f1"] == 0.0 and r["argument_accuracy"]["location"] == 0.0
    assert relation_scores([[{"subject": "a", "predicate": "p", "object": "b"}]], [[]])["recall"] == 0.0


# ---------- dane
def test_dataset_integrity():
    gold = [json.loads(l) for l in (ROOT / "data/gold.jsonl").read_text(encoding="utf-8").splitlines()]
    docs = [json.loads(l) for l in (ROOT / "data/documents.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(docs) >= 100 and len(gold) >= 60
    assert len({d["text"] for d in docs}) == len(docs)           # brak powtórzeń
    assert {g["split"] for g in gold} == {"val", "test"}
    for g in gold:
        for e in g["entities"]:
            assert g["text"][e["start"]:e["end"]] == e["text"]
    assert sum(g["split"] == "val" for g in gold) >= 30 and sum(g["split"] == "test" for g in gold) >= 30


def test_link_verification_skips_pending_and_rejects_invalid_qids():
    assert _verification_qids([
        {"qid": "Q31487"},
        {"qid": "?"},
        {"qid": None},
    ]) == ["Q31487"]
    with pytest.raises(ValueError, match="Niepoprawne QID-y"):
        _verification_qids([{"canonical": "Kraków", "qid": "?"}, {"canonical": "błędny", "qid": "Q?"}])


# ---------- linker na sfałszowanym API
DATA = {
    "Q1": {"label": "Jaguar", "desc": "brytyjska marka samochodów luksusowych", "p31": ["Q4830453"], "sl": 90},
    "Q2": {"label": "jaguar", "desc": "gatunek ssaka z rodziny kotowatych", "p31": ["Q16521"], "sl": 120},
    "Q3": {"label": "Jaguar", "desc": "japońska piosenka", "p31": ["Q134556"], "sl": 5},
    "Q31487": {"label": "Kraków", "desc": "miasto w Polsce", "p31": ["Q515"], "sl": 200},
    "Q9": {"label": "Zakłady Mięsne Dobrosławice", "desc": "zakład w innym kraju", "p31": [], "sl": 1},
}


class FakeResp:
    def __init__(self, data, status=200): self._d, self.status_code, self.headers = data, status, {}
    def json(self): return self._d
    def raise_for_status(self): pass


class FakeSession:
    def __init__(self, fail_first=0): self.calls, self.fail_first = 0, fail_first
    def get(self, url, params, headers=None, timeout=None):
        self.calls += 1
        if self.calls <= self.fail_first: return FakeResp({}, 429)
        if params["action"] == "wbsearchentities":
            q = params["search"].casefold()
            ids = [k for k, v in DATA.items() if v["label"].casefold().startswith(q[:4])]
            return FakeResp({"search": [{"id": i, "label": DATA[i]["label"], "description": DATA[i]["desc"]} for i in ids]})
        ents = {}
        for i in params["ids"].split("|"):
            v = DATA[i]
            ents[i] = {"labels": {"pl": {"value": v["label"]}}, "descriptions": {"pl": {"value": v["desc"]}}, "aliases": {},
                       "claims": {"P31": [{"mainsnak": {"datavalue": {"value": {"id": c}}}} for c in v["p31"]]},
                       "sitelinks": {f"s{n}": {} for n in range(v["sl"])}}
        return FakeResp({"entities": ents})


def linker(strategy="context", **kw):
    return EntityLinker(WikidataClient(session=FakeSession(**kw), cache_path=None, min_interval=0, sleep=lambda s: None), strategy)


def test_context_disambiguates_jaguar():
    car = linker().link("Jaguar", "ORG", "Marka Jaguar pokazała nowy model samochodu elektrycznego w Londynie.")
    assert car.status == "LINKED" and car.qid == "Q1"
    # baseline „first” nie zna kontekstu – bierze pierwszy wynik wyszukiwania
    assert linker("first").link("Jaguar", "ORG", "dowolny kontekst").qid == "Q1"


def test_context_signal_supports_matching_sense():
    """Sygnał kontekstowy faworyzuje sens zgodny z tematyką zdania; ograniczenie typu NER nadal może go przeważyć."""
    ctx = "Jaguar polował w dżungli na kapibary, to drapieżny ssak."
    lk = linker(); cands = lk.generate_candidates("Jaguar")
    lk._score(cands, "Jaguar", None, "ORG", ctx)
    by = {c.qid: c for c in cands}
    assert by["Q2"].parts["domain"] > 0 > by["Q1"].parts["domain"]
    assert by["Q2"].type_match == "mismatch"   # taksonu nie da się pogodzić z etykietą ORG – ograniczenie opisane w README


def test_type_mismatch_gives_nil_for_person():
    r = linker().link("Jaguar", "PER", "Jaguar powiedział, że przyjdzie.")
    assert r.status == "NIL" and r.qid is None


def test_unknown_company_gives_nil():
    r = linker().link("Zakłady Mięsne Dobrosław", "ORG", "Spółka Zakłady Mięsne Dobrosław otworzyła zakład.")
    assert r.status == "NIL"


def test_linking_inflected_city_via_lemma():
    r = linker().link("Krakowie", "LOC", "Firma ma biuro w Krakowie.", lemma="Kraków")
    assert r.qid == "Q31487"


def test_retry_on_429_then_success():
    lk = linker(fail_first=2)
    assert lk.link("Kraków", "LOC", "w Krakowie").qid == "Q31487" and lk.client.stats["retries"] == 2


def test_api_failure_is_error_not_nil():
    r = linker(fail_first=99).link("Kraków", "LOC", "w Krakowie")
    assert r.status == "ERROR" and r.qid is None


def test_linking_metrics():
    rep = linking_report(["Q1", None, "Q3", None], ["Q1", None, "Q9", "Q5"])
    assert rep["accuracy"] == 0.5 and rep["nil"]["tp"] == 1 and rep["wrong_link_instead_of_nil"] == 1
    assert recall_at_k(["Q1", "Q2", None], [["Q1"], ["Q7", "Q2"], []], k=1) == 0.5


def test_ner_miss_is_not_counted_as_wrong_link_for_nil():
    rep = linking_report([None, None, "Q1"], [None, "<NER-MISS>", "<NER-MISS>"])
    assert rep["wrong_link_instead_of_nil"] == 0 and rep["n_unlinked_nil_mentions"] == 1
    assert rep["accuracy"] == 1 / 3          # niewykryta wzmianka nadal obniża accuracy end-to-end


def test_gold_links_have_valid_qids():
    import re
    rows = [json.loads(l) for l in (ROOT / "data/nel_gold.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in rows:
        assert r["qid"] is None or re.fullmatch(r"Q[1-9]\d*", r["qid"]), r


class BusySession(FakeSession):
    """Zwraca przejściowy błąd wyszukiwarki Wikidata, a potem poprawne odpowiedzi."""
    def get(self, url, params, headers=None, timeout=None):
        self.calls += 1
        if self.calls <= self.fail_first:
            return FakeResp({"error": {"code": "cirrussearch-too-busy-error", "info": "Search is currently too busy."}})
        self.fail_first = 0
        return FakeSession.get(self, url, params, headers, timeout)


def test_retry_on_search_too_busy_error():
    client = WikidataClient(session=BusySession(fail_first=2), cache_path=None, min_interval=0, sleep=lambda s: None)
    assert EntityLinker(client, "context").link("Kraków", "LOC", "w Krakowie").qid == "Q31487"
    assert client.stats["retries"] == 2


def test_first_lemma_uses_lemma_and_any_type_disables_type_constraint():
    assert linker("first_lemma").link("Krakowie", "LOC", "", lemma="Kraków").qid == "Q31487"
    ctx = "Jaguar polował w dżungli na kapibary, to drapieżny ssak."
    res = linker().link("Jaguar", "ANY", ctx)
    assert res.qid == "Q2"                        # bez ograniczenia typu o sensie decyduje kontekst


def test_gold_fingerprint_ignores_line_endings(tmp_path):
    from src.eval_nel import gold_fingerprint
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_bytes(b'{"x": 1}\n{"y": 2}\n'); b.write_bytes(b'{"x": 1}\r\n{"y": 2}\r\n')
    assert gold_fingerprint(str(a)) == gold_fingerprint(str(b))
