"""Linkowanie encji z Wikidata: generowanie kandydatów (wbsearchentities), wzbogacanie (wbgetentities),
rozróżnianie (NED) na podstawie typu i kontekstu oraz obsługa NIL.

Strategie:
  first       – baseline: pierwszy wynik wbsearchentities dla powierzchniowej formy wzmianki (NIL tylko gdy brak wyników)
  first_lemma – j.w., ale zapytanie o formę podstawową (lemat); odróżnia wpływ lematyzacji od wpływu kontekstu
  context – ocena kandydatów: dopasowanie nazwy/aliasów, zgodność typu (P31 + opis), popularność (liczba sitelinks),
            zgodność domeny tematycznej z kontekstem i nakładanie się słów kontekstu z opisem; poniżej progu -> NIL
Statusy: LINKED, NIL (brak wiarygodnego dopasowania), ERROR (problem z API – to NIE jest NIL).
"""
from __future__ import annotations
import json, logging, math, re, time, unicodedata
from dataclasses import dataclass, field, asdict
from pathlib import Path

import requests

log = logging.getLogger(__name__)
API = "https://www.wikidata.org/w/api.php"
USER_AGENT = "polski-ie-course-project/0.2 (educational; contact: see repository)"


RETRYABLE_CODES = {"maxlag", "ratelimited", "cirrussearch-too-busy-error", "readonly"}  # przejściowe błędy serwera


class WikidataError(RuntimeError):
    """Nieodwracalny błąd komunikacji z Wikidata (po wyczerpaniu prób)."""


class WikidataClient:
    """Cienki klient Wikibase Action API z cache na dysku, throttlingiem i ponawianiem żądań."""

    def __init__(self, session=None, cache_path: str | Path | None = ".cache/wikidata.json", min_interval: float = 0.25,
                 max_retries: int = 4, timeout: float = 15.0, offline: bool = False, sleep=time.sleep):
        self.session = session or requests.Session()
        self.cache_path = Path(cache_path) if cache_path else None
        self.min_interval, self.max_retries, self.timeout, self.offline, self._sleep = min_interval, max_retries, timeout, offline, sleep
        self._last = 0.0
        self.cache: dict[str, dict] = {}
        self.stats = {"requests": 0, "cache_hits": 0, "retries": 0, "errors": 0}
        if self.cache_path and self.cache_path.exists():
            try: self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except (OSError, ValueError): log.warning("Nie można wczytać cache %s – zaczynam od pustego.", self.cache_path)

    def flush(self):
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")

    def _request(self, params: dict) -> dict:
        params = {**params, "format": "json", "maxlag": 5}
        key = json.dumps(params, sort_keys=True, ensure_ascii=False)
        if key in self.cache:
            self.stats["cache_hits"] += 1; return self.cache[key]
        if self.offline: raise WikidataError("tryb offline: brak odpowiedzi w cache")
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0: self._sleep(wait)
            self._last = time.monotonic(); self.stats["requests"] += 1
            try:
                r = self.session.get(API, params=params, headers={"User-Agent": USER_AGENT}, timeout=self.timeout)
                if r.status_code in (429, 503) or r.status_code >= 500:
                    delay = float(r.headers.get("Retry-After", 2 ** attempt)) if hasattr(r, "headers") else 2 ** attempt
                    last_exc = WikidataError(f"HTTP {r.status_code}")
                    self.stats["retries"] += 1; self._sleep(min(delay, 30)); continue
                r.raise_for_status()
                data = r.json()
                if "error" in data:  # np. maxlag – serwer przeciążony
                    code = data["error"].get("code")
                    if code in RETRYABLE_CODES or str(code).startswith("internal_api_error"):
                        last_exc = WikidataError(code); self.stats["retries"] += 1; self._sleep(2 ** attempt); continue
                    raise WikidataError(f"błąd API: {data['error']}")
                self.cache[key] = data
                return data
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_exc = exc; self.stats["retries"] += 1; self._sleep(2 ** attempt)
            except (requests.HTTPError, ValueError) as exc:  # 4xx, niepoprawny JSON
                self.stats["errors"] += 1
                raise WikidataError(f"niepoprawna odpowiedź: {exc}") from exc
        self.stats["errors"] += 1
        raise WikidataError(f"nie udało się pobrać danych po {self.max_retries + 1} próbach: {last_exc}")

    def search(self, query: str, language: str = "pl", limit: int = 10) -> list[dict]:
        data = self._request({"action": "wbsearchentities", "search": query, "language": language,
                              "uselang": language, "type": "item", "limit": limit})
        return data.get("search", [])

    def get_entities(self, qids: list[str]) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for i in range(0, len(qids), 50):
            chunk = qids[i:i + 50]
            data = self._request({"action": "wbgetentities", "ids": "|".join(chunk), "languages": "pl|en",
                                  "props": "labels|descriptions|aliases|claims|sitelinks"})
            for qid, ent in data.get("entities", {}).items():
                if "missing" not in ent: out[qid] = ent
        return out


# ------------------------------------------------------------------ typy i domeny
TYPE_CLASSES = {
    "PER": {"Q5"},
    "LOC": {"Q515", "Q1549591", "Q6256", "Q3624078", "Q486972", "Q532", "Q3957", "Q82794", "Q35657", "Q150093", "Q4022",
            "Q8502", "Q23442", "Q23397", "Q2221906", "Q15284", "Q5119", "Q484170"},
    "ORG": {"Q43229", "Q4830453", "Q783794", "Q891723", "Q3918", "Q31855", "Q327333", "Q476028", "Q6881511", "Q245065",
            "Q163740", "Q4438121", "Q847017", "Q875538"},
}
ANTI_CLASSES = {"Q4167410", "Q101352", "Q202444", "Q3409032", "Q13406463", "Q11424", "Q482994", "Q5398426", "Q7889",
                "Q16521", "Q571", "Q134556", "Q7366"}  # strona ujednoznaczniająca, nazwisko, imię, lista, film, album, serial, gra, takson…
TYPE_HINTS = {
    "PER": ["osoba", "piłkarz", "pisarz", "pisarka", "aktor", "aktorka", "polityk", "naukowiec", "tenisist", "sportowiec",
            "człowiek", "human", "footballer", "writer", "politician", "actor", "scientist", "tennis", "born"],
    "ORG": ["przedsiębiorstwo", "firma", "spółka", "organizacja", "uniwersytet", "uczelnia", "instytucja", "klub", "koncern",
            "marka", "bank", "company", "organization", "organisation", "university", "club", "brand", "manufacturer", "enterprise", "institution"],
    "LOC": ["miasto", "wieś", "państwo", "rzeka", "region", "miejscowość", "gmina", "jezioro", "wyspa", "województwo", "kontynent",
            "city", "town", "village", "country", "river", "lake", "island", "region", "municipality", "capital", "continent"],
}
DOMAINS = {
    "motor": ["samochod", "samochód", "motoryz", "auto", "pojazd", "silnik", "car ", "automobile", "vehicle", "elektryczn"],
    "animal": ["zwierz", "ssak", "gatun", "kotowat", "drapież", "dżungl", "kapibar", "animal", "species", "mammal", "taxon", "polowa", "polując"],
    "sport": ["klub", "mecz", "piłk", "trener", "stadion", "ekstraklas", "football", "club", "zawodnik", "derby", "bramk", "pokona", "kibic", "sport"],
    "watch": ["zegar", "zegark", "watch", "timepiece", "kolekcjoner"],
    "geo": ["rzek", "miast", "miejscow", "wojew", "gmin", "river", "city", "town", "village", "country", "powiat", "jezior", "przepływa"],
    "business": ["spółk", "firm", "przedsiębiorstw", "giełd", "akcj", "company", "enterprise", "inwest", "przychod", "koncern", "zatrudni", "biuro"],
    "science": ["uniwersytet", "naukow", "badani", "uczelni", "politechni", "university", "research", "instytut"],
    "culture": ["pisark", "pisarz", "książk", "film", "aktor", "muzy", "festiwal", "teatr", "novel", "writer", "literat", "nobl"],
    "politics": ["minister", "rząd", "wybor", "premier", "sejm", "polityk", "parlament", "government", "politician", "kanclerz"],
    "alphabet": ["alfabet", "liter", "greck", "letter", "alphabet", "ohm"],
}
STOP = set("oraz który która które jego jest była było będzie zostało przez przed jako dla przy oraz tego tych także jeszcze około nowe nowy nowa".split())


def _fold(s: str) -> str:
    s = s.casefold().replace("ł", "l")
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[\wąćęłńóśźż]+", text.casefold()) if len(t) >= 4 and t not in STOP]


def _domains(text: str) -> set[str]:
    low = " " + text.casefold() + " "
    return {d for d, stems in DOMAINS.items() if any(st in low for st in stems)}


@dataclass
class Candidate:
    qid: str
    label: str
    description: str = ""
    aliases: list[str] = field(default_factory=list)
    instance_of: list[str] = field(default_factory=list)
    sitelinks: int = 0
    rank: int = 0
    string_score: float = 0.0
    type_match: str = "unknown"   # match | mismatch | unknown
    score: float = 0.0
    parts: dict = field(default_factory=dict)

    def brief(self):
        d = asdict(self)
        d.pop("aliases"); d["score"] = round(self.score, 3)
        return d


@dataclass
class LinkResult:
    qid: str | None
    status: str                       # LINKED | NIL | ERROR
    candidates: list[dict]
    score: float | None = None
    reason: str | None = None


def _claims_p31(ent: dict) -> list[str]:
    out = []
    for c in ent.get("claims", {}).get("P31", []):
        try: out.append(c["mainsnak"]["datavalue"]["value"]["id"])
        except (KeyError, TypeError): continue
    return out


def _pick(ent: dict, kind: str) -> str:
    for lang in ("pl", "en"):
        v = ent.get(kind, {}).get(lang)
        if v: return v.get("value", "")
    return ""


def _aliases(ent: dict) -> list[str]:
    out = []
    for lang in ("pl", "en"):
        out += [a["value"] for a in ent.get("aliases", {}).get(lang, [])]
        if ent.get("labels", {}).get(lang): out.append(ent["labels"][lang]["value"])
    return out


def type_match(cand: Candidate, entity_type: str) -> str:
    """Zgodność typu kandydata z typem z NER. Typ spoza PER/ORG/LOC (np. "ANY") wyłącza ograniczenie typu."""
    if entity_type not in TYPE_CLASSES: return "unknown"
    own = TYPE_CLASSES.get(entity_type, set())
    others = set().union(*(v for k, v in TYPE_CLASSES.items() if k != entity_type)) if entity_type in TYPE_CLASSES else set()
    p31 = set(cand.instance_of)
    if p31 & own: return "match"
    if p31 & (ANTI_CLASSES | others): return "mismatch"
    desc = cand.description.casefold()
    if any(h in desc for h in TYPE_HINTS.get(entity_type, [])): return "match"
    other_hints = [h for k, v in TYPE_HINTS.items() if k != entity_type for h in v]
    if desc and any(h in desc for h in other_hints) and not any(h in desc for h in TYPE_HINTS.get(entity_type, [])): return "mismatch"
    return "unknown"


def _string_score(mention_variants: list[str], cand: Candidate) -> float:
    names = [cand.label] + cand.aliases
    best = 0.0
    for v in mention_variants:
        fv = _fold(v)
        for n in names:
            fn = _fold(n)
            if n == v: best = max(best, 1.0)
            elif fn == fv: best = max(best, 0.95)
            elif fn.startswith(fv) and len(fv) >= 4: best = max(best, 0.6)
            elif fv in fn: best = max(best, 0.4)
    return best


class EntityLinker:
    def __init__(self, client: WikidataClient | None = None, strategy: str = "context", nil_threshold: float = 0.75,
                 limit: int = 10):
        if strategy not in ("first", "first_lemma", "context"):
            raise ValueError("strategy musi być 'first', 'first_lemma' albo 'context'")
        self.client, self.strategy, self.nil_threshold, self.limit = client or WikidataClient(), strategy, nil_threshold, limit

    # --- generowanie kandydatów
    def variants(self, mention: str, lemma: str | None) -> list[str]:
        vs = [mention.strip()]
        if lemma and lemma.strip() and lemma.strip() not in vs: vs.append(lemma.strip())
        return vs

    def generate_candidates(self, mention: str, lemma: str | None = None) -> list[Candidate]:
        seen: dict[str, Candidate] = {}
        order = 0
        for variant in self.variants(mention, lemma):
            for lang in ("pl", "en"):
                results = self.client.search(variant, lang, self.limit)
                for item in results:
                    if item["id"] not in seen:
                        seen[item["id"]] = Candidate(item["id"], item.get("label") or item.get("display", {}).get("label", {}).get("value", ""),
                                                     item.get("description", ""), rank=order)
                    order += 1
                if len(results) >= 3: break  # wystarczy jeden język, jeśli są dobre wyniki
        cands = sorted(seen.values(), key=lambda c: c.rank)[:self.limit * 2]
        if cands:
            ents = self.client.get_entities([c.qid for c in cands])
            for c in cands:
                e = ents.get(c.qid)
                if not e: continue  # brak danych – zostają pola z wyszukiwania
                c.label = _pick(e, "labels") or c.label
                c.description = _pick(e, "descriptions") or c.description
                c.aliases = _aliases(e); c.instance_of = _claims_p31(e); c.sitelinks = len(e.get("sitelinks", {}))
        return cands

    # --- rozróżnianie
    def _score(self, cands: list[Candidate], mention: str, lemma: str | None, label: str, context: str):
        variants = self.variants(mention, lemma)
        ctx_domains = _domains(context)
        mention_tokens = {t for v in variants for t in _tokens(v)}
        ctx_tokens = [t for t in _tokens(context) if t not in mention_tokens]
        max_sl = max((c.sitelinks for c in cands), default=0) or 1
        for c in cands:
            c.string_score = _string_score(variants, c)
            c.type_match = type_match(c, label)
            cand_text = " ".join([c.label, c.description, *c.aliases])
            cand_domains = _domains(cand_text)
            hits = sum(any(ct[:5] == w[:5] for w in _tokens(cand_text)) for ct in ctx_tokens)
            domain = (0.3 if ctx_domains & cand_domains else (-0.1 if ctx_domains and cand_domains else 0.0))
            parts = {"string": 0.5 * c.string_score,
                     "type": {"match": 0.35, "mismatch": -0.5, "unknown": 0.0}[c.type_match],
                     "popularity": 0.2 * math.log1p(c.sitelinks) / math.log1p(max_sl),
                     "rank": 0.1 / (1 + c.rank), "domain": domain, "overlap": min(0.3, 0.1 * hits)}
            c.parts = {k: round(v, 3) for k, v in parts.items()}; c.score = sum(parts.values())

    def link(self, mention: str, label: str, context: str = "", lemma: str | None = None) -> LinkResult:
        try:
            if self.strategy in ("first", "first_lemma"):
                query = (lemma or mention) if self.strategy == "first_lemma" else mention
                first = self.client.search(query, "pl", self.limit)
                if not first: return LinkResult(None, "NIL", [], reason="brak wyników wyszukiwania")
                cands = [Candidate(i["id"], i.get("label", ""), i.get("description", ""), rank=r) for r, i in enumerate(first)]
                return LinkResult(first[0]["id"], "LINKED", [c.brief() for c in cands], reason="pierwszy wynik wyszukiwania")
            cands = self.generate_candidates(mention, lemma)
            if not cands: return LinkResult(None, "NIL", [], reason="brak kandydatów")
            self._score(cands, mention, lemma, label, context)
        except WikidataError as exc:
            return LinkResult(None, "ERROR", [], reason=str(exc))
        cands.sort(key=lambda c: c.score, reverse=True)
        best = cands[0]
        brief = [c.brief() for c in cands[:10]]
        if best.type_match == "mismatch": return LinkResult(None, "NIL", brief, best.score, "typ kandydata niezgodny z typem wzmianki")
        if best.string_score < 0.9: return LinkResult(None, "NIL", brief, best.score, "brak dokładnego dopasowania nazwy/aliasu")
        if best.score < self.nil_threshold: return LinkResult(None, "NIL", brief, best.score, "zbyt niska pewność")
        return LinkResult(best.qid, "LINKED", brief, best.score)
