"""Ekstraktory NER. Pozycje start/end są indeksami znakowymi [start, end).

Dostępne metody (`get_ner_many(texts, method)`):
  rule         – własny ekstraktor regułowy (re + słowniki + wzorce kontekstowe)
  spacy        – spaCy pl_core_news_*  (etykiety NKJP -> PER/ORG/LOC/DATE)
  stanza       – Stanza (model polski, etykiety NKJP)
  transformers – model token-classification z Hugging Face (domyślnie wielojęzyczny WikiNEuRal)
  spacy+rules  – hybryda: PER/ORG/LOC z modelu spaCy, DATE/MONEY/PERCENT z reguł
  stanza+rules – j.w. dla Stanza
"""
from __future__ import annotations
import re
from dataclasses import dataclass, asdict
from .normalize import MONTH_ALT, CURRENCY_ALT, MAGNITUDE_ALT, NUMBER_RE, WEEKDAY_RE

CORE_LABELS = ("PER", "ORG", "LOC")
VALUE_LABELS = ("DATE", "MONEY", "PERCENT")


@dataclass
class Entity:
    text: str
    label: str
    start: int
    end: int
    lemma: str | None = None
    qid: str | None = None
    link_status: str = "NOT_LINKED"

    def to_dict(self):
        return asdict(self)


# ------------------------------------------------------------------ słowniki
def _f(canonical: str, *forms: str):
    return (canonical, [canonical, *forms])

# Słownik jest ogólny (największe miasta, państwa, znane instytucje i firmy) i nie powstał z tekstów
# testowych. Odmiana jest wypisana jawnie – ekstraktor regułowy nie ma lematyzatora.
GAZETTEER = {
    "LOC": [
        _f("Polska", "Polski", "Polsce", "Polskę", "Polską"), _f("Niemcy", "Niemiec", "Niemcom", "Niemczech", "Niemcami"),
        _f("Czechy", "Czech", "Czechom", "Czechach", "Czechami"), _f("Słowacja", "Słowacji", "Słowację"),
        _f("Ukraina", "Ukrainy", "Ukrainie", "Ukrainę", "Ukrainą"), _f("Litwa", "Litwy", "Litwie", "Litwę"),
        _f("Francja", "Francji", "Francję", "Francją"), _f("Hiszpania", "Hiszpanii", "Hiszpanię", "Hiszpanią"),
        _f("Grecja", "Grecji", "Grecję", "Grecją"), _f("Włochy", "Włoch", "Włoszech", "Włochami"),
        _f("Wielka Brytania", "Wielkiej Brytanii", "Wielką Brytanię", "Wielką Brytanią"),
        _f("Szwajcaria", "Szwajcarii", "Szwajcarię", "Szwajcarią"), _f("Chiny", "Chin", "Chinach", "Chinami"),
        _f("Europa", "Europy", "Europie", "Europę", "Europą"), _f("Bałtyk", "Bałtyku", "Bałtykiem"),
        _f("Warszawa", "Warszawy", "Warszawie", "Warszawę", "Warszawą"), _f("Kraków", "Krakowa", "Krakowie", "Krakowowi", "Krakowem"),
        _f("Łódź", "Łodzi", "Łodzią"), _f("Wrocław", "Wrocławia", "Wrocławiu", "Wrocławiem", "Wrocławowi"),
        _f("Poznań", "Poznania", "Poznaniu", "Poznaniem"), _f("Gdańsk", "Gdańska", "Gdańsku", "Gdańskiem"),
        _f("Szczecin", "Szczecina", "Szczecinie", "Szczecinem"), _f("Bydgoszcz", "Bydgoszczy", "Bydgoszczą"),
        _f("Lublin", "Lublina", "Lublinie", "Lublinem"), _f("Białystok", "Białegostoku", "Białymstoku", "Białymstokiem"),
        _f("Katowice", "Katowic", "Katowicach", "Katowicami"), _f("Gdynia", "Gdyni", "Gdynię", "Gdynią"),
        _f("Częstochowa", "Częstochowy", "Częstochowie", "Częstochowę"), _f("Radom", "Radomia", "Radomiu"),
        _f("Rzeszów", "Rzeszowa", "Rzeszowie", "Rzeszowem"), _f("Toruń", "Torunia", "Toruniu", "Toruniem"),
        _f("Kielce", "Kielc", "Kielcach", "Kielcami"), _f("Gliwice", "Gliwic", "Gliwicach", "Gliwicami"),
        _f("Olsztyn", "Olsztyna", "Olsztynie"), _f("Opole", "Opola", "Opolu", "Opolem"),
        _f("Sopot", "Sopotu", "Sopocie"), _f("Zakopane", "Zakopanego", "Zakopanem"),
        _f("Berlin", "Berlina", "Berlinie"), _f("Londyn", "Londynu", "Londynie"), _f("Paryż", "Paryża", "Paryżu"),
        _f("Praga", "Pragi", "Pradze", "Pragę"), _f("Bruksela", "Brukseli", "Brukselę"), _f("Wiedeń", "Wiednia", "Wiedniu"),
        _f("Rzym", "Rzymu", "Rzymie"), _f("Oslo"),
    ],
    "ORG": [
        _f("Orlen", "Orlenu", "Orlenowi", "Orlenem", "Orlenie"), _f("Comarch", "Comarchu", "Comarchem"),
        _f("Allegro"), _f("Tauron", "Tauronu", "Tauronem"), _f("KGHM"), _f("LPP"), _f("InPost", "InPostu"),
        _f("CD Projekt", "CD Projektu", "CD Projektem"), _f("PKO Bank Polski", "PKO Banku Polskiego"),
        _f("Narodowy Bank Polski", "Narodowego Banku Polskiego"), _f("Główny Urząd Statystyczny", "Głównego Urzędu Statystycznego"),
        _f("Ministerstwo Finansów", "Ministerstwa Finansów"), _f("Unia Europejska", "Unii Europejskiej", "Unię Europejską"),
        _f("Sejm", "Sejmu", "Sejmem"), _f("Senat", "Senatu"), _f("Enea"), _f("Biedronka", "Biedronki"),
        _f("Grupa Azoty", "Grupy Azoty", "Grupie Azoty"), _f("Grupa Żywiec", "Grupy Żywiec"),
        _f("Pekao"), _f("Rzeczpospolita", "Rzeczpospolitej"), _f("Polskie Linie Lotnicze LOT", "Polskich Linii Lotniczych LOT"),
    ],
}

# Najczęstsze polskie imiona (lista frekwencyjna, nie dopasowana do korpusu). Wzorce rdzeniowe łapią formy odmienione.
FIRST_NAME_STEMS = (
    "Ann", "Mar(?:ia|ii|ię|ią)", "Katarzyn", "Małgorzat", "Agnieszk", "Barbar", "Ew", "Krystyn", "Elżbiet", "Magdalen",
    "Joann", "Zofi", "Jan(?:usz)?", "Andrzej", "Piotr", "Krzysztof", "Stanisław", "Tomasz", "Pawe", "Pawł", "Józef",
    "Marcin", "Mar(?:ek|k|ku|kiem)", "Micha", "Grzegorz", "Jerzy", "Tadeusz", "Adam", "Łukasz", "Zbigniew", "Ryszard",
    "Dariusz", "Henryk", "Mariusz", "Kazimierz", "Wojciech", "Robert", "Mateusz", "Rafa", "Jacek", "Maciej", "Kamil",
    "Jakub", "Karolin", "Natali", "Aleksandr", "Monik", "Dorot", "Iwon", "Teres", "Hann", "Olg",
)
TITLE_CUES = ("prezes\\w*", "wiceprezes\\w*", "dyrektor\\w*", "minister\\w*", "premier\\w*", "wicepremier\\w*",
              "burmistrz\\w*", "wójt\\w*", "wojewod\\w*", "prof\\.", "dr", "doktor\\w*", "pisarz\\w*", "pisark\\w*",
              "kanclerz\\w*", "rektor\\w*", "szef\\w*", "kierownik\\w*", "kierowniczk\\w*", "trener\\w*", "pan", "pani")
ORG_CUES = ("firma", "firmy", "firmie", "firmę", "firmą", "spółka", "spółki", "spółce", "spółkę", "spółką", "koncern", "koncernu",
            "koncernem", "grupa", "grupy", "grupie", "grupę", "sieć", "sieci", "klub", "klubu", "klubem", "klubie",
            "producent", "producenta", "dostawca", "dostawcy", "hurtownia", "hurtowni", "fundacja", "orkiestra", "marka",
            "marki", "marce", "markę", "stowarzyszenie", "bank", "banku", "zespół", "zespołu")
# Generyczne człony nazw instytucji – muszą być uzupełnione co najmniej jednym wyrazem wielką literą.
ORG_HEADS = (r"Uniwersytet\w*", r"Politechnik\w+", r"Ministerstw\w+", r"Instytut\w*", r"Narodow\w+\s+Instytut\w*",
             r"Muzeum|Muzeów|Muzeu\w*", r"Urz[ąę]d\w*", r"Akademi\w+", r"Narodow\w+\s+Bank\w*", r"Bank\w*",
             r"Fundacj\w+", r"Stowarzyszeni\w+", r"Biur[oa]\w*", r"Fabryk\w+", r"Zakład\w*", r"Rad[aąyęz]\w*",
             r"Szkoł\w+\s+Główn\w+", r"Polski\w*\s+Związk\w+")

W = r"\wąćęłńóśźż"
CAP = rf"[A-ZĄĆĘŁŃÓŚŹŻ][{W}]*(?:-[{W}]+)*"
CAP_SEQ = rf"{CAP}(?:\s+(?:i\s+)?{CAP}){{0,4}}"
PREPS = ("w", "we", "na", "do", "z", "ze", "nad", "pod", "koło", "przez", "między", "ku", "obok", "pomiędzy")


def _alt(items): return "|".join(sorted(items, key=len, reverse=True))


_FORM2ENTRY = {form: (label, canon) for label, entries in GAZETTEER.items() for canon, forms in entries for form in forms}
_GAZ_RE = re.compile(rf"(?<![{W}-])(" + _alt(re.escape(x) for x in _FORM2ENTRY) + rf")(?![{W}])")
_FIRST_RE = r"(?:" + "|".join(FIRST_NAME_STEMS) + rf")[{W}]{{0,3}}"
_PER_RE = re.compile(rf"(?<![{W}-])({_FIRST_RE}\s+{CAP})(?![{W}])")
_TITLE_PER_RE = re.compile(rf"(?<![{W}-])(?i:prof\.|dr)\s+({CAP}\s+{CAP})(?![{W}])")
_ORG_CUE_RE = re.compile(rf"(?<![{W}-])(?i:{'|'.join(ORG_CUES)})\s+({CAP_SEQ})")
_ORG_HEAD_RE = re.compile(rf"(?<![{W}-])((?:{'|'.join(ORG_HEADS)})(?:\s+(?:i\s+)?{CAP}){{1,5}})")
_ORG_LEGAL_RE = re.compile(rf"({CAP_SEQ})\s+(?:S\.A\.|sp\. z o\.o\.|Sp\. z o\.o\.)")
_LOC_PREP_RE = re.compile(rf"(?<![{W}-])(?i:{'|'.join(PREPS)})\s+({CAP})(?![{W}])")
_LOC_CUE_RE = re.compile(rf"(?<![{W}-])(?:gmin\w+|miast\w+|miejscowo\w+|wsi|wyspa|wyspy|rzek\w+|jezior\w+|dzielnicy)\s+({CAP})(?![{W}])")

_DATE_RES = [
    re.compile(rf"(?<![\w-])(?:{WEEKDAY_RE}\s+)?\d{{1,2}}\s+(?:{MONTH_ALT})\s+\d{{4}}(?:\s+(?:roku|rok|r\.))?", re.I),
    re.compile(rf"(?<![\w-])(?:{MONTH_ALT})\s+\d{{4}}(?:\s+(?:roku|rok|r\.))?", re.I),
    re.compile(r"(?<![\w-])(?:pierwszym|drugim|trzecim|czwartym|I|II|III|IV)\s+(?:kwartale|kwartał|półroczu)\s+\d{4}(?:\s+(?:roku|rok|r\.))?", re.I),
    re.compile(r"(?<![\w-])(?:19|20)\d{2}\s+(?:roku|rok|r\.)", re.I),
    re.compile(r"(?<![\d-])\d{4}-\d{2}-\d{2}(?![\d-])"),
    re.compile(r"(?<![\d.])\d{1,2}[./]\d{1,2}[./]\d{4}(?![\d])"),
]
_END = rf"(?![{W}])"
_MONEY_RE = re.compile(rf"(?<![\w.,])(?:(?:{NUMBER_RE})\s*(?:{MAGNITUDE_ALT})?|(?:milion|miliard)(?:a|y|ów)?)\s*(?:{CURRENCY_ALT}){_END}", re.I)
_MONEY_WORDS_RE = re.compile(rf"(?<![\w.,])(?:jeden|jedna|dwa|dwie|trzy|cztery|pięć|sześć|siedem|osiem|dziewięć|dziesięć)\s+(?:milion|miliard|tysiąc|tysiące|tysięcy)\w*\s+(?:{CURRENCY_ALT}){_END}", re.I)
_PERCENT_RE = re.compile(rf"(?<![\w.,])(?:{NUMBER_RE})\s*(?:%|procent(?:y|ów)?{_END}|proc\.|punkt\w*\s+procentow\w+|pkt\s+proc\.)", re.I)

_PRIORITY = {"gaz": 5, "gazloc": 2, "value": 5, "head": 4, "cue": 3, "legal": 3, "per": 3, "locprep": 1}


def rule_ner(text: str) -> list[Entity]:
    """Ekstraktor regułowy. Kandydaty z różnych źródeł rozstrzygane są wg priorytetu, a potem długości."""
    cands: list[tuple[int, int, str, str, str | None]] = []  # start, end, label, source, lemma
    for m in _GAZ_RE.finditer(text):
        label, canon = _FORM2ENTRY[m.group(1)]
        cands.append((m.start(1), m.end(1), label, "gaz" if label == "ORG" else "gazloc", canon))
    for pat in _DATE_RES:
        for m in pat.finditer(text): cands.append((m.start(), m.end(), "DATE", "value", None))
    for pat in (_MONEY_RE, _MONEY_WORDS_RE):
        for m in pat.finditer(text): cands.append((m.start(), m.end(), "MONEY", "value", None))
    for m in _PERCENT_RE.finditer(text): cands.append((m.start(), m.end(), "PERCENT", "value", None))
    for pat, label, src in ((_PER_RE, "PER", "per"), (_TITLE_PER_RE, "PER", "per"), (_ORG_HEAD_RE, "ORG", "head"),
                            (_ORG_CUE_RE, "ORG", "cue"), (_ORG_LEGAL_RE, "ORG", "legal"), (_LOC_CUE_RE, "LOC", "locprep")):
        for m in pat.finditer(text): cands.append((m.start(1), m.end(1), label, src, None))
    for m in _LOC_PREP_RE.finditer(text):
        tok = m.group(1)
        if len(tok) > 1 and tok.isupper(): continue  # akronimy (np. „w PKB”) nie są nazwami miejsc
        cands.append((m.start(1), m.end(1), "LOC", "locprep", None))

    cands.sort(key=lambda c: (-_PRIORITY[c[3]], -(c[1] - c[0]), c[0]))
    taken: list[tuple[int, int]] = []
    out: list[Entity] = []
    for s, e, label, src, lemma in cands:
        if any(s < te and ts < e for ts, te in taken): continue
        taken.append((s, e))
        out.append(Entity(text[s:e], label, s, e, lemma=lemma))
    return sorted(out, key=lambda x: (x.start, x.end))


# ------------------------------------------------------------------ modele ML
_LABELS = {"persname": "PER", "orgname": "ORG", "placename": "LOC", "geogname": "LOC", "date": "DATE",  # NKJP
           "person": "PER", "per": "PER", "org": "ORG", "gpe": "LOC", "loc": "LOC",                     # inne zestawy
           "money": "MONEY", "percent": "PERCENT"}
_MODELS: dict = {}


def map_label(raw: str) -> str | None:
    """Ujednolicenie etykiet modeli. MISC, time i inne nieobsługiwane -> None."""
    return _LABELS.get(raw.casefold())


def _restore_case(surface: str, lemma: str) -> str:
    if surface[:1].isupper() and lemma[:1].islower(): return lemma[:1].upper() + lemma[1:]
    return lemma


def lemma_from_tokens(pairs: list[tuple[str, str]]) -> str:
    return " ".join(_restore_case(s, l or s) for s, l in pairs)


def _load_spacy(model: str = "pl_core_news_sm"):
    if ("spacy", model) not in _MODELS:
        try:
            import spacy
            _MODELS[("spacy", model)] = spacy.load(model)
        except (ImportError, OSError) as exc:
            raise RuntimeError(f"Nie można załadować modelu spaCy '{model}'. Zainstaluj: "
                               f"python -m spacy download {model}") from exc
    return _MODELS[("spacy", model)]


def spacy_ner_many(texts: list[str], model: str = "pl_core_news_sm") -> list[list[Entity]]:
    nlp = _load_spacy(model)
    out = []
    for doc in nlp.pipe(texts, batch_size=32):
        ents = []
        for ent in doc.ents:
            label = map_label(ent.label_)
            if label is None: continue
            ents.append(Entity(ent.text, label, ent.start_char, ent.end_char,
                               lemma=lemma_from_tokens([(t.text, t.lemma_) for t in ent])))
        out.append(ents)
    return out


def _load_stanza():
    if "stanza" not in _MODELS:
        try:
            import stanza
        except ImportError as exc:
            raise RuntimeError("Zainstaluj Stanza: pip install stanza") from exc
        try:
            _MODELS["stanza"] = stanza.Pipeline("pl", processors="tokenize,pos,lemma,ner", use_gpu=False, verbose=False)
        except Exception as exc:  # brak zasobów modelu
            raise RuntimeError("Brak modelu Stanza dla języka polskiego. Uruchom: "
                               "python -c \"import stanza; stanza.download('pl')\"") from exc
    return _MODELS["stanza"]


def stanza_ner_many(texts: list[str]) -> list[list[Entity]]:
    nlp = _load_stanza()
    out = []
    for text in texts:
        ents = []
        for ent in nlp(text).ents:
            label = map_label(ent.type)
            if label is None: continue
            words = [w for t in ent.tokens for w in t.words]
            ents.append(Entity(ent.text, label, ent.start_char, ent.end_char,
                               lemma=lemma_from_tokens([(w.text, w.lemma) for w in words]) if words else None))
        out.append(ents)
    return out


def transformers_ner_many(texts: list[str], model: str = "Babelscape/wikineural-multilingual-ner") -> list[list[Entity]]:
    """Opcjonalny ekstraktor Hugging Face (PER/ORG/LOC/MISC). Wymaga: pip install transformers torch."""
    if ("hf", model) not in _MODELS:
        try:
            from transformers import pipeline
            _MODELS[("hf", model)] = pipeline("token-classification", model=model, aggregation_strategy="simple")
        except Exception as exc:
            raise RuntimeError(f"Nie można załadować modelu Transformers '{model}': {exc}") from exc
    pipe = _MODELS[("hf", model)]
    out = []
    for text in texts:
        ents = []
        for r in pipe(text):
            label = map_label(r["entity_group"])
            if label is None: continue
            s, e = int(r["start"]), int(r["end"])
            ents.append(Entity(text[s:e], label, s, e))
        out.append(ents)
    return out


# ------------------------------------------------------------------ interfejs
def _hybrid(ml_many):
    """PER/ORG/LOC z modelu ML; DATE/MONEY/PERCENT z reguł (modele PL nie rozpoznają kwot i procentów)."""
    def run(texts: list[str]) -> list[list[Entity]]:
        res = []
        for text, ents in zip(texts, ml_many(texts)):
            core = [e for e in ents if e.label in CORE_LABELS]
            values = [e for e in rule_ner(text) if e.label in VALUE_LABELS
                      and not any(e.start < c.end and c.start < e.end for c in core)]
            res.append(sorted(core + values, key=lambda x: (x.start, x.end)))
        return res
    return run


EXTRACTORS = {
    "rule": lambda texts: [rule_ner(t) for t in texts],
    "spacy": spacy_ner_many,
    "stanza": stanza_ner_many,
    "transformers": transformers_ner_many,
    "spacy+rules": _hybrid(spacy_ner_many),
    "stanza+rules": _hybrid(stanza_ner_many),
}


def get_ner_many(texts: list[str], method: str = "rule") -> list[list[Entity]]:
    if method not in EXTRACTORS:
        raise ValueError(f"Nieznana metoda NER: {method}. Dostępne: {', '.join(EXTRACTORS)}")
    return EXTRACTORS[method](texts)


def get_ner(text: str, method: str = "rule") -> list[Entity]:
    return get_ner_many([text], method)[0]


def preload(method: str) -> None:
    """Ładuje model, żeby czas ładowania nie wchodził do czasu przetwarzania dokumentów."""
    if method.startswith("spacy"): _load_spacy()
    elif method.startswith("stanza"): _load_stanza()
    elif method == "transformers": transformers_ner_many(["test"])
