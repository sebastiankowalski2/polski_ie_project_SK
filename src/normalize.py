"""Normalizacja dat, kwot i procentów. Zwraca None, gdy normalizacja nie jest jednoznaczna."""
from __future__ import annotations
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation

# Formy dopełniacza (dzień + miesiąc: „15 maja”) i miejscownika („w maju”) -> numer miesiąca.
_MONTH_FORMS = {
    "01": ["stycznia", "styczniu", "styczeń", "styczen"], "02": ["lutego", "lutym", "luty"],
    "03": ["marca", "marcu", "marzec"], "04": ["kwietnia", "kwietniu", "kwiecień"],
    "05": ["maja", "maju", "maj"], "06": ["czerwca", "czerwcu", "czerwiec"],
    "07": ["lipca", "lipcu", "lipiec"], "08": ["sierpnia", "sierpniu", "sierpień"],
    "09": ["września", "wrześniu", "wrzesień"], "10": ["października", "październiku", "październik"],
    "11": ["listopada", "listopadzie", "listopad"], "12": ["grudnia", "grudniu", "grudzień"],
}
MONTHS = {form: num for num, forms in _MONTH_FORMS.items() for form in forms}
MONTH_ALT = "|".join(sorted(MONTHS, key=len, reverse=True))
WEEKDAY_RE = r"(?:poniedziałek|wtorek|środa|środę|czwartek|piątek|sobota|sobotę|niedziela|niedzielę)"

CURRENCY_ALT = r"zł|złotych|złote|złotego|złotym|PLN|euro|EUR|€|dolarów|dolara|USD|\$|funtów|funta|GBP|franków|CHF"
CURRENCY_MAP = {"zł": "PLN", "złotych": "PLN", "złote": "PLN", "złotego": "PLN", "złotym": "PLN", "pln": "PLN",
                "euro": "EUR", "eur": "EUR", "€": "EUR", "dolarów": "USD", "dolara": "USD", "usd": "USD", "$": "USD",
                "funtów": "GBP", "funta": "GBP", "gbp": "GBP", "franków": "CHF", "chf": "CHF"}
_MAGNITUDES = [("mld", 10**9), ("miliard", 10**9), ("mln", 10**6), ("milion", 10**6),
               ("tys", 10**3), ("tysiąc", 10**3), ("tysięc", 10**3), ("tysiące", 10**3)]
MAGNITUDE_ALT = r"mld\.?|miliard(?:a|y|ów)?|mln\.?|milion(?:a|y|ów)?|tys\.?|tysiąc(?:e|y)?|tysięcy"
NUMBER_RE = r"\d{1,3}(?:[ \u00a0]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?"
_NUMBER_WORDS = {"jeden": 1, "jedna": 1, "dwa": 2, "dwie": 2, "trzy": 3, "cztery": 4, "pięć": 5, "sześć": 6,
                 "siedem": 7, "osiem": 8, "dziewięć": 9, "dziesięć": 10, "kilkanaście": None, "sto": 100}


def normalize_date(value: str) -> str | None:
    """'15 maja 2026 roku' -> '2026-05-15'; 'maju 2026 roku' -> '2026-05'; '2025 roku' -> '2025'."""
    s = re.sub(r"\s+", " ", value.strip().lower())
    s = re.sub(rf"^{WEEKDAY_RE}\s+", "", s)
    s = re.sub(r"\s+(?:roku|rok|r\.?)$", "", s).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        try: datetime.strptime(s, "%Y-%m-%d"); return s
        except ValueError: return None
    for fmt in ("%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y"):
        try: return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError: pass
    m = re.fullmatch(rf"(\d{{1,2}})\s+({MONTH_ALT})\s+(\d{{4}})", s)
    if m:
        try:
            return datetime(int(m.group(3)), int(MONTHS[m.group(2)]), int(m.group(1))).strftime("%Y-%m-%d")
        except ValueError:
            return None
    m = re.fullmatch(rf"({MONTH_ALT})\s+(\d{{4}})", s)
    if m: return f"{m.group(2)}-{MONTHS[m.group(1)]}"
    if re.fullmatch(r"(?:19|20)\d{2}", s): return s
    return None  # np. kwartały, daty względne, daty bez roku


def _to_number(raw: str) -> Decimal | None:
    s = raw.replace("\u00a0", "").replace(" ", "").replace(",", ".")
    try: return Decimal(s)
    except InvalidOperation: return None


def _as_number(d: Decimal) -> int | float:
    return int(d) if d == d.to_integral_value() else float(d)


def normalize_money(value: str) -> tuple[int | float | None, str | None]:
    """'2 miliony złotych' -> (2000000, 'PLN'); '18,5 mln zł' -> (18500000, 'PLN'). Brak jednoznaczności -> None."""
    s = value.strip()
    cur_m = re.search(rf"({CURRENCY_ALT})\s*$", s, re.I) or re.match(rf"^({CURRENCY_ALT})", s, re.I)
    currency = CURRENCY_MAP.get(cur_m.group(1).lower()) if cur_m else None
    body = s[:cur_m.start()] if cur_m and cur_m.end() == len(s) else s
    num_m = re.search(NUMBER_RE, body)
    number: Decimal | None = None
    rest = body
    if num_m:
        number = _to_number(num_m.group(0)); rest = body[num_m.end():]
    else:
        for w, v in _NUMBER_WORDS.items():
            wm = re.search(rf"\b{w}\b", body, re.I)
            if wm and v: number = Decimal(v); rest = body[wm.end():]; break
    mag = Decimal(1)
    low = rest.strip().lower()
    for stem, factor in _MAGNITUDES:
        if low.startswith(stem): mag = Decimal(factor); break
    if number is None:
        if mag != 1 and re.match(r"^(milion|miliard|tysi)", low): number = Decimal(1)  # „milion złotych”
        else: return None, currency
    return _as_number(number * mag), currency


def normalize_percent(value: str) -> float | None:
    m = re.search(NUMBER_RE, value)
    if not m: return None
    n = _to_number(m.group(0))
    return float(n) if n is not None else None


# --- zgodność wsteczna z pierwszą wersją repozytorium ---
def normalize_amount(value: str):
    return normalize_money(value)[0]
