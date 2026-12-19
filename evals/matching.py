import re
from collections import Counter
from difflib import SequenceMatcher
from datetime import date, datetime

from dateutil import parser as date_parser


SCALAR_FIELDS = (
    "vendor_name",
    "vendor_address",
    "invoice_number",
    "invoice_date",
    "due_date",
    "customer_name",
    "subtotal",
    "tax_amount",
    "total_amount",
    "currency",
)

FIELD_KIND = {
    "vendor_name": "text",
    "vendor_address": "text",
    "invoice_number": "id",
    "invoice_date": "date",
    "due_date": "date",
    "customer_name": "text",
    "subtotal": "money",
    "tax_amount": "money",
    "total_amount": "money",
    "currency": "currency",
}

MONEY_TOLERANCE = 0.01
FUZZY_THRESHOLD = 0.9
DESCRIPTION_THRESHOLD = 0.6
LINE_ITEM_COLUMNS = ("quantity", "unit_price", "amount")

CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR", "¥": "JPY"}


def normalize_text(s) -> str:
    # Lowercase, turn punctuation into spaces, collapse whitespace
    return " ".join(re.sub(r"[^0-9a-z]+", " ", str(s).lower()).split())


def token_f1(a: str, b: str) -> float:
    a_tokens = normalize_text(a).split()
    b_tokens = normalize_text(b).split()
    if not a_tokens or not b_tokens:
        return float(a_tokens == b_tokens)
    overlap = sum((Counter(a_tokens) & Counter(b_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(a_tokens)
    recall = overlap / len(b_tokens)
    return 2 * precision * recall / (precision + recall)


YEAR_FIRST = re.compile(r"^\s*\d{4}\s*\D?\s*\d{1,2}\s*\D?\s*\d{1,2}")
# Weekday names let dateutil invent a day for partial dates ("October 2015 Monday"), so drop them
WEEKDAY = re.compile(r"\b(mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)(day|sday|nesday|rsday|urday)?\b\.?,?", re.I)
# Two different fill-in defaults: a partial date like "May 2014" parses differently under each
_DEFAULTS = (datetime(2000, 1, 1), datetime(2001, 2, 2))


def parse_date_candidates(s) -> set[date]:
    # Ambiguous dates like 03/04/2024 get both readings; year-first dates are never ambiguous.
    # Unparseable or partial dates get no readings.
    s = WEEKDAY.sub(" ", str(s))
    candidates = set()
    for dayfirst in (False,) if YEAR_FIRST.match(s) else (False, True):
        try:
            readings = {date_parser.parse(s, dayfirst=dayfirst, default=d).date() for d in _DEFAULTS}
        except (ValueError, OverflowError):
            continue
        if len(readings) == 1:
            candidates |= readings
    return candidates


def normalize_currency(s) -> str | None:
    if s is None:
        return None
    s = str(s).strip()
    return CURRENCY_SYMBOLS.get(s, s.upper())


def _normalize_id(s) -> str:
    return re.sub(r"[\s#]", "", str(s)).casefold()


def match_field(field: str, pred, gold) -> bool:
    if pred is None or gold is None:
        return pred is None and gold is None

    kind = FIELD_KIND[field]
    if kind == "money":
        try:
            # Small epsilon keeps the one-cent boundary inclusive despite float error
            return abs(float(pred) - float(gold)) <= MONEY_TOLERANCE + 1e-9
        except (TypeError, ValueError):
            return False
    if kind == "date":
        return date.fromisoformat(str(gold)) in parse_date_candidates(pred)
    if kind == "id":
        return _normalize_id(pred) == _normalize_id(gold)
    if kind == "currency":
        return normalize_currency(pred) == normalize_currency(gold)
    return normalize_text(pred) == normalize_text(gold)


def fuzzy_match_field(field: str, pred, gold) -> bool:
    if FIELD_KIND[field] != "text" or pred is None or gold is None:
        return match_field(field, pred, gold)
    return token_f1(pred, gold) >= FUZZY_THRESHOLD


def align_line_items(pred: list[dict], gold: list[dict]) -> list[tuple[int, int]]:
    # Greedy assignment: best-scoring pairs first, each row used at most once
    scored = []
    for p_idx, p in enumerate(pred):
        for g_idx, g in enumerate(gold):
            similarity = SequenceMatcher(
                None,
                normalize_text(p.get("description") or ""),
                normalize_text(g.get("description") or ""),
            ).ratio()
            if similarity < DESCRIPTION_THRESHOLD:
                continue
            # A matching amount only breaks ties; it never outweighs description similarity
            amount_match = match_field("total_amount", p.get("amount"), g.get("amount"))
            scored.append((round(similarity, 3), amount_match, p_idx, g_idx))

    pairs = []
    used_pred, used_gold = set(), set()
    for _, _, p_idx, g_idx in sorted(scored, reverse=True):
        if p_idx in used_pred or g_idx in used_gold:
            continue
        pairs.append((p_idx, g_idx))
        used_pred.add(p_idx)
        used_gold.add(g_idx)
    return pairs
