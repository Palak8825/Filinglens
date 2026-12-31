"""
Citation verifier. A citation survives only if its quote appears (near-)verbatim in the chunk it
points to. This is the feature: it turns "the model said so" into "page N says so".

A fuzzy score alone can't do this: on a long quote, 1.2% changed to 12%, "increased" changed to
"decreased" or a dropped "not" still scores above 92 on partial_ratio. So the fuzzy score is only a first
filter, and the quote must then match a run of the chunk token by token, with nothing swapped, added or
missing. What is still forgiven is what PDFs and scanners do to text:
  - whitespace, line breaks, punctuation, and spaces inside a word or number ("₹72 0 crore");
  - thousands separators;
  - look-alike letters within a word of 5+ letters ("financlal" for "financial").
Figures must be identical, including decimal points and signs; "(1,234)" is negative, as in accounts.
Known gap: a spaced dash ("- 1.2%") may be a minus or a separator, and the text can't say which. It must be
quoted if it falls inside the quote, but is ignored just before it, so a quote can start right after one.
"""
from __future__ import annotations

import re
from typing import NamedTuple

from rapidfuzz import fuzz

from core.retrieve import Hit

FUZZ_THRESHOLD = 92  # partial_ratio; first filter only, rejects paraphrase and heavily garbled text
MIN_FUZZY_LEN = 20  # near-verbatim matching only for quotes long enough not to match by accident
MIN_EXACT_LEN = 12  # short quotes (table rows like "NIM 2.6% 2.7% 2.5%") must match exactly...
MIN_NOISY_WORD = 5  # shorter words must be spelled identically: one letter is too much of them


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


class _Token(NamedTuple):
    kind: str         # "word", "figure" or "%"
    text: str         # figures: no thousands separators, "-" in front if negative
    glue: str | None  # what joins it to the previous token if a stray space split them; None = can't be joined
    dash: str         # before a number: "spaced" ("- 80%"), "tight" ("10-12") or "" (none)


_TOKEN = re.compile(r"(?P<word>[^\W\d_]+)|(?P<figure>(?:\d+(?:,\d+)*|(?<![\w.])\.\d+)(?:\.\d+)*)|(?P<pct>%)")
_CURRENCY = r"(?:(?:₹|rs\.?|inr|us\$|\$|€)\s?)?"
_DASH = "[-‐‑−–—]"
# A dash is a minus sign when it touches the figure (or its currency) and doesn't follow a letter or digit:
# "10-12%" and "2025-26" are ranges, and in "Gross NPA - 1.2%" the dash is probably a separator.
_MINUS = re.compile(rf"(?<![\w%)]){_DASH}{_CURRENCY}(?=\.?\d)")
_ANY_DASH = re.compile(rf"{_DASH}(?P<space>\s?)\(?\s?{_CURRENCY}(?=\.?\d)")
_BRACKETED = re.compile(rf"\(\s?{_CURRENCY}(?=\.?\d)[\d,. ]+%?\s?\)")
_FIRST_FIGURE = re.compile(r"\.?\d")
_FIRST_TOKEN = re.compile(r"\.?\d|[^\W\d_]")


def _glue(kind: str, gap: str, text: str) -> str | None:
    if kind == "word":
        return "" if re.fullmatch(r"[\s\-‐‑\u00ad'’]*", gap) else None
    if kind == "figure":
        if gap.isspace():
            return ""  # "72 0"
        if re.fullmatch(r"\s?\.\s?", gap):
            return "."  # "18. 5"
        if re.fullmatch(r"\s?,\s?", gap) and re.match(r"(\d\d,)*\d{3}(?!\d)", text):
            return ""  # "1, 234", but not the list "4, 5"
    return None


def _tokens(s: str) -> list[_Token]:
    negative = {_FIRST_FIGURE.search(s, m.start()).start() for rx in (_MINUS, _BRACKETED) for m in rx.finditer(s)}
    # Kept on the token right after the dash, which is the currency in "- Rs. 80".
    dashes = {_FIRST_TOKEN.search(s, m.start()).start(): "spaced" if m["space"] else "tight"
              for m in _ANY_DASH.finditer(s)}
    out: list[_Token] = []
    end = 0
    for m in _TOKEN.finditer(s):
        kind = {"word": "word", "figure": "figure", "pct": "%"}[m.lastgroup]
        text = m.group()
        glue = _glue(kind, s[end:m.start()], text) if out and out[-1].kind == kind else None
        if kind == "figure":
            text = ("-" if m.start() in negative else "") + text.replace(",", "")
        out.append(_Token(kind, text, glue, dashes.get(m.start(), "")))
        end = m.end()
    return out


def _shape(word: str) -> str:
    """The word with letters that scanners confuse folded together.

    Only pairs that don't turn one ordinary word into another in the filings: folding l/t would equate
    lender/tender, n/r change/charge, o/e these/those.
    """
    return word.replace("rn", "m").translate(str.maketrans("ljcq", "iieg"))


def _same(a: _Token, b: _Token) -> bool:
    if a.kind != b.kind:
        return False
    if a.text == b.text:
        return True
    return a.kind == "word" and min(len(a.text), len(b.text)) >= MIN_NOISY_WORD and _shape(a.text) == _shape(b.text)


def _dash_changed(q: _Token, c: _Token, first: bool) -> bool:
    """A spaced dash before a number on one side only. On the page, it's ignored just before the quote starts."""
    return (q.dash == "spaced" and not c.dash) or (c.dash == "spaced" and not q.dash and not first)


def _joined(whole: _Token, parts: list[_Token], i: int) -> int:
    """How many tokens from parts[i] on spell `whole` once stray spaces are removed (0 = they don't)."""
    if parts[i].kind != whole.kind:
        return 0
    text, n = parts[i].text, 1
    while len(text) < len(whole.text) and i + n < len(parts) and parts[i + n].glue is not None:
        text += parts[i + n].glue + parts[i + n].text
        n += 1
    return n if n > 1 and text == whole.text else 0


def _matches_at(q: list[_Token], c: list[_Token], j: int) -> bool:
    """Whether the whole quote matches the chunk from token j on, with no token swapped, added or missing."""
    i = 0
    while i < len(q):
        if j >= len(c) or _dash_changed(q[i], c[j], first=i == 0):
            return False
        if _same(q[i], c[j]):
            i, j = i + 1, j + 1
        elif n := _joined(q[i], c, j):
            i, j = i + 1, j + n
        elif n := _joined(c[j], q, i):
            i, j = i + n, j + 1
        else:
            return False
    return True


def quote_in_chunk(quote: str, chunk_text: str) -> bool:
    q, c = _norm(quote), _norm(chunk_text)
    if len(q) >= MIN_FUZZY_LEN:
        if q not in c and fuzz.partial_ratio(q, c) < FUZZ_THRESHOLD:
            return False
    # ...and carry both a label and a figure, so "revenue" or a bare "2.6%" still fails.
    elif not (len(q) >= MIN_EXACT_LEN and re.search(r"[a-z]{2,}", q) and re.search(r"\d", q) and q in c):
        return False
    # Whole tokens, so a quote that starts or ends inside a number ("6,395" from "16,395") fails too.
    qt, ct = _tokens(q), _tokens(c)
    return bool(qt) and any(_matches_at(qt, ct, j) for j in range(len(ct)))


def verify_citations(raw_citations: list[dict], ref_map: dict[str, Hit]):
    from core.answer import Citation  # local import to avoid cycle

    kept: list[Citation] = []
    dropped = 0
    for c in raw_citations:
        ref, quote = str(c.get("ref", "")), str(c.get("quote", ""))
        h = ref_map.get(ref)
        if h is None:
            dropped += 1
            continue
        ok = quote_in_chunk(quote, h.text)
        if not ok:
            dropped += 1
            continue
        kept.append(Citation(ref, quote, h.document_id, h.title, h.doc_type, h.page, True, h.fiscal_period))
    return kept, dropped
