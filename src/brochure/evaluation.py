"""Heuristic checks for a finished brochure.

The checks need no model and no network. They point to places worth reading,
but they do not prove that a brochure is correct (see check_brochure).
"""

import re
from dataclasses import dataclass, field

from brochure.pipeline import PROMO_PATTERN

FIRST_PERSON = re.compile(r"\b(?:[Ww]e|[Oo]urs?|[Uu]s)\b")  # "US" is the country
EXTRA_PROMOTIONS = r"\b(?:coupons?|(?:promo|promotional|discount) codes?|limited[- ]time)\b"
PROMOTION = re.compile(f"{PROMO_PATTERN.pattern}|{EXTRA_PROMOTIONS}", re.IGNORECASE)

# [text] is a placeholder, [text](url) is a Markdown link.
PLACEHOLDER = re.compile(r"\[([^\[\]]+)\](?!\()")
NOT_PLACEHOLDERS = {"at", "dot"}  # disguised email: "ed [at] example [dot] com"

# Headings from the brochure prompt. They are never facts about the company.
HEADINGS = {"about", "products and services", "customers and impact",
            "culture and careers", "locations and contact"}

HEADING = re.compile(r"^\s*#+\s*(.*?)\s*$")
LINE_MARKER = re.compile(r"^\s*(?:#+|[-*+•>]|\d{1,2}[.)])\s+")
LABEL = re.compile(r"^(\s*(?:(?:[-*+•]|\d{1,2}[.)])\s+)?)\*\*([^*]+?)(?::\*\*|\*\*:)\s*")
LINK = re.compile(r"\[([^\[\]]+)\]\([^)]*\)")
EMPHASIS = re.compile(r"[*`]|(?<!\w)_+|_+(?!\w)")

# Letters or digits, joined inside by apostrophes, dots or "&" (O'Reilly, Nebula.io, 3.5).
TOKEN = re.compile(r"[^\W_]+(?:['.&][^\W_]+)*")
SENTENCE_END = re.compile(r"[.!?…][\"'”)\]]*\s+$")
OPENING_MARKS = "\"'“(["


@dataclass
class BrochureCheck:
    """The result of all checks for one brochure."""

    words: int
    first_person: int
    promotions: list[str] = field(default_factory=list)
    placeholders: list[str] = field(default_factory=list)
    unsupported_terms: list[str] = field(default_factory=list)


def _clean(text: str) -> str:
    """Use one spelling for apostrophes, and drop thousands separators (1,000 -> 1000)."""
    text = text.replace("’", "'").replace("‘", "'")
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)


def _words(text: str) -> list[str]:
    """Lowercase words without possessives. Hyphens separate words."""
    return [token.removesuffix("'s") for token in TOKEN.findall(_clean(text).lower())]


def _singulars(word: str) -> set[str]:
    """Possible singular forms. Numbers get none: 1990s is not the plural of 1990."""
    if len(word) < 3 or not word.endswith("s") or any(c.isdigit() for c in word):
        return set()
    forms = {word[:-1]}
    if word.endswith("es"):
        forms.add(word[:-2])
    if word.endswith("ies"):
        forms.add(word[:-3] + "y")
    return forms


def _context_words(context: str) -> set[str]:
    """Every word of the context, plus the possible singular forms."""
    words = set(_words(context))
    for word in list(words):
        words |= _singulars(word)
    return words


def _is_supported(term: str, known: set[str]) -> bool:
    """True if every word of the term is in the context, in any order."""
    return all(word in known or _singulars(word) & known for word in _words(term))


def _prepare_lines(text: str) -> list[str]:
    """Remove Markdown marks and standard headings, one line of plain text at a time.

    A bold label ("- **Coffee**: Single origin") becomes a line of its own, so
    the text after it counts as a new start.
    """
    lines = []
    for line in _clean(text).splitlines():
        heading = HEADING.match(line)
        if heading and heading.group(1).lower() in HEADINGS:
            continue
        for part in LABEL.sub(r"\1\2\n", line).splitlines():
            part = LINE_MARKER.sub("", part)
            lines.append(EMPHASIS.sub("", LINK.sub(r"\1", part)))
    return lines


def _is_start(before: str) -> bool:
    """True if a word starts a line or a sentence, given the text before it."""
    # Opening marks go first, so that in '. "Quality' the word still follows a full stop.
    before = before.rstrip(OPENING_MARKS)
    return not before.strip() or bool(SENTENCE_END.search(before))


def _terms_in_line(line: str) -> list[str]:
    """The capitalised names and the numbers of one line, in reading order."""
    terms = []
    phrase: list[re.Match] = []  # capitalised words that stand next to each other

    def close_phrase():
        if not phrase:
            return
        kept = phrase[1:] if _is_start(line[:phrase[0].start()]) else phrase
        if kept:
            terms.append(line[kept[0].start():kept[-1].end()])
        phrase.clear()

    previous_end = 0
    for token in TOKEN.finditer(line):
        word = token.group()
        # Only spaces or hyphens may join a phrase; a comma starts a new one.
        if line[previous_end:token.start()].strip(" \t-"):
            close_phrase()
        previous_end = token.end()

        if any(c.isdigit() for c in word):
            close_phrase()
            terms.append(word)
        elif word[0].isupper():
            phrase.append(token)
        else:
            close_phrase()
    close_phrase()
    return terms


def find_unsupported_terms(text: str, context: str) -> list[str]:
    """Names and numbers of the brochure that are not in the context, without repeats."""
    known = _context_words(context)
    terms = [term for line in _prepare_lines(text) for term in _terms_in_line(line)]
    return [term for term in dict.fromkeys(terms) if not _is_supported(term, known)]


def check_brochure(text: str, context: str) -> BrochureCheck:
    """Run all checks on a brochure, against the exact context it was written from.

    Known limits, so every result still needs a human reader:
    - Claims in lowercase words are not checked (for example invented job roles).
    - A phrase counts as supported when all its words occur somewhere in the
      context, so a wrong combination of real words is missed.
    - A one-word name at the start of a sentence, line or bullet is skipped.
    - A word after an abbreviation ("St. Louis") looks like a sentence start.
    """
    return BrochureCheck(
        words=len(text.split()),
        first_person=len(FIRST_PERSON.findall(text)),
        promotions=[match.group() for match in PROMOTION.finditer(text)],
        placeholders=[match.group() for match in PLACEHOLDER.finditer(text)
                      if match.group(1).strip().lower() not in NOT_PLACEHOLDERS],
        unsupported_terms=find_unsupported_terms(text, context),
    )
