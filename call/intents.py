"""Deterministic text intents for the call agent. No I/O, no models.

Everything the state machine branches on lives here as plain regex/sets so a
transition can be reproduced from a transcript. The LLM never decides whether
the caller said yes or asked for a human - that is exactly the kind of
decision that must not vary between runs.
"""

from __future__ import annotations

import re

_DIGIT_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}
# "oh"/"o" are digits only when they sit inside a run of other digits - see
# normalize_claim_number. They are the ambiguous ones.
_OH_WORDS = {"oh", "o"}
_MULTIPLIERS = {"double": 2, "triple": 3}
_TOKEN = re.compile(r"[a-z]+|\d+")


def normalize_claim_number(text: str) -> str | None:
    """Turn STT text into a CANDIDATE `CLM-<digits>` string, or None if no digits.

    The candidate is deliberately not length-checked: "I heard six digits" is
    information the flow needs (it means a digit was dropped), and validation
    is a separate step so a wrong-length guess is never silently "fixed".

    "oh"/"o" count as zero only inside a run of other digit tokens. A bare
    "oh, my claim number is..." must not inject a leading 0 and push a clean
    seven-digit read to eight.
    """
    tokens = _TOKEN.findall(text.lower())

    def numeric(tok: str) -> bool:
        return tok.isdigit() or tok in _DIGIT_WORDS or tok in _OH_WORDS or tok in _MULTIPLIERS

    def real_digit(tok: str) -> bool:
        return tok.isdigit() or tok in _DIGIT_WORDS

    digits: list[str] = []
    i = 0
    while i < len(tokens):
        if not numeric(tokens[i]):
            i += 1
            continue
        j = i
        while j < len(tokens) and numeric(tokens[j]):
            j += 1
        run = tokens[i:j]
        i = j
        if not any(real_digit(t) for t in run):
            continue  # a lone "oh" / "double" is conversation, not a digit
        repeat = 1
        for tok in run:
            if tok in _MULTIPLIERS:
                repeat = _MULTIPLIERS[tok]
                continue
            if tok.isdigit():
                piece = tok * repeat if len(tok) == 1 else tok
            else:
                piece = (_DIGIT_WORDS.get(tok) or "0") * repeat
            digits.append(piece)
            repeat = 1
    return f"CLM-{''.join(digits)}" if digits else None


def validate_claim_number(candidate: str | None, pattern: str) -> bool:
    return candidate is not None and re.match(pattern, candidate) is not None


def _norm(text: str) -> str:
    """Lowercase, drop apostrophes ("that's" -> "thats"), punctuation -> spaces."""
    t = text.lower().replace("’", "'").replace("'", "")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", t).split())


_NEGATION_WORDS = re.compile(r"\b(not|isnt|wasnt|arent|dont|never|cant)\b")
_YES_WORDS = {
    "yes", "yeah", "yep", "yup", "yea", "correct", "right", "affirmative",
    "sure", "exactly", "absolutely", "ok", "okay", "indeed",
}
_NO_WORDS = {"no", "nope", "nah", "wrong", "incorrect", "negative", "nay"}
_NO_PHRASES = re.compile(
    r"\b(?:(?:is|was|that|thats|it|its) not|isnt|wasnt|not (?:right|correct|it|quite|exactly|really)"
    r"|dont think so)\b"
)
# "no problem" / "no worries" are agreement, not refusal.
_SOFT_NO = re.compile(r"\bno (?:problem|worries|doubt)\b")


def is_no(text: str) -> bool:
    t = _SOFT_NO.sub(" ", _norm(text))
    if set(t.split()) & _NO_WORDS:
        return True
    # "that's not right" / "not correct" - negation next to an agreement word.
    return bool(_NO_PHRASES.search(t)) and bool(set(t.split()) & (_YES_WORDS | {"that", "it", "thats", "its"}))


def is_yes(text: str) -> bool:
    """Affirmation. Mutually exclusive with is_no: if both fire, no wins.

    At a confirm step a wrong "yes" sends the caller someone else's claim,
    while a wrong "no" costs one more read-back, so ties go to no.
    """
    if is_no(text):
        return False
    t = _norm(text)
    if _NEGATION_WORDS.search(t):  # "I'm not sure" contains "sure"
        return False
    return bool(set(t.split()) & _YES_WORDS)


_TARGET = (
    r"(?:(?:a|an|the|your|my|one|any|some)\s+)?"
    r"(?:(?:real|live|actual|human|customer service|claims|claim)\s+)*"
    r"(?:person|human|agent|representative|rep|operator|someone|somebody|supervisor|manager|adjuster|adjustor)\b"
)
# "talk/speak/transfer ... to|with <target>": the verb is what makes it a
# request. Past/progressive forms ("spoke to", "was talking to") are left out
# on purpose - "I spoke to an agent yesterday" is a complaint, not a request.
_ASK_VERB = re.compile(
    r"\b(?:talk|speak|chat|connect|transfer|put|patch|pass|route|forward|reach)\b"
    r"(?:\s+\w+){0,3}?\s+(?:to|with|through to|through)\s+" + _TARGET
)
_ASK_WANT = re.compile(
    r"\b(?:need|want|wanna|get|give|like)\s+(?:me\s+)?"
    r"(?:to\s+(?:talk|speak)\s+(?:to|with)\s+)?" + _TARGET
)
_ASK_BARE = re.compile(
    r"(?:(?:yes|no|um|uh|hi|hello|ok|okay|please)\s+)?(?:(?:a|an|the)\s+)?(?:(?:real|live)\s+)?"
    r"(?:person|human|agent|representative|rep|operator|supervisor|customer service)(?:\s+please)?"
)
_NEGATED_BEFORE = re.compile(r"\b(?:dont|do not|not|never|no need|without|didnt|cant)\s+(?:\w+\s+){0,3}$")


def asks_for_human(text: str) -> bool:
    """True only for request phrasing, never for merely mentioning a person.

    "I'm a person who lost my claim" has no request verb, so it can't match;
    "I don't want to talk to a person" is caught by the negation look-behind.
    """
    t = _norm(text)
    if _ASK_BARE.fullmatch(t):
        return True
    for pat in (_ASK_VERB, _ASK_WANT):
        for m in pat.finditer(t):
            if not _NEGATED_BEFORE.search(t[: m.start()]):
                return True
    return False


_CLOSING = re.compile(
    r"\b(?:thats (?:all|it|everything)|that is (?:all|it)|thatll be all|that will be all"
    r"|nothing (?:else|more)|no more|(?:no|nope) (?:thanks|thank you)"
    r"|im (?:good|all set|done|fine)|i am (?:good|all set|done)|all set"
    r"|goodbye|bye|see you|take care|have a good (?:day|one))\b"
)
_JUST_THANKS = re.compile(r"(?:(?:ok|okay|great|perfect|alright|cool) )?(?:thanks|thank you)(?: so much| very much| a lot)?")


def is_closing(text: str) -> bool:
    t = _norm(text)
    return bool(_CLOSING.search(t) or _JUST_THANKS.fullmatch(t))
