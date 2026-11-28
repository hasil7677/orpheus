"""Field note from a dictated visit.

A model may propose a value. Code keeps it only when the cited span is an
exact substring of the transcript and the value sits inside that span.
Otherwise the field is UNKNOWN. A missing span is never a success.
"""

from __future__ import annotations

from dataclasses import dataclass

# Stable order for the four fields a visit note may hold.
FIELD_NAMES = ("customer", "place", "work_done", "still_open")

# Labeled-line headers, lowercase. Longer names are matched first.
_HEADER_TO_NAME = {
    "customer": "customer",
    "place": "place",
    "work done": "work_done",
    "still open": "still_open",
}
_HEADERS = tuple(sorted(_HEADER_TO_NAME, key=len, reverse=True))


@dataclass(frozen=True)
class CitedField:
    name: str
    value: str | None  # None means UNKNOWN
    span: str | None
    start: int | None


def _unknown(name: str) -> CitedField:
    return CitedField(name=name, value=None, span=None, start=None)


def _blank(text: str) -> bool:
    return text.strip() == ""


def _without_bom(transcript: str) -> str:
    """A leading UTF-8 BOM is not part of the dictated text."""
    if transcript.startswith("\ufeff"):
        return transcript[1:]
    return transcript


def authorize(
    transcript: str,
    name: str,
    value: str | None,
    span: str | None,
    start: int | None = None,
) -> CitedField:
    """Keep a proposal only when the span cites the transcript.

    On any failure the value, span, and start are all None. A value that
    appears somewhere else in the transcript, but not inside the cited
    span, is still UNKNOWN.
    """
    transcript = _without_bom(transcript)
    if name not in FIELD_NAMES:
        return _unknown(name)
    if value is None or span is None:
        return _unknown(name)
    if not isinstance(value, str) or not isinstance(span, str):
        return _unknown(name)
    if _blank(value) or _blank(span):
        return _unknown(name)

    if start is not None:
        # A supplied index must hit this span. Do not search elsewhere.
        if isinstance(start, bool) or not isinstance(start, int):
            return _unknown(name)
        if transcript[start:start + len(span)] != span:
            return _unknown(name)
        resolved = start
    else:
        resolved = transcript.find(span)
        if resolved < 0:
            return _unknown(name)

    # Case-sensitive. The value has to sit inside the span itself.
    if value not in span:
        return _unknown(name)

    return CitedField(name=name, value=value, span=span, start=resolved)


def build_note(transcript: str, proposals: list[dict]) -> list[CitedField]:
    """Authorize proposals into exactly four fields, in FIELD_NAMES order.

    The first proposal for a name that authorizes is kept. Later proposals
    do not overwrite it. Names outside FIELD_NAMES are ignored.
    """
    transcript = _without_bom(transcript)
    kept: dict[str, CitedField] = {}
    for proposal in proposals:
        if not isinstance(proposal, dict):
            continue
        name = proposal.get("name")
        if name not in FIELD_NAMES or name in kept:
            continue
        cited = authorize(
            transcript,
            name,
            proposal.get("value"),
            proposal.get("span"),
            proposal.get("start"),
        )
        if cited.value is None:
            continue
        kept[name] = cited

    return [
        kept.get(name) or _unknown(name)
        for name in FIELD_NAMES
    ]


def _proposal_from_line(body: str, line_start: int) -> dict | None:
    """Parse one 'Header: text' line. Return None when it is not a label."""
    indent = len(body) - len(body.lstrip(" \t"))
    content = body[indent:]
    lowered = content.lower()

    header = None
    for candidate in _HEADERS:
        if not lowered.startswith(candidate):
            continue
        after_header = content[len(candidate):]
        if after_header.lstrip(" \t").startswith(":"):
            header = candidate
            break
    if header is None:
        return None

    after_header = content[len(header):]
    pad = len(after_header) - len(after_header.lstrip(" \t"))
    # pad points at the colon. Text after it is the cited span.
    raw_value = after_header[pad + 1:]
    span = raw_value.strip()
    proposal: dict = {
        "name": _HEADER_TO_NAME[header],
        "value": span,
        "span": span,
    }
    if span:
        lead = len(raw_value) - len(raw_value.lstrip())
        proposal["start"] = line_start + indent + len(header) + pad + 1 + lead
    return proposal


def propose_labeled_lines(transcript: str) -> list[dict]:
    """Propose fields from labeled lines. Does not authorize them.

    This is a typed-demo convenience. The caller must pass the result
    through build_note. A line is kept here only as a proposal.
    """
    transcript = _without_bom(transcript)
    proposals: list[dict] = []
    offset = 0
    for raw in transcript.splitlines(keepends=True):
        newline = len(raw) - len(raw.rstrip("\r\n"))
        body = raw[:-newline] if newline else raw
        proposal = _proposal_from_line(body, offset)
        if proposal is not None:
            proposals.append(proposal)
        offset += len(raw)
    return proposals
