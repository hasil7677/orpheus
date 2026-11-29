"""Adversarial tests for field-note citation. No models, GPU, or network.

A proposal is kept only when its span is an exact slice of the transcript
at `start` and the value sits inside that span. Anything else is UNKNOWN.
"""

from note.field_note import (
    FIELD_NAMES,
    CitedField,
    authorize,
    build_note,
    propose_labeled_lines,
)

# Labeled-line headers the note parser accepts, one per FIELD_NAMES entry.
# "work done" and "still open" are the headers; the field names use underscores.
_LINES = {
    "customer": ("customer", "Ada Lovelace"),
    "place": ("place", "the north shop"),
    "work_done": ("work done", "replaced the seal"),
    "still_open": ("still open", "waiting on the invoice"),
}


def _proposal(name, value, span, start):
    return {"name": name, "value": value, "span": span, "start": start}


def _by_name(fields):
    return {field.name: field for field in fields}


def test_span_not_in_transcript():
    transcript = "Jane fixed the pump"
    got = authorize(transcript, "customer", "Bob", "Bob", 0)
    assert isinstance(got, CitedField)
    assert got.value is None


def test_value_not_in_span_even_if_elsewhere():
    # The value is the whole transcript, so a check against the transcript
    # instead of the span would keep it. The span is only "Jane".
    transcript = "Jane fixed the pump"
    assert transcript.startswith("Jane")
    got = authorize(transcript, "customer", "Jane fixed the pump", "Jane", 0)
    assert got.value is None


def test_start_does_not_point_at_span():
    transcript = "xx Jane fixed the pump"
    assert transcript.index("Jane") == 3
    got = authorize(transcript, "customer", "Jane", "Jane", 0)
    assert got.value is None


def test_authorize_happy_path():
    transcript = "Jane fixed the pump"
    span = "Jane fixed"
    assert transcript.startswith(span)
    got = authorize(transcript, "customer", "Jane", span, 0)
    assert got.value == "Jane"
    assert got.start == 0

    later = "see Jane"
    start = later.index("Jane")
    assert start != 0
    got = authorize(later, "customer", "Jane", "Jane", start)
    assert got.value == "Jane"
    assert got.start == start


def test_build_note_field_order_and_unknown():
    assert "customer" in FIELD_NAMES
    assert len(FIELD_NAMES) == 4
    transcript = "Jane fixed the pump"
    built = build_note(transcript, [_proposal("customer", "Jane", "Jane", 0)])
    assert len(built) == 4
    assert [field.name for field in built] == list(FIELD_NAMES)
    found = _by_name(built)
    assert found["customer"].value == "Jane"
    assert found["customer"].start == 0
    for name in FIELD_NAMES:
        if name != "customer":
            assert found[name].value is None


def test_later_valid_proposal_kept():
    transcript = "Jane fixed the pump"
    bad = _proposal("customer", "Jane fixed the pump", "Jane", 0)
    good = _proposal("customer", "Jane", "Jane", 0)
    found = _by_name(build_note(transcript, [bad, good]))
    assert found["customer"].value == "Jane"
    assert found["customer"].start == 0


def test_first_valid_not_overwritten():
    transcript = "Jane fixed the pump"
    first = _proposal("customer", "Jane", "Jane", 0)
    pump_at = transcript.index("pump")
    second = _proposal("customer", "pump", "pump", pump_at)
    # The second citation would authorize on its own.
    assert authorize(transcript, "customer", "pump", "pump", pump_at).value == "pump"
    found = _by_name(build_note(transcript, [first, second]))
    assert found["customer"].value == "Jane"
    assert found["customer"].start == 0


def test_empty_transcript_all_unknown():
    empty = build_note("", [])
    assert [field.name for field in empty] == list(FIELD_NAMES)
    assert all(field.value is None for field in empty)

    planted = build_note("", [_proposal("customer", "Jane", "Jane", 0)])
    assert [field.name for field in planted] == list(FIELD_NAMES)
    assert all(field.value is None for field in planted)


def test_labeled_lines_then_build_note():
    missing = [name for name in FIELD_NAMES if name not in _LINES]
    assert not missing
    note = "\n".join(f"{_LINES[name][0]}: {_LINES[name][1]}" for name in FIELD_NAMES)
    proposals = propose_labeled_lines(note)
    built = build_note(note, proposals)
    assert [field.name for field in built] == list(FIELD_NAMES)
    assert [field.value for field in built] == [_LINES[name][1] for name in FIELD_NAMES]
    for field in built:
        assert field.start is not None
        assert field.span is not None
        assert note[field.start:field.start + len(field.span)] == field.span
        assert field.value in field.span


def test_leading_bom_still_cites_customer():
    note = "\n".join(f"{_LINES[name][0]}: {_LINES[name][1]}" for name in FIELD_NAMES)
    bom = "\ufeff" + note
    built = build_note(bom, propose_labeled_lines(bom))
    assert [field.value for field in built] == [_LINES[name][1] for name in FIELD_NAMES]
    for field in built:
        assert field.span is not None and field.start is not None
        assert _without_bom_text(bom)[field.start:field.start + len(field.span)] == field.span


def _without_bom_text(text: str) -> str:
    return text[1:] if text.startswith("\ufeff") else text


def test_invented_value_stays_unknown():
    transcript = "Jane fixed the pump"
    proposals = [_proposal("customer", "compressor", transcript, 0)]
    assert "compressor" not in transcript
    found = _by_name(build_note(transcript, proposals))
    assert found["customer"].value is None
    assert [field.name for field in build_note(transcript, proposals)] == list(FIELD_NAMES)


def test_unknown_name_ignored_and_rejected():
    transcript = "Jane fixed the pump"
    rejected = authorize(transcript, "not_a_field", "Jane", "Jane", 0)
    assert rejected.value is None
    built = build_note(transcript, [_proposal("not_a_field", "Jane", "Jane", 0)])
    assert [field.name for field in built] == list(FIELD_NAMES)
    assert all(field.value is None for field in built)
    assert all(field.name != "not_a_field" for field in built)
