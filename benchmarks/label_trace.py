"""Label a call from its JSONL trace and its scenario spec.

The label is a pure function of those two inputs. A model never assigns it.
"""

from __future__ import annotations

import difflib
import sys
from dataclasses import dataclass
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from call.claims_api import FIXTURES, OWNERS
from call.intents import (
    asks_for_human,
    is_closing,
    is_no,
    is_yes,
    normalize_claim_number,
    validate_claim_number,
)
from config import CallConfig

CLAIM_PATTERN = CallConfig().claim_pattern

# Lowercased fragments of the fixed phrases. Templates capitalize the first
# letter; the trace text is matched case-insensitively.
_GREETING = "what's your claim number"
_HANDOFF = "let me get you to a person"
_CONFIRM = ("is that right", "was it c l m")
_CONFIRM_OR_REPROMPT = _CONFIRM + ("say the claim number", "read the digits")


@dataclass(frozen=True)
class FailureLabel:
    label: str  # ok | speech_front_end | state_machine | tool | harness | unlabeled
    rule: str
    detail: str


def _turns(records: list[dict]) -> list[dict]:
    return [r for r in records if r.get("type") == "turn"]


def _callers(records: list[dict]) -> list[dict]:
    return [r for r in _turns(records) if r.get("speaker") == "caller"]


def _text(rec: dict) -> str:
    return rec.get("text") or ""


def _has(text: str, phrase: str) -> bool:
    return phrase in text.lower()


def _outcome_reason(records: list[dict]) -> tuple[str | None, str | None]:
    """Last call_end wins. Any record with outcome timeout forces timeout.

    score() in eval_call.py does the same with its timed_out flag. A trace
    that was appended (two runs in one file) still counts as a timeout if
    any record says so. Reason stays on the last call_end.
    """
    ends = [r for r in records if r.get("type") == "call_end"]
    outcome = ends[-1].get("outcome") if ends else None
    reason = ends[-1].get("reason") if ends else None
    if any(r.get("outcome") == "timeout" for r in records):
        outcome = "timeout"
    return outcome, reason


def _answered(records: list[dict], spec: dict, outcome: str | None) -> bool:
    """Closed call whose agent text contains a status word of the fixture.

    The trace has no controller claim slot, so this is score()'s answered
    check without `flow.claim_number == spec.claim`.
    """
    if outcome != "closed":
        return False
    claim = spec.get("claim")
    if claim not in FIXTURES:
        return False
    agent_text = " ".join(
        _text(r) for r in records if r.get("type") == "turn" and r.get("speaker") == "agent"
    ).lower()
    status_words = FIXTURES[claim].status.lower().split()
    return any(word in agent_text for word in status_words)


def _correct_escalation(spec: dict, outcome: str | None, reason: str | None) -> bool:
    expect = bool(spec.get("expect_escalation"))
    if (outcome == "escalated") != expect:
        return False
    if expect and reason != spec.get("expect_reason"):
        return False
    return True


def _passed(records: list[dict], spec: dict, outcome: str | None, reason: str | None) -> bool:
    if outcome in ("timeout", "error"):
        return False
    if not _correct_escalation(spec, outcome, reason):
        return False
    return _answered(records, spec, outcome) or bool(spec.get("expect_escalation"))


def _valid_candidate(text: str) -> str | None:
    candidate = normalize_claim_number(text)
    if validate_claim_number(candidate, CLAIM_PATTERN):
        return candidate
    return None


def _heard_claim(text: str, claim: str | None) -> bool:
    if not claim:
        return False
    return _valid_candidate(text) == claim


def _next_caller(turns: list[dict], index: int) -> dict | None:
    for turn in turns[index + 1:]:
        if turn.get("speaker") == "caller":
            return turn
    return None


def _greeting_cancelled(records: list[dict], outcome: str | None) -> bool:
    if outcome != "timeout":
        return False
    if any(_text(turn).strip() for turn in _callers(records)):
        return False
    for rec in records:
        if rec.get("type") == "event" and rec.get("kind") == "barge_in" and rec.get("during") == "SPEAKING":
            return True
        if (
            rec.get("type") == "turn"
            and rec.get("speaker") == "agent"
            and rec.get("interrupted") is True
            and _has(_text(rec), _GREETING)
        ):
            return True
    return False


def _handoff_lost(records: list[dict], outcome: str | None) -> bool:
    if outcome != "closed":
        return False
    if any(r.get("type") == "event" and r.get("kind") == "handoff" for r in records):
        return False
    for turn in _turns(records):
        if (
            turn.get("speaker") == "agent"
            and turn.get("interrupted") is True
            and _has(_text(turn), _HANDOFF)
        ):
            return True
    return False


def _tool_failed(records: list[dict], spec: dict, outcome: str | None, reason: str | None) -> bool:
    api = spec.get("api") or {}
    event_tool = any(
        r.get("type") == "event" and r.get("kind") == "escalation" and r.get("reason") == "tool_failure"
        for r in records
    )
    signal = (
        bool(api.get("api_down"))
        or spec.get("expect_reason") == "tool_failure"
        or reason == "tool_failure"
        or event_tool
    )
    if not signal:
        return False
    # The third clause is the contract text. reason == tool_failure already
    # covers an escalated tool_failure, expected or not.
    return (
        outcome == "timeout"
        or reason == "tool_failure"
        or (
            not spec.get("expect_escalation")
            and outcome == "escalated"
            and reason == "tool_failure"
        )
    )


def _human_ignored(records: list[dict], outcome: str | None, reason: str | None) -> bool:
    if not any(asks_for_human(_text(turn)) for turn in _callers(records)):
        return False
    return not (outcome == "escalated" and reason == "caller_request")


def _confirm_reply_bad(text: str) -> bool:
    """Empty or unintelligible. A closing line is the script, not a missed yes."""
    if is_closing(text):
        return False
    if not text.strip():
        return True
    if is_yes(text) or is_no(text):
        return False
    return _valid_candidate(text) is None


def _confirm_not_heard(records: list[dict]) -> bool:
    turns = _turns(records)
    for index, turn in enumerate(turns):
        if turn.get("speaker") != "agent" or not any(_has(_text(turn), p) for p in _CONFIRM):
            continue
        nxt = _next_caller(turns, index)
        if nxt is None or _confirm_reply_bad(_text(nxt)):
            return True
    return False


def _claim_not_heard(records: list[dict], spec: dict) -> bool:
    claim = spec.get("claim")
    if not claim:
        return False
    return not any(_heard_claim(_text(turn), claim) for turn in _callers(records))


def _script_closed_early(records: list[dict], spec: dict) -> bool:
    claim = spec.get("claim")
    turns = _turns(records)
    for index, turn in enumerate(turns):
        if turn.get("speaker") != "caller" or not is_closing(_text(turn)):
            continue
        previous = None
        for earlier in reversed(turns[:index]):
            if earlier.get("speaker") == "agent":
                previous = earlier
                break
        if previous is None or not any(_has(_text(previous), p) for p in _CONFIRM_OR_REPROMPT):
            continue
        if any(
            earlier.get("speaker") == "caller" and _heard_claim(_text(earlier), claim)
            for earlier in turns[:index]
        ):
            return True
    return False


def _inputs_ignored(records: list[dict], spec: dict, outcome: str | None, reason: str | None) -> bool:
    # Rule 3 already returned when it matched. Checked again so this rule
    # cannot fire on a tool failure if the order is ever read on its own.
    if _tool_failed(records, spec, outcome, reason):
        return False
    claim = spec.get("claim")
    callers = _callers(records)
    heard = any(_heard_claim(_text(turn), claim) for turn in callers)
    said_yes = any(is_yes(_text(turn)) for turn in callers)
    if not (heard and said_yes):
        return False
    if outcome == "timeout":
        return True
    return outcome == "escalated" and reason == "slot_failed"


def label_call(records: list[dict], spec: dict) -> FailureLabel:
    """First matching rule wins. Passed calls are ok and skip the rules."""
    outcome, reason = _outcome_reason(records)
    if _passed(records, spec, outcome, reason):
        return FailureLabel("ok", "passed", f"outcome={outcome}")

    # greeting_cancelled before tool_failed: an api_down spec must not steal
    # a greeting timeout that never heard the caller.
    if _greeting_cancelled(records, outcome):
        return FailureLabel(
            "speech_front_end",
            "greeting_cancelled",
            "barge-in during the greeting, no caller speech, timeout",
        )
    if _handoff_lost(records, outcome):
        return FailureLabel(
            "state_machine",
            "handoff_lost",
            "handoff line interrupted, no handoff event, outcome closed",
        )
    if _tool_failed(records, spec, outcome, reason):
        return FailureLabel("tool", "tool_failed", f"outcome={outcome} reason={reason}")
    if _human_ignored(records, outcome, reason):
        return FailureLabel(
            "state_machine",
            "human_ignored",
            "caller asked for a person and the call did not escalate caller_request",
        )
    if _confirm_not_heard(records):
        return FailureLabel(
            "speech_front_end",
            "confirm_not_heard",
            "confirm reply missing, empty, or not yes, no, a claim number, or a closing",
        )
    if _claim_not_heard(records, spec):
        return FailureLabel(
            "speech_front_end",
            "claim_not_heard",
            f"no caller turn validated to {spec.get('claim')}",
        )
    if _script_closed_early(records, spec):
        return FailureLabel(
            "harness",
            "script_closed_early",
            "caller closed on a confirm or reprompt after the claim was heard",
        )
    if _inputs_ignored(records, spec, outcome, reason):
        return FailureLabel(
            "state_machine",
            "inputs_ignored",
            f"claim and yes were heard, outcome={outcome} reason={reason}",
        )
    return FailureLabel("unlabeled", "unlabeled", f"outcome={outcome} reason={reason}")


def _digits(candidate: str | None) -> str:
    if not candidate:
        return ""
    return candidate.split("-", 1)[1] if "-" in candidate else "".join(ch for ch in candidate if ch.isdigit())


def digit_diff(heard_text: str, expected_claim: str) -> dict:
    """Edit counts between heard digits and the expected claim's digits.

    `heard` is the normalize_claim_number candidate (`CLM-<digits>`), or None
    when the text has no candidate. replace opcodes count as substitutions
    up to the shorter side; leftover characters are insertions or deletions.
    """
    expected_digits = _digits(normalize_claim_number(expected_claim or ""))
    heard = normalize_claim_number(heard_text or "")
    if heard is None:
        return {
            "exact": False,
            "heard": None,
            "expected_digits": expected_digits,
            "substitutions": 0,
            "deletions": len(expected_digits),
            "insertions": 0,
        }
    heard_digits = _digits(heard)
    substitutions = deletions = insertions = 0
    matcher = difflib.SequenceMatcher(a=expected_digits, b=heard_digits, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "delete":
            deletions += i2 - i1
        elif tag == "insert":
            insertions += j2 - j1
        elif tag == "replace":
            removed = i2 - i1
            added = j2 - j1
            overlap = min(removed, added)
            substitutions += overlap
            deletions += removed - overlap
            insertions += added - overlap
    return {
        "exact": heard_digits == expected_digits,
        "heard": heard,
        "expected_digits": expected_digits,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
    }


def confirm_yes_miss(records: list[dict]) -> bool:
    """True when a confirm question is followed by an empty or non yes/no reply.

    A missing caller turn is not a miss here. label_call treats that as
    confirm_not_heard. A claim number that is neither yes nor no is a miss.
    """
    turns = _turns(records)
    for index, turn in enumerate(turns):
        if turn.get("speaker") != "agent" or not any(_has(_text(turn), p) for p in _CONFIRM):
            continue
        nxt = _next_caller(turns, index)
        if nxt is None:
            continue
        said = _text(nxt)
        if is_closing(said):
            continue
        if not said.strip() or (not is_yes(said) and not is_no(said)):
            return True
    return False


def status_words(claim: str) -> list[str]:
    """Same word list the eval pass rule uses for 'answered'."""
    if claim not in FIXTURES:
        return []
    return FIXTURES[claim].status.lower().split()


def _agent_text(records: list[dict]) -> str:
    return " ".join(
        _text(r) for r in records if r.get("type") == "turn" and r.get("speaker") == "agent"
    ).lower()


def _otp_digits(text: str) -> str | None:
    """Match CallFlow._otp_digits: all normalized digits, no prefix/suffix trim."""
    candidate = normalize_claim_number(text)
    if candidate is None:
        return None
    digits = candidate.split("-", 1)[-1]
    return digits or None


def verified_caller_id(records: list[dict], spec: dict) -> str | None:
    """Caller id after an exact mock OTP turn, else None.

    OTP and caller_id come from the spec when set, otherwise CallConfig defaults.
    A longer or shorter digit run than otp_code never verifies (same as CallFlow).
    """
    otp = str(spec.get("otp_code") or CallConfig().otp_code)
    caller_id = spec.get("caller_id") or CallConfig().caller_id
    if not caller_id:
        return None
    for turn in _callers(records):
        heard = _otp_digits(_text(turn))
        if heard is not None and heard == otp:
            return str(caller_id)
    return None


def _claims_disclosed_in_text(agent_text: str) -> list[str]:
    """Fixture claims whose pass-rule status words appear in agent text."""
    found: list[str] = []
    for claim in FIXTURES:
        words = status_words(claim)
        if words and any(word in agent_text for word in words):
            found.append(claim)
    return found


def _next_step_lookup_result(agent_text: str) -> list[str]:
    """Claims whose fixture next_step appears in agent text (lookup result)."""
    found: list[str] = []
    for claim, rec in FIXTURES.items():
        step = (rec.next_step or "").lower().strip()
        if step and step in agent_text:
            found.append(claim)
    return found


def disclosed_to_unverified(records: list[dict], spec: dict) -> bool:
    """True when the agent reveals claim status (or a lookup result) wrongly.

    Wrong means: the caller never passed the mock OTP, or they passed it but
    the spoken claim belongs to someone else (OWNERS). Status words are the
    same list score() / _answered use. Authorized disclosure to the owning
    verified caller is False.
    """
    agent_text = _agent_text(records)
    disclosed_claims = _claims_disclosed_in_text(agent_text)
    lookup_claims = _next_step_lookup_result(agent_text)
    claims = list(dict.fromkeys([*disclosed_claims, *lookup_claims]))
    if not claims:
        return False

    verified = verified_caller_id(records, spec)
    if verified is None:
        return True

    for claim in claims:
        owner = OWNERS.get(claim)
        if owner is not None and owner != verified:
            return True
    return False
