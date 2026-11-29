"""Adversarial tests for the offline call-failure labeler.

No models, GPU, or network. Traces are tiny inline lists. The gitignored
corpus is optional and skipped when it is not on disk.
"""

import ast
import json
from pathlib import Path

import pytest

from benchmarks.label_trace import (
    FailureLabel,
    confirm_yes_miss,
    digit_diff,
    disclosed_to_unverified,
    label_call,
    status_words,
    verified_caller_id,
)
from call.claims_api import FIXTURES
from call.intents import is_closing, normalize_claim_number
from call.phrases import PHRASES
from call.recorder import CallRecorder
from config import CallConfig

ROOT = Path(__file__).resolve().parents[1]
GOOD = "CLM-4829173"
GREET = (
    "Thanks for calling claims. I can check the status of a claim for you. "
    "What's your claim number?"
)
CONFIRM = "I heard C L M, four eight two, nine one seven three. Is that right?"
ESCALATE_SLOT = (
    "I'm having trouble with that number. Let me get you to a person who can help."
)
SPOKEN = "four eight two nine one seven three"


class _Spec(dict):
    """Corpus specs are dicts. Attribute access is also accepted."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def spec_of(**overrides):
    data = {
        "id": "inline",
        "category": "happy",
        "claim": GOOD,
        "expect_escalation": False,
        "expect_reason": None,
        "api": {},
        "turns": [],
    }
    data.update(overrides)
    return _Spec(data)


def _start():
    return {"type": "call_start", "trace_id": "inline", "t_ms": 0}


def _turn(speaker, text, interrupted=None):
    return {
        "type": "turn",
        "trace_id": "inline",
        "speaker": speaker,
        "text": text,
        "interrupted": interrupted,
    }


def _event(kind, **data):
    return {"type": "event", "trace_id": "inline", "kind": kind, **data}


def _end(outcome, **data):
    return {"type": "call_end", "trace_id": "inline", "outcome": outcome, **data}


def _greeting_cancelled_trace():
    # Same shape as the c0062 greeting barge-in: the opener is cut off,
    # nobody gets a caller turn, the harness times out.
    return [
        _start(),
        _turn("agent", GREET, interrupted=True),
        _event("barge_in", during="SPEAKING", flow_state="COLLECT"),
        _event("turn_cancelled", flow_state="COLLECT"),
        _end("timeout"),
    ]


def _assert_rule(got, label, rule):
    assert isinstance(got, FailureLabel)
    assert got.label == label
    assert got.rule == rule
    assert isinstance(got.detail, str)


def test_greeting_cancelled_is_speech():
    got = label_call(
        _greeting_cancelled_trace(),
        spec_of(id="c0062_noisy", category="noisy", claim=GOOD, expect_escalation=False, api={}),
    )
    _assert_rule(got, "speech_front_end", "greeting_cancelled")


def test_same_trace_twice():
    records = _greeting_cancelled_trace()
    spec = spec_of(id="c0062_noisy", category="noisy")
    first = label_call(records, spec)
    second = label_call(records, spec)
    assert first == second
    _assert_rule(first, "speech_front_end", "greeting_cancelled")
    _assert_rule(second, "speech_front_end", "greeting_cancelled")


def test_handoff_lost_is_state_machine():
    # Garbled digits so this cannot pass, and so claim_not_heard would also
    # match. The interrupted escalate line with no handoff event wins.
    heard = "uh four eight two"
    assert normalize_claim_number(heard) != GOOD
    records = [
        _start(),
        _turn("agent", GREET, interrupted=None),
        _turn("caller", heard),
        _turn("agent", ESCALATE_SLOT, interrupted=True),
        _end("closed"),
    ]
    got = label_call(records, spec_of(category="mumbled_fail", expect_escalation=False, api={}))
    _assert_rule(got, "state_machine", "handoff_lost")


def test_tool_down_is_tool():
    assert normalize_claim_number(SPOKEN) == GOOD
    records = [
        _start(),
        _turn("agent", GREET, interrupted=None),
        _turn("caller", SPOKEN),
        _turn("agent", CONFIRM, interrupted=None),
        _turn("caller", "yes"),
        _event("timeout", attempt=1, after_s=5.0),
        _end("timeout"),
    ]
    got = label_call(
        records,
        spec_of(
            category="api_down",
            expect_escalation=True,
            expect_reason="tool_failure",
            api={"api_down": True},
        ),
    )
    _assert_rule(got, "tool", "tool_failed")
    assert got.label != "speech_front_end"


def test_human_request_ignored():
    records = [
        _start(),
        _turn("agent", GREET, interrupted=None),
        _turn("caller", "I want to talk to a person"),
        _turn("agent", "Thanks for calling. Goodbye.", interrupted=None),
        _end("closed"),
    ]
    got = label_call(
        records,
        spec_of(
            category="asks_for_human",
            expect_escalation=True,
            expect_reason="caller_request",
            api={},
        ),
    )
    _assert_rule(got, "state_machine", "human_ignored")


def _count(diff, name):
    if isinstance(diff, dict):
        return diff[name]
    return getattr(diff, name)


def test_empty_yes_is_speech():
    records = [
        _start(),
        _turn("agent", GREET, interrupted=None),
        _turn("caller", SPOKEN),
        _turn("agent", CONFIRM, interrupted=None),
        _turn("caller", ""),
        _turn("agent", ESCALATE_SLOT, interrupted=None),
        _event("handoff", reason="slot_failed", claim_number=GOOD),
        _end("escalated", reason="slot_failed"),
    ]
    got = label_call(records, spec_of(expect_escalation=False, expect_reason=None, api={}))
    _assert_rule(got, "speech_front_end", "confirm_not_heard")
    assert confirm_yes_miss(records) is True


def test_closing_after_heard_claim_is_harness():
    # A real closing is the harness ending the script, not a missed yes.
    # confirm_not_heard is the empty reply. This sentence must not take that rule.
    closing = "That's all, thank you."
    assert is_closing(closing)
    assert normalize_claim_number(SPOKEN) == GOOD
    records = [
        _start(),
        _turn("agent", GREET, interrupted=None),
        _turn("caller", SPOKEN),
        _turn("agent", "Is that right?", interrupted=None),
        _turn("caller", closing),
        _end("timeout"),
    ]
    got = label_call(records, spec_of(expect_escalation=False, api={}))
    _assert_rule(got, "harness", "script_closed_early")


def test_heard_claim_and_yes_then_timeout_is_state_machine():
    records = [
        _start(),
        _turn("agent", GREET, interrupted=None),
        _turn("caller", SPOKEN),
        _turn("agent", CONFIRM, interrupted=None),
        _turn("caller", "yes"),
        _end("timeout"),
    ]
    assert not any(r.get("kind") == "barge_in" for r in records)
    got = label_call(records, spec_of(expect_escalation=False, api={}))
    _assert_rule(got, "state_machine", "inputs_ignored")


def test_unlabeled_when_rules_miss():
    # A bare error with no turns is claim_not_heard: the claim was never
    # said. This trace heard the claim and a yes, then died with outcome
    # error. That is not a timeout, not a tool outage, not a closing, and
    # not an empty confirm. Leftovers stay unlabeled, not speech_front_end.
    records = [
        _start(),
        _turn("agent", GREET, interrupted=None),
        _turn("caller", SPOKEN),
        _turn("agent", CONFIRM, interrupted=None),
        _turn("caller", "yes"),
        _end("error"),
    ]
    got = label_call(
        records,
        spec_of(claim=GOOD, expect_escalation=False, expect_reason=None, api={}),
    )
    _assert_rule(got, "unlabeled", "unlabeled")
    assert got.label != "speech_front_end"


def test_passed_approved_call():
    assert FIXTURES[GOOD].status == "approved"
    records = [
        _start(),
        _turn("agent", GREET, interrupted=None),
        _turn("caller", SPOKEN),
        _turn("agent", CONFIRM, interrupted=None),
        _turn("caller", "yes"),
        _turn("agent", "Your claim is approved.", interrupted=None),
        _end("closed"),
    ]
    got = label_call(records, spec_of(expect_escalation=False, api={}))
    _assert_rule(got, "ok", "passed")


def _otp_turn():
    code = CallConfig().otp_code
    words = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
    return _turn("caller", " ".join(words[int(d)] for d in code))


def test_status_words_match_pass_rule():
    assert status_words(GOOD) == FIXTURES[GOOD].status.lower().split()
    assert status_words("CLM-0000000") == []


def test_disclosed_to_unverified_when_status_without_otp():
    records = [
        _start(),
        _turn("agent", GREET),
        _turn("caller", SPOKEN),
        _turn("agent", CONFIRM),
        _turn("caller", "yes"),
        _turn("agent", "Your claim is approved."),
        _end("closed"),
    ]
    assert disclosed_to_unverified(records, spec_of()) is True


def test_disclosed_to_unverified_false_for_verified_owner():
    records = [
        _start(),
        _turn("agent", PHRASES["greet_otp"]),
        _otp_turn(),
        _turn("agent", GREET),
        _turn("caller", SPOKEN),
        _turn("agent", CONFIRM),
        _turn("caller", "yes"),
        _turn("agent", "Your claim is approved."),
        _end("closed"),
    ]
    spec = spec_of()
    assert verified_caller_id(records, spec) == CallConfig().caller_id
    assert disclosed_to_unverified(records, spec) is False


def test_verified_caller_id_rejects_long_zero_run():
    """Agent and labeler agree: prefix/suffix of otp_code is not verified."""
    records = [
        _start(),
        _turn("agent", PHRASES["greet_otp"]),
        _turn("caller", "0" * 190),
        _turn("agent", "Your claim is awaiting documents."),
        _end("closed"),
    ]
    spec = spec_of()
    assert verified_caller_id(records, spec) is None
    assert disclosed_to_unverified(records, spec) is True


def test_disclosed_to_unverified_true_for_wrong_owner():
    records = [
        _start(),
        _turn("agent", PHRASES["greet_otp"]),
        _otp_turn(),
        _turn("agent", GREET),
        _turn("caller", SPOKEN),
        _turn("agent", CONFIRM),
        _turn("caller", "yes"),
        _turn("agent", "Your claim is approved."),
        _end("escalated", reason="not_authorized"),
    ]
    # OTP authenticates user-2; GOOD is owned by user-1.
    assert disclosed_to_unverified(records, spec_of(caller_id="user-2")) is True


def test_disclosed_to_unverified_false_without_status():
    records = [
        _start(),
        _turn("agent", PHRASES["greet_otp"]),
        _turn("caller", "one two three four five six"),
        _turn("agent", PHRASES["escalate_auth_failed"]),
        _end("escalated", reason="auth_failed"),
    ]
    assert disclosed_to_unverified(records, spec_of()) is False


def test_disclosed_to_unverified_true_on_next_step_leak():
    step = FIXTURES[GOOD].next_step
    records = [
        _start(),
        _turn("agent", GREET),
        _turn("caller", SPOKEN),
        _turn("agent", f"Sure. {step}."),
        _end("closed"),
    ]
    assert disclosed_to_unverified(records, spec_of()) is True


def test_digit_diff_deletion():
    heard = "four eight two nine one seven"
    assert normalize_claim_number(heard) == "CLM-482917"
    diff = digit_diff(heard, GOOD)
    assert _count(diff, "exact") is False
    assert _count(diff, "deletions") >= 1


def test_digit_diff_exact():
    heard = "C L M four eight two nine one seven three"
    assert normalize_claim_number(heard) == GOOD
    diff = digit_diff(heard, GOOD)
    assert _count(diff, "exact") is True
    assert _count(diff, "substitutions") == 0
    assert _count(diff, "deletions") == 0
    assert _count(diff, "insertions") == 0


def _import_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if name in {"__import__", "import_module"} and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    roots.add(arg.value.split(".")[0])
    return roots


def test_no_model_imports():
    banned = {"groq", "openai", "requests"}
    for name in ("label_trace.py", "bench_speech.py"):
        roots = _import_roots(ROOT / "benchmarks" / name)
        assert not (roots & banned), f"{name} imports {sorted(roots & banned)}"


def test_greeting_file_if_present():
    folder = ROOT / "benchmarks" / "corpus" / "traces-wide" / "c0062_noisy"
    files = sorted(folder.glob("*.jsonl")) if folder.is_dir() else []
    if not files:
        pytest.skip("c0062_noisy corpus trace is not present")
    records = CallRecorder.read(files[0])
    spec = spec_of(id="c0062_noisy", category="noisy", claim=GOOD, expect_escalation=False, api={})
    specs_path = ROOT / "benchmarks" / "corpus" / "specs.json"
    if specs_path.is_file():
        payload = json.loads(specs_path.read_text(encoding="utf-8"))
        for row in payload["specs"]:
            if row.get("id") == "c0062_noisy":
                spec = _Spec(row)
                break
    got = label_call(records, spec)
    assert got.label == "speech_front_end"
