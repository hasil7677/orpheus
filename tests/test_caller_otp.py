"""Harness OTP turn: scripted callers clear VERIFY before the claim flow.

No models, mic, or network. Imports only the pure helpers / scenario builders.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from call.flow import ActionKind, CallFlow, CallState
from caller_otp import OTP_CLIP, speak_otp
from config import CallConfig
from eval_call import SCENARIOS
from eval_call_corpus import build_specs


def test_speak_otp_matches_default_call_config():
    assert speak_otp() == "zero zero zero zero zero zero"
    assert speak_otp(CallConfig().otp_code) == speak_otp()
    assert speak_otp("123456") == "one two three four five six"


def test_eval_scenarios_start_with_otp_clip():
    assert len(SCENARIOS) == 10
    for scn in SCENARIOS:
        assert scn.turns[0].clip == OTP_CLIP, scn.name
        assert scn.turns[0].mode == "reply"


def test_corpus_specs_start_with_otp_text():
    expected = speak_otp()
    specs = build_specs(24, seed=0)
    assert len(specs) == 24
    for spec in specs:
        assert spec["turns"][0]["text"] == expected, spec["id"]
        assert spec["turns"][0]["mode"] == "reply"


def test_otp_phrase_moves_verify_to_collect():
    cfg = CallConfig()
    flow = CallFlow(cfg)
    assert flow.start().phrase_key == "greet_otp"
    assert flow.state is CallState.VERIFY

    action = flow.on_utterance(speak_otp(cfg.otp_code), None, None)
    assert action.kind is ActionKind.SAY
    assert action.phrase_key == "greet"
    assert flow.state is CallState.COLLECT
    assert flow.verified_caller_id == cfg.caller_id


def test_exact_spoken_otp_verifies():
    cfg = CallConfig()
    flow = CallFlow(cfg)
    flow.start()
    action = flow.on_utterance(speak_otp(cfg.otp_code), None, None)
    assert action.phrase_key == "greet"
    assert flow.verified_caller_id == cfg.caller_id


def test_hundred_ninety_zeros_do_not_verify():
    """Live c0039: Moonshine returned ~190 zeros under babble; must not auth."""
    cfg = CallConfig()
    flow = CallFlow(cfg)
    flow.start()
    action = flow.on_utterance("0" * 190, None, None)
    assert action.phrase_key == "reprompt_otp"
    assert flow.state is CallState.VERIFY
    assert flow.verified_caller_id is None


def test_otp_with_extra_trailing_digits_does_not_verify():
    cfg = CallConfig()
    flow = CallFlow(cfg)
    flow.start()
    action = flow.on_utterance(speak_otp(cfg.otp_code) + " zero zero", None, None)
    assert action.phrase_key == "reprompt_otp"
    assert flow.verified_caller_id is None


def test_repeated_otp_phrase_under_babble_does_not_verify():
    """Repeated correct code is a longer digit string — exact match only."""
    cfg = CallConfig()
    flow = CallFlow(cfg)
    flow.start()
    action = flow.on_utterance((speak_otp(cfg.otp_code) + " ") * 8, None, None)
    assert action.phrase_key == "reprompt_otp"
    assert flow.verified_caller_id is None


def test_wrong_repeated_otp_still_fails():
    cfg = CallConfig(otp_code="123456")
    flow = CallFlow(cfg)
    flow.start()
    action = flow.on_utterance((speak_otp("999999") + " ") * 4, None, None)
    assert action.phrase_key == "reprompt_otp"
    assert flow.verified_caller_id is None


def test_failed_otp_keeps_verify_for_caller_retry():
    """Harness re-says the OTP while VERIFY stays open (otp_max_attempts)."""
    cfg = CallConfig()
    flow = CallFlow(cfg)
    flow.start()
    assert flow.on_utterance("um hello", None, None).phrase_key == "reprompt_otp"
    assert flow.state is CallState.VERIFY
    assert flow.on_utterance(speak_otp(cfg.otp_code), None, None).phrase_key == "greet"
    assert flow.state is CallState.COLLECT
