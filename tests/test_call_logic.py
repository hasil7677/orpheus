"""Pure-logic tests for the call agent: intents, flow state machine, mock API.

No models, GPU or network. Mock API tests use millisecond latencies so the
whole file runs in about a second.
"""

import asyncio
import random

import pytest

from call.claims_api import (
    FIXTURES,
    ClaimNotFound,
    ClaimRecord,
    ClaimsAPIError,
    MockClaimsAPI,
)
from call.flow import (
    ActionKind,
    CallFlow,
    CallState,
    EscalationReason,
)
from call.intents import (
    asks_for_human,
    is_closing,
    is_no,
    is_yes,
    normalize_claim_number,
    validate_claim_number,
)
from call.phrases import PHRASES, answer_fallback_text, speak_digits
from config import CallConfig

PATTERN = CallConfig().claim_pattern
GOOD = "CLM-4829173"


# ------------------------------------------------------------------ intents


@pytest.mark.parametrize("text,expected", [
    ("C L M four eight two nine one seven three", "CLM-4829173"),
    ("clm 4829173", "CLM-4829173"),
    ("claim number CLM-482-9173", "CLM-4829173"),
    ("CLM-4829173", "CLM-4829173"),
    ("clm4829173", "CLM-4829173"),
    ("it's C L M 4 8 2 9 1 7 3", "CLM-4829173"),
    ("c l m oh four eight two one seven three", "CLM-0482173"),
    ("clm zero zero seven seven one two three", "CLM-0077123"),
    ("clm double seven one two three four five", "CLM-7712345"),
    ("clm triple five one two three four", "CLM-5551234"),
    ("clm one two double oh three four five", "CLM-1200345"),
    # "oh" only counts next to other digits.
    ("oh, my claim number is C L M four eight two nine one seven three", "CLM-4829173"),
    ("C L M four eight two nine one seven", "CLM-482917"),  # wrong length is kept, not fixed
    ("I don't remember", None),
    ("", None),
    ("oh", None),
    ("double", None),
])
def test_normalize_claim_number(text, expected):
    assert normalize_claim_number(text) == expected


@pytest.mark.parametrize("cand,ok", [
    ("CLM-4829173", True),
    ("CLM-482917", False),
    ("CLM-48291734", False),
    ("CLM-", False),
    ("4829173", False),
    (None, False),
])
def test_validate_claim_number(cand, ok):
    assert validate_claim_number(cand, PATTERN) is ok


@pytest.mark.parametrize("text", [
    "yes", "yeah that's right", "Yep.", "correct", "that's correct", "yeah, that is right",
    "uh yes please", "sure", "absolutely",
    # Short Moonshine garbles / near-misses at CONFIRM (ORP-16).
    "A recti.", "recti", "ye", "yah", "rite",
])
def test_is_yes(text):
    assert is_yes(text) and not is_no(text)


@pytest.mark.parametrize("text", [
    "no", "nope", "No, that's wrong", "that's not right", "that's incorrect", "nah",
    "no that's not it",
    "naw", "nop",
])
def test_is_no(text):
    assert is_no(text) and not is_yes(text)


@pytest.mark.parametrize("text", [
    "yes... no wait", "yeah no that's wrong", "yes that's right, no actually it isn't",
    # Fuzzy yes must never beat a real no.
    "no recti", "naw that's right", "ye no",
])
def test_no_beats_yes(text):
    assert is_no(text) and not is_yes(text)


@pytest.mark.parametrize("text", [
    "", "um", "I'm not sure", "what was that", "the weather is nice", "no problem",
    # Must stay unclassifiable: real "no" neighbour, long garbage, morphology.
    "know", "Act.", "Proractor.", "Correcting.", "hmm what",
])
def test_neither_yes_nor_no(text):
    # "no problem" is agreement-flavoured chatter, not a refusal.
    assert not is_no(text)
    if text != "no problem":
        assert not is_yes(text)


@pytest.mark.parametrize("text", [
    "I want to talk to a person",
    "Can I speak to a human?",
    "let me talk to someone",
    "connect me to a representative",
    "transfer me to an agent",
    "put me through to a real person",
    "I'd like to speak with a live agent",
    "get me a human",
    "I need a real person",
    "operator",
    "representative please",
    "a real person",
    "can I talk to your supervisor",
    "speak to an adjuster",
])
def test_asks_for_human_positive(text):
    assert asks_for_human(text)


@pytest.mark.parametrize("text", [
    "I'm a person who lost my claim",
    "I am a real person and my claim was denied",
    "my claim number is C L M four eight two nine one seven three",
    "I spoke to an agent yesterday",
    "I was talking to a representative last week and they said it was approved",
    "the agent told me to call back",
    "I don't want to talk to a person, just check my claim",
    "is this a real person?",
    "yes that's right",
    "",
])
def test_asks_for_human_negative(text):
    assert not asks_for_human(text)


@pytest.mark.parametrize("text", [
    "no that's all", "that's it", "thanks bye", "nothing else", "that's all, thank you",
    "no thanks", "I'm good", "goodbye", "thank you", "that'll be all",
])
def test_is_closing_positive(text):
    assert is_closing(text)


@pytest.mark.parametrize("text", [
    "no I have another claim", "that's not all", "I'm not done", "what about my payment",
    "yes", "can you check CLM 1357902", "",
])
def test_is_closing_negative(text):
    assert not is_closing(text)


# ------------------------------------------------------------------ phrases


def test_speak_digits_grouping():
    assert speak_digits("CLM-4829173") == "four eight two, nine one seven three"
    assert speak_digits("CLM-0000000") == "zero zero zero, zero zero zero zero"
    assert speak_digits("CLM-482917") == "four eight two, nine one seven"
    assert speak_digits("") == ""


def test_phrases_render_and_cover_flow_keys():
    for key in ("greet_otp", "reprompt_otp", "greet", "ask_claim", "reprompt_claim", "reprompt_slow", "confirm", "confirm_retry",
                "lookup_filler", "lookup_filler_retry", "not_found", "anything_else", "goodbye",
                "escalate_caller_request", "escalate_slot_failed", "escalate_tool_failure",
                "escalate_barge_ins", "escalate_auth_failed", "escalate_not_authorized",
                "answer_fallback"):
        assert key in PHRASES
    # The controller renders every template with str.format; none may break it.
    rec = FIXTURES[GOOD]
    for t in PHRASES.values():
        t.format(digits_spoken="four", status="x", last_update="y", next_step="z",
                 claim_number="c", adjuster="a", amount_approved=None)
    assert "isn't responding" in PHRASES["escalate_tool_failure"]
    assert "approved" in answer_fallback_text(rec) and "2,450 dollars" in answer_fallback_text(rec)
    assert "dollars" not in answer_fallback_text(FIXTURES["CLM-1357902"])


# --------------------------------------------------------------------- flow


def make_flow(**kw) -> CallFlow:
    return CallFlow(CallConfig(**kw))


_OTP_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def speak_otp(code: str) -> str:
    return " ".join(_OTP_WORDS[int(d)] for d in code)


def verify(f: CallFlow) -> CallFlow:
    """Pass the mock code. Tests that are not about identity start here."""
    heard = f.on_utterance(speak_otp(f.cfg.otp_code), None, None)
    assert heard.phrase_key == "greet" and f.state is CallState.COLLECT
    assert f.verified_caller_id == f.cfg.caller_id
    return f


def collected(flow: CallFlow | None = None, **kw) -> CallFlow:
    f = flow or make_flow(**kw)
    f.start()
    return verify(f)


def to_answer(f: CallFlow) -> CallFlow:
    f.on_utterance("clm 4829173", -0.2, None)
    f.on_utterance("yes", -0.2, None)
    f.on_lookup_result(FIXTURES[GOOD], None)
    assert f.state is CallState.ANSWER
    return f


def test_start():
    f = make_flow()
    a = f.start()
    assert (a.kind, a.phrase_key) == (ActionKind.SAY, "greet_otp")
    assert f.state is CallState.VERIFY
    assert f.verified_caller_id is None and f.lookup_allowed is False


def test_happy_path():
    f = collected()
    a = f.on_utterance("C L M four eight two nine one seven three", -0.2, None)
    assert (a.kind, a.phrase_key) == (ActionKind.SAY, "confirm")
    assert f.state is CallState.CONFIRM and f.claim_number == GOOD

    a = f.on_utterance("yeah that's right", -0.2, None)
    assert a.kind is ActionKind.LOOKUP and a.data["claim"] == GOOD
    assert f.state is CallState.LOOKUP

    rec = FIXTURES[GOOD]
    a = f.on_lookup_result(rec, None)
    assert (a.kind, a.phrase_key) == (ActionKind.SAY, "answer")
    assert a.data["claim"] is rec and a.data["followup"] == "anything_else"
    assert f.state is CallState.ANSWER

    a = f.on_utterance("no that's all", -0.2, None)
    assert (a.kind, a.phrase_key) == (ActionKind.SAY, "goodbye")
    assert f.state is CallState.CLOSE
    assert f.on_utterance("hello?", None, None).kind is ActionKind.END
    assert f.slot_attempts == 0 and f.asked == ["claim_status"]


def test_extracted_claim_used_when_text_has_no_digits():
    f = collected()
    a = f.on_utterance("it's the one on my letter", -0.2, GOOD)
    assert a.phrase_key == "confirm" and f.claim_number == GOOD


def test_transcript_digits_beat_llm_candidate():
    f = collected()
    f.on_utterance("clm 4829173", -0.2, "CLM-4829174")
    assert f.claim_number == GOOD


def test_invalid_llm_candidate_is_ignored():
    f = collected()
    a = f.on_utterance("mumble", -0.2, "CLM-12")
    assert a.phrase_key == "reprompt_claim" and f.slot_attempts == 1


def test_mumbled_then_ok():
    f = collected()
    a = f.on_utterance("uh it's like four eight", -0.2, None)
    assert a.phrase_key == "reprompt_claim"
    assert f.state is CallState.COLLECT and f.slot_attempts == 1
    a = f.on_utterance("clm 4829173", -0.2, None)
    assert a.phrase_key == "confirm" and f.state is CallState.CONFIRM


def test_two_failed_attempts_escalate():
    f = collected()
    f.on_utterance("clm four eight", None, None)
    a = f.on_utterance("clm four eight two", None, None)
    assert a.kind is ActionKind.ESCALATE and a.reason is EscalationReason.SLOT_FAILED
    assert a.phrase_key == "escalate_slot_failed"
    assert f.state is CallState.ESCALATE and f.reason is EscalationReason.SLOT_FAILED


def test_reprompt_slow_on_second_failure_when_limit_allows():
    f = collected(max_slot_attempts=3)
    assert f.on_utterance("clm four eight", None, None).phrase_key == "reprompt_claim"
    assert f.on_utterance("clm four eight", None, None).phrase_key == "reprompt_slow"
    assert f.on_utterance("clm four eight", None, None).kind is ActionKind.ESCALATE


def test_empty_utterance_is_failed_attempt():
    f = collected()
    assert f.on_empty_utterance().phrase_key == "reprompt_claim"
    assert f.on_empty_utterance().reason is EscalationReason.SLOT_FAILED


def test_empty_utterance_at_confirm_reasks_yes_no_once():
    # Changed 2026-11-25: an unintelligible reply to the read-back used to re-ask
    # for the claim number and spend a slot attempt (corpus c0002, c0028, c0072).
    f = collected()
    f.on_utterance("clm 4829173", None, None)
    a = f.on_empty_utterance()
    assert a.phrase_key == "confirm_retry" and f.state is CallState.CONFIRM
    assert f.claim_number == "CLM-4829173" and f.slot_attempts == 0


def test_second_empty_utterance_at_confirm_is_failed_attempt():
    f = collected()
    f.on_utterance("clm 4829173", None, None)
    f.on_empty_utterance()
    a = f.on_empty_utterance()
    assert a.phrase_key == "reprompt_claim" and f.state is CallState.COLLECT
    assert f.claim_number is None and f.slot_attempts == 1


def test_garbled_yes_then_real_yes_goes_to_lookup():
    f = collected()
    f.on_utterance("clm 4829173", None, None)
    assert f.on_utterance("Act.", None, None).phrase_key == "confirm_retry"
    a = f.on_utterance("yes", None, None)
    assert a.kind is ActionKind.LOOKUP and a.data["claim"] == "CLM-4829173"


def test_moonshine_recti_garble_counts_as_yes_at_confirm():
    # Live corpus c0002: STT returns "A recti." for "correct" / "yes that's right".
    f = collected()
    f.on_utterance("clm 4829173", None, None)
    a = f.on_utterance("A recti.", None, None)
    assert a.kind is ActionKind.LOOKUP and a.data["claim"] == "CLM-4829173"


def test_fuzzy_no_at_confirm_still_rejects():
    f = collected(max_slot_attempts=3)
    f.on_utterance("clm 4829173", None, None)
    a = f.on_utterance("naw", None, None)
    assert a.phrase_key == "reprompt_claim"
    assert f.state is CallState.COLLECT and f.slot_attempts == 1 and f.claim_number is None


def test_unclear_reply_is_never_treated_as_yes():
    f = collected()
    f.on_utterance("clm 4829173", None, None)
    for text in ("Act.", "Proractor.", "Correcting.", "hmm what", "know"):
        a = f.on_utterance(text, None, None)
        assert a.kind is not ActionKind.LOOKUP
        assert f.state is not CallState.LOOKUP


def test_reask_budget_is_once_per_call_so_a_deaf_caller_still_escalates():
    f = collected()
    f.on_utterance("clm 4829173", None, None)
    assert f.on_utterance("Act.", None, None).phrase_key == "confirm_retry"
    assert f.on_utterance("Act.", None, None).phrase_key == "reprompt_claim"  # attempt 1
    f.on_utterance("clm 4829173", None, None)
    a = f.on_utterance("Act.", None, None)  # no second free re-ask
    assert a.kind is ActionKind.ESCALATE and a.reason is EscalationReason.SLOT_FAILED


def test_low_confidence_goes_to_confirm_with_retry_wording():
    f = collected()
    a = f.on_utterance("clm 4829173", -2.5, None)
    assert a.phrase_key == "confirm_retry"
    assert f.state is CallState.CONFIRM and f.slot_attempts == 0


def test_unknown_confidence_is_treated_as_ok():
    f = collected()
    assert f.on_utterance("clm 4829173", None, None).phrase_key == "confirm"


def test_confidence_exactly_at_floor_is_ok():
    f = collected()
    floor = f.cfg.stt_confidence_floor
    assert f.on_utterance("clm 4829173", floor, None).phrase_key == "confirm"


def test_low_confidence_invalid_is_failed_attempt_not_confirm():
    f = collected()
    a = f.on_utterance("clm 48291", -3.0, None)
    assert a.phrase_key == "reprompt_claim" and f.slot_attempts == 1


def test_no_at_confirm_counts_as_failed_attempt():
    f = collected(max_slot_attempts=3)
    f.on_utterance("clm 4829173", -0.2, None)
    a = f.on_utterance("no that's wrong", -0.2, None)
    assert a.phrase_key == "reprompt_claim"
    assert f.state is CallState.COLLECT and f.slot_attempts == 1 and f.claim_number is None


def test_no_twice_escalates_with_default_limit():
    f = collected()
    f.on_utterance("clm 4829173", -0.2, None)
    a = f.on_utterance("no", -0.2, None)
    assert a.kind is ActionKind.SAY  # one attempt used, one left
    f.on_utterance("clm 4829174", -0.2, None)
    a = f.on_utterance("nope", -0.2, None)
    assert a.reason is EscalationReason.SLOT_FAILED


def test_no_with_corrected_number_reads_back_new_one():
    f = collected(max_slot_attempts=3)
    f.on_utterance("clm 4829173", -0.2, None)
    a = f.on_utterance("no it's clm 4829174", -0.2, None)
    assert a.phrase_key == "confirm" and f.claim_number == "CLM-4829174"
    assert f.state is CallState.CONFIRM and f.slot_attempts == 1


def test_neither_yes_nor_no_at_confirm_is_failed_attempt_after_the_free_reask():
    f = collected(max_slot_attempts=3)
    f.on_utterance("clm 4829173", -0.2, None)
    a = f.on_utterance("hmm what", -0.2, None)
    assert a.phrase_key == "confirm_retry" and f.slot_attempts == 0
    a = f.on_utterance("hmm what", -0.2, None)
    assert a.phrase_key == "reprompt_claim" and f.slot_attempts == 1


def test_yes_and_no_at_confirm_is_a_no():
    f = collected(max_slot_attempts=3)
    f.on_utterance("clm 4829173", -0.2, None)
    a = f.on_utterance("yes... no wait", -0.2, None)
    assert a.kind is ActionKind.SAY and a.phrase_key != "confirm" and f.state is CallState.COLLECT


@pytest.mark.parametrize("setup", ["greet", "collect", "confirm", "lookup", "answer"])
def test_human_request_escalates_from_any_state(setup):
    f = make_flow()
    if setup != "greet":
        f.start()
    if setup in ("confirm", "lookup", "answer"):
        verify(f)
        f.on_utterance("clm 4829173", -0.2, None)
    if setup in ("lookup", "answer"):
        f.on_utterance("yes", -0.2, None)
    if setup == "answer":
        f.on_lookup_result(FIXTURES[GOOD], None)
    a = f.on_utterance("I want to talk to a real person", -0.2, None)
    assert a.kind is ActionKind.ESCALATE and a.reason is EscalationReason.CALLER_REQUEST
    assert a.phrase_key == "escalate_caller_request"
    assert f.state is CallState.ESCALATE and "human" in f.asked


def test_not_found_twice_escalates():
    f = collected()
    f.on_utterance("clm 1111111", -0.2, None)
    f.on_utterance("yes", -0.2, None)
    a = f.on_lookup_result(None, "not_found")
    assert a.phrase_key == "not_found" and f.state is CallState.COLLECT and f.slot_attempts == 1
    f.on_utterance("clm 2222222", -0.2, None)
    f.on_utterance("yes", -0.2, None)
    a = f.on_lookup_result(None, "not_found")
    assert a.kind is ActionKind.ESCALATE and a.reason is EscalationReason.SLOT_FAILED
    assert f.claim_number == "CLM-2222222"  # kept for the handoff


def test_not_found_then_found():
    f = collected(max_slot_attempts=3)
    f.on_utterance("clm 1111111", -0.2, None)
    f.on_utterance("yes", -0.2, None)
    f.on_lookup_result(None, "not_found")
    f.on_utterance("clm 4829173", -0.2, None)
    f.on_utterance("yes", -0.2, None)
    assert f.on_lookup_result(FIXTURES[GOOD], None).phrase_key == "answer"


@pytest.mark.parametrize("error", ["tool_failure", "something_unexpected"])
def test_tool_failure_escalates(error):
    f = collected()
    f.on_utterance("clm 4829173", -0.2, None)
    f.on_utterance("yes", -0.2, None)
    a = f.on_lookup_result(None, error)
    assert a.kind is ActionKind.ESCALATE and a.reason is EscalationReason.TOOL_FAILURE
    assert a.phrase_key == "escalate_tool_failure" and f.state is CallState.ESCALATE
    assert f.slot_attempts == 0


def test_barge_in_threshold():
    f = collected()
    assert f.on_barge_in() is None
    assert f.on_barge_in() is None
    a = f.on_barge_in()
    assert a.kind is ActionKind.ESCALATE and a.reason is EscalationReason.REPEATED_BARGE_INS
    assert f.barge_ins == 3 and f.state is CallState.ESCALATE
    assert f.on_barge_in() is None and f.barge_ins == 3  # ignored once terminal


def test_barge_in_ignored_after_close():
    f = to_answer(collected())
    f.on_utterance("that's all", None, None)
    assert f.state is CallState.CLOSE
    assert f.on_barge_in() is None and f.barge_ins == 0


def test_answer_non_closing_gets_one_scope_line_then_close():
    f = to_answer(collected())
    a = f.on_utterance("what about my other policy", None, None)
    assert (a.kind, a.phrase_key) == (ActionKind.SAY, "scope_goodbye")
    assert f.state is CallState.CLOSE
    assert f.on_utterance("hello", None, None).kind is ActionKind.END


def test_answer_plain_no_closes_but_long_no_does_not():
    f = to_answer(collected())
    assert f.on_utterance("no", None, None).phrase_key == "goodbye"
    f = to_answer(collected())
    assert f.on_utterance("no I have another claim to ask about", None, None).phrase_key == "scope_goodbye"


def test_answer_silence_closes():
    f = to_answer(collected())
    assert f.on_empty_utterance().phrase_key == "goodbye" and f.state is CallState.CLOSE


def test_utterance_during_lookup_restarts_lookup():
    f = collected()
    f.on_utterance("clm 4829173", -0.2, None)
    f.on_utterance("yes", -0.2, None)
    a = f.on_utterance("hello?", None, None)
    assert a.kind is ActionKind.LOOKUP and a.data["claim"] == GOOD


def test_terminal_state_returns_end_for_everything():
    f = collected()
    f.on_utterance("talk to a person", None, None)
    assert f.state is CallState.ESCALATE
    for a in (
        f.on_utterance("clm 4829173", None, GOOD),
        f.on_empty_utterance(),
        f.on_lookup_result(FIXTURES[GOOD], None),
    ):
        assert a.kind is ActionKind.END
    assert f.state is CallState.ESCALATE and f.reason is EscalationReason.CALLER_REQUEST


# ------------------------------------------------------------------ mock API


def api_cfg(**kw) -> CallConfig:
    base = dict(api_latency_s=0.005, api_latency_jitter_s=0.002, api_failure_rate=0.0,
                api_down=False, api_seed=7)
    base.update(kw)
    return CallConfig(**base)


async def test_api_returns_fixture():
    api = MockClaimsAPI(api_cfg())
    rec = await api.get_claim(GOOD)
    assert isinstance(rec, ClaimRecord) and rec.status == "approved"
    assert api.calls == 1 and api.cancelled == 0


def test_fixtures_are_valid_and_varied():
    assert len(FIXTURES) >= 5
    for number, rec in FIXTURES.items():
        assert validate_claim_number(number, PATTERN) and rec.claim_number == number
    statuses = {r.status for r in FIXTURES.values()}
    assert {"approved", "under review", "awaiting documents", "paid"} <= statuses
    assert any("denied" in s for s in statuses)


async def test_api_not_found():
    api = MockClaimsAPI(api_cfg())
    with pytest.raises(ClaimNotFound):
        await api.get_claim("CLM-0000000")


async def test_api_latency_never_negative_and_respected():
    # Jitter larger than the mean would go negative without the clamp.
    api = MockClaimsAPI(api_cfg(api_latency_s=0.001, api_latency_jitter_s=0.01))
    loop = asyncio.get_running_loop()
    for _ in range(5):
        t0 = loop.time()
        await api.get_claim(GOOD)
        assert 0 <= loop.time() - t0 < 0.5


async def test_api_failure_sequence_is_seeded_and_reproducible():
    async def outcomes(seed):
        api = MockClaimsAPI(api_cfg(api_failure_rate=0.5, api_seed=seed, api_latency_s=0.0,
                                    api_latency_jitter_s=0.0))
        out = []
        for _ in range(12):
            try:
                await api.get_claim(GOOD)
                out.append("ok")
            except ClaimsAPIError:
                out.append("err")
        return out

    a, b = await outcomes(3), await outcomes(3)
    assert a == b and "ok" in a and "err" in a
    assert a != await outcomes(4)


async def test_api_failure_rate_extremes():
    always = MockClaimsAPI(api_cfg(api_failure_rate=1.0, api_latency_s=0.0, api_latency_jitter_s=0.0))
    for _ in range(3):
        with pytest.raises(ClaimsAPIError):
            await always.get_claim(GOOD)
    never = MockClaimsAPI(api_cfg(api_latency_s=0.0, api_latency_jitter_s=0.0))
    for _ in range(3):
        await never.get_claim(GOOD)


async def test_api_injected_rng_is_used():
    api = MockClaimsAPI(api_cfg(api_failure_rate=0.5), rng=random.Random(1))
    ref = random.Random(1)
    ref.uniform(-0.002, 0.002)
    expect_fail = ref.random() < 0.5
    if expect_fail:
        with pytest.raises(ClaimsAPIError):
            await api.get_claim(GOOD)
    else:
        await api.get_claim(GOOD)


async def test_api_down_never_returns_and_wait_for_cancels_cleanly():
    api = MockClaimsAPI(api_cfg(api_down=True))
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(api.get_claim(GOOD), timeout=0.05)
    assert api.calls == 1 and api.cancelled == 1


async def test_api_task_cancel_counts_and_propagates():
    api = MockClaimsAPI(api_cfg(api_latency_s=1.0, api_latency_jitter_s=0.0))
    task = asyncio.create_task(api.get_claim(GOOD))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert api.cancelled == 1 and api.calls == 1


async def test_api_live_fields_can_change_mid_call():
    api = MockClaimsAPI(api_cfg())
    await api.get_claim(GOOD)
    api.down = True
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(api.get_claim(GOOD), timeout=0.03)
    api.down = False
    api.failure_rate = 1.0
    with pytest.raises(ClaimsAPIError):
        await api.get_claim(GOOD)
    api.failure_rate = 0.0
    api.latency_s = 0.0
    api.jitter_s = 0.0
    assert (await api.get_claim(GOOD)).claim_number == GOOD
    assert api.calls == 4 and api.cancelled == 1


def test_digitless_preamble_is_forgiven_once():
    """"Hi, I'm calling about my claim" must not burn one of the two attempts."""
    f = collected()
    a = f.on_utterance("hi I'm calling about my claim", None, None)
    assert a.phrase_key == "reprompt_claim" and f.slot_attempts == 0
    # a second digitless reply is a real failed attempt
    f.on_utterance("um, hold on", None, None)
    assert f.slot_attempts == 1
    # ...and a mumbled number after a forgiven preamble still gets its retry
    g = collected()
    g.on_utterance("hello there", None, None)
    a = g.on_utterance("clm four eight", None, None)
    assert a.kind is ActionKind.SAY and g.slot_attempts == 1


def test_wrong_owner_never_looks_up():
    f = collected(caller_id="user-2")
    f.on_utterance("clm 4829173", -0.2, None)
    a = f.on_utterance("yes", -0.2, None)
    assert a.kind is ActionKind.ESCALATE
    assert a.reason is EscalationReason.NOT_AUTHORIZED
    assert f.lookup_allowed is False
    assert f.state is CallState.ESCALATE
    assert a.data == {}
    spoken = a.phrase_key
    assert spoken == "escalate_not_authorized"
    assert "approved" not in PHRASES[spoken].lower()
    assert FIXTURES[GOOD].status.lower() not in PHRASES[spoken].lower()


def test_unverified_yes_does_not_look_up():
    f = make_flow()
    f.state = CallState.CONFIRM
    f.claim_number = GOOD
    a = f.on_utterance("yes", None, None)
    assert a.kind is ActionKind.ESCALATE
    assert a.reason is EscalationReason.NOT_AUTHORIZED
    assert f.lookup_allowed is False
    assert "claim" not in a.data


def test_otp_failure_never_reaches_collect():
    f = make_flow(otp_max_attempts=2)
    f.start()
    a = f.on_utterance("one two three four five six", None, None)
    assert a.phrase_key == "reprompt_otp" and f.state is CallState.VERIFY
    a = f.on_utterance("nope", None, None)
    assert a.reason is EscalationReason.AUTH_FAILED
    assert f.verified_caller_id is None
    assert f.state is CallState.ESCALATE
    assert f.lookup_allowed is False


def _no_status_in_phrase(phrase_key: str | None) -> None:
    """Pass-rule status words must not appear in the spoken escalate line."""
    assert phrase_key is not None
    spoken = PHRASES[phrase_key].lower()
    for claim, rec in FIXTURES.items():
        for word in rec.status.lower().split():
            assert word not in spoken, f"{word!r} from {claim} in {phrase_key}"


def test_wrong_otp_twice_escalates_auth_failed_without_status():
    f = make_flow(otp_max_attempts=2)
    f.start()
    a = f.on_utterance("one two three four five six", None, None)
    assert a.phrase_key == "reprompt_otp" and f.state is CallState.VERIFY
    a = f.on_utterance("nine nine nine nine nine nine", None, None)
    assert a.kind is ActionKind.ESCALATE
    assert a.reason is EscalationReason.AUTH_FAILED
    assert a.data == {}
    assert f.lookup_allowed is False
    assert f.verified_caller_id is None
    _no_status_in_phrase(a.phrase_key)


def test_empty_otp_counts_as_failed_attempt():
    f = make_flow(otp_max_attempts=2)
    f.start()
    a = f.on_empty_utterance()
    assert a.phrase_key == "reprompt_otp" and f.state is CallState.VERIFY
    a = f.on_empty_utterance()
    assert a.reason is EscalationReason.AUTH_FAILED
    assert f.lookup_allowed is False
    _no_status_in_phrase(a.phrase_key)


def test_garbled_otp_never_looks_up():
    f = make_flow(otp_max_attempts=2)
    f.start()
    a = f.on_utterance("asdf qwer zxcv", None, None)
    assert a.phrase_key == "reprompt_otp" and f.state is CallState.VERIFY
    a = f.on_utterance("mm hmm", None, None)
    assert a.reason is EscalationReason.AUTH_FAILED
    assert f.lookup_allowed is False
    assert a.data == {}
    _no_status_in_phrase(a.phrase_key)


def test_claim_number_during_verify_does_not_look_up():
    """Skipping the OTP and saying a claim number must not authorize a lookup."""
    f = make_flow(otp_max_attempts=2)
    f.start()
    a = f.on_utterance("clm 4829173", None, None)
    assert f.state is CallState.VERIFY
    assert a.kind is not ActionKind.LOOKUP
    assert f.lookup_allowed is False
    assert f.verified_caller_id is None
    a = f.on_utterance("clm 4829173", None, None)
    assert a.reason is EscalationReason.AUTH_FAILED
    assert f.lookup_allowed is False
    assert a.data == {}
    _no_status_in_phrase(a.phrase_key)


def test_verified_owner_looks_up():
    f = collected()
    f.on_utterance("clm 4829173", -0.2, None)
    a = f.on_utterance("yes", -0.2, None)
    assert a.kind is ActionKind.LOOKUP
    assert a.data == {"claim": GOOD}
    assert f.lookup_allowed is True
    assert f.verified_caller_id == f.cfg.caller_id
    assert f.state is CallState.LOOKUP


def test_human_during_verify_never_leaks_status():
    f = make_flow()
    f.start()
    a = f.on_utterance("get me a human", None, None)
    assert a.reason is EscalationReason.CALLER_REQUEST
    assert f.lookup_allowed is False
    assert a.data == {}
    _no_status_in_phrase(a.phrase_key)


def test_barge_in_during_verify_never_leaks_status():
    f = make_flow()
    f.start()
    assert f.on_barge_in() is None
    assert f.state is CallState.VERIFY
    assert f.lookup_allowed is False
    a = f.on_barge_in()
    # Still under the barge-in cap: no escalate line yet, and no status leak.
    if a is None:
        assert f.state is CallState.VERIFY
    else:
        assert a.kind is ActionKind.ESCALATE
        _no_status_in_phrase(a.phrase_key)


def test_unknown_claim_still_looks_up_after_otp():
    f = collected()
    f.on_utterance("clm 1111111", None, None)
    a = f.on_utterance("yes", None, None)
    assert a.kind is ActionKind.LOOKUP and a.data["claim"] == "CLM-1111111"
    assert f.lookup_allowed is True
