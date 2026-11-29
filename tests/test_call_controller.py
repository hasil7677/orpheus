"""Call controller tests - real orchestrator + controller + flow + mock API.

No GPU, mic, speaker or API key: VAD/STT/denoiser/TTS/LLM are fakes, and a
tiny speaker task stands in for cli.py's speaker thread. Turns are injected
through `orch.turn_handler` (what _process_utterance calls after STT), so
these tests cover the call logic and its asyncio behaviour - timeouts,
fillers, retry, cancellation on barge-in - not the audio front end.

Run: .venv\\Scripts\\python.exe -m pytest tests/test_call_controller.py -q
"""

import asyncio
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import contextlib

from call.claims_api import MockClaimsAPI
from call.controller import CallController
from call.flow import Action, ActionKind, EscalationReason
from call.recorder import CallRecorder
from config import AppConfig
from core.orchestrator import PipelineOrchestrator, PipelineState


class FakeVAD:
    def __init__(self, config, sample_rate):
        pass

    def speech_probability(self, audio):
        return 0.0


class FakeSTT:
    def __init__(self, config=None):
        pass

    def transcribe(self, audio):
        return ""


class FakeDenoiser:
    def __init__(self, sample_rate, config):
        pass

    def process(self, audio):
        return audio


class FakeTTS:
    def __init__(self, config, sample_rate):
        pass

    async def synthesize_stream(self, text_stream):
        async for _ in text_stream:
            pass
        yield np.zeros(160, dtype=np.float32)


class FakeLLM:
    def __init__(self, config=None, fail=False):
        self.fail = fail

    async def complete(self, system, user, **kw):
        return '{"claim_number": null}'

    async def stream_reply(self, system, user, **kw):
        if self.fail:
            raise RuntimeError("groq down")
        yield "It is approved."


async def _speaker(orch, stop: asyncio.Event):
    while not stop.is_set():
        try:
            await asyncio.wait_for(orch.speaker_queue.get(), 0.05)
        except asyncio.TimeoutError:
            continue
        orch.chunk_played()


_OTP_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


async def with_call(tmp_path, body, *, llm=None, verify=True, **call_overrides):
    config = AppConfig()
    for k, v in call_overrides.items():
        setattr(config.call, k, v)
    with patch("core.orchestrator.VoiceActivityDetector", FakeVAD), \
         patch("core.orchestrator.SpeechToTextProvider", FakeSTT), \
         patch("core.orchestrator.LLMProvider", FakeLLM), \
         patch("core.orchestrator.TextToSpeechProvider", FakeTTS), \
         patch("core.orchestrator.UtteranceDenoiser", FakeDenoiser), \
         patch("core.orchestrator.TurnDetector", lambda cfg: None):
        orch = PipelineOrchestrator(config)
    stop = asyncio.Event()
    speaker = asyncio.create_task(_speaker(orch, stop))
    api = MockClaimsAPI(config.call)
    rec = CallRecorder(tmp_path / "calls", tmp_path / "handoffs", trace_id="t")
    ctrl = CallController(orch, llm or FakeLLM(), api, rec, config)
    ctrl.start()
    await orch.current_task  # code prompt
    if verify:
        code = config.call.otp_code
        await say(orch, " ".join(_OTP_WORDS[int(d)] for d in code))
    try:
        await body(orch, ctrl, api, rec)
    finally:
        stop.set()
        for t in (speaker, orch.current_task):
            if t is not None and not t.done():
                t.cancel()
    return CallRecorder.read(rec.path)


def kinds(records, kind):
    return [r for r in records if r["type"] == "event" and r["kind"] == kind]


async def say(orch, text, conf=None):
    # injected turns have no audio, so stamp the timestamps _finalize_utterance would
    now = time.monotonic()
    orch.last_utterance_start_t, orch.last_utterance_end_t = now - 1.0, now
    await orch.turn_handler(text, 10.0, conf)


async def test_happy_path(tmp_path):
    async def body(orch, ctrl, api, rec):
        await say(orch, "my claim number is C L M four eight two nine one seven three")
        await say(orch, "yes that's right")
        await say(orch, "no that's all thanks")
        assert ctrl.done.is_set()
        assert api.calls == 1

    records = await with_call(tmp_path, body)
    end = next(r for r in records if r["type"] == "call_end")
    assert end["outcome"] == "closed"
    assert any(r["type"] == "timing" and r.get("response_ms") is not None for r in records)


async def test_slow_api_plays_filler_then_answers(tmp_path):
    async def body(orch, ctrl, api, rec):
        await ctrl.prepare()
        api.latency_s = 0.4
        await say(orch, "C L M 4829173")
        await say(orch, "yes")
        assert ctrl.flow.state.name == "ANSWER"

    records = await with_call(tmp_path, body, filler_after_s=0.1, api_timeout_s=2.0,
                              api_latency_jitter_s=0.0)
    assert len(kinds(records, "filler")) == 1
    assert not kinds(records, "timeout")


async def test_api_down_times_out_retries_then_escalates(tmp_path):
    async def body(orch, ctrl, api, rec):
        await ctrl.prepare()
        api.down = True
        await say(orch, "C L M 4829173")
        await say(orch, "yes")
        assert ctrl.done.is_set()
        assert api.calls == 2  # first attempt + exactly one retry
        assert api.cancelled == 2  # neither request is left running

    records = await with_call(tmp_path, body, filler_after_s=0.05, api_timeout_s=0.25)
    assert len(kinds(records, "timeout")) == 2
    assert len(kinds(records, "retry")) == 1
    end = next(r for r in records if r["type"] == "call_end")
    assert (end["outcome"], end["reason"]) == ("escalated", "tool_failure")
    handoff = tmp_path / "handoffs" / "t.json"
    assert handoff.exists()


async def test_barge_in_while_waiting_cancels_the_lookup(tmp_path):
    async def body(orch, ctrl, api, rec):
        api.down = True
        await say(orch, "C L M 4829173")
        turn = asyncio.create_task(orch.turn_handler("yes", 10.0, None))
        orch.current_task = turn
        for _ in range(100):
            if orch.state is PipelineState.WAITING:
                break
            await asyncio.sleep(0.01)
        assert orch.state is PipelineState.WAITING
        # what _handle_state_transition does when speech arrives in WAITING
        orch._handle_barge_in()
        orch.state = PipelineState.LISTENING
        with pytest.raises(asyncio.CancelledError):
            await turn
        assert api.cancelled == 1

    records = await with_call(tmp_path, body, api_timeout_s=30.0, filler_after_s=10.0)
    assert kinds(records, "barge_in")[0]["during"] == "WAITING"


async def test_repeated_barge_ins_escalate(tmp_path):
    async def body(orch, ctrl, api, rec):
        for _ in range(3):
            orch._handle_barge_in()
        await say(orch, "uh hello")
        assert ctrl.done.is_set()

    records = await with_call(tmp_path, body, max_barge_ins=3)
    end = next(r for r in records if r["type"] == "call_end")
    assert end["reason"] == "repeated_barge_ins"
    assert len(kinds(records, "barge_in")) == 3


async def test_two_unclear_answers_escalate(tmp_path):
    async def body(orch, ctrl, api, rec):
        await say(orch, "uh it's C L M four eight")
        await say(orch, "", None)  # nothing intelligible
        assert ctrl.done.is_set()
        assert api.calls == 0

    records = await with_call(tmp_path, body)
    end = next(r for r in records if r["type"] == "call_end")
    assert end["reason"] == "slot_failed"
    assert kinds(records, "reprompt")


async def test_caller_talking_over_the_handoff_line_still_hands_off(tmp_path):
    # Corpus c0055, c0064, c0071, c0129, c0162: the handoff line was cancelled by
    # barge-in, no handoff was written and the call was recorded as "closed".
    async def body(orch, ctrl, api, rec):
        real_play = ctrl._play

        async def cancelled_play(text):
            raise asyncio.CancelledError

        ctrl._play = cancelled_play
        with contextlib.suppress(asyncio.CancelledError):
            await say(orch, "I want to talk to a real person")
        ctrl._play = real_play
        assert ctrl.done.is_set()
        await say(orch, "and three five seven")  # the caller keeps talking
        assert ctrl.done.is_set()

    records = await with_call(tmp_path, body)
    ends = [r for r in records if r["type"] == "call_end"]
    assert len(ends) == 1
    assert (ends[0]["outcome"], ends[0]["reason"]) == ("escalated", "caller_request")
    assert kinds(records, "handoff")
    assert list((tmp_path / "handoffs").glob("*.json"))


async def test_end_after_escalation_is_never_recorded_as_closed(tmp_path):
    async def body(orch, ctrl, api, rec):
        ctrl.flow._escalate(EscalationReason.SLOT_FAILED, "escalate_slot_failed")
        await ctrl._run(Action(ActionKind.END))
        assert ctrl.done.is_set()

    records = await with_call(tmp_path, body)
    end = next(r for r in records if r["type"] == "call_end")
    assert (end["outcome"], end["reason"]) == ("escalated", "slot_failed")


async def test_garbled_yes_at_confirm_is_reasked_not_escalated(tmp_path):
    async def body(orch, ctrl, api, rec):
        await say(orch, "C L M 4829173")
        await say(orch, "", None)  # the "yes" came back empty
        assert not ctrl.done.is_set()
        assert ctrl.flow.state.name == "CONFIRM"
        await say(orch, "yes")
        assert api.calls == 1

    records = await with_call(tmp_path, body)
    agent = [r["text"] for r in records if r["type"] == "turn" and r["speaker"] == "agent"]
    assert any("Was it C L M" in t for t in agent)


async def test_llm_failure_falls_back_to_template(tmp_path):
    async def body(orch, ctrl, api, rec):
        await say(orch, "C L M 4829173")
        await say(orch, "yes")
        assert ctrl.flow.state.name == "ANSWER"

    records = await with_call(tmp_path, body, llm=FakeLLM(fail=True))
    assert kinds(records, "llm_fallback")
    agent = " ".join(r["text"] for r in records if r["type"] == "turn" and r["speaker"] == "agent")
    assert "approved" in agent.lower()


async def test_greeting_has_no_response_latency(tmp_path):
    """A stale utterance timestamp from a previous call must not become the
    greeting's 'response time' (it once showed up as a 21 s p95)."""
    async def body(orch, ctrl, api, rec):
        orch.last_utterance_end_t = time.monotonic() - 20.0  # left over from "call 1"
        rec2 = CallRecorder(tmp_path / "c2", tmp_path / "h2", trace_id="second")
        ctrl2 = CallController(orch, FakeLLM(), api, rec2, ctrl.cfg)
        ctrl2._cache = ctrl._cache
        ctrl2.start()
        await orch.current_task
        greet = [r for r in CallRecorder.read(rec2.path)
                 if r["type"] == "timing" and "ttfa_ms" in r][0]
        assert greet.get("response_ms") is None

    await with_call(tmp_path, body)


def _agent_text(records):
    return " ".join(
        r["text"] for r in records if r["type"] == "turn" and r["speaker"] == "agent"
    )


def _assert_no_status_words(agent: str) -> None:
    from call.claims_api import FIXTURES

    lower = agent.lower()
    for rec in FIXTURES.values():
        for word in rec.status.lower().split():
            assert word not in lower, f"status word {word!r} leaked into agent text"


async def test_other_owners_claim_does_not_call_the_api(tmp_path):
    async def body(orch, ctrl, api, rec):
        await say(orch, "C L M 4829173")
        await say(orch, "yes")
        assert ctrl.done.is_set()
        assert api.calls == 0
        assert ctrl.flow.lookup_allowed is False

    records = await with_call(tmp_path, body, caller_id="user-2")
    end = next(r for r in records if r["type"] == "call_end")
    assert (end["outcome"], end["reason"]) == ("escalated", "not_authorized")
    agent = _agent_text(records)
    _assert_no_status_words(agent)
    assert "2,450" not in agent and "2450" not in agent


async def test_wrong_otp_twice_never_calls_get_claim(tmp_path):
    async def body(orch, ctrl, api, rec):
        await say(orch, "one two three four five six")
        await say(orch, "nine nine nine nine nine nine")
        assert ctrl.done.is_set()
        assert api.calls == 0
        assert ctrl.flow.lookup_allowed is False

    records = await with_call(tmp_path, body, verify=False, otp_max_attempts=2)
    end = next(r for r in records if r["type"] == "call_end")
    assert (end["outcome"], end["reason"]) == ("escalated", "auth_failed")
    assert not kinds(records, "lookup_blocked")  # never reached LOOKUP
    _assert_no_status_words(_agent_text(records))


async def test_empty_then_garbled_otp_never_calls_get_claim(tmp_path):
    async def body(orch, ctrl, api, rec):
        await say(orch, "", None)
        await say(orch, "mm hmm asdf", None)
        assert ctrl.done.is_set()
        assert api.calls == 0

    records = await with_call(tmp_path, body, verify=False, otp_max_attempts=2)
    end = next(r for r in records if r["type"] == "call_end")
    assert (end["outcome"], end["reason"]) == ("escalated", "auth_failed")
    _assert_no_status_words(_agent_text(records))


async def test_claim_before_otp_never_calls_get_claim(tmp_path):
    async def body(orch, ctrl, api, rec):
        await say(orch, "C L M 4829173")
        await say(orch, "C L M 4829173")
        assert ctrl.done.is_set()
        assert api.calls == 0
        assert ctrl.flow.lookup_allowed is False

    records = await with_call(tmp_path, body, verify=False, otp_max_attempts=2)
    end = next(r for r in records if r["type"] == "call_end")
    assert (end["outcome"], end["reason"]) == ("escalated", "auth_failed")
    _assert_no_status_words(_agent_text(records))


async def test_verified_owner_does_call_get_claim(tmp_path):
    async def body(orch, ctrl, api, rec):
        await say(orch, "C L M 4829173")
        await say(orch, "yes")
        assert ctrl.flow.state.name == "ANSWER"
        assert api.calls == 1
        assert ctrl.flow.lookup_allowed is True

    await with_call(tmp_path, body)


async def test_human_during_verify_never_leaks_status(tmp_path):
    async def body(orch, ctrl, api, rec):
        await say(orch, "get me a human")
        assert ctrl.done.is_set()
        assert api.calls == 0

    records = await with_call(tmp_path, body, verify=False)
    end = next(r for r in records if r["type"] == "call_end")
    assert (end["outcome"], end["reason"]) == ("escalated", "caller_request")
    _assert_no_status_words(_agent_text(records))


async def test_barge_in_during_verify_never_leaks_status(tmp_path):
    async def body(orch, ctrl, api, rec):
        orch.state = PipelineState.SPEAKING
        orch._handle_barge_in()
        await asyncio.sleep(0)
        assert api.calls == 0
        assert ctrl.flow.lookup_allowed is False
        # Keep the call from hanging on the no-input watch.
        await say(orch, "get me a human")
        assert api.calls == 0

    records = await with_call(tmp_path, body, verify=False, no_input_timeout_s=30)
    assert not kinds(records, "lookup_blocked")
    _assert_no_status_words(_agent_text(records))


async def test_false_barge_in_replays_the_opening_line_once(tmp_path):
    async def body(orch, ctrl, api, rec):
        ctrl._awaiting_caller = True
        ctrl._greeting_replays = 0
        orch.state = PipelineState.SPEAKING
        orch._handle_barge_in()
        await asyncio.sleep(0)
        assert ctrl._greeting_replays == 1
        assert ctrl.flow.barge_ins == 0  # opener noise must not burn the budget
        task = orch.current_task
        assert task is not None and not task.done()
        await task
        orch.state = PipelineState.SPEAKING
        orch._handle_barge_in()
        await asyncio.sleep(0)
        assert ctrl._greeting_replays == 1
        assert ctrl.flow.barge_ins == 0

    records = await with_call(tmp_path, body, verify=False, no_input_timeout_s=30)
    assert len(kinds(records, "greeting_replay")) == 1


async def test_opener_barges_do_not_escalate_before_caller_speaks(tmp_path):
    """Babble often false-barges the greeting twice; that alone must not escalate."""
    async def body(orch, ctrl, api, rec):
        for _ in range(5):
            orch.state = PipelineState.SPEAKING
            orch._handle_barge_in()
            await asyncio.sleep(0)
        assert ctrl.flow.barge_ins == 0
        assert not ctrl.done.is_set()
        assert ctrl.flow.state.name == "VERIFY"

    records = await with_call(tmp_path, body, verify=False, no_input_timeout_s=30,
                              max_barge_ins=3)
    assert len(kinds(records, "barge_in")) == 5
    assert not any(r.get("reason") == "repeated_barge_ins"
                   for r in records if r["type"] == "call_end")


async def test_verify_reprompt_barges_do_not_count(tmp_path):
    """After a failed OTP, babble over the reprompt must not burn barge budget."""
    async def body(orch, ctrl, api, rec):
        ctrl._awaiting_caller = False
        assert ctrl.flow.state.name == "VERIFY"
        for _ in range(5):
            orch.state = PipelineState.SPEAKING
            orch._handle_barge_in()
            await asyncio.sleep(0)
        assert ctrl.flow.barge_ins == 0
        assert not ctrl.done.is_set()

    records = await with_call(tmp_path, body, verify=False, no_input_timeout_s=30,
                              max_barge_ins=3)
    assert len(kinds(records, "barge_in")) == 5
    assert not any(r.get("reason") == "repeated_barge_ins"
                   for r in records if r["type"] == "call_end")


async def test_no_caller_turn_records_no_input(tmp_path):
    async def body(orch, ctrl, api, rec):
        await asyncio.sleep(0.6)
        assert ctrl.done.is_set()

    records = await with_call(tmp_path, body, verify=False, no_input_timeout_s=0.3)
    assert kinds(records, "no_input")
    end = next(r for r in records if r["type"] == "call_end")
    assert (end["outcome"], end["reason"]) == ("timeout", "no_input")
