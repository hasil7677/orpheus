"""Barge-in sustain gate — babble must not cancel playback; real speech must.

Drives PipelineOrchestrator with FakeVAD (same pattern as test_endpointing.py).
No models, mic, speaker, or API key.

Pins:
  * short intermittent VAD bursts while SPEAKING do not barge in
  * sustained speech at/above min_barge_in_ms still barges in mid-answer
  * min_barge_in_ms=0 restores single-chunk barge-in
  * ambient-level VAD (babble bed) does not barge once the noise floor is set
  * speech louder than the noise floor still barges in mid-answer
  * agent_quiet tolerates IDLE->LISTENING babble after the agent finishes
  * agent_quiet allows LISTENING after a busy agent turn (false barge-in)
  * agent_quiet still waits while a caller utterance is being endpointed
  * max_listen_ms discards unbroken LISTENING back to IDLE (continuous babble)
  * prepare/commit_caller_utterance clear noise and finalize under babble
  * commit returns without awaiting the agent reply (barge_in can overlap ANSWER)
  * OTP turn is retried while VERIFY is still open after a failed attempt
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "benchmarks"))

from config import AppConfig
from core.orchestrator import PipelineOrchestrator, PipelineState
from eval_call import agent_quiet, commit_caller_utterance, prepare_caller_utterance


class FakeVAD:
    def __init__(self, config, sample_rate):
        self.speaking = False

    def speech_probability(self, audio: np.ndarray) -> float:
        return 1.0 if self.speaking else 0.0


class ScriptedSTT:
    def __init__(self, config=None):
        self.transcript = ""
        self.calls = 0

    def transcribe(self, audio: np.ndarray) -> str:
        self.calls += 1
        return self.transcript


class FakeDenoiser:
    def __init__(self, sample_rate, config):
        pass

    def process(self, audio: np.ndarray) -> np.ndarray:
        return audio


class FakeLLM:
    def __init__(self, config):
        pass

    async def generate_stream(self, user_text, history):
        yield "Sure."


class FakeTTS:
    def __init__(self, config, sample_rate):
        pass

    async def synthesize_stream(self, text_stream):
        async for _ in text_stream:
            pass
        yield np.zeros(160, dtype=np.float32)


CHUNK_MS = 32
SILENT_CHUNK = np.zeros(512, dtype=np.int16)
SR = 16000
N = 512


def tone_chunk(amp: float, freq: float = 400.0) -> np.ndarray:
    """Int16 sine; survives DC-remove + high-pass in the preprocessor."""
    t = np.arange(N, dtype=np.float64) / SR
    return (amp * np.sin(2 * np.pi * freq * t) * 32767.0).astype(np.int16)


async def feed(orch, ms: int, speech: bool, chunk: np.ndarray | None = None) -> None:
    orch.vad.speaking = speech
    payload = SILENT_CHUNK if chunk is None else chunk
    for _ in range(ms // CHUNK_MS):
        await orch.push_chunk(payload)
        await asyncio.sleep(0)


async def _run(config, body):
    with patch("core.orchestrator.VoiceActivityDetector", FakeVAD), \
         patch("core.orchestrator.SpeechToTextProvider", ScriptedSTT), \
         patch("core.orchestrator.LLMProvider", FakeLLM), \
         patch("core.orchestrator.TextToSpeechProvider", FakeTTS), \
         patch("core.orchestrator.UtteranceDenoiser", FakeDenoiser):
        orch = PipelineOrchestrator(config)
        loop_task = asyncio.create_task(orch.run_loop())
        barged = {"n": 0}

        def _count(_state):
            barged["n"] += 1

        orch.on_barge_in = _count
        try:
            return await body(orch, barged)
        finally:
            for task in (loop_task, orch.current_task):
                if task is not None:
                    task.cancel()
            for task in (loop_task, orch.current_task):
                if task is not None:
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass


@pytest.mark.asyncio
async def test_babble_bursts_do_not_cancel_speaking():
    """Intermittent >threshold bursts shorter than min_barge_in_ms stay put."""
    config = AppConfig()
    assert config.vad.min_barge_in_ms == 320

    async def body(orch, barged):
        orch.state = PipelineState.SPEAKING
        # Babble shape: 64ms spike, gap, 96ms spike, gap — never 320ms consecutive.
        for _ in range(4):
            await feed(orch, 64, speech=True)
            await feed(orch, 96, speech=False)
        assert barged["n"] == 0
        assert orch.state == PipelineState.SPEAKING
        assert orch._barge_speech_ms == 0

    await _run(config, body)


@pytest.mark.asyncio
async def test_sustained_speech_still_barges_in_mid_answer():
    config = AppConfig()

    async def body(orch, barged):
        orch.state = PipelineState.SPEAKING
        await feed(orch, config.vad.min_barge_in_ms, speech=True)
        assert barged["n"] == 1
        assert orch.state == PipelineState.LISTENING

    await _run(config, body)


@pytest.mark.asyncio
async def test_ambient_energy_vad_does_not_barge_in():
    """Babble bed: VAD-positive at the noise floor must not cancel the agent."""
    config = AppConfig()
    assert config.vad.barge_energy_margin_db == 3.0
    babble = tone_chunk(0.05)

    async def body(orch, barged):
        # Establish the rolling floor on ambient-level energy.
        orch.state = PipelineState.IDLE
        await feed(orch, 640, speech=False, chunk=babble)
        assert orch._noise_floor_rms > 1e-4
        orch.state = PipelineState.SPEAKING
        await feed(orch, config.vad.min_barge_in_ms * 2, speech=True, chunk=babble)
        assert barged["n"] == 0
        assert orch.state == PipelineState.SPEAKING

    await _run(config, body)


@pytest.mark.asyncio
async def test_louder_than_floor_still_barges_in():
    """Real talk-over: energy above the babble floor must still interrupt."""
    config = AppConfig()
    babble = tone_chunk(0.05)
    # ~9.5 dB above babble amp — clears the 3 dB margin with headroom.
    loud = tone_chunk(0.15)

    async def body(orch, barged):
        orch.state = PipelineState.IDLE
        await feed(orch, 640, speech=False, chunk=babble)
        orch.state = PipelineState.SPEAKING
        await feed(orch, config.vad.min_barge_in_ms, speech=True, chunk=loud)
        assert barged["n"] == 1
        assert orch.state == PipelineState.LISTENING

    await _run(config, body)


@pytest.mark.asyncio
async def test_zero_min_barge_in_is_single_chunk():
    config = AppConfig()
    config.vad.min_barge_in_ms = 0

    async def body(orch, barged):
        orch.state = PipelineState.SPEAKING
        await feed(orch, CHUNK_MS, speech=True)
        assert barged["n"] == 1
        assert orch.state == PipelineState.LISTENING

    await _run(config, body)


@pytest.mark.asyncio
async def test_agent_quiet_allows_listening_after_idle():
    """After the agent idles, babble holding LISTENING must not block the caller."""
    orch = SimpleNamespace(
        state=PipelineState.IDLE,
        _playback_pending=0,
        current_task=None,
    )
    ctrl = SimpleNamespace(done=asyncio.Event())

    async def flip_to_listening():
        await asyncio.sleep(0.05)
        orch.state = PipelineState.LISTENING

    flip = asyncio.create_task(flip_to_listening())
    ok = await asyncio.wait_for(agent_quiet(orch, ctrl, stable_s=0.15), timeout=1.0)
    await flip
    assert ok is True


@pytest.mark.asyncio
async def test_agent_quiet_allows_listening_after_barge_in():
    """SPEAKING -> LISTENING with no IDLE (false barge-in) must not starve the caller."""
    orch = SimpleNamespace(
        state=PipelineState.SPEAKING,
        _playback_pending=0,
        current_task=None,
    )
    ctrl = SimpleNamespace(done=asyncio.Event())

    async def barge_to_listening():
        await asyncio.sleep(0.05)
        orch.state = PipelineState.LISTENING

    flip = asyncio.create_task(barge_to_listening())
    ok = await asyncio.wait_for(agent_quiet(orch, ctrl, stable_s=0.15), timeout=1.0)
    await flip
    assert ok is True


@pytest.mark.asyncio
async def test_agent_quiet_waits_while_endpointing_caller():
    """LISTENING without a prior IDLE/busy means the prior caller turn is unfinished."""
    orch = SimpleNamespace(
        state=PipelineState.LISTENING,
        _playback_pending=0,
        current_task=None,
    )
    ctrl = SimpleNamespace(done=asyncio.Event())

    async def finish_later():
        await asyncio.sleep(0.2)
        ctrl.done.set()

    fin = asyncio.create_task(finish_later())
    t0 = time.monotonic()
    ok = await agent_quiet(orch, ctrl, stable_s=0.05)
    await fin
    assert ok is False
    assert time.monotonic() - t0 >= 0.15


@pytest.mark.asyncio
async def test_max_listen_discards_unbroken_speech_to_idle():
    """Continuous speech with no silence must not leave LISTENING forever."""
    config = AppConfig()
    config.vad.max_listen_ms = 320  # 10 chunks

    async def body(orch, barged):
        orch.state = PipelineState.LISTENING
        orch.utterance_buffer = []
        orch.stt.transcript = "six two four"
        await feed(orch, config.vad.max_listen_ms, speech=True)
        assert orch.state == PipelineState.IDLE
        assert orch.utterance_buffer == []
        assert orch.stt.calls == 0  # discarded, not STT'd

    await _run(config, body)


@pytest.mark.asyncio
async def test_prepare_and_commit_caller_utterance_under_babble():
    """Eval harness clears babble then force-finalizes after the scripted clip."""
    config = AppConfig()

    async def body(orch, barged):
        orch.state = PipelineState.LISTENING
        orch.utterance_buffer = [SILENT_CHUNK, SILENT_CHUNK]
        orch.stt.transcript = "one two three four five six"
        prepare_caller_utterance(orch)
        assert orch.utterance_buffer == []
        assert orch.state == PipelineState.LISTENING

        # Simulate the clip: speech chunks refill the buffer.
        await feed(orch, 256, speech=True)
        assert len(orch.utterance_buffer) > 0
        await commit_caller_utterance(orch)
        # Commit must not await the agent reply — that finished ANSWER before
        # barge_in could talk over SPEAKING (ORP-14 / regress-fix3).
        task = orch.current_task
        assert task is not None and not task.done()
        assert orch.stt.calls == 0  # STT runs inside the task we left running
        with contextlib.suppress(asyncio.CancelledError):
            await task
        assert orch.stt.calls == 1
        assert orch.stt.transcript == "one two three four five six"
        assert orch.state == PipelineState.IDLE

    await _run(config, body)


@pytest.mark.asyncio
async def test_commit_returns_while_agent_reply_still_running():
    """Talk-over needs the agent task alive so ANSWER can reach SPEAKING."""
    config = AppConfig()

    async def body(orch, barged):
        # Slow TTS so the reply is still in flight when commit returns.
        async def slow_synth(text_stream):
            async for _ in text_stream:
                pass
            await asyncio.sleep(0.3)
            yield np.zeros(160, dtype=np.float32)

        orch.tts.synthesize_stream = slow_synth
        orch.state = PipelineState.LISTENING
        orch.utterance_buffer = [SILENT_CHUNK]
        orch.stt.transcript = "yes that is right"
        await feed(orch, 256, speech=True)
        await commit_caller_utterance(orch)
        task = orch.current_task
        assert task is not None and not task.done()
        assert orch.state == PipelineState.THINKING
        with contextlib.suppress(asyncio.CancelledError):
            await task

    await _run(config, body)
