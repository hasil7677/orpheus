"""Async glue between the call flow (pure logic) and the live pipeline.

The orchestrator owns audio: VAD, endpointing, barge-in, STT. The CallFlow owns
decisions. This class is the only place they meet:

    caller audio -> orchestrator (VAD/STT) -> handle_turn -> CallFlow.on_*
                                                   |
                         Action(SAY / LOOKUP / ESCALATE / END) <- flow
                                                   |
                  TTS -> orchestrator.enqueue_audio -> speaker

It runs *inside* the orchestrator's `current_task`, so the existing barge-in
path (cancel current_task, flush the speaker queue) cancels whatever the
controller is doing - a TTS stream, a playback wait, or the claims API call -
with ordinary asyncio cancellation. No second cancellation mechanism.
"""

import asyncio
import contextlib
import time
from dataclasses import asdict
from typing import AsyncGenerator

import numpy as np

from call.claims_api import ClaimNotFound, ClaimRecord, ClaimsAPIError
from call.flow import Action, ActionKind, CallFlow, CallState
from call.intents import asks_for_human, normalize_claim_number, validate_claim_number
from call.phrases import PHRASES, answer_fallback_text, speak_digits
from call.recorder import CallRecorder
from config import AppConfig
from core.orchestrator import PipelineOrchestrator, PipelineState

_EXTRACT_SYSTEM = (
    "You extract an insurance claim number from a speech-to-text transcript. "
    "Claim numbers look like CLM- followed by exactly 7 digits. Spoken digits "
    "may be written as words. Reply with JSON: {\"claim_number\": \"CLM-1234567\"} "
    "or {\"claim_number\": null}. If any digit is missing, unclear or you would "
    "have to guess, return null. Never invent digits."
)

_ANSWER_SYSTEM = (
    "You are a claims status agent on a phone line. Using ONLY the facts given, "
    "tell the caller their claim status in at most two short, natural spoken "
    "sentences. No markdown, no lists, no emojis. Do not ask a follow-up "
    "question; that is handled separately. Do not invent details."
)

_PLAYBACK_TIMEOUT_S = 60.0


class CallController:
    def __init__(self, orch: PipelineOrchestrator, llm, api, recorder: CallRecorder,
                 config: AppConfig):
        self.orch = orch
        self.llm = llm
        self.api = api
        self.rec = recorder
        self.cfg = config
        self.flow = CallFlow(config.call)
        # Set when the call reaches CLOSE or ESCALATE and the last line has
        # finished playing. The CLI and the eval harness both wait on it.
        self.done = asyncio.Event()
        self._cache: dict[str, list[np.ndarray]] = {}
        self._pending_escalation: Action | None = None
        self._ended = False
        # Per-handler timing context, reset at the top of handle_turn.
        self._turn_t0 = 0.0
        self._first_audio_logged = True
        self._stt: dict = {}
        # True until the first caller turn. A barge-in before that cancelled
        # the opening line and used to leave the call waiting forever.
        self._awaiting_caller = True
        self._greeting_replays = 0
        self._opening_phrase = "greet_otp"
        self._no_input_task: asyncio.Task | None = None

    # ------------------------------------------------------------------ setup

    def attach(self) -> None:
        self.orch.turn_handler = self.handle_turn
        self.orch.on_barge_in = self._on_barge_in

    async def prepare(self) -> None:
        """Pre-synthesize every fixed phrase.

        A filler that has to wait ~500ms for Kokoro to start is worse than
        silence - it defeats the point of covering a 1s wait. So everything
        without placeholders is rendered once, up front, and replayed from RAM.
        """
        for template in PHRASES.values():
            if "{" in template or template in self._cache:
                continue
            chunks = []
            async for chunk in self.orch.tts.synthesize_stream(_one_shot(template)):
                chunks.append(self.orch.tts_postprocessor.process(chunk))
            self._cache[template] = chunks

    def start(self) -> None:
        """Begin the call: greeting runs as current_task so barge-in can cut it."""
        self.rec.start_call(mode="call_agent")
        self.attach()
        self.orch.interrupt_speaker.clear()
        self.orch.state = PipelineState.THINKING
        # The greeting follows no caller speech, so it has no response latency.
        # Zero this so a timestamp left over from an earlier call on the same
        # orchestrator can't be reported as one (_log_first_audio skips 0).
        self.orch.last_utterance_end_t = 0.0
        self._turn_t0 = time.monotonic()
        self._first_audio_logged = False
        self._stt = {}
        self.orch.current_task = asyncio.create_task(self._guarded(self._run(self.flow.start())))
        self._arm_no_input()

    # ------------------------------------------------------------- turn entry

    async def handle_turn(self, text: str, stt_ms: float, stt_confidence: float | None) -> None:
        now = time.monotonic()
        self._turn_t0 = now
        self._first_audio_logged = False
        self._stt = {"stt_ms": stt_ms, "stt_confidence": stt_confidence,
                     "endpoint_ms": max(0.0, (now - self.orch.last_utterance_end_t) * 1000 - stt_ms)}
        self._cancel_no_input()
        idx = self.rec.turn("caller", text, self.orch.last_utterance_start_t,
                            self.orch.last_utterance_end_t, stt_confidence=stt_confidence)
        self.rec.timing(idx, **self._stt)
        await self._guarded(self._handle_text(text, stt_confidence))

    async def _handle_text(self, text: str, stt_confidence: float | None) -> None:
        if self._ended:
            return
        if self._pending_escalation is not None:
            action, self._pending_escalation = self._pending_escalation, None
            await self._run(action)
            return

        if not text.strip():
            self.rec.event("reprompt", why="empty_transcript")
            await self._run(self.flow.on_empty_utterance())
            return

        if self.flow.state is CallState.LOOKUP:
            # A barge-in cancelled the pending lookup. Unless the caller asked
            # for a person, treat what they said as backchannel ("hello?") and
            # run the lookup again rather than feeding it to the slot logic.
            if asks_for_human(text):
                await self._run(self.flow.on_utterance(text, stt_confidence, None))
            else:
                self.rec.event("lookup_restart", why="barge_in_while_waiting")
                await self._run(Action(ActionKind.LOOKUP, None, {"claim": self.flow.claim_number}))
            return

        extracted = None
        if self.flow.state is CallState.COLLECT:
            extracted = await self._extract_claim(text)
        action = self.flow.on_utterance(text, stt_confidence, extracted)
        if action.kind is ActionKind.SAY and action.phrase_key in (
                "reprompt_claim", "reprompt_slow", "confirm_retry"):
            self.rec.event("reprompt", key=action.phrase_key, attempts=self.flow.slot_attempts)
        await self._run(action)

    def _on_barge_in(self, state: PipelineState) -> None:
        self.rec.event("barge_in", during=state.name, flow_state=self.flow.state.name)
        # Opener false-barges from room noise are handled by greeting replay +
        # no_input. Counting them toward max_barge_ins burns the mid-call budget
        # before the caller has said anything (babble often hits the cap on the
        # greeting alone).
        if self._awaiting_caller:
            if (
                self._greeting_replays < 1
                and state is PipelineState.SPEAKING
            ):
                # call_soon runs after _handle_barge_in cancels the current task,
                # so the replay is not the task being cancelled.
                self._greeting_replays += 1
                self.rec.event("greeting_replay", phrase=self._opening_phrase)
                asyncio.get_running_loop().call_soon(self._schedule_greeting_replay)
            return
        # OTP reprompt under babble (c0102 fix3): caller already spoke once so
        # _awaiting_caller is false, but VERIFY still has nothing to disclose.
        # Counting these burns the mid-call barge budget before COLLECT.
        if self.flow.state is CallState.VERIFY:
            return
        action = self.flow.on_barge_in()
        if action is not None:
            # Can't await in the audio loop. Stash it; the caller's interrupting
            # utterance still gets finalized and handle_turn picks this up first.
            self._pending_escalation = action

    def _schedule_greeting_replay(self) -> None:
        if self._ended or not self._awaiting_caller:
            return
        self.orch.interrupt_speaker.clear()
        action = Action(ActionKind.SAY, self._opening_phrase)
        self.orch.current_task = asyncio.create_task(self._guarded(self._run(action)))

    def _arm_no_input(self) -> None:
        timeout = self.cfg.call.no_input_timeout_s
        if timeout <= 0:
            return
        self._no_input_task = asyncio.create_task(self._no_input_watch(timeout))

    async def _no_input_watch(self, timeout: float) -> None:
        try:
            await asyncio.sleep(timeout)
        except asyncio.CancelledError:
            return
        if self._ended or not self._awaiting_caller:
            return
        self.rec.event("no_input", after_s=timeout)
        await self._end("timeout", reason="no_input")

    def _cancel_no_input(self) -> None:
        self._awaiting_caller = False
        task = self._no_input_task
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()

    async def _guarded(self, coro) -> None:
        """Run a turn body; if the call is cancelled mid-flight, log what was lost."""
        try:
            await coro
        except asyncio.CancelledError:
            self.rec.event("turn_cancelled", flow_state=self.flow.state.name)
            raise

    # ------------------------------------------------------------ action loop

    async def _run(self, action: Action | None) -> None:
        while action is not None and not self._ended:
            if action.kind is ActionKind.SAY:
                await self._say(action)
                action = None
            elif action.kind is ActionKind.LOOKUP:
                claim = action.data.get("claim") or self.flow.claim_number
                record, error = await self._lookup(claim)
                action = self.flow.on_lookup_result(record, error)
            elif action.kind is ActionKind.ESCALATE:
                await self._escalate(action)
                action = None
            elif action.kind is ActionKind.END:
                if self.flow.state is CallState.ESCALATE:
                    # Never relabel a decided handoff as a normal close.
                    reason = self.flow.reason.value if self.flow.reason else "unknown"
                    await self._end("escalated", reason=reason)
                else:
                    await self._end("closed")
                action = None

    async def _say(self, action: Action) -> None:
        key = action.phrase_key
        if key == "answer":
            await self._say_answer(action.data["claim"])
            followup = action.data.get("followup")
            if followup:
                await self._play(PHRASES[followup])
        else:
            await self._play(self._render(key, action.data))
        # The flow's next step after the closing line is END, which the flow
        # itself emits on the following input - but a CLOSE state has no more
        # input coming, so finish the call here.
        if self.flow.state is CallState.CLOSE:
            await self._end("closed")

    def _render(self, key: str, data: dict) -> str:
        fields = {"digits_spoken": speak_digits(self.flow.claim_number or ""), **data}
        return PHRASES[key].format(**fields)

    # --------------------------------------------------------------- speaking

    async def _play(self, text: str) -> None:
        """Speak one phrase, returning only once it has finished playing."""
        await self._play_stream(text, None)

    async def _play_stream(self, text: str, tokens: AsyncGenerator[str, None] | None) -> str:
        orch = self.orch
        t_start = time.monotonic()
        spoken = text
        cached = self._cache.get(text) if tokens is None else None
        if cached is not None:
            source = _replay(cached)
        else:
            collected: list[str] = []

            async def tee():
                async for tok in (tokens if tokens is not None else _one_shot(text)):
                    collected.append(tok)
                    yield tok

            source = orch.tts.synthesize_stream(tee())

        first = True
        interrupted = True
        try:
            async for chunk in source:
                if first:
                    first = False
                    orch.interrupt_speaker.clear()
                    orch._barge_speech_ms = 0
                    orch.state = PipelineState.SPEAKING
                    self._log_first_audio(t_start)
                if cached is None:
                    chunk = orch.tts_postprocessor.process(chunk)
                await orch.enqueue_audio(chunk)
            if tokens is not None:
                spoken = "".join(collected).strip()
            await asyncio.wait_for(orch.wait_playback_done(), _PLAYBACK_TIMEOUT_S)
            interrupted = False
        finally:
            if tokens is not None and interrupted:
                spoken = "".join(collected).strip() or text
            self.rec.turn("agent", spoken, t_start, time.monotonic(),
                          interrupted=interrupted or None)
            if not interrupted:
                orch._barge_speech_ms = 0
                orch.state = PipelineState.IDLE
        return spoken

    def _log_first_audio(self, t_start: float) -> None:
        if self._first_audio_logged:
            return
        self._first_audio_logged = True
        now = time.monotonic()
        self.rec.timing(
            None,
            ttfa_ms=1000 * (now - t_start),
            # caller stopped talking -> first agent audio: what the caller feels
            response_ms=1000 * (now - self.orch.last_utterance_end_t)
            if self.orch.last_utterance_end_t else None,
            **{k: v for k, v in getattr(self, "_llm_timing", {}).items()},
        )
        self._llm_timing = {}

    async def _say_answer(self, record: ClaimRecord) -> None:
        facts = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in asdict(record).items()
                          if v is not None and k != "claim_number")
        t0 = time.monotonic()
        fallback = answer_fallback_text(record)
        try:
            stream = self.llm.stream_reply(_ANSWER_SYSTEM, f"Claim facts - {facts}")
            ttft_seen = False

            async def timed():
                nonlocal ttft_seen
                async for tok in stream:
                    if not ttft_seen:
                        ttft_seen = True
                        self._llm_timing = {"ttft_ms": 1000 * (time.monotonic() - t0)}
                    yield tok

            await self._play_stream(fallback, timed())
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # Groq down/slow: say the templated answer instead
            self.rec.event("llm_fallback", error=repr(exc))
            await self._play(fallback)

    # -------------------------------------------------------- slot extraction

    async def _extract_claim(self, text: str) -> str | None:
        """Deterministic first, LLM only as a rescue.

        The regex normalizer handles clean spoken digits for free. The LLM is
        asked only when that doesn't yield a valid number, and is told to
        return null rather than guess - an invented digit that the caller then
        "confirms" by saying yes is the worst failure this line can have.
        """
        pattern = self.cfg.call.claim_pattern
        det = normalize_claim_number(text)
        if validate_claim_number(det, pattern) or self.llm is None:
            return det
        try:
            raw = await self.llm.complete(_EXTRACT_SYSTEM, text, max_tokens=40,
                                          timeout_s=3.0, json_mode=True)
            import json
            cand = json.loads(raw).get("claim_number")
        except Exception as exc:
            self.rec.event("llm_fallback", stage="extract", error=repr(exc))
            return det
        return cand if validate_claim_number(cand, pattern) else det

    # ------------------------------------------------------------- the lookup

    async def _lookup(self, claim: str) -> tuple[ClaimRecord | None, str | None]:
        """Claims API call: filler at 1s, hard timeout at 5s, one retry, then fail.

        Returns (record, None) or (None, "not_found" | "tool_failure" | "not_authorized").
        Cancellation (barge-in) propagates; the in-flight request is cancelled
        in the `finally`, so a caller who talks over the wait never leaves an
        orphaned request running.

        lookup_allowed is set only by the flow after the owner check. A LOOKUP
        action that skipped that check must not touch the API.
        """
        if not self.flow.lookup_allowed:
            self.rec.event("lookup_blocked", claim=claim)
            return None, "not_authorized"
        cfg = self.cfg.call
        orch = self.orch
        orch._barge_speech_ms = 0
        orch.state = PipelineState.WAITING
        t_all = time.monotonic()
        try:
            for attempt in range(1 + cfg.api_retries):
                if attempt:
                    self.rec.event("retry", attempt=attempt)
                    await self._play(PHRASES["lookup_filler_retry"])
                    orch._barge_speech_ms = 0
                    orch.state = PipelineState.WAITING
                task = asyncio.create_task(self.api.get_claim(claim))
                try:
                    async with asyncio.timeout(cfg.api_timeout_s):
                        try:
                            record = await asyncio.wait_for(asyncio.shield(task), cfg.filler_after_s)
                        except asyncio.TimeoutError:
                            self.rec.event("filler", after_s=cfg.filler_after_s, attempt=attempt)
                            if attempt == 0:
                                await self._play_nonblocking(PHRASES["lookup_filler"])
                            record = await task
                    return record, None
                except ClaimNotFound:
                    return None, "not_found"
                except ClaimsAPIError as exc:
                    self.rec.event("api_error", attempt=attempt, error=repr(exc))
                except TimeoutError:
                    self.rec.event("timeout", attempt=attempt, after_s=cfg.api_timeout_s)
                finally:
                    if not task.done():
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await task
            return None, "tool_failure"
        finally:
            self.rec.timing(None, tool_ms=1000 * (time.monotonic() - t_all))
            if orch.state is PipelineState.WAITING:
                orch.state = PipelineState.THINKING

    async def _play_nonblocking(self, text: str) -> None:
        """Queue a (cached) filler without waiting for it to finish playing.

        The lookup keeps running underneath; waiting for the filler to end
        would just move the timeout clock for no reason.
        """
        t_start = time.monotonic()
        chunks = self._cache.get(text)
        if chunks is None:
            return
        self.orch.interrupt_speaker.clear()
        for chunk in chunks:
            await self.orch.enqueue_audio(chunk)
        self._log_first_audio(t_start)
        self.rec.turn("agent", text, t_start, time.monotonic(), filler=True)
        # Stay barge-in capable; nothing else is playing, so WAITING it is.
        self.orch._barge_speech_ms = 0
        self.orch.state = PipelineState.WAITING

    # ------------------------------------------------------ escalation / end

    async def _escalate(self, action: Action) -> None:
        reason = action.reason.value if action.reason else "unknown"
        self.rec.event("escalation", reason=reason, flow_state=self.flow.state.name)
        # Record the handoff before speaking: the decision is already made, and a
        # caller talking over the line cancels the play below.
        self.rec.write_handoff(self.flow.claim_number, list(self.flow.asked), reason,
                               slot_attempts=self.flow.slot_attempts,
                               barge_ins=self.flow.barge_ins)
        try:
            if action.phrase_key:
                await self._play(self._render(action.phrase_key, action.data))
        except asyncio.CancelledError:
            await self._end("escalated", reason=reason)
            raise
        await self._end("escalated", reason=reason)

    async def _end(self, outcome: str, **data) -> None:
        if self._ended:
            return
        self._ended = True
        self._awaiting_caller = False
        watcher = self._no_input_task
        if watcher is not None and watcher is not asyncio.current_task() and not watcher.done():
            watcher.cancel()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self.orch.wait_playback_done(), _PLAYBACK_TIMEOUT_S)
        self.rec.end_call(outcome, **data)
        self.orch.state = PipelineState.IDLE
        self.done.set()


async def _one_shot(text: str) -> AsyncGenerator[str, None]:
    yield text


async def _replay(chunks: list[np.ndarray]) -> AsyncGenerator[np.ndarray, None]:
    for c in chunks:
        yield c
