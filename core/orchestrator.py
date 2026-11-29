import asyncio
import re
import threading
import time
from enum import Enum, auto
from typing import Awaitable, Callable

import numpy as np

from audio.postprocessor import TTSPostProcessor, UtteranceDenoiser
from audio.preprocessor import AudioPreprocessor
from config import AppConfig
from models.llm import LLMProvider
from models.stt import SpeechToTextProvider
from models.tts import TextToSpeechProvider
from models.turn_detector import TurnDetector
from models.vad import VoiceActivityDetector

_ASTERISK_ACTIONS = re.compile(r"\*[^*]*\*")

# A finished sentence ends in terminal punctuation, possibly behind a closing
# quote or bracket. Moonshine punctuates its output, so this is the whole
# signal the punctuation gate runs on.
_TURN_END = re.compile(r"[.!?][\"'’”)\]]*\s*$")
# ...except a trailing ellipsis, which is exactly how an ASR renders someone
# trailing off mid-thought — the one case where a terminal '.' means the
# opposite of "done".
_TRAILING_OFF = re.compile(r"(\.\.\.|…)[\"'’”)\]]*\s*$")
# Preprocessed float32 chunks below this RMS are treated as silence for the
# barge energy gate (clean room → fall back to VAD-only).
_NOISE_FLOOR_EPS = 1e-4


def looks_like_end_of_turn(transcript: str) -> bool:
    """Whether a partial transcript reads as a completed turn.

    Deliberately dumb and free: no model, no memory, no network. It is wrong in
    both directions — "New York" as an answer to "where do you live" has no
    period, and an ASR will happily punctuate a sentence the speaker was going
    to continue — which is why the caller keeps a hard ceiling on the wait.
    """
    text = transcript.strip()
    if not text or _TRAILING_OFF.search(text):
        return False
    return bool(_TURN_END.search(text))


class PipelineState(Enum):
    IDLE = auto()
    LISTENING = auto()
    THINKING = auto()
    SPEAKING = auto()
    # Call mode only: a tool call (e.g. the claims lookup) is in flight and
    # nothing is playing. Unlike THINKING it is barge-in capable, so a caller
    # who talks during a slow API wait cancels the pending work instead of
    # being silently ignored. The plain pipeline never enters it.
    WAITING = auto()


# (transcript, stt_ms, stt_confidence) -> None. See PipelineOrchestrator.turn_handler.
TurnHandler = Callable[[str, float, "float | None"], Awaitable[None]]


class PipelineOrchestrator:
    """
    Flow: Mic chunk -> preprocess -> VAD -> [buffer] -> STT -> Groq LLM -> Kokoro TTS -> speaker.

    Concurrency: the caller feeds raw mic chunks into `mic_queue` from a
    PyAudio read thread; `run_loop` drains it on the asyncio event loop.
    Heavy per-utterance work (STT/LLM/TTS) runs as a cancellable background
    task so barge-in can interrupt it cleanly.
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self.state = PipelineState.IDLE
        self.current_task: asyncio.Task | None = None

        self.mic_queue: asyncio.Queue = asyncio.Queue(maxsize=50)
        self.speaker_queue: asyncio.Queue = asyncio.Queue()

        # Cross-thread stop signal for whatever's *actively* being written to
        # the sound device right now. Cancelling current_task and draining
        # speaker_queue only stops audio that hasn't started playing yet —
        # the speaker thread (cli.py) must check this between small writes to
        # actually cut off a chunk that's already mid-playback.
        self.interrupt_speaker = threading.Event()

        # Call-mode extension points. All default to None/unused, in which
        # case every code path below is identical to the plain pipeline.
        #   turn_handler: replaces the LLM->TTS stage of _process_utterance.
        #     It receives the finished transcript (possibly empty - an empty
        #     transcript is a failed attempt in call mode) and owns state
        #     transitions while it runs.
        #   on_barge_in: called synchronously from _handle_barge_in, before
        #     the in-flight task is cancelled, so the call log can timestamp it.
        self.turn_handler: TurnHandler | None = None
        self.on_barge_in: Callable[[PipelineState], None] | None = None
        # Monotonic time the caller actually stopped talking for the last
        # finalized utterance (finalize time minus the endpointing silence).
        self.last_utterance_end_t: float = 0.0
        self.last_utterance_start_t: float = 0.0

        # Playback accounting. _process_utterance goes IDLE as soon as TTS has
        # *synthesized* everything, which is well before it has *played*; a
        # call that hangs up after its closing line needs the real finish time.
        # The speaker thread reports each chunk via chunk_played().
        self._playback_pending = 0
        self._playback_idle = asyncio.Event()
        self._playback_idle.set()

        print("Loading models...")
        self.preprocessor = AudioPreprocessor(config.audio, config.processing)
        self.vad = VoiceActivityDetector(config.vad, config.audio.sample_rate)
        self.stt = SpeechToTextProvider(config.models)
        self.llm = LLMProvider(config.models)
        self.tts = TextToSpeechProvider(config.models, config.audio.tts_sample_rate)
        self.denoiser = UtteranceDenoiser(config.audio.sample_rate, config.processing)
        self.tts_postprocessor = TTSPostProcessor(config.audio.tts_sample_rate, config.processing)
        # Lazy: only loaded the first time turn_detector mode is actually
        # used, not just because it's the configured default at construction
        # time. Keeps the ~8MB + model load off every mode that isn't in use,
        # and means switching endpoint_mode on a live config (e.g. the eval
        # harness alternating modes clip by clip) still works correctly.
        self.turn_detector: TurnDetector | None = None
        print("All models loaded.")

        self.utterance_buffer: list[np.ndarray] = []
        self.silence_ms = 0
        # Consecutive speech while SPEAKING/WAITING. Reset on any silent chunk.
        # Barge-in fires only once this reaches vad.min_barge_in_ms.
        self._barge_speech_ms = 0
        # Rolling ambient RMS for the barge energy gate. Updated every chunk.
        self._noise_floor_rms = 0.0
        self.conversation_history: list[dict] = []

        # Endpoint-gate state, shared by both non-fixed modes (endpoint_mode
        # in {"punctuation", "turn_detector"}). The check itself runs in a
        # worker thread so the mic keeps draining while it's busy;
        # _next_check_ms is the silence_ms at which to ask again.
        self._endpoint_check: asyncio.Task | None = None
        self._next_check_ms = config.vad.silence_floor_ms
        # Most recent gate transcript, kept for the ceiling path in
        # punctuation mode. Always None in turn_detector mode — that check
        # never produces a transcript, so the ceiling path there just
        # finalizes and pays STT like the fixed baseline does. Valid only
        # until the next voiced chunk, which is exactly when it gets cleared.
        self._gate_transcript: tuple[str, float] | None = None
        # Serializes every call into Moonshine. A gate check that gets
        # cancelled when speech resumes leaves its thread running to
        # completion (asyncio.to_thread can't interrupt it), so without this
        # the next transcribe could enter the same ONNX session concurrently.
        self._stt_lock = threading.Lock()

    async def push_chunk(self, raw_chunk: np.ndarray) -> None:
        """Called from the PyAudio read side. Drops oldest on overflow (TDD 7.2)."""
        if self.mic_queue.full():
            try:
                self.mic_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        await self.mic_queue.put(raw_chunk)

    @staticmethod
    def _chunk_rms(chunk: np.ndarray) -> float:
        if chunk.size == 0:
            return 0.0
        x = chunk.astype(np.float64, copy=False)
        return float(np.sqrt(np.mean(x * x)))

    def _update_noise_floor(self, rms: float) -> None:
        """Track ambient level with slow rise and slow fall.

        Fast downward adapt (ORP-13 first live run) let quiet valleys in babble
        pull the floor down after a loud caller turn; normal babble peaks then
        cleared the barge margin for sustained stretches (c0102 mid-call).
        Keep both directions slow so the floor holds the ambient bed.
        """
        floor = self._noise_floor_rms
        if floor <= 0.0:
            self._noise_floor_rms = rms
            return
        if rms < floor:
            self._noise_floor_rms = 0.995 * floor + 0.005 * rms
        else:
            self._noise_floor_rms = 0.998 * floor + 0.002 * rms

    def _barge_loud_enough(self, rms: float) -> bool:
        """True when this chunk is loud enough vs ambient to count as barge speech.

        Babble alone is VAD-positive but sits at the noise floor (ORP-12 traces:
        mid-call barges with only the continuous babble bed on the mic). A real
        caller adds energy on top of that bed. Clean-room silence (no floor yet)
        falls back to VAD-only so existing barge behaviour is unchanged.
        """
        margin = self.config.vad.barge_energy_margin_db
        if margin <= 0:
            return True
        floor = self._noise_floor_rms
        if floor < _NOISE_FLOOR_EPS:
            return True
        return rms >= floor * (10.0 ** (margin / 20.0))

    async def run_loop(self) -> None:
        debug_counter = 0
        while True:
            raw_chunk = await self.mic_queue.get()
            clean_chunk = self.preprocessor.process_chunk(raw_chunk)
            rms = self._chunk_rms(clean_chunk)
            self._update_noise_floor(rms)
            prob = self.vad.speech_probability(clean_chunk)
            is_speech = prob > self.config.vad.threshold

            if self.state == PipelineState.SPEAKING:
                debug_counter += 1
                if debug_counter % 10 == 0:  # ~every 320ms, not every 32ms chunk
                    print(f"    (while speaking: vad_prob={prob:.2f}, threshold={self.config.vad.threshold})")
            else:
                debug_counter = 0

            await self._handle_state_transition(clean_chunk, is_speech, rms)

    async def _handle_state_transition(
        self, chunk: np.ndarray, is_speech: bool, rms: float = 0.0
    ) -> None:
        if self.state == PipelineState.IDLE:
            self._barge_speech_ms = 0
            if is_speech:
                self.state = PipelineState.LISTENING
                self.utterance_buffer = [chunk]
                self.silence_ms = 0
                self._reset_endpoint_gate()
                print("Listening...")

        elif self.state == PipelineState.LISTENING:
            self.utterance_buffer.append(chunk)
            # Continuous voiced noise (babble) never accrues silence_timeout, so
            # without a cap a false barge-in leaves the pipeline LISTENING
            # forever and the caller never gets a turn. Discard at the cap
            # (do not STT): force-finalizing pure babble burns OTP attempts on
            # hallucinated digits. Eval harness commit_caller_utterance still
            # finalizes after a real scripted clip.
            cap = self.config.vad.max_listen_ms
            if cap > 0:
                total_ms = len(self.utterance_buffer) * self.config.audio.chunk_ms
                if total_ms >= cap:
                    print(f"  [LISTEN cap {total_ms}ms] discarding unbroken speech")
                    self.utterance_buffer = []
                    self.silence_ms = 0
                    self._reset_endpoint_gate()
                    self.state = PipelineState.IDLE
                    return
            if is_speech:
                # Rolling reset: one voiced chunk puts the whole endpointing
                # decision back to zero, so breaths and filler never
                # accumulate toward a cut. Both modes depend on this.
                self.silence_ms = 0
                self._reset_endpoint_gate()
            else:
                self.silence_ms += self.config.audio.chunk_ms
                if self.config.vad.endpoint_mode == "fixed":
                    if self.silence_ms >= self.config.vad.silence_timeout_ms:
                        await self._finalize_utterance()
                else:
                    await self._advance_endpoint_gate()

        elif self.state in (PipelineState.SPEAKING, PipelineState.WAITING):
            # VAD alone is not enough under babble: require energy above the
            # rolling floor for consecutive min_barge_in_ms (see _barge_loud_enough).
            if is_speech and self._barge_loud_enough(rms):
                self._barge_speech_ms += self.config.audio.chunk_ms
                if self._barge_speech_ms >= self.config.vad.min_barge_in_ms:
                    self._barge_speech_ms = 0
                    self._handle_barge_in()
                    self.state = PipelineState.LISTENING
                    self.utterance_buffer = [chunk]
                    self.silence_ms = 0
                    self._reset_endpoint_gate()
            else:
                self._barge_speech_ms = 0

    def _reset_endpoint_gate(self) -> None:
        """Abandon any in-flight turn-complete check and re-arm the floor."""
        if self._endpoint_check is not None and not self._endpoint_check.done():
            self._endpoint_check.cancel()
        self._endpoint_check = None
        self._next_check_ms = self.config.vad.silence_floor_ms
        self._gate_transcript = None

    async def _advance_endpoint_gate(self) -> None:
        """One chunk's worth of progress on the turn-complete decision.

        Shared by 'punctuation' and 'turn_detector' — same floor/recheck/
        ceiling shape, only the worker function (and whether it produces a
        reusable transcript) differs. Called on every silent chunk while
        LISTENING. Three things can happen: the ceiling forces a cut, a
        finished check answers the question, or a new check gets launched.
        Everything else is waiting.
        """
        vad = self.config.vad

        if self.silence_ms >= vad.silence_ceiling_ms:
            # The gate said "not done" (or failed) all the way to the cap.
            # Cut anyway — a wrong cut costs a re-ask, a hang costs the call.
            # Reuse the last gate transcript if there is one: it covers the
            # same speech (only silence has been added since), and paying a
            # fresh STT pass here would put the full ASR cost on top of the
            # longest wait the endpointer can produce — the worst possible
            # place for it.
            cached = self._gate_transcript
            print(f"  [ENDPOINT ceiling {self.silence_ms}ms] cutting anyway"
                  f"{' (reusing gate transcript)' if cached else ''}")
            self._reset_endpoint_gate()
            if cached is not None:
                await self._finalize_utterance(transcript=cached[0], stt_ms=cached[1])
            else:
                await self._finalize_utterance()
            return

        check = self._endpoint_check
        if check is not None:
            if not check.done():
                return
            self._endpoint_check = None
            try:
                complete, transcript, stt_ms = check.result()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                # Fall through to the ceiling rather than dropping the turn.
                print(f"  [ENDPOINT error] gate check failed: {exc!r}")
                self._next_check_ms = self.silence_ms + vad.endpoint_recheck_ms
                return

            if complete:
                # Only silence has been appended since the snapshot the gate
                # transcribed (any voiced chunk would have cancelled it), so
                # that transcript still describes the whole utterance and the
                # main path can skip re-transcribing it. turn_detector mode
                # never has one — STT runs fresh in _finalize_utterance.
                detail = f'"{transcript}"' if transcript else "(STT pending)"
                print(f"  [ENDPOINT {self.silence_ms}ms] turn complete: {detail}")
                await self._finalize_utterance(transcript=transcript, stt_ms=stt_ms)
                return

            print(f"  [ENDPOINT {self.silence_ms}ms] still going, waiting")
            if transcript and transcript.strip():
                self._gate_transcript = (transcript, stt_ms)
            self._next_check_ms = self.silence_ms + vad.endpoint_recheck_ms
            return

        buffered_ms = len(self.utterance_buffer) * self.config.audio.chunk_ms
        if (self.silence_ms >= self._next_check_ms
                and buffered_ms >= vad.min_speech_ms):
            audio = np.concatenate(self.utterance_buffer)
            worker = (self._turn_is_complete if self.config.vad.endpoint_mode == "punctuation"
                      else self._turn_is_complete_via_detector)
            self._endpoint_check = asyncio.create_task(
                asyncio.to_thread(worker, audio)
            )

    def _turn_is_complete(self, audio: np.ndarray) -> tuple[bool, str, float]:
        """Worker-thread half of the punctuation gate: is this buffer a
        finished turn?

        Runs the same denoise+STT the main path would, so the transcript is
        reusable verbatim when the answer is yes — which is what keeps the
        gate free on the common case instead of costing a second ASR pass.
        """
        t0 = time.monotonic()
        with self._stt_lock:
            denoised = self.denoiser.process(audio)
            transcript = self.stt.transcribe(denoised)
        return (looks_like_end_of_turn(transcript), transcript,
                1000 * (time.monotonic() - t0))

    def _turn_is_complete_via_detector(self, audio: np.ndarray) -> tuple[bool, None, float]:
        """Worker-thread half of the turn_detector gate: is this buffer a
        finished turn, per smart-turn-v3?

        Unlike the punctuation gate this never produces a transcript — the
        model judges raw audio — so the caller always finalizes without a
        cached transcript and STT runs once afterward, same as fixed mode.
        """
        t0 = time.monotonic()
        if self.turn_detector is None:
            self.turn_detector = TurnDetector(self.config.vad)
        denoised = self.denoiser.process(audio)
        complete = self.turn_detector.is_turn_complete(denoised)
        return (complete, None, 1000 * (time.monotonic() - t0))

    def _locked_transcribe(self, audio: np.ndarray) -> str:
        with self._stt_lock:
            return self.stt.transcribe(audio)

    def _locked_transcribe_scored(self, audio: np.ndarray):
        with self._stt_lock:
            return self.stt.transcribe_scored(audio)

    async def _finalize_utterance(self, transcript: str | None = None,
                                  stt_ms: float = 0.0) -> None:
        """Close the utterance and hand it off.

        `transcript` is the punctuation gate's already-computed transcription
        of this same audio; when present the STT pass is skipped rather than
        repeated, and `stt_ms` is what that transcription actually cost.
        """
        total_ms = len(self.utterance_buffer) * self.config.audio.chunk_ms
        now = time.monotonic()
        self.last_utterance_end_t = now - self.silence_ms / 1000.0
        self.last_utterance_start_t = now - total_ms / 1000.0
        buffer = self.utterance_buffer
        self.utterance_buffer = []

        if total_ms < self.config.vad.min_speech_ms:
            self.state = PipelineState.IDLE
            return

        self.state = PipelineState.THINKING
        audio_data = np.concatenate(buffer)
        self.current_task = asyncio.create_task(
            self._process_utterance(audio_data, transcript, stt_ms)
        )

    async def enqueue_audio(self, chunk: np.ndarray) -> None:
        """Queue a chunk for the speaker thread, tracked for wait_playback_done."""
        self._playback_pending += 1
        self._playback_idle.clear()
        await self.speaker_queue.put(chunk)

    def chunk_played(self) -> None:
        """A queued chunk finished playing, was cut off, or was dropped.

        Must run on the event loop (the speaker thread uses call_soon_threadsafe).
        """
        self._playback_pending = max(0, self._playback_pending - 1)
        if self._playback_pending == 0:
            self._playback_idle.set()

    async def wait_playback_done(self) -> None:
        await self._playback_idle.wait()

    def _handle_barge_in(self) -> None:
        print("Barge-in detected — stopping playback.")
        if self.on_barge_in is not None:
            self.on_barge_in(self.state)
        self.interrupt_speaker.set()
        if self.current_task and not self.current_task.done():
            self.current_task.cancel()
        while not self.speaker_queue.empty():
            try:
                self.speaker_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            self.chunk_played()

    async def _process_utterance(self, audio: np.ndarray,
                                 transcript: str | None = None,
                                 stt_ms: float = 0.0) -> None:
        try:
            self.interrupt_speaker.clear()
            t0 = time.monotonic()

            stt_confidence: float | None = None
            if transcript is None:
                denoised = await asyncio.to_thread(self.denoiser.process, audio)
                if self.turn_handler is not None and hasattr(self.stt, "transcribe_scored"):
                    scored = await asyncio.to_thread(self._locked_transcribe_scored, denoised)
                    transcript, stt_confidence = scored.text, scored.mean_logprob
                else:
                    transcript = await asyncio.to_thread(self._locked_transcribe, denoised)
                stt_ms = 1000 * (time.monotonic() - t0)
            t1 = time.monotonic()
            print(f"  [STT {stt_ms:.0f}ms] You said: \"{transcript}\"")

            if self.turn_handler is not None:
                await self.turn_handler(transcript, stt_ms, stt_confidence)
                # A handler that finished without choosing a state (or left
                # one of the busy states behind) must not strand the loop.
                if self.state in (PipelineState.THINKING, PipelineState.SPEAKING,
                                  PipelineState.WAITING):
                    self.state = PipelineState.IDLE
                return

            if not transcript.strip():
                self.state = PipelineState.IDLE
                return

            token_stream = self.llm.generate_stream(transcript, self.conversation_history)
            first_token_timed = {"done": False}

            async def _timed_tokens():
                async for token in token_stream:
                    if not first_token_timed["done"]:
                        first_token_timed["done"] = True
                        t2 = time.monotonic()
                        print(f"  [LLM TTFT {1000 * (t2 - t1):.0f}ms]")
                    yield token

            # Stay in THINKING (barge-in-inert) until audio is actually about
            # to play. Flipping to SPEAKING any earlier means the user's own
            # continued/natural speech during LLM+TTS latency gets treated as
            # an interruption of a response that hasn't started yet.
            first_audio_timed = {"done": False}
            t_llm_start = time.monotonic()

            async for audio_chunk in self.tts.synthesize_stream(_timed_tokens()):
                if not first_audio_timed["done"]:
                    first_audio_timed["done"] = True
                    t3 = time.monotonic()
                    print(f"  [TTS TTFA {1000 * (t3 - t_llm_start):.0f}ms]")
                    self._barge_speech_ms = 0
                    self.state = PipelineState.SPEAKING
                polished = self.tts_postprocessor.process(audio_chunk)
                await self.enqueue_audio(polished)

            self._barge_speech_ms = 0
            self.state = PipelineState.IDLE

        except asyncio.CancelledError:
            # Cancellation only ever comes from _handle_barge_in(), which has
            # already synchronously moved state to LISTENING (to start
            # capturing the new utterance) before this handler runs. Only
            # reset to IDLE if that hasn't happened — otherwise this clobbers
            # the just-entered LISTENING state and silently drops the start
            # of whatever the user said right after interrupting.
            if self.state in (PipelineState.THINKING, PipelineState.SPEAKING,
                              PipelineState.WAITING):
                self.state = PipelineState.IDLE
            raise
        except Exception as exc:
            # Without this, any failure here (Groq network error, STT
            # exception, etc.) kills the background task silently —
            # _handle_state_transition has no recovery branch for THINKING/
            # SPEAKING, so the pipeline would stop responding to speech
            # entirely until the process is restarted.
            print(f"  [error] utterance processing failed: {exc!r}")
            self.state = PipelineState.IDLE
