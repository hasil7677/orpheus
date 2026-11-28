from typing import Literal

from pydantic import BaseModel, Field


class AudioConfig(BaseModel):
    sample_rate: int = Field(default=16000, description="Input sample rate for VAD/STT")
    tts_sample_rate: int = Field(default=24000, description="Output sample rate from Kokoro")
    chunk_ms: int = Field(default=32, description="Buffer size in milliseconds (Silero VAD needs 32ms)")
    channels: int = Field(default=1, description="Mono audio required")
    phone_mode: bool = Field(default=False, description="Band-limit mic input to 8 kHz telephone quality")

    @property
    def chunk_samples(self) -> int:
        return int(self.sample_rate * self.chunk_ms / 1000)


class VADConfig(BaseModel):
    threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Speech probability threshold")
    silence_timeout_ms: int = Field(default=650, description="Consecutive silence before cutting utterance")
    min_speech_ms: int = Field(default=250, description="Minimum duration to be considered valid speech")
    min_barge_in_ms: int = Field(
        default=320,
        ge=0,
        description=(
            "Consecutive speech required while SPEAKING/WAITING before a barge-in "
            "cancels playback. 0 restores single-chunk barge-in. Default 320ms "
            "(10 x 32ms chunks) ignores brief VAD spikes from babble/noise while "
            "still letting a real caller talk over the agent."
        ),
    )
    barge_energy_margin_db: float = Field(
        default=3.0,
        description=(
            "While SPEAKING/WAITING, a VAD-positive chunk only counts toward "
            "min_barge_in_ms if its RMS is at least this many dB above the "
            "rolling noise-floor estimate. Continuous babble is speech-like to "
            "Silero (prob~0.98) but sits at the ambient floor; a real talk-over "
            "adds energy on top. <=0 disables the energy gate (VAD-only)."
        ),
    )
    max_listen_ms: int = Field(
        default=8000,
        ge=0,
        description=(
            "Hard cap on a single LISTENING buffer. Continuous babble can keep "
            "VAD above threshold indefinitely, so silence_timeout_ms never fires "
            "and the pipeline would stay LISTENING forever after a false barge-in. "
            "At this cap the buffer is discarded and state returns to IDLE (no STT) "
            "so noise cannot burn OTP attempts. 0 disables the cap."
        ),
    )

    endpoint_mode: Literal["fixed", "punctuation", "turn_detector"] = Field(
        default="fixed",
        description=(
            "How the end of a turn is decided. 'fixed' waits silence_timeout_ms "
            "of continuous silence — cheap, predictable, and what the measured "
            "latency table was produced with. 'punctuation' cuts the wait to "
            "silence_floor_ms, transcribes what has been buffered so far, and "
            "finalizes only if the transcript looks like a finished sentence; "
            "otherwise it keeps listening up to silence_ceiling_ms. Costs no "
            "extra memory (Moonshine is already resident) and no extra STT pass "
            "on the common case, because the transcript that answered the "
            "question is the one handed to the LLM. 'turn_detector' uses the "
            "same floor/recheck/ceiling shape but asks a dedicated audio model "
            "(smart-turn-v3, see models/turn_detector.py) instead of STT+regex — "
            "no transcript comes out of the check, so STT still runs once after "
            "the decision, same cost as 'fixed', just with a smarter cutoff."
        ),
    )
    turn_detector_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="turn_detector mode: probability above which a turn counts as complete",
    )
    silence_floor_ms: int = Field(
        default=300,
        description="punctuation mode: silence before the first turn-complete check",
    )
    silence_ceiling_ms: int = Field(
        default=2000,
        description=(
            "punctuation mode: hard cap on the wait. Finalizes unconditionally "
            "at this point so a transcript that never gains punctuation — or an "
            "STT failure inside the gate — can't hang the turn."
        ),
    )
    endpoint_recheck_ms: int = Field(
        default=250,
        description="punctuation mode: extra silence to accrue before asking again",
    )

    @property
    def max_endpoint_wait_ms(self) -> int:
        """Longest silence the endpointer can wait before it must finalize.

        Benchmark harnesses use this to size the silence tail they append to a
        clip; a tail shorter than this never triggers endpointing at all.
        """
        if self.endpoint_mode == "fixed":
            return self.silence_timeout_ms
        return self.silence_ceiling_ms


class ModelConfig(BaseModel):
    stt_model: str = Field(default="moonshine/base")
    tts_voice: str = Field(default="af_heart")
    tts_speed: float = Field(default=1.0)
    llm_model: str = Field(default="openai/gpt-oss-20b", description="Groq model id")
    llm_system_prompt: str = Field(
        default=(
            "You are a helpful voice assistant. Keep responses concise, "
            "conversational, and under 3 sentences when possible. Do not use "
            "markdown, emojis, or stage directions like *smiles*."
        )
    )
    llm_max_tokens: int = Field(default=256)
    llm_max_history_turns: int = Field(
        default=10,
        description=(
            "Max user+assistant turn pairs kept in conversation_history. Older "
            "turns are dropped once exceeded — otherwise the full history is "
            "resent to Groq every request and grows unboundedly for a "
            "long-running conversation, eventually hitting the model's context "
            "window and increasing latency/cost along the way."
        ),
    )


class AudioProcessingConfig(BaseModel):
    highpass_cutoff_hz: int = Field(default=80)
    enable_noise_reduction: bool = Field(default=True, description="Applied once per utterance, not per-chunk")
    target_lufs: float = Field(default=-16.0)
    tts_apply_effects: bool = Field(
        default=False,
        description=(
            "De-ess/compress/LUFS-normalize Kokoro's output. Off by default: Kokoro's "
            "raw audio is already clean, and this chain runs per streamed chunk (not "
            "once per utterance), so filter/loudness state resets each call and "
            "produces audible artifacts (clicks, pumping) rather than improving it."
        ),
    )


class CallConfig(BaseModel):
    """Call-agent mode (insurance claim status line). Unused by the plain pipeline."""

    claim_pattern: str = Field(default=r"^CLM-\d{7}$", description="Canonical claim number format")
    max_slot_attempts: int = Field(default=2, description="Failed claim-number attempts before escalating")
    max_barge_ins: int = Field(default=3, description="Barge-ins per call before escalating")
    no_input_timeout_s: float = Field(
        default=20.0,
        description="End the call if no caller turn arrives. 0 disables the watch.",
    )
    stt_confidence_floor: float = Field(
        default=-1.0,
        description=(
            "Mean token log-prob below which a transcript counts as low confidence. "
            "Placeholder, tuned on a handful of eval clips - not calibrated."
        ),
    )

    filler_after_s: float = Field(default=1.0, description="Play a filler phrase if the API hasn't answered by then")
    api_timeout_s: float = Field(default=5.0, description="Per-attempt claims API timeout")
    api_retries: int = Field(default=1, description="Retries after a timeout/failure before apologising and escalating")

    # Mock claims API
    api_latency_s: float = Field(default=0.4, description="Mock API mean latency")
    api_latency_jitter_s: float = Field(default=0.2)
    api_failure_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    api_down: bool = Field(default=False, description="Mock API never answers")
    api_seed: int = Field(default=0)

    # Mock code only - not sent to a phone, not real identity verification.
    # Stand-in until a real OTP provider exists. caller_id is who a matching
    # mock code maps to; authorization still checks that id against the claim owner.
    otp_code: str = Field(
        default="000000",
        description="Mock OTP code (000000). Not delivered to a phone; not real identity verification.",
    )
    otp_max_attempts: int = Field(
        default=4,
        description=(
            "Wrong or empty codes before escalation. Exact 6-digit match still "
            "required; under babble Moonshine often returns a wrong-length run "
            "on early tries, so a few retries are needed before giving up."
        ),
    )
    caller_id: str = Field(
        default="user-1",
        description="Caller id a matching mock OTP maps to (mock only, not real identity verification)",
    )

    calls_dir: str = Field(default="calls", description="Per-call JSONL transcripts (git-ignored)")
    handoffs_dir: str = Field(default="handoffs", description="Escalation handoff JSON (git-ignored)")


class AppConfig(BaseModel):
    audio: AudioConfig = AudioConfig()
    vad: VADConfig = VADConfig()
    models: ModelConfig = ModelConfig()
    processing: AudioProcessingConfig = AudioProcessingConfig()
    call: CallConfig = CallConfig()
