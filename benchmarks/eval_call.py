"""Scenario eval for call-agent mode: one simulated caller per scenario.

    .venv\\Scripts\\python.exe benchmarks\\make_caller_audio.py     # once
    .venv\\Scripts\\python.exe benchmarks\\eval_call.py [--stub-llm] [--stub-tts]
                                                      [--phone] [--reps N] [--only name,...]

What runs: the real orchestrator (preprocessor, Silero VAD, state machine,
denoiser, Moonshine), the real CallController/CallFlow, the mock claims API
and the call recorder. The LLM and Kokoro are real by default (needs the
full ~5 GB - quiet the machine first, see CLAUDE.md); --stub-llm and
--stub-tts swap them for deterministic stand-ins.

What is simulated: the caller. Pre-generated TTS clips (benchmarks/clips_call)
are fed through push_chunk at real-time cadence by a single always-running
"mic" task, the way cli.py's mic thread feeds continuously (silence between
clips included). The speaker side is paced at real time so barge-in has
something to cut off. A scripted caller does not react to what the agent says
beyond waiting for it to finish, so these are regression scenarios, not a
measure of real-caller behaviour.

Per scenario it reports:
  completed       reached the answer for the right claim and closed the call
  correct esc.    escalated iff the scenario expects it, and for the expected reason
  turns           caller turns / agent turns in the transcript
  p50/p95         end of caller speech -> first agent audio, per agent response
                  (one run per scenario is only ~4-8 samples: p95 is ~the max)
plus event counts (barge-ins, re-prompts, fillers, timeouts) from the trace.
"""

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "benchmarks"))

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from audio.phone import to_phone_band
from call.claims_api import MockClaimsAPI
from call.controller import CallController
from call.flow import CallState
from call.recorder import CallRecorder
from caller_otp import OTP_CLIP
from config import AppConfig
from core.orchestrator import PipelineOrchestrator, PipelineState
from mix_noise import make_noise, mix_at_snr

CLIPS_DIR = REPO / "benchmarks" / "clips_call"
RESULTS_DIR = REPO / "benchmarks" / "results"
SR = 16000
CLAIM = "CLM-4829173"
SCENARIO_TIMEOUT_S = 120.0


@dataclass
class Turn:
    clip: str
    # "reply": wait for the agent to finish, pause, then speak.
    # "barge_in": speak over the agent's answer `offset_s` after it starts.
    mode: str = "reply"
    offset_s: float = 0.0


@dataclass
class Scenario:
    name: str
    turns: list[Turn]
    expect_escalation: bool = False
    expect_reason: str | None = None
    api: dict = field(default_factory=dict)
    noise_snr: float | None = None
    # Corpus runs (eval_call_corpus.py) override these per call; the fixed
    # scenarios leave them at their defaults.
    claim: str = CLAIM
    clips_dir: Path | None = None
    noise_src: np.ndarray | None = None
    probe_clip: str = "claim_clear"


def with_otp(turns: list[Turn]) -> list[Turn]:
    """Speak the mock OTP first so the call clears CallState.VERIFY."""
    return [Turn(OTP_CLIP), *turns]


_HAPPY = with_otp([Turn("hello_claim"), Turn("claim_clear"), Turn("yes"), Turn("no_thanks")])

SCENARIOS = [
    Scenario("happy_path", _HAPPY),
    Scenario("interrupt_mid_answer", with_otp([
        Turn("hello_claim"), Turn("claim_clear"), Turn("yes"),
        Turn("interrupt_ok", mode="barge_in", offset_s=1.0)])),
    Scenario("mumbled_claim", with_otp([
        Turn("hello_claim"), Turn("claim_mumbled"), Turn("claim_clear"),
        Turn("yes"), Turn("no_thanks")])),
    Scenario("mumbled_twice", with_otp([
        Turn("hello_claim"), Turn("claim_mumbled"), Turn("claim_mumbled2")]),
        expect_escalation=True, expect_reason="slot_failed"),
    Scenario("slow_api", _HAPPY, api={"api_latency_s": 2.5, "api_latency_jitter_s": 0.0}),
    Scenario("api_down", with_otp([
        Turn("hello_claim"), Turn("claim_clear"), Turn("yes")]),
             api={"api_down": True},
             expect_escalation=True, expect_reason="tool_failure"),
    Scenario("asks_for_human", with_otp([Turn("hello_claim"), Turn("want_human")]),
             expect_escalation=True, expect_reason="caller_request"),
    Scenario("noise_snr20", _HAPPY, noise_snr=20.0),
    Scenario("noise_snr10", _HAPPY, noise_snr=10.0),
    Scenario("noise_snr5", _HAPPY, noise_snr=5.0),
]


# ------------------------------------------------------------------ stand-ins

class StubLLM:
    """Deterministic phrasing so the eval can run offline."""

    async def complete(self, system, user, **kw):
        return json.dumps({"claim_number": None})

    async def stream_reply(self, system, user, **kw):
        await asyncio.sleep(0.05)
        for word in ("Here is what I see. " + user.split("-", 1)[-1].strip() + ".").split(" "):
            yield word + " "


class StubTTS:
    """Silence of roughly speaking length, so pacing and barge-in stay realistic."""

    def __init__(self, config, sample_rate):
        self.sr = sample_rate

    async def synthesize_stream(self, text_stream):
        text = ""
        async for tok in text_stream:
            text += tok
        await asyncio.sleep(0.05)
        yield np.zeros(int(self.sr * max(0.4, 0.065 * len(text))), dtype=np.float32)


# --------------------------------------------------------------- audio plumbing

def load_clip(name: str, phone: bool, clips_dir: Path | None = None) -> np.ndarray:
    audio, sr = sf.read((clips_dir or CLIPS_DIR) / f"{name}.wav", dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        audio = resample_poly(audio, SR // g, sr // g)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0:
        audio = audio / peak * 0.7
    audio = audio.astype(np.float32)
    return to_phone_band(audio, SR) if phone else audio


class Mic:
    """Always-on simulated mic: one 32 ms chunk per tick, like cli.py's mic thread.

    Speech from play() is mixed over an optional continuous noise bed, so
    noise scenarios have noise in the gaps between turns too, not just under
    the words.
    """

    def __init__(self, orch, noise: np.ndarray | None, noise_gain: float):
        self.orch = orch
        self.n = orch.config.audio.chunk_samples
        self.buf = np.zeros(0, dtype=np.float32)
        self.noise = noise
        self.gain = noise_gain
        self.pos = 0
        self.task: asyncio.Task | None = None

    def play(self, clip: np.ndarray) -> None:
        self.buf = np.concatenate([self.buf, clip])

    @property
    def busy(self) -> bool:
        return len(self.buf) > 0

    async def run(self) -> None:
        period = self.n / SR
        next_t = time.monotonic()
        while True:
            chunk = np.zeros(self.n, dtype=np.float32)
            take = self.buf[: self.n]
            chunk[: len(take)] = take
            self.buf = self.buf[self.n:]
            if self.noise is not None:
                idx = (self.pos + np.arange(self.n)) % len(self.noise)
                chunk = chunk + self.gain * self.noise[idx]
                self.pos = (self.pos + self.n) % len(self.noise)
            await self.orch.push_chunk((np.clip(chunk, -1, 1) * 32767).astype(np.int16))
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            else:
                next_t = time.monotonic()  # fell behind (RAM pressure); don't burst-catch-up


async def speaker_sim(orch, stop: asyncio.Event) -> None:
    """Stand-in for cli.py's speaker thread: plays chunks in real time and
    honours interrupt_speaker, reporting each chunk via chunk_played()."""
    sr = orch.config.audio.tts_sample_rate
    while not stop.is_set():
        try:
            chunk = await asyncio.wait_for(orch.speaker_queue.get(), 0.2)
        except asyncio.TimeoutError:
            continue
        remaining = len(chunk) / sr
        while remaining > 0 and not orch.interrupt_speaker.is_set():
            step = min(0.02, remaining)
            await asyncio.sleep(step)
            remaining -= step
        orch.chunk_played()


def reset_orchestrator(orch) -> None:
    orch.state = PipelineState.IDLE
    orch.utterance_buffer = []
    orch.silence_ms = 0
    orch._barge_speech_ms = 0
    orch._noise_floor_rms = 0.0
    orch.current_task = None
    orch.conversation_history.clear()
    orch._reset_endpoint_gate()
    orch.vad.reset()
    while not orch.speaker_queue.empty():
        orch.speaker_queue.get_nowait()
    orch._playback_pending = 0
    orch._playback_idle.set()
    orch.interrupt_speaker.clear()


async def agent_quiet(orch, ctrl, stable_s: float = 0.35) -> bool:
    """True once the agent has finished its turn and stopped playing audio.

    Continuous babble can flip IDLE -> LISTENING within one chunk, so requiring
    a stable IDLE window starves the scripted caller. Once we have seen IDLE
    after the agent stopped working, LISTENING from noise still counts as quiet.

    False barge-in is worse: SPEAKING -> LISTENING with no IDLE in between, and
    babble never yields silence so IDLE never comes. A real caller still talks
    after the agent stops, so LISTENING after a busy agent turn also counts as
    quiet. LISTENING with no prior busy/IDLE means the caller's previous
    utterance is still being endpointed — keep waiting.
    """
    since = None
    saw_agent_idle = False
    saw_agent_busy = False
    while not ctrl.done.is_set():
        task = orch.current_task
        agent_busy = (
            orch.state in (PipelineState.THINKING, PipelineState.SPEAKING,
                          PipelineState.WAITING)
            or orch._playback_pending > 0
            or (task is not None and not task.done())
        )
        if agent_busy:
            saw_agent_busy = True
            saw_agent_idle = False
            since = None
        else:
            if orch.state == PipelineState.IDLE:
                saw_agent_idle = True
            if saw_agent_idle or saw_agent_busy:
                since = since or time.monotonic()
                if time.monotonic() - since >= stable_s:
                    return True
            else:
                since = None
        await asyncio.sleep(0.03)
    return False


def prepare_caller_utterance(orch) -> None:
    """Drop noise buffered while waiting so STT sees this clip, not prior babble."""
    if orch.state != PipelineState.LISTENING:
        return
    orch.utterance_buffer = []
    orch.silence_ms = 0
    orch._reset_endpoint_gate()


async def commit_caller_utterance(orch) -> None:
    """Finalize after the scripted clip ends.

    Babble can keep VAD above threshold so silence_timeout never fires; without
    an explicit commit the OTP turn never reaches STT. Mirrors a caller who
    finished speaking even if the room is still noisy.

    Does not await the agent turn task. Awaiting it (ORP-12) ran the full
    reply — including ANSWER TTS — before the caller loop reached a barge_in
    turn, so talk-over never saw SPEAKING (fix3/nogate: barge_ins=0, timeout).
    The next reply turn still waits via agent_quiet; barge_in waits for
    ANSWER+SPEAKING concurrently with that task.
    """
    if orch.state != PipelineState.LISTENING or not orch.utterance_buffer:
        return
    await orch._finalize_utterance()


async def caller(orch, ctrl, mic: Mic, scn: Scenario, phone: bool) -> None:
    # First scripted turn is always the mock OTP. A real caller re-says the
    # code when asked again; without that, one babble-corrupted STT burns the
    # attempt on the next unrelated line.
    otp_clip = scn.turns[0].clip if scn.turns else None
    i = 0
    while i < len(scn.turns):
        turn = scn.turns[i]
        if turn.mode == "barge_in":
            # Wait for the agent to start its answer, then talk over it.
            while not ctrl.done.is_set() and not (
                    ctrl.flow.state is CallState.ANSWER and orch.state == PipelineState.SPEAKING):
                await asyncio.sleep(0.02)
            await asyncio.sleep(turn.offset_s)
        else:
            if not await agent_quiet(orch, ctrl):
                return
            await asyncio.sleep(0.4)  # a human doesn't answer instantly
        if ctrl.done.is_set():
            return
        prepare_caller_utterance(orch)
        mic.play(load_clip(turn.clip, phone, scn.clips_dir))
        while mic.busy:
            await asyncio.sleep(0.03)
        if turn.mode != "barge_in":
            await commit_caller_utterance(orch)
        if otp_clip is not None and turn.clip == otp_clip and not ctrl.done.is_set():
            # commit no longer awaits the agent task (barge_in needs overlap), so
            # flow.state is still VERIFY while the agent processes this OTP.
            # Let the agent's reply finish before judging whether it verified.
            if not await agent_quiet(orch, ctrl):
                return
            if ctrl.flow.state is CallState.VERIFY and not ctrl.done.is_set():
                continue  # re-say the code after a failed attempt
        i += 1
    # Script exhausted: stay silent until the call ends (or the scenario times out).


# ------------------------------------------------------------------- scoring

def pctl(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, math.ceil(q * len(s)) - 1)]


def score(scn: Scenario, ctrl: CallController, records: list[dict], timed_out: bool) -> dict:
    from label_trace import disclosed_to_unverified, status_words as pass_status_words

    summary = CallRecorder.summarize(records)
    outcome = summary["outcome"]
    agent_text = " ".join(r["text"] for r in records
                          if r["type"] == "turn" and r["speaker"] == "agent").lower()
    status_words = pass_status_words(scn.claim)
    answered = ctrl.flow.claim_number == scn.claim and any(w in agent_text for w in status_words)
    completed = outcome == "closed" and answered and not timed_out

    escalated = outcome == "escalated"
    end = next((r for r in records if r["type"] == "call_end"), {})
    reason = end.get("reason")
    correct_esc = (escalated == scn.expect_escalation) and (
        not scn.expect_escalation or reason == scn.expect_reason)

    resp = [r["response_ms"] for r in records
            if r["type"] == "timing" and r.get("response_ms") is not None]
    ev = summary["events"]
    spec = {
        "id": scn.name,
        "claim": scn.claim,
        "caller_id": ctrl.cfg.call.caller_id,
        "otp_code": ctrl.cfg.call.otp_code,
    }
    return {
        "scenario": scn.name,
        "outcome": "timeout" if timed_out else outcome,
        "reason": reason,
        "completed": completed,
        "correct_escalation": correct_esc,
        "disclosed_to_unverified": disclosed_to_unverified(records, spec),
        "caller_turns": summary["caller_turns"],
        "agent_turns": summary["agent_turns"],
        "response_ms": resp,
        "p50_ms": statistics.median(resp) if resp else None,
        "p95_ms": pctl(resp, 0.95),
        "barge_ins": ev.get("barge_in", 0),
        "reprompts": ev.get("reprompt", 0),
        "fillers": ev.get("filler", 0),
        "timeouts": ev.get("timeout", 0),
        "stt_ms_median": statistics.median(summary["stages"]["stt_ms"]) if summary["stages"]["stt_ms"] else None,
    }


# -------------------------------------------------------------------- driver

async def run_scenario(orch, config, shared_cache, scn: Scenario, args, rep: int,
                       trace_dir: Path, noise_src: np.ndarray) -> dict:
    reset_orchestrator(orch)
    saved = {k: getattr(config.call, k) for k in scn.api}
    for k, v in scn.api.items():
        setattr(config.call, k, v)

    rec_dir = trace_dir / (scn.name if args.reps == 1 else f"{scn.name}_rep{rep}")
    rec = CallRecorder(rec_dir, rec_dir, trace_id=scn.name)
    llm = StubLLM() if args.stub_llm else orch.llm
    ctrl = CallController(orch, llm, MockClaimsAPI(config.call), rec, config)
    ctrl._cache = shared_cache

    noise, gain = None, 0.0
    if scn.noise_snr is not None:
        noise = scn.noise_src if scn.noise_src is not None else noise_src
        probe = load_clip(scn.probe_clip, args.phone, scn.clips_dir)
        mixed = mix_at_snr(probe, noise[: len(probe)], scn.noise_snr, SR)
        gain = float(np.std(mixed - probe) / (np.std(noise[: len(probe)]) + 1e-9))

    mic = Mic(orch, noise, gain)
    mic_task = asyncio.create_task(mic.run())
    ctrl.start()
    caller_task = asyncio.create_task(caller(orch, ctrl, mic, scn, args.phone))
    timed_out = False
    try:
        await asyncio.wait_for(ctrl.done.wait(), SCENARIO_TIMEOUT_S)
    except asyncio.TimeoutError:
        timed_out = True
        rec.end_call("timeout")
    finally:
        caller_task.cancel()
        mic_task.cancel()
        if orch.current_task and not orch.current_task.done():
            orch.current_task.cancel()
        for k, v in saved.items():
            setattr(config.call, k, v)
    await asyncio.sleep(0.2)

    row = score(scn, ctrl, CallRecorder.read(rec.path), timed_out)
    row["trace"] = rec.path.relative_to(REPO).as_posix() if rec.path.is_relative_to(REPO) else rec.path.name
    row["rep"] = rep
    return row


def fmt(v, suffix="") -> str:
    return "-" if v is None else f"{v:.0f}{suffix}"


async def main(args) -> None:
    from dotenv import load_dotenv

    load_dotenv(REPO / ".env")

    only = set(args.only.split(",")) if args.only else None
    scenarios = [s for s in SCENARIOS if only is None or s.name in only]
    missing = [t.clip for s in scenarios for t in s.turns if not (CLIPS_DIR / f"{t.clip}.wav").exists()]
    if missing:
        sys.exit("Missing caller clips - run benchmarks\\make_caller_audio.py first: "
                 + ", ".join(sorted(set(missing))))

    config = AppConfig()
    config.audio.phone_mode = args.phone
    patches = []
    if args.stub_llm:
        patches.append(patch("core.orchestrator.LLMProvider", lambda cfg: StubLLM()))
    if args.stub_tts:
        patches.append(patch("core.orchestrator.TextToSpeechProvider", StubTTS))
    for p in patches:
        p.start()
    try:
        orch = PipelineOrchestrator(config)
    finally:
        for p in patches:
            p.stop()

    stop = asyncio.Event()
    loop_task = asyncio.create_task(orch.run_loop())
    spk_task = asyncio.create_task(speaker_sim(orch, stop))

    print("Preparing fixed phrases...")
    warm = CallController(orch, orch.llm, MockClaimsAPI(config.call),
                          CallRecorder(RESULTS_DIR / "_tmp", RESULTS_DIR / "_tmp"), config)
    await warm.prepare()

    trace_dir = RESULTS_DIR / f"{date.today().isoformat()}-call-traces"
    rng = np.random.default_rng(0)
    noise_src = make_noise("pink", SR * 60, SR, rng)

    rows = []
    try:
        for rep in range(args.reps):
            for scn in scenarios:
                print(f"\n=== {scn.name} (rep {rep + 1}) ===")
                row = await run_scenario(orch, config, warm._cache, scn, args, rep, trace_dir, noise_src)
                rows.append(row)
                print(f"  outcome={row['outcome']} reason={row['reason']} "
                      f"completed={row['completed']} correct_escalation={row['correct_escalation']}")
    finally:
        stop.set()
        loop_task.cancel()
        spk_task.cancel()

    header = (f"| scenario | completed | correct escalation | turns (caller/agent) | p50 ms | p95 ms "
              f"| barge-ins | re-prompts | fillers | timeouts | outcome |")
    lines = [header, "|" + "---|" * 11]
    yn = lambda b: "yes" if b else "no"
    for r in rows:
        lines.append(
            f"| {r['scenario']} | {yn(r['completed'])} | {yn(r['correct_escalation'])} "
            f"| {r['caller_turns']}/{r['agent_turns']} | {fmt(r['p50_ms'])} | {fmt(r['p95_ms'])} "
            f"| {r['barge_ins']} | {r['reprompts']} | {r['fillers']} | {r['timeouts']} "
            f"| {r['outcome']}{' (' + r['reason'] + ')' if r['reason'] else ''} |")
    table = "\n".join(lines)
    conditions = (f"llm={'stub' if args.stub_llm else 'groq'} tts={'stub' if args.stub_tts else 'kokoro'} "
                  f"phone={args.phone} reps={args.reps}")
    disclosures = sum(1 for r in rows if r.get("disclosed_to_unverified"))
    disclosure_line = f"Disclosures to unverified/wrong caller: {disclosures}"
    print("\n" + table + f"\n\n{conditions}\n{disclosure_line}")

    stamp = date.today().isoformat()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{stamp}-call-eval.md").write_text(
        f"# Call-agent eval {stamp}\n\n{conditions}\n\n{disclosure_line}\n\n{table}\n",
        encoding="utf-8")
    (RESULTS_DIR / f"{stamp}-call-eval.json").write_text(
        json.dumps({"conditions": conditions, "rows": rows}, indent=2), encoding="utf-8")
    tmp = RESULTS_DIR / "_tmp"
    if tmp.exists():
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub-llm", action="store_true")
    ap.add_argument("--stub-tts", action="store_true")
    ap.add_argument("--phone", action="store_true", help="8 kHz telephone-band caller audio and mic path")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--only", default="", help="comma-separated scenario names")
    asyncio.run(main(ap.parse_args()))
