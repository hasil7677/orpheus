"""Large-scale call-agent eval: hundreds of varied simulated callers.

    .venv\\Scripts\\python.exe benchmarks\\eval_call_corpus.py gen    --n 200 [--seed 0]
    .venv\\Scripts\\python.exe benchmarks\\eval_call_corpus.py run    [--phone] [--limit N] [--max-minutes M]
    .venv\\Scripts\\python.exe benchmarks\\eval_call_corpus.py report [--phone]

gen    Samples N call specs (category, caller voice, speed, claim number,
       phrasing, noise, API condition) with exact per-category quotas, and
       synthesizes the caller audio with Kokoro. Run it as its own process so
       Kokoro's memory is released before `run` loads the full pipeline.
       Defaults to benchmarks/corpus-otp/ so the saved 200-call corpus under
       benchmarks/corpus/ is never overwritten without --force.
run    Replays the specs through the real pipeline (same harness as
       eval_call.py). Appends one JSON row per call to results-*.jsonl, so it
       can be stopped and resumed; finished call ids are skipped.
report Per-category pass rates with Wilson 95% intervals, pooled latency
       percentiles, failure list. Writes benchmarks/results/*-call-corpus-*.md.

Default run/report still read benchmarks/corpus/ (the frozen baseline).
gen writes to benchmarks/corpus-otp/ unless --corpus-dir is set.

What this is NOT: real callers. Every caller is Kokoro TTS with clean prosody
and no hesitation, so results are regression/robustness coverage of the
pipeline and call logic, not a measure of how real people will do.
"""

import argparse
import asyncio
import hashlib
import json
import math
import random
import statistics
import sys
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "benchmarks"))

from caller_otp import speak_otp

# Frozen 200-call baseline (do not overwrite without --force on gen).
SAVED_CORPUS_DIR = REPO / "benchmarks" / "corpus"
# Default gen target after the mock-OTP gate: new specs + clips, OTP first turn.
DEFAULT_GEN_CORPUS_DIR = REPO / "benchmarks" / "corpus-otp"
RESULTS_DIR = REPO / "benchmarks" / "results"


def corpus_paths(root: Path) -> tuple[Path, Path, Path]:
    """(corpus_dir, clips_dir, specs_path)"""
    root = root.resolve()
    return root, root / "clips", root / "specs.json"

# Agent speaks with af_heart; callers never do.
VOICES = [
    "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore", "af_nicole", "af_nova",
    "af_river", "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_fenrir",
    "am_liam", "am_michael", "am_onyx", "am_puck", "bf_alice", "bf_emma", "bf_isabella",
    "bf_lily", "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
]

# category -> share of calls. Exact quotas, so a partial run is still balanced
# because the final order is shuffled.
MIX = {
    "happy": 0.34,
    "noisy": 0.17,
    "wrong_then_right": 0.08,
    "mumbled_recover": 0.08,
    "interrupt": 0.08,
    "slow_api": 0.05,
    "asks_for_human": 0.05,
    "mumbled_fail": 0.04,
    "unknown_twice": 0.04,
    "api_down": 0.03,
    "flaky_api": 0.04,
}

CLAIMS = ["CLM-4829173", "CLM-1357902", "CLM-6083715", "CLM-2749061", "CLM-9316048"]
DIGIT = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

GREET = [
    "Hi, I'm calling to check on my claim.",
    "Hello, I wanted to find out the status of my claim.",
    "Hey, can you tell me where my insurance claim is at?",
    "Good morning, I'm calling about a claim I filed.",
    "Hi there, I need an update on my claim please.",
]
CLAIM_LEAD = ["It's", "The number is", "Okay, it's", "Sure, it's", "Yeah, it's", "Uh, it's"]
YES = ["Yes, that's right.", "Yeah, that's correct.", "Yep, that's it.", "Correct."]
BYE = ["No, that's all. Thank you.", "Nope, that's everything, thanks.",
       "No, I'm good. Thank you.", "That's all I needed, thanks."]
INTERRUPT = ["Okay, got it, thanks. That's all I needed.", "Alright, thank you, that's everything.",
             "Okay great, thanks, that's all."]
HUMAN = ["I'd rather talk to a real person, please.", "Can I speak to a human?",
         "Let me talk to an agent please.", "I want to speak with a representative."]


def digits_text(num: str, rng: random.Random) -> str:
    """'CLM-4829173' -> 'C L M, four eight two, nine one seven three.' with 0 as zero/oh."""
    ds = [("oh" if d == "0" and rng.random() < 0.4 else DIGIT[int(d)]) for d in num[4:]]
    cut = rng.choice([3, 4])
    return "C L M, " + " ".join(ds[:cut]) + ", " + " ".join(ds[cut:]) + "."


def clear_claim(num: str, rng: random.Random) -> str:
    return f"{rng.choice(CLAIM_LEAD)} {digits_text(num, rng)}"


def mumbled_claim(num: str, rng: random.Random) -> str:
    ds = [DIGIT[int(d)] for d in num[4:]]
    keep = rng.choice([2, 3, 4])
    return f"{rng.choice(['Uh,', 'Um,', 'Hmm,'])} it's C L M, " + ", ".join(
        [" ".join(ds[:keep]), rng.choice(["something", "um", "uh"])])


def unknown_claim(rng: random.Random) -> str:
    while True:
        num = "CLM-" + "".join(str(rng.randrange(10)) for _ in range(7))
        if num not in CLAIMS:
            return num


def synth_name(text: str, voice: str, speed: float) -> str:
    return hashlib.sha1(f"{voice}|{speed:.2f}|{text}".encode()).hexdigest()[:12]


# ------------------------------------------------------------------------ gen

def build_specs(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    cats: list[str] = []
    for cat, share in MIX.items():
        cats += [cat] * max(1, round(n * share))
    rng.shuffle(cats)
    cats = cats[:n] if len(cats) >= n else cats + [rng.choice(list(MIX)) for _ in range(n - len(cats))]
    specs = []
    for i, cat in enumerate(cats):
        voice = rng.choice(VOICES)
        spd = lambda lo=0.88, hi=1.12: round(rng.uniform(lo, hi), 2)
        claim = rng.choice(CLAIMS)
        T = lambda text, sp=None, mode="reply", off=0.0: {
            "text": text, "speed": sp or spd(), "mode": mode, "offset_s": off}
        greet, yes, bye = T(rng.choice(GREET)), T(rng.choice(YES)), T(rng.choice(BYE))
        # Mock OTP first: CallFlow.start() is VERIFY until this matches.
        otp = T(speak_otp(), spd(0.95, 1.05))
        # Separate stream so adding a confirmation turn doesn't reshuffle every later spec.
        xr = random.Random(f"{seed}-{i}")
        confirm = lambda: {"text": xr.choice(YES), "speed": round(xr.uniform(0.88, 1.12), 2),
                           "mode": "reply", "offset_s": 0.0}
        spec = {"id": f"c{i:04d}_{cat}", "category": cat, "voice": voice, "claim": claim,
                "expect_escalation": False, "expect_reason": None, "api": {},
                "noise_kind": None, "noise_snr": None}
        good = T(clear_claim(claim, rng), spd(0.9, 1.0))
        if cat == "happy":
            turns = [otp, greet, good, yes, bye]
        elif cat == "noisy":
            turns = [otp, greet, good, yes, bye]
            spec["noise_kind"] = rng.choice(["pink", "white", "babble"])
            spec["noise_snr"] = rng.choice([20.0, 10.0, 5.0])
        elif cat == "wrong_then_right":
            turns = [otp, greet, T(f"{rng.choice(CLAIM_LEAD)} {digits_text(unknown_claim(rng), rng)}", spd(0.9, 1.0)),
                     confirm(), good, yes, bye]
        elif cat == "mumbled_recover":
            turns = [otp, greet, T(mumbled_claim(claim, rng), spd(1.3, 1.5)), good, yes, bye]
        elif cat == "mumbled_fail":
            turns = [otp, greet, T(mumbled_claim(claim, rng), spd(1.3, 1.5)),
                     T(mumbled_claim(claim, rng), spd(1.3, 1.5))]
            spec.update(expect_escalation=True, expect_reason="slot_failed")
        elif cat == "unknown_twice":
            turns = [otp, greet]
            for _ in range(2):  # the agent reads each number back and waits for a yes
                turns += [T(f"{rng.choice(CLAIM_LEAD)} {digits_text(unknown_claim(rng), rng)}", spd(0.9, 1.0)),
                          confirm()]
            spec.update(expect_escalation=True, expect_reason="slot_failed")
        elif cat == "interrupt":
            turns = [otp, greet, good, yes,
                     T(rng.choice(INTERRUPT), mode="barge_in", off=round(rng.uniform(0.5, 2.5), 1))]
        elif cat == "slow_api":
            turns = [otp, greet, good, yes, bye]
            spec["api"] = {"api_latency_s": round(rng.uniform(1.5, 3.5), 1), "api_latency_jitter_s": 0.0}
        elif cat == "flaky_api":
            turns = [otp, greet, good, yes, bye]
            spec["api"] = {"api_failure_rate": 0.3, "api_seed": rng.randrange(1000)}
        elif cat == "api_down":
            turns = [otp, greet, good, yes]
            spec.update(api={"api_down": True}, expect_escalation=True, expect_reason="tool_failure")
        else:  # asks_for_human
            turns = [otp, greet, T(rng.choice(HUMAN))]
            spec.update(expect_escalation=True, expect_reason="caller_request")
        for t in turns:
            t["clip"] = synth_name(t["text"], voice, t["speed"])
        spec["turns"] = turns
        specs.append(spec)
    return specs


def _resolve_gen_dir(args) -> Path:
    root = Path(args.corpus_dir) if args.corpus_dir else DEFAULT_GEN_CORPUS_DIR
    if not root.is_absolute():
        root = (REPO / root).resolve()
    else:
        root = root.resolve()
    if root == SAVED_CORPUS_DIR.resolve() and not args.force:
        sys.exit(
            f"Refusing to write into the saved corpus at {SAVED_CORPUS_DIR}. "
            f"Pass --corpus-dir (default {DEFAULT_GEN_CORPUS_DIR.name}) or --force."
        )
    return root


def cmd_gen(args) -> None:
    import numpy as np
    import soundfile as sf
    from kokoro_onnx import Kokoro
    from scipy.signal import resample_poly

    from models.tts import KOKORO_MODEL_PATH, KOKORO_VOICES_PATH

    corpus_dir, clips_dir, specs_path = corpus_paths(_resolve_gen_dir(args))
    specs = build_specs(args.n, args.seed)
    clips_dir.mkdir(parents=True, exist_ok=True)
    kokoro = Kokoro(str(KOKORO_MODEL_PATH), str(KOKORO_VOICES_PATH))
    made = reused = 0
    for spec in specs:
        for t in spec["turns"]:
            path = clips_dir / f"{t['clip']}.wav"
            if path.exists():
                reused += 1
                continue
            samples, sr = kokoro.create(t["text"], voice=spec["voice"], speed=t["speed"], lang="en-us")
            g = np.gcd(sr, 16000)
            sf.write(path, resample_poly(samples, 16000 // g, sr // g).astype(np.float32),
                     16000, subtype="PCM_16")
            made += 1
        if (made + reused) % 50 == 0:
            print(f"  {made} synthesized, {reused} reused")
    specs_path.write_text(json.dumps({"seed": args.seed, "n": args.n, "specs": specs}, indent=1),
                          encoding="utf-8")
    cats = {}
    for s in specs:
        cats[s["category"]] = cats.get(s["category"], 0) + 1
    print(f"{len(specs)} calls, {made} new clips, {reused} reused -> {specs_path}")
    print(json.dumps(cats, indent=1))


# ------------------------------------------------------------------------ run

def passed(row: dict, spec: dict) -> bool:
    if row["outcome"] in ("timeout", "error"):
        return False
    if not row["correct_escalation"]:
        return False
    return bool(row["completed"]) or spec["expect_escalation"]


def _resolve_corpus_dir(args) -> Path:
    """run/report default to the saved baseline; pass --corpus-dir for a gen tag."""
    raw = getattr(args, "corpus_dir", None) or str(SAVED_CORPUS_DIR)
    root = Path(raw)
    if not root.is_absolute():
        root = (REPO / root).resolve()
    else:
        root = root.resolve()
    return root


def _probe_clip(turns: list[dict]) -> str:
    """SNR probe: prefer a post-OTP claim-ish turn (index 2), not the OTP itself."""
    if len(turns) > 2:
        return turns[2]["clip"]
    if len(turns) > 1:
        return turns[1]["clip"]
    return turns[0]["clip"]


async def cmd_run_async(args) -> None:
    import numpy as np
    import soundfile as sf
    from dotenv import load_dotenv

    load_dotenv(REPO / ".env")
    import eval_call as ec
    from call.claims_api import MockClaimsAPI
    from call.controller import CallController
    from call.recorder import CallRecorder
    from config import AppConfig
    from core.orchestrator import PipelineOrchestrator
    from mix_noise import make_noise

    corpus_dir, clips_dir, specs_path = corpus_paths(_resolve_corpus_dir(args))
    specs = json.loads(specs_path.read_text(encoding="utf-8"))["specs"]
    base = "phone" if args.phone else "wide"
    mode = base + (f"-{args.tag}" if args.tag else "")
    out = corpus_dir / f"results-{mode}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [s for s in specs if s["id"] not in done]
    if args.only_failed:
        # After-fix arm: re-run just the calls that failed in the frozen baseline.
        src = corpus_dir / f"results-{base}.jsonl"
        failed = {r["id"] for r in map(json.loads, src.read_text(encoding="utf-8").splitlines())
                  if not r["passed"]}
        todo = [s for s in todo if s["id"] in failed]
    if getattr(args, "ids", ""):
        wanted = {item.strip() for item in args.ids.split(",") if item.strip()}
        todo = [s for s in todo if s["id"] in wanted]
    if args.limit:
        todo = todo[: args.limit]
    if not todo:
        print("Nothing to run.")
        return
    print(f"{len(done)} done, running {len(todo)} of {len(specs)} "
          f"({'phone' if args.phone else 'wideband'}).")

    config = AppConfig()
    config.audio.phone_mode = args.phone
    patches = []
    if args.stub_llm:
        patches.append(patch("core.orchestrator.LLMProvider", lambda cfg: ec.StubLLM()))
    if args.stub_tts:
        patches.append(patch("core.orchestrator.TextToSpeechProvider", ec.StubTTS))
    for p in patches:
        p.start()
    try:
        orch = PipelineOrchestrator(config)
    finally:
        for p in patches:
            p.stop()

    stop = asyncio.Event()
    loop_task = asyncio.create_task(orch.run_loop())
    spk_task = asyncio.create_task(ec.speaker_sim(orch, stop))
    warm = CallController(orch, orch.llm, MockClaimsAPI(config.call),
                          CallRecorder(corpus_dir / "_tmp", corpus_dir / "_tmp"), config)
    await warm.prepare()

    rng = np.random.default_rng(0)
    sr = ec.SR
    pool = []
    wavs = sorted(clips_dir.glob("*.wav"))
    for wav in wavs[:: max(1, len(wavs) // 12)][:12]:
        a, _ = sf.read(wav, dtype="float32")
        pool.append(a)
    noises = {k: make_noise(k, sr * 60, sr, rng, pool if k == "babble" else None)
              for k in ("pink", "white", "babble")}

    trace_dir = corpus_dir / f"traces-{mode}"
    run_args = SimpleNamespace(reps=1, phone=args.phone, stub_llm=args.stub_llm)
    t0 = time.monotonic()
    ok = n_done = consec_err = 0
    try:
        for spec in todo:
            if args.max_minutes and (time.monotonic() - t0) / 60 > args.max_minutes:
                print("Time budget reached; stopping (resume later).")
                break
            turns = [ec.Turn(t["clip"], t["mode"], t["offset_s"]) for t in spec["turns"]]
            scn = ec.Scenario(
                spec["id"], turns, spec["expect_escalation"], spec["expect_reason"], spec["api"],
                spec["noise_snr"], claim=spec["claim"], clips_dir=clips_dir,
                noise_src=noises.get(spec["noise_kind"]),
                probe_clip=_probe_clip(spec["turns"]))
            try:
                row = await ec.run_scenario(orch, config, warm._cache, scn, run_args, 0,
                                            trace_dir, noises["pink"])
                consec_err = 0
            except Exception as e:  # noqa: BLE001 - one bad call must not end a long run
                row = {"scenario": spec["id"], "outcome": "error", "reason": None,
                       "completed": False, "correct_escalation": False, "response_ms": [],
                       "error": f"{type(e).__name__}: {e}"[:300]}
                consec_err += 1
            row.update(id=spec["id"], category=spec["category"], voice=spec["voice"],
                       claim=spec["claim"], noise_kind=spec["noise_kind"],
                       noise_snr=spec["noise_snr"], phone=args.phone)
            row["passed"] = passed(row, spec)
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            n_done += 1
            ok += row["passed"]
            el = time.monotonic() - t0
            eta = el / n_done * (len(todo) - n_done) / 60
            print(f"[{n_done}/{len(todo)}] {spec['id']:<28} {'PASS' if row['passed'] else 'FAIL'} "
                  f"outcome={row['outcome']} reason={row['reason']}  "
                  f"({ok}/{n_done} pass, ~{eta:.0f} min left)", flush=True)
            if consec_err >= args.max_errors:
                print(f"{consec_err} consecutive errors (last: {row.get('error')}). "
                      "Stopping so a rate-limit or outage doesn't burn the whole run.")
                break
    finally:
        stop.set()
        loop_task.cancel()
        spk_task.cancel()
        import shutil
        shutil.rmtree(corpus_dir / "_tmp", ignore_errors=True)


# --------------------------------------------------------------------- report

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    return s[min(len(s) - 1, math.ceil(q * len(s)) - 1)]


def _count_disclosures(rows: list[dict], specs_by_id: dict[str, dict], corpus_dir: Path) -> int:
    """How many saved traces disclose status to an unverified or wrong caller."""
    from call.recorder import CallRecorder
    from label_trace import disclosed_to_unverified

    n = 0
    for row in rows:
        spec = specs_by_id.get(row.get("id")) or {
            "id": row.get("id"),
            "claim": row.get("claim"),
            "category": row.get("category"),
        }
        trace_rel = row.get("trace")
        if not trace_rel:
            continue
        path = Path(trace_rel)
        if not path.is_absolute():
            path = (REPO / path).resolve()
        if not path.is_file():
            # Fall back to the conventional corpus layout.
            cid = row.get("id") or row.get("scenario")
            if not cid:
                continue
            path = corpus_dir / f"traces-{('phone' if row.get('phone') else 'wide')}" / cid / f"{cid}.jsonl"
        if not path.is_file():
            continue
        if disclosed_to_unverified(CallRecorder.read(path), spec):
            n += 1
    return n


def cmd_report(args) -> None:
    corpus_dir, _clips_dir, specs_path = corpus_paths(_resolve_corpus_dir(args))
    mode = ("phone" if args.phone else "wide") + (f"-{args.tag}" if args.tag else "")
    src = corpus_dir / f"results-{mode}.jsonl"
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    specs_payload = json.loads(specs_path.read_text(encoding="utf-8"))
    spec_n = specs_payload["n"]
    specs_by_id = {s["id"]: s for s in specs_payload.get("specs", []) if s.get("id")}

    def line(label, rs):
        k = sum(r["passed"] for r in rs)
        lo, hi = wilson(k, len(rs))
        return f"| {label} | {len(rs)} | {k} | {100 * k / len(rs):.1f}% | {100 * lo:.1f}-{100 * hi:.1f}% |"

    disclosures = _count_disclosures(rows, specs_by_id, corpus_dir)

    out = [f"# Call-agent corpus eval {date.today().isoformat()} ({mode}band)\n",
           f"{len(rows)} of {spec_n} generated calls run. llm=groq tts=kokoro. Callers are "
           "synthetic Kokoro TTS: this measures robustness of the pipeline and call logic, "
           "not real-caller performance.\n",
           "Pass = completed the right claim and closed (or, for escalation categories, "
           "escalated for the expected reason). Timeout/error = fail.\n",
           f"Disclosures to unverified/wrong caller: {disclosures}\n",
           "## Pass rate (Wilson 95% interval)\n",
           "| group | n | pass | rate | 95% CI |", "|---|---|---|---|---|", line("**all calls**", rows)]
    cats = sorted({r["category"] for r in rows})
    out += [line(c, [r for r in rows if r["category"] == c]) for c in cats]
    noisy = [r for r in rows if r["category"] == "noisy"]
    if noisy:
        out += ["", "### Noisy calls by noise type and SNR\n",
                "| group | n | pass | rate | 95% CI |", "|---|---|---|---|---|"]
        for kind in ("pink", "white", "babble"):
            for snr in (20.0, 10.0, 5.0):
                rs = [r for r in noisy if r["noise_kind"] == kind and r["noise_snr"] == snr]
                if rs:
                    out.append(line(f"{kind} {snr:.0f} dB", rs))
    resp = [x for r in rows for x in r.get("response_ms", [])]
    out += ["", "## Response latency (end of caller speech -> first agent audio)\n",
            f"{len(resp)} responses pooled: p50 {pct(resp, .5):.0f} ms, p95 {pct(resp, .95):.0f} ms, "
            f"p99 {pct(resp, .99):.0f} ms, max {max(resp):.0f} ms.\n" if resp else "No responses.\n"]
    errs = [r for r in rows if r["outcome"] == "error"]
    fails = [r for r in rows if not r["passed"]]
    out += [f"## Failures ({len(fails)}; {len(errs)} harness/API errors)\n",
            "| id | outcome | reason | voice | noise |", "|---|---|---|---|---|"]
    for r in fails:
        noise = f"{r['noise_kind']} {r['noise_snr']:.0f}dB" if r.get("noise_kind") else "-"
        out.append(f"| {r['id']} | {r['outcome']} | {r.get('reason') or r.get('error', '-')} "
                   f"| {r['voice']} | {noise} |")
    text = "\n".join(out) + "\n"
    print(text)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dest = RESULTS_DIR / f"{date.today().isoformat()}-call-corpus-{mode}.md"
    dest.write_text(text, encoding="utf-8")
    print(f"Wrote {dest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--n", type=int, default=200)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--corpus-dir", default="",
                   help=f"write specs+clips here (default {DEFAULT_GEN_CORPUS_DIR.name})")
    g.add_argument("--force", action="store_true",
                   help="allow writing into the saved benchmarks/corpus/ tree")
    r = sub.add_parser("run")
    r.add_argument("--phone", action="store_true")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--max-minutes", type=float, default=0)
    r.add_argument("--max-errors", type=int, default=5)
    r.add_argument("--stub-llm", action="store_true")
    r.add_argument("--stub-tts", action="store_true")
    r.add_argument("--tag", default="", help="separate results/traces set, e.g. afterfix")
    r.add_argument("--corpus-dir", default="",
                   help="specs/clips/results root (default benchmarks/corpus)")
    r.add_argument("--only-failed", action="store_true",
                   help="run only ids that failed in the untagged results file")
    r.add_argument("--ids", default="",
                   help="comma-separated spec ids to run, e.g. c0062_noisy,c0091_noisy")
    p = sub.add_parser("report")
    p.add_argument("--phone", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--corpus-dir", default="",
                   help="specs/results root (default benchmarks/corpus)")
    a = ap.parse_args()
    if a.cmd == "gen":
        cmd_gen(a)
    elif a.cmd == "run":
        asyncio.run(cmd_run_async(a))
    else:
        cmd_report(a)
