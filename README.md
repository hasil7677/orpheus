# orpheus

A real-time, voice-to-voice AI pipeline - speak to it, it talks back. About **2 seconds** from the moment you stop talking to the moment it starts, on a 4GB GTX 1650; see [Latency](#latency) for the per-stage breakdown.

Runs speech detection, transcription, and voice synthesis locally (voice synthesis on the GPU, speech detection and transcription on the CPU; tested on a 4GB GTX 1650), with the LLM ("brain") outsourced to [Groq's](https://console.groq.com) free API - a 4GB card can't run a usable local LLM alongside STT+TTS, so this hybrid gets you privacy + low latency on the ear/voice while keeping response quality high.

## Demo

<video src="https://raw.githubusercontent.com/hasil7677/orpheus/main/demo.mp4" controls width="100%"></video>

(If the player above doesn't render, [watch/download it directly](demo.mp4).)

## Stack

| Stage | Model | Where it runs |
|---|---|---|
| Voice activity detection | [Silero VAD](https://github.com/snakers4/silero-vad) | CPU |
| Speech-to-text | [Moonshine](https://github.com/moonshine-ai/moonshine) (ONNX) | CPU (the `moonshine_onnx` package builds its sessions without a GPU provider) |
| LLM | Groq-hosted (`openai/gpt-oss-20b`) | Cloud |
| Text-to-speech | [Kokoro](https://github.com/thewh1teagle/kokoro-onnx) (82M, ONNX) | GPU |

## Latency

Measured on a GTX 1650 (4GB, driver 580.97) + Ryzen 5 5600H, Windows 11,
`openai/gpt-oss-20b` on Groq. 28 turns across 2 runs; the first turn of each
run is excluded as cold start. All numbers in milliseconds.

| Stage | Where | Median | p90 | Range |
|---|---|---:|---:|---:|
| VAD endpointing (`silence_timeout_ms`) | CPU | 650 | 650 | fixed |
| Speech-to-text (denoise + Moonshine) | local | 180 | 359 | 109–593 |
| LLM time-to-first-token | Groq (network) | 492 | 1032 | 375–1907 |
| Text-to-speech time-to-first-audio | GPU | 524 | 813 | 328–906 |
| **Mouth-to-ear** (end of speech → first audio out) | | **~2000** | ~2760 | 1510–3780 |

Measured end-to-end (STT + TTFA) was **1359ms median**, to which the fixed
650ms endpointing delay is added. Stage medians don't sum exactly to the
end-to-end median - each column is the median of its own distribution.

The three stages the console prints are *not* disjoint: `[TTS TTFA]` is timed
from the start of the LLM stream, so it already contains `[LLM TTFT]`. The
TTS row above is the derived incremental cost (`TTFA - TTFT`) - that is the
figure to compare against other TTS engines.

Latency scales with utterance length, mostly through STT:

| Utterance | STT | LLM TTFT | TTS TTFA | STT + TTFA |
|---|---:|---:|---:|---:|
| 1.26s | 133 | 446 | 867 | 992 |
| 1.77s | 180 | 469 | 953 | 1133 |
| 4.01s | 281 | 679 | 1438 | 1750 |

So the local half of the pipeline is comfortably sub-second - STT plus TTS is
~700ms at the median, and a short question is answered in under a second of
compute. The two things that dominate perceived delay are the fixed 650ms
endpointing pause and the round-trip to Groq, neither of which is GPU-bound.
Lowering `silence_timeout_ms` is the single most effective knob.

Harness, raw traces and full caveats are in [`benchmarks/`](benchmarks/) -
`benchmarks/analyze.py` regenerates this table from the saved logs.

<details>
<summary>Measurement conditions</summary>

Utterances were played into the real pipeline at real-time cadence (32ms
int16 chunks) rather than spoken into a mic, so VAD, denoise, STT, LLM and
TTS all run exactly as in `cli.py`; only PyAudio is substituted. Timings are
the orchestrator's own instrumentation, unmodified.

Run on an otherwise-idle machine. This box has 5.86GB RAM against a ~5GB
pipeline working set, and under memory pressure (WSL/Docker/browsers
resident) the same code measured up to 10x slower with intermittent
allocation failures - if your numbers look nothing like these, check free
memory first.

ONNX Runtime execution providers actually active in this run: Kokoro on
`CUDAExecutionProvider`, Moonshine on `CPUExecutionProvider` - the
`moonshine_onnx` package constructs its sessions without a `providers=`
argument, so STT falls back to CPU regardless of the GPU build. The STT
figures above are therefore CPU figures.

</details>

## Call-agent mode (claim status line)

`cli.py --mode call` turns the pipeline into an insurance claim-status phone line. The caller says a mock 6-digit code (`000000`, not sent to a phone - not real identity verification), then a claim number. The agent reads the number back, and looks it up only if that mock code matched and that caller owns the claim. A claim owned by someone else escalates with no status in the spoken line and no API call. Code decides every state change (`call/flow.py`). The LLM only phrases the answer and, as a fallback, proposes a claim number that code then validates. A model response never decides who gets escalated or who may hear a claim.

```
.venv\Scripts\python.exe cli.py --mode call            # add --phone, --api-down, --api-latency 3
.venv\Scripts\python.exe benchmarks\eval_call.py       # 10-scenario eval, live Groq + Kokoro
.venv\Scripts\python.exe benchmarks\eval_call_corpus.py run   # 200-call corpus (needs ~5 GB free RAM)
```

### What was measured

200 simulated callers (Kokoro TTS voices, 11 categories), live Groq, wideband audio. Source: `benchmarks/results/2026-11-25-call-corpus-wide.md`.

| group | calls | pass | rate | 95% CI |
|---|---:|---:|---:|---|
| all calls | 200 | 164 | 82.0% | 76.1-86.7% |
| happy | 68 | 59 | 86.8% | 76.7-92.9% |
| noisy | 34 | 19 | 55.9% | 39.5-71.1% |
| noisy, babble | 9 | 0 | 0.0% | 0.0-29.9% |
| noisy, pink or white | 25 | 19 | 76.0% | 56.6-88.5% |
| asks_for_human | 10 | 10 | 100% | 72.2-100% |
| slow_api | 10 | 10 | 100% | 72.2-100% |

Response latency (end of caller speech to first agent audio): p50 1515 ms, p95 2782 ms over 774 responses, measured under memory pressure, so indicative only. The 10-scenario smoke evals (`2026-11-10` wideband, `2026-11-11` phone-band) all got the expected outcome: 7 completed, 3 escalated as designed. The corpus run had 0 harness errors in 200 calls.

### What failed

36 of 200 calls failed. A script grouped them from the saved traces (counts below add to 36):

- **Unclear "yes" at the read-back (13).** STT turned a short "yes" into empty text or words like "Act." The agent then asked for the claim number again, which is the wrong question, and spent a slot attempt.
- **STT dropped or garbled digits (8).** The agent refused to guess, which is the intended behaviour.
- **Babble noise (9, every babble call failed).** Background speech at call start cancelled the greeting and nothing replayed it, so the call hung. Not fixed. The babble was built from this corpus's own TTS clips, so I cannot say how much a real room would do.
- **Handoff dropped (5).** A caller talking over the "let me get you to a person" line cancelled it, no handoff was written, and the call was recorded as closed.
- **Flaky API (1).** Two failures in a row on a 30%-failure mock escalated. That is probably correct behaviour against a pass rule that is too strict.

### After the fixes

Two fixes were made after the baseline: the handoff is now written before the line plays, and an unclear reply to the read-back gets one free yes/no re-ask. Both have unit tests (216 pass in `tests/`). Re-running only the 36 failed calls (`2026-11-25-call-corpus-wide-afterfix.md`), 6 now pass and all 5 dropped-handoff calls end as escalated. This is not a new overall pass rate, because the passing calls were not re-run. The corpus cannot show the read-back fix working: the scripted callers do not react to the agent, so the re-asked question gets the next scripted line instead of a "yes".

### Caveats

- Callers are synthetic TTS (American and British Kokoro voices) with no hesitation. This measures the pipeline and call logic, not real-caller performance.
- Scripted callers do not respond to what the agent says, so some failures are caused by the script.
- Pass criteria were not written down before the numbers were seen. I am not claiming the agent is good enough for a real line.
- "Answered" is a weak check: the right claim number plus any status word. There is no detector for the agent reading out another caller's claim.
- Calls c0000-c0115 ran on 2026-11-11/12; c0116-c0199 were re-run on 2026-11-25 after the first Groq key expired.
- Proof labels: `LIVE_VERIFIED` - 200 simulated calls on live Groq and Kokoro. `SANDBOX_VERIFIED` - 216 unit tests with fake providers, counted on 2026-11-25. `UNTESTED` - live mic and speakers, real callers, any fix for the babble-noise failures.
- Not tested with a live mic and speakers. Only the harness and mocked tests have run.

### Failure labels (2026-11-28)

The five bullets above were grouped after the run. They are not a function in the repo. `benchmarks/label_trace.py` is that function. It reads a saved trace and the scenario spec and returns one label: `speech_front_end`, `state_machine`, `tool`, `harness`, or `unlabeled`. A passed call is `ok`. The same trace twice returns the same label. No model is in that path.

Applied to the saved 36 failures (`benchmarks/results/2026-11-28-failure-labels.md`, regenerated by `benchmarks/bench_speech.py`):

| label | n | rules |
|---|---:|---|
| speech_front_end | 29 | confirm not heard 12, greeting cancelled 9, claim not heard 8 |
| state_machine | 5 | handoff lost 5 |
| tool | 2 | tool failed 2 |
| harness | 0 | |
| unlabeled | 0 | |

0 disagreements with the stored pass flag. 23 of the 36 never had a caller turn that validated to the scripted claim. This is a reconstruction. The rules were written on 2026-11-28, after the calls. It does not replace 164/200.

Dated correction, 2026-11-28: `pytest tests` counted 242 passed that morning, then 247 after the mock-OTP and owner check, then 249 after the greeting replay (14.30s, `.venv\Scripts\python.exe -m pytest tests -q`), then 277 passed (16.19s) after the authorize-gate safety tests, disclosure metric, harness OTP turn, and sustained barge-in. The 216 figure above is the 2026-11-25 count and stays there.

Dated correction, 2026-11-28 evening IST: a barge-in during the opening line, before any caller turn, replays that line once. If no caller turn arrives, `CallConfig.no_input_timeout_s` (default 20) records event `no_input` and ends the call as `timeout` / `no_input`. Re-ran only the 9 babble calls (`--tag greeting-replay`) at 6:01-6:04 PM IST. All 9 failed the task and ended `timeout` / `no_input` at about 20s, each with one `greeting_replay` and no caller turn. Baseline `c0062_noisy` had ended at 120s with no reason. 0/9 and 164/200 stay. The corpus scripts do not say the mock OTP, and the replay is barged in too, so this is a hang check, not a new pass rate.

Dated note, 2026-11-28: scripted evals now speak the mock OTP (`000000`) first. New corpus audio goes under `benchmarks/corpus-otp/`. The OTP corpus has not been generated. The saved 164/200 numbers are pre-gate and not comparable to a post-OTP run.

Dated note, 2026-11-28: the corpus report prints a disclosure metric line. On the saved pre-gate corpus that count is 137 (`benchmarks/results/2026-11-28-call-corpus-wide.md`), expected because those calls had no OTP.

Dated note, 2026-11-28: barge-in now requires sustained speech (`vad.min_barge_in_ms=320`) instead of a single voiced chunk. `UNTESTED` live. The greeting-replay babble result 0/9 stays as history.

## Field note

`cli.py --mode note --transcript notes.txt` turns a dictated visit into four fields: customer, place, work done, still open. A value is kept only when the cited span is an exact substring of the transcript and the value sits inside that span. Otherwise the field prints `UNKNOWN`. The line parser is a convenience for `Customer:` style lines. It does not get to skip that check.

```
.venv\Scripts\python.exe cli.py --mode note --transcript visit.txt
```

## Setup

1. **Python 3.11 required** - `kokoro-onnx` doesn't support 3.14 yet, and PyTorch
   has no CUDA wheels for 3.14 yet either. This repo assumes a `py -3.11` venv:

   ```
   py -3.11 -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Groq API key** (free): sign up at https://console.groq.com/keys, then:

   ```
   copy .env.example .env
   ```
   and paste the key into `.env`.

3. **Kokoro model files** (not bundled in the pip package - download once):
   - `kokoro-v1.0.onnx` and `voices-v1.0.bin` from
     https://github.com/thewh1teagle/kokoro-onnx/releases
   - Place both in `assets/`.

4. **Smoke-test each component before running the full pipeline:**

   ```
   .venv\Scripts\python.exe scripts\smoke\smoke_vad.py
   .venv\Scripts\python.exe scripts\smoke\smoke_tts.py
   .venv\Scripts\python.exe scripts\smoke\smoke_stt.py
   .venv\Scripts\python.exe scripts\smoke\smoke_llm.py
   ```

   `smoke_tts.py` prints the active ONNX Runtime providers - confirm
   `CUDAExecutionProvider` shows up, otherwise it silently fell back to CPU
   and TTS will be much slower.

   Two more smoke scripts need no GPU/mic/API key at all (models/Groq are
   faked) and run in a couple seconds:

   ```
   .venv\Scripts\python.exe scripts\smoke\smoke_barge_in.py
   .venv\Scripts\python.exe scripts\smoke\smoke_history_trim.py
   ```

   These six are standalone smoke scripts (live API/CUDA calls), not pytest
   tests - the real pytest suite (`pytest tests/`) covers orchestrator-level
   and unit-level regressions with everything mocked; see `tests/`.

5. **Run it:**

   ```
   .venv\Scripts\python.exe cli.py
   ```

   Speak into your mic; console prints STT/LLM-TTFT/TTS-TTFA timings for
   each turn so you can compare your hardware against the [Latency](#latency)
   table. Note that TTS-TTFA is timed from the start of the LLM stream and so
   includes LLM-TTFT - the three printed numbers do not sum. Try talking over
   the AI mid-response to test barge-in.

## Choosing a specific mic/speaker

By default this uses your OS default input/output devices. To pick a
different one:

```
.venv\Scripts\python.exe list_devices.py
```

This prints each device's index. Copy the ones you want into `.env`:

```
AUDIO_INPUT_DEVICE=3
AUDIO_OUTPUT_DEVICE=5
```

Leave a value unset (or remove it) to fall back to the OS default for that
device.

## Notes

- `silence_timeout_ms` (config.py, default 650ms) controls how long a pause
  has to be before the utterance is considered "done." Lower = snappier but
  more likely to cut people off mid-thought; higher = more natural but slower.
- Noise reduction runs once per full utterance (`audio/postprocessor.py`),
  not per audio chunk - spectral gating needs more context than a single
  32ms VAD frame to work well, and doing it per-chunk was too slow anyway.
- Conversation history sent to the LLM is capped at `llm_max_history_turns`
  (config.py, default 10 user+assistant turn pairs) so a long-running
  conversation doesn't grow the request payload unboundedly.
- If `kokoro-onnx` errors on phonemization, install `espeak-ng` and make
  sure it's on `PATH`.

## Corrections

- **2026-11-27:** the Stack table and the opening paragraph used to say speech-to-text and speech detection ran on the GPU. Moonshine runs on the CPU (see Measurement conditions above) and Silero VAD runs on the CPU. Only voice synthesis (Kokoro) is on the GPU. The Latency numbers were already CPU figures and did not change.
- **2026-11-27:** the call-agent section's first draft said callers had "no accents" and that the first 116 calls ran "with the same code". Both were unsupported: the voices include British accents, and the earlier code state was not recorded. Both claims were removed.

## License

MIT - see [LICENSE](LICENSE).
