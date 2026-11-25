> **Read this first.** This is NOT a 200-call result. It re-runs only the 36 calls that failed in the frozen baseline (`2026-11-25-call-corpus-wide.md`, 164/200) after two fixes: (1) the escalation handoff is written before the handoff line plays, and the call ends `escalated` even if the caller talks over the line; (2) an unintelligible reply to the claim read-back gets one free yes/no re-ask instead of re-asking for the claim number. It cannot show that calls which passed before still pass. 6 of the 36 now pass; 30 still fail. The scripted callers do not react to the agent, so the new yes/no re-ask is answered with the next scripted line (usually "that's all, thank you") and four calls (c0002, c0072, c0150, c0182) end in timeout instead of escalation. That is a harness limit, not evidence the fix works or fails for real callers. Latency here is 100 responses, run with about 600-1500 MB of RAM free.

# Call-agent corpus eval 2026-11-25 (wide-afterfixband)

36 of 200 generated calls run. llm=groq tts=kokoro. Callers are synthetic Kokoro TTS: this measures robustness of the pipeline and call logic, not real-caller performance.

Pass = completed the right claim and closed (or, for escalation categories, escalated for the expected reason). Timeout/error = fail.

## Pass rate (Wilson 95% interval)

| group | n | pass | rate | 95% CI |
|---|---|---|---|---|
| **all calls** | 36 | 6 | 16.7% | 7.9-31.9% |
| api_down | 2 | 0 | 0.0% | 0.0-65.8% |
| flaky_api | 1 | 0 | 0.0% | 0.0-79.3% |
| happy | 9 | 0 | 0.0% | 0.0-29.9% |
| interrupt | 2 | 0 | 0.0% | 0.0-65.8% |
| mumbled_fail | 1 | 1 | 100.0% | 20.7-100.0% |
| mumbled_recover | 1 | 0 | 0.0% | 0.0-79.3% |
| noisy | 15 | 3 | 20.0% | 7.0-45.2% |
| unknown_twice | 2 | 2 | 100.0% | 34.2-100.0% |
| wrong_then_right | 3 | 0 | 0.0% | 0.0-56.2% |

### Noisy calls by noise type and SNR

| group | n | pass | rate | 95% CI |
|---|---|---|---|---|
| pink 10 dB | 1 | 0 | 0.0% | 0.0-79.3% |
| pink 5 dB | 2 | 1 | 50.0% | 9.5-90.5% |
| white 5 dB | 3 | 2 | 66.7% | 20.8-93.9% |
| babble 10 dB | 6 | 0 | 0.0% | 0.0-39.0% |
| babble 5 dB | 3 | 0 | 0.0% | 0.0-56.2% |

## Response latency (end of caller speech -> first agent audio)

100 responses pooled: p50 1563 ms, p95 2265 ms, p99 2828 ms, max 4672 ms.

## Failures (30; 0 harness/API errors)

| id | outcome | reason | voice | noise |
|---|---|---|---|---|
| c0002_happy | timeout | - | bf_lily | - |
| c0005_noisy | escalated | slot_failed | am_eric | pink 10dB |
| c0007_api_down | timeout | - | am_fenrir | - |
| c0017_flaky_api | escalated | tool_failure | bm_lewis | - |
| c0021_interrupt | timeout | - | bm_lewis | - |
| c0026_happy | escalated | slot_failed | af_nicole | - |
| c0028_wrong_then_right | escalated | slot_failed | af_river | - |
| c0029_wrong_then_right | escalated | slot_failed | bf_isabella | - |
| c0060_noisy | timeout | - | bf_isabella | pink 5dB |
| c0062_noisy | timeout | - | am_onyx | babble 10dB |
| c0064_happy | escalated | slot_failed | af_nicole | - |
| c0068_happy | escalated | slot_failed | af_kore | - |
| c0072_happy | timeout | - | bm_george | - |
| c0073_happy | escalated | slot_failed | am_puck | - |
| c0091_noisy | timeout | - | am_adam | babble 5dB |
| c0102_noisy | timeout | - | bm_fable | babble 10dB |
| c0107_noisy | timeout | - | am_onyx | babble 5dB |
| c0114_noisy | timeout | - | af_aoede | babble 10dB |
| c0129_noisy | escalated | slot_failed | af_nicole | white 5dB |
| c0133_noisy | timeout | - | bm_daniel | babble 10dB |
| c0142_interrupt | escalated | slot_failed | af_nicole | - |
| c0150_happy | timeout | - | am_adam | - |
| c0153_happy | escalated | slot_failed | bm_george | - |
| c0162_api_down | escalated | slot_failed | af_nicole | - |
| c0176_noisy | timeout | - | af_sky | babble 5dB |
| c0182_happy | timeout | - | bm_george | - |
| c0189_noisy | timeout | - | bm_daniel | babble 10dB |
| c0191_noisy | timeout | - | bm_fable | babble 10dB |
| c0192_wrong_then_right | escalated | slot_failed | bf_lily | - |
| c0193_mumbled_recover | escalated | slot_failed | af_kore | - |
