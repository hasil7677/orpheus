> **Provenance (2026-11-25).** Calls c0000-c0115 ran on 2026-11-11/12. Calls c0116-c0199 ran on 2026-11-25 after the first Groq key expired on 2026-11-12. An earlier run of those 84 calls with the expired key (LLM down, 70/84 pass) was discarded and is not in these numbers. All 200 rows here ran with live Groq (0 auth errors in the traces). No agent code changed between the two batches. Pass criteria were not written down before the numbers were seen. Latency was measured with roughly 600-1600 MB of RAM free, so treat it as indicative.

# Call-agent corpus eval 2026-11-25 (wideband)

200 of 200 generated calls run. llm=groq tts=kokoro. Callers are synthetic Kokoro TTS: this measures robustness of the pipeline and call logic, not real-caller performance.

Pass = completed the right claim and closed (or, for escalation categories, escalated for the expected reason). Timeout/error = fail.

## Pass rate (Wilson 95% interval)

| group | n | pass | rate | 95% CI |
|---|---|---|---|---|
| **all calls** | 200 | 164 | 82.0% | 76.1-86.7% |
| api_down | 6 | 4 | 66.7% | 30.0-90.3% |
| asks_for_human | 10 | 10 | 100.0% | 72.2-100.0% |
| flaky_api | 8 | 7 | 87.5% | 52.9-97.8% |
| happy | 68 | 59 | 86.8% | 76.7-92.9% |
| interrupt | 16 | 14 | 87.5% | 64.0-96.5% |
| mumbled_fail | 8 | 7 | 87.5% | 52.9-97.8% |
| mumbled_recover | 16 | 15 | 93.8% | 71.7-98.9% |
| noisy | 34 | 19 | 55.9% | 39.5-71.1% |
| slow_api | 10 | 10 | 100.0% | 72.2-100.0% |
| unknown_twice | 8 | 6 | 75.0% | 40.9-92.9% |
| wrong_then_right | 16 | 13 | 81.2% | 57.0-93.4% |

### Noisy calls by noise type and SNR

| group | n | pass | rate | 95% CI |
|---|---|---|---|---|
| pink 20 dB | 3 | 3 | 100.0% | 43.8-100.0% |
| pink 10 dB | 6 | 5 | 83.3% | 43.6-97.0% |
| pink 5 dB | 3 | 1 | 33.3% | 6.1-79.2% |
| white 20 dB | 2 | 2 | 100.0% | 34.2-100.0% |
| white 10 dB | 3 | 3 | 100.0% | 43.8-100.0% |
| white 5 dB | 8 | 5 | 62.5% | 30.6-86.3% |
| babble 10 dB | 6 | 0 | 0.0% | 0.0-39.0% |
| babble 5 dB | 3 | 0 | 0.0% | 0.0-56.2% |

## Response latency (end of caller speech -> first agent audio)

774 responses pooled: p50 1515 ms, p95 2782 ms, p99 3468 ms, max 5844 ms.

## Failures (36; 0 harness/API errors)

| id | outcome | reason | voice | noise |
|---|---|---|---|---|
| c0002_happy | escalated | slot_failed | bf_lily | - |
| c0005_noisy | escalated | slot_failed | am_eric | pink 10dB |
| c0007_api_down | timeout | - | am_fenrir | - |
| c0001_unknown_twice | escalated | - | af_sky | - |
| c0017_flaky_api | escalated | tool_failure | bm_lewis | - |
| c0021_interrupt | timeout | - | bm_lewis | - |
| c0026_happy | escalated | slot_failed | af_nicole | - |
| c0028_wrong_then_right | escalated | slot_failed | af_river | - |
| c0029_wrong_then_right | escalated | slot_failed | bf_isabella | - |
| c0055_unknown_twice | closed | - | af_nicole | - |
| c0060_noisy | escalated | slot_failed | bf_isabella | pink 5dB |
| c0062_noisy | timeout | - | am_onyx | babble 10dB |
| c0064_happy | closed | - | af_nicole | - |
| c0068_happy | escalated | slot_failed | af_kore | - |
| c0071_mumbled_fail | closed | - | af_nicole | - |
| c0072_happy | escalated | slot_failed | bm_george | - |
| c0073_happy | escalated | slot_failed | am_puck | - |
| c0091_noisy | timeout | - | am_adam | babble 5dB |
| c0102_noisy | timeout | - | bm_fable | babble 10dB |
| c0107_noisy | timeout | - | am_onyx | babble 5dB |
| c0114_noisy | timeout | - | af_aoede | babble 10dB |
| c0129_noisy | closed | - | af_nicole | white 5dB |
| c0133_noisy | timeout | - | bm_daniel | babble 10dB |
| c0142_interrupt | escalated | slot_failed | af_nicole | - |
| c0150_happy | escalated | slot_failed | am_adam | - |
| c0151_noisy | escalated | slot_failed | af_bella | white 5dB |
| c0153_happy | escalated | slot_failed | bm_george | - |
| c0162_api_down | closed | - | af_nicole | - |
| c0169_noisy | escalated | slot_failed | af_river | pink 5dB |
| c0173_noisy | escalated | slot_failed | am_onyx | white 5dB |
| c0176_noisy | timeout | - | af_sky | babble 5dB |
| c0182_happy | escalated | slot_failed | bm_george | - |
| c0189_noisy | timeout | - | bm_daniel | babble 10dB |
| c0191_noisy | timeout | - | bm_fable | babble 10dB |
| c0192_wrong_then_right | escalated | slot_failed | bf_lily | - |
| c0193_mumbled_recover | escalated | slot_failed | af_kore | - |
