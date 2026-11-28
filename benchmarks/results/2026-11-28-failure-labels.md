Reconstruction dated 2026-11-28. Rules were not frozen before the 2026-11-25 run, so this file only sorts traces that were already saved. This is not a new pass rate. The baseline remains the committed 164/200 figure (82% in benchmarks/results/2026-11-25-call-corpus-wide.md). This report does not recompute or replace 82%.

Source: benchmarks/corpus/results-wide.jsonl, 200 rows. Stored passed is false for 36 rows. Labels below are counted on those stored failures only.

## Labels on stored failures

| label | n |
|---|---|
| speech_front_end | 29 |
| state_machine | 5 |
| tool | 2 |
| harness | 0 |
| unlabeled | 0 |

| rule | n |
|---|---|
| confirm_not_heard | 12 |
| greeting_cancelled | 9 |
| claim_not_heard | 8 |
| handoff_lost | 5 |
| tool_failed | 2 |

No stored failure matched human_ignored, script_closed_early, or inputs_ignored. unlabeled is 0: leftovers were not folded into speech_front_end.

## Recomputed pass vs stored passed

0 disagreements. For every row with a readable trace, label ok matches the stored passed flag.

Recomputed pass is label_call returning ok. It uses the trace and the spec only. The stored flag is the 2026-11-25 row.

## Digit diffs on stored failures

23 of 36 labeled failures never produced a caller turn whose transcript validated to the spec claim (normalize_claim_number equal to the claim and matching CallConfig().claim_pattern).

Digit diffs are summed over one caller turn per labeled failure: the turn with the smallest substitutions + deletions + insertions. A call with no caller turn is compared as empty text.

Summed substitutions 3, deletions 109, insertions 7.

## Confirm misses

confirm_yes_miss is true for 13 of 36 labeled failures.

## Failed calls

| id | stored outcome | label | rule |
|---|---|---|---|
| c0002_happy | escalated | speech_front_end | confirm_not_heard |
| c0005_noisy | escalated | speech_front_end | claim_not_heard |
| c0007_api_down | timeout | tool | tool_failed |
| c0001_unknown_twice | escalated | speech_front_end | confirm_not_heard |
| c0017_flaky_api | escalated | tool | tool_failed |
| c0021_interrupt | timeout | speech_front_end | confirm_not_heard |
| c0026_happy | escalated | speech_front_end | claim_not_heard |
| c0028_wrong_then_right | escalated | speech_front_end | confirm_not_heard |
| c0029_wrong_then_right | escalated | speech_front_end | confirm_not_heard |
| c0055_unknown_twice | closed | state_machine | handoff_lost |
| c0060_noisy | escalated | speech_front_end | confirm_not_heard |
| c0062_noisy | timeout | speech_front_end | greeting_cancelled |
| c0064_happy | closed | state_machine | handoff_lost |
| c0068_happy | escalated | speech_front_end | claim_not_heard |
| c0071_mumbled_fail | closed | state_machine | handoff_lost |
| c0072_happy | escalated | speech_front_end | confirm_not_heard |
| c0073_happy | escalated | speech_front_end | claim_not_heard |
| c0091_noisy | timeout | speech_front_end | greeting_cancelled |
| c0102_noisy | timeout | speech_front_end | greeting_cancelled |
| c0107_noisy | timeout | speech_front_end | greeting_cancelled |
| c0114_noisy | timeout | speech_front_end | greeting_cancelled |
| c0129_noisy | closed | state_machine | handoff_lost |
| c0133_noisy | timeout | speech_front_end | greeting_cancelled |
| c0142_interrupt | escalated | speech_front_end | claim_not_heard |
| c0150_happy | escalated | speech_front_end | confirm_not_heard |
| c0151_noisy | escalated | speech_front_end | claim_not_heard |
| c0153_happy | escalated | speech_front_end | claim_not_heard |
| c0162_api_down | closed | state_machine | handoff_lost |
| c0169_noisy | escalated | speech_front_end | confirm_not_heard |
| c0173_noisy | escalated | speech_front_end | confirm_not_heard |
| c0176_noisy | timeout | speech_front_end | greeting_cancelled |
| c0182_happy | escalated | speech_front_end | confirm_not_heard |
| c0189_noisy | timeout | speech_front_end | greeting_cancelled |
| c0191_noisy | timeout | speech_front_end | greeting_cancelled |
| c0192_wrong_then_right | escalated | speech_front_end | confirm_not_heard |
| c0193_mumbled_recover | escalated | speech_front_end | claim_not_heard |

Traces with more than one call_end record: c0001_unknown_twice (2). The labeler reads the whole file as one trace, so a confirm in an earlier run is followed by the next run's caller turn. A record with outcome timeout forces the recomputed outcome to timeout. Reason stays on the last call_end. Stored passed on that row is still false, so it is not a pass disagreement.

## Specs

Specs were read from benchmarks/corpus/specs.json. Rows that fell back to a minimal spec: 0.

If specs.json is missing, or a row id is not in it, the bench builds a minimal spec from the row: id, category, and claim. expect_escalation stays false and expect_reason stays null, except api_down (expect tool_failure), asks_for_human (caller_request), and mumbled_fail or unknown_twice (slot_failed). api is left unset.

## Proof

SANDBOX_VERIFIED: label_call, digit_diff, and confirm_yes_miss were run in this process on saved traces and on constructed records. c0062_noisy labels speech_front_end / greeting_cancelled. This bench was run on the saved traces in benchmarks/corpus/results-wide.jsonl. No model was called. No corpus run was started.
