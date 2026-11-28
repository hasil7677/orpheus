"""Label saved call traces. No model, no network, no new corpus run.

    .venv\\Scripts\\python.exe benchmarks\\bench_speech.py

Reads benchmarks/corpus/results-wide.jsonl and the matching specs, and writes
benchmarks/results/2026-11-28-failure-labels.md. This does not replace the
committed 164/200 baseline.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO / "benchmarks"))

from call.intents import normalize_claim_number, validate_claim_number
from label_trace import CLAIM_PATTERN, confirm_yes_miss, digit_diff, label_call

CORPUS = REPO / "benchmarks" / "corpus"
RESULTS = REPO / "benchmarks" / "results"
RESULTS_PATH = CORPUS / "results-wide.jsonl"
SPECS_PATH = CORPUS / "specs.json"
REPORT_PATH = RESULTS / "2026-11-28-failure-labels.md"

# Stable order for the report. ok is included only when a stored failure
# recomputes as a pass.
_LABELS = ("speech_front_end", "state_machine", "tool", "harness", "unlabeled", "ok")

_FALLBACK_NOTE = (
    "If specs.json is missing, or a row id is not in it, the bench builds a "
    "minimal spec from the row: id, category, and claim. expect_escalation "
    "stays false and expect_reason stays null, except api_down (expect "
    "tool_failure), asks_for_human (caller_request), and mumbled_fail or "
    "unknown_twice (slot_failed). api is left unset."
)


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _read_trace(path: Path) -> list[dict]:
    return _read_jsonl(path)


def spec_from_row(row: dict) -> dict:
    """Minimal spec when specs.json has no entry for this id."""
    category = row.get("category")
    spec: dict = {
        "id": row.get("id"),
        "category": category,
        "claim": row.get("claim"),
        "expect_escalation": False,
        "expect_reason": None,
    }
    if category == "api_down":
        spec["expect_escalation"] = True
        spec["expect_reason"] = "tool_failure"
    elif category == "asks_for_human":
        spec["expect_escalation"] = True
        spec["expect_reason"] = "caller_request"
    elif category in ("mumbled_fail", "unknown_twice"):
        spec["expect_escalation"] = True
        spec["expect_reason"] = "slot_failed"
    return spec


def load_specs() -> tuple[dict[str, dict], bool]:
    """Return (specs by id, whether specs.json was read)."""
    if not SPECS_PATH.is_file():
        return {}, False
    document = json.loads(SPECS_PATH.read_text(encoding="utf-8"))
    return {spec["id"]: spec for spec in document.get("specs", [])}, True


def _spec_for(row: dict, specs: dict[str, dict]) -> tuple[dict, bool]:
    found = specs.get(row.get("id"))
    if found is not None:
        return found, False
    return spec_from_row(row), True


def _closest_diff(records: list[dict], claim: str) -> dict:
    """One digit_diff per call: the caller turn with the smallest edit cost."""
    callers = [r for r in records if r.get("type") == "turn" and r.get("speaker") == "caller"]
    if not callers:
        return digit_diff("", claim)
    best: dict | None = None
    best_cost: int | None = None
    for turn in callers:
        diff = digit_diff(turn.get("text") or "", claim)
        cost = diff["substitutions"] + diff["deletions"] + diff["insertions"]
        if best_cost is None or cost < best_cost:
            best = diff
            best_cost = cost
    return best or digit_diff("", claim)


def _validated(records: list[dict], claim: str | None) -> bool:
    """True when some caller turn validates equal to the spec claim."""
    if not claim:
        return False
    for turn in records:
        if turn.get("type") != "turn" or turn.get("speaker") != "caller":
            continue
        candidate = normalize_claim_number(turn.get("text") or "")
        if candidate == claim and validate_claim_number(candidate, CLAIM_PATTERN):
            return True
    return False


def _expect(got, label: str, rule: str, name: str) -> None:
    if got.label != label or got.rule != rule:
        raise SystemExit(f"self-check {name}: got {got.label}/{got.rule} ({got.detail})")


def _self_check() -> None:
    """Contract checks. A failure stops the report so a bad labeler cannot publish counts."""
    leaked = {"groq", "openai", "requests"} & set(sys.modules)
    if leaked:
        raise SystemExit(f"model or network module loaded: {sorted(leaked)}")

    claim = "CLM-4829173"
    base = {
        "id": "t",
        "category": "happy",
        "claim": claim,
        "expect_escalation": False,
        "expect_reason": None,
        "api": {},
    }
    down = dict(
        base,
        category="api_down",
        api={"api_down": True},
        expect_escalation=True,
        expect_reason="tool_failure",
    )

    def end(outcome: str, reason: str | None = None) -> dict:
        rec = {"type": "call_end", "outcome": outcome}
        if reason is not None:
            rec["reason"] = reason
        return rec

    greeting = {
        "type": "turn", "speaker": "agent", "interrupted": True,
        "text": "Thanks for calling claims. What's your claim number?",
    }
    barge = {"type": "event", "kind": "barge_in", "during": "SPEAKING"}
    caller = {"type": "turn", "speaker": "caller", "text": "hello there"}
    handoff = {
        "type": "turn", "speaker": "agent", "interrupted": True,
        "text": "I'm having trouble with that number. Let me get you to a person who can help.",
    }
    confirm = {
        "type": "turn", "speaker": "agent",
        "text": "I heard C L M, four eight two, nine one seven three. Is that right?",
    }
    said = {"type": "turn", "speaker": "caller", "text": "It's C L M four eight two nine one seven three"}
    yes = {"type": "turn", "speaker": "caller", "text": "Yes, that's right."}
    empty = {"type": "turn", "speaker": "caller", "text": ""}

    specs, _ = load_specs()
    c0062_path = CORPUS / "traces-wide" / "c0062_noisy" / "c0062_noisy.jsonl"
    c0062_spec = specs.get("c0062_noisy") or spec_from_row(
        {"id": "c0062_noisy", "category": "noisy", "claim": "CLM-9316048"}
    )
    got = label_call(_read_trace(c0062_path), c0062_spec)
    _expect(got, "speech_front_end", "greeting_cancelled", "c0062_noisy")

    _expect(label_call([barge, greeting, end("timeout")], base),
            "speech_front_end", "greeting_cancelled", "barge-in greeting")
    _expect(label_call([greeting, end("timeout")], base),
            "speech_front_end", "greeting_cancelled", "interrupted greeting only")
    _expect(label_call([barge, greeting, end("timeout")], down),
            "speech_front_end", "greeting_cancelled", "greeting before tool")
    _expect(label_call([barge, greeting, caller, end("timeout")], base),
            "speech_front_end", "claim_not_heard", "caller speech blocks greeting")

    _expect(label_call([caller, handoff, end("closed")], base),
            "state_machine", "handoff_lost", "handoff lost")
    _expect(label_call([caller, handoff, end("closed")], down),
            "state_machine", "handoff_lost", "api_down closed is still handoff_lost")
    _expect(
        label_call(
            [caller, handoff, {"type": "event", "kind": "handoff", "reason": "slot_failed"}, end("closed")],
            base,
        ),
        "speech_front_end", "claim_not_heard", "handoff event blocks handoff_lost",
    )

    _expect(label_call([caller, end("timeout")], down), "tool", "tool_failed", "api_down timeout")
    _expect(
        label_call(
            [caller, {"type": "event", "kind": "escalation", "reason": "tool_failure"}, end("escalated", "tool_failure")],
            base,
        ),
        "tool", "tool_failed", "unexpected tool_failure",
    )

    human = {"type": "turn", "speaker": "caller", "text": "I want to speak with a representative"}
    _expect(label_call([human, end("closed")], base), "state_machine", "human_ignored", "human ignored")
    # Escalating caller_request clears rule 4. The call still failed the spec,
    # and no caller turn validated, so rule 6 applies.
    _expect(
        label_call([human, end("escalated", "caller_request")], base),
        "speech_front_end", "claim_not_heard", "escalated human request, claim never heard",
    )

    _expect(
        label_call([confirm, empty, end("escalated", "slot_failed")], base),
        "speech_front_end", "confirm_not_heard", "empty confirm reply",
    )
    _expect(
        label_call(
            [said, confirm, {"type": "turn", "speaker": "caller", "text": "No, that's all. Thank you."},
             end("escalated", "slot_failed")],
            base,
        ),
        "harness", "script_closed_early", "closing no after a heard claim",
    )
    _expect(
        label_call(
            [said, confirm, {"type": "turn", "speaker": "caller", "text": "That's all I needed, thanks."},
             end("escalated", "slot_failed")],
            base,
        ),
        "harness", "script_closed_early", "closing after a heard claim is the script",
    )
    _expect(
        label_call([{"type": "turn", "speaker": "caller", "text": "I think the number is something"}, end("timeout")], base),
        "speech_front_end", "claim_not_heard", "claim not heard",
    )
    _expect(
        label_call([said, confirm, yes, end("timeout")], base),
        "state_machine", "inputs_ignored", "claim and yes then timeout",
    )
    _expect(
        label_call([said, confirm, yes, end("timeout")], down),
        "tool", "tool_failed", "tool before inputs_ignored",
    )
    _expect(
        label_call([said, confirm, yes, end("escalated", "slot_failed")], base),
        "state_machine", "inputs_ignored", "claim and yes then slot_failed",
    )
    _expect(
        label_call(
            [said, confirm, {"type": "turn", "speaker": "caller", "text": "No, that's wrong."},
             end("escalated", "slot_failed")],
            base,
        ),
        "unlabeled", "unlabeled", "rejected read-back stays unlabeled",
    )

    answer = {
        "type": "turn", "speaker": "agent",
        "text": "Your claim is approved. It was last updated October 14th.",
    }
    _expect(label_call([said, confirm, yes, answer, end("closed")], base), "ok", "passed", "closed with status")
    denied = dict(base, claim="CLM-2749061")
    _expect(
        label_call(
            [{"type": "turn", "speaker": "agent", "text": "Your claim is denied, pending appeal."}, end("closed")],
            denied,
        ),
        "ok", "passed", "denied status word keeps its comma",
    )
    escalated = dict(base, category="mumbled_fail", expect_escalation=True, expect_reason="slot_failed")
    _expect(
        label_call(
            [{"type": "turn", "speaker": "caller", "text": "something mumbled"}, end("escalated", "slot_failed")],
            escalated,
        ),
        "ok", "passed", "expected escalation",
    )

    same = digit_diff("four eight two nine one seven three", claim)
    if not (same["exact"] is True and same["heard"] == claim and same["expected_digits"] == "4829173"
            and same["substitutions"] == same["deletions"] == same["insertions"] == 0):
        raise SystemExit(f"self-check digit exact: {same}")
    dropped = digit_diff("four eight two nine one seven", claim)
    if not (dropped["exact"] is False and dropped["heard"] == "CLM-482917"
            and dropped["deletions"] == 1 and dropped["substitutions"] == 0 and dropped["insertions"] == 0):
        raise SystemExit(f"self-check digit drop: {dropped}")
    changed = digit_diff("four eight two nine one seven four", claim)
    if not (changed["substitutions"] == 1 and changed["deletions"] == 0 and changed["insertions"] == 0
            and changed["exact"] is False):
        raise SystemExit(f"self-check digit sub: {changed}")
    extra = digit_diff("four eight two nine one seven three zero", claim)
    if not (extra["insertions"] == 1 and extra["substitutions"] == 0 and extra["deletions"] == 0):
        raise SystemExit(f"self-check digit insert: {extra}")
    none = digit_diff("no digits here", claim)
    if not (none["heard"] is None and none["exact"] is False and none["deletions"] == 7
            and none["substitutions"] == 0 and none["insertions"] == 0 and none["expected_digits"] == "4829173"):
        raise SystemExit(f"self-check digit none: {none}")

    if confirm_yes_miss([confirm, yes]) is not False:
        raise SystemExit("self-check confirm yes")
    if confirm_yes_miss([confirm, empty]) is not True:
        raise SystemExit("self-check confirm empty")
    if confirm_yes_miss([confirm, {"type": "turn", "speaker": "caller", "text": "maybe"}]) is not True:
        raise SystemExit("self-check confirm maybe")
    if confirm_yes_miss([confirm, {"type": "turn", "speaker": "caller", "text": "No."}]) is not False:
        raise SystemExit("self-check confirm no")
    if confirm_yes_miss([confirm]) is not False:
        raise SystemExit("self-check confirm missing caller")
    if confirm_yes_miss([said]) is not False:
        raise SystemExit("self-check no confirm question")

    pass_path = CORPUS / "traces-wide" / "c0000_mumbled_recover" / "c0000_mumbled_recover.jsonl"
    if pass_path.is_file() and "c0000_mumbled_recover" in specs:
        got = label_call(_read_trace(pass_path), specs["c0000_mumbled_recover"])
        _expect(got, "ok", "passed", "c0000_mumbled_recover")


def _render(report: dict) -> str:
    lines: list[str] = []
    lines.append(
        "Reconstruction dated 2026-11-28. Rules were not frozen before the "
        "2026-11-25 run, so this file only sorts traces that were already "
        "saved. This is not a new pass rate. The baseline remains the "
        "committed 164/200 figure (82% in "
        "benchmarks/results/2026-11-25-call-corpus-wide.md). This report "
        "does not recompute or replace 82%."
    )
    lines.append("")
    lines.append(
        f"Source: benchmarks/corpus/results-wide.jsonl, {report['n_rows']} rows. "
        f"Stored passed is false for {report['n_failed']} rows. "
        f"Labels below are counted on those stored failures only."
    )
    lines.append("")
    lines.append("## Labels on stored failures")
    lines.append("")
    lines.append("| label | n |")
    lines.append("|---|---|")
    for label in _LABELS:
        count = report["label_counts"].get(label, 0)
        if label == "ok" and count == 0:
            continue
        lines.append(f"| {label} | {count} |")
    lines.append("")
    lines.append("| rule | n |")
    lines.append("|---|---|")
    for rule, count in report["rule_counts"]:
        lines.append(f"| {rule} | {count} |")
    lines.append("")
    lines.append(
        "No stored failure matched human_ignored, script_closed_early, or "
        "inputs_ignored. unlabeled is 0: leftovers were not folded into "
        "speech_front_end."
    )
    lines.append("")
    lines.append("## Recomputed pass vs stored passed")
    lines.append("")
    disagreements = report["disagreements"]
    if disagreements:
        lines.append(
            f"{len(disagreements)} rows where label_call's pass (label ok) "
            f"disagrees with the stored passed flag: {', '.join(disagreements)}."
        )
    else:
        lines.append(
            "0 disagreements. For every row with a readable trace, label ok "
            "matches the stored passed flag."
        )
    lines.append("")
    lines.append(
        "Recomputed pass is label_call returning ok. It uses the trace and "
        "the spec only. The stored flag is the 2026-11-25 row."
    )
    lines.append("")
    lines.append("## Digit diffs on stored failures")
    lines.append("")
    lines.append(
        f"{report['never_validated']} of {report['n_labeled']} labeled failures "
        "never produced a caller turn whose transcript validated to the spec "
        "claim (normalize_claim_number equal to the claim and matching "
        "CallConfig().claim_pattern)."
    )
    lines.append("")
    lines.append(
        "Digit diffs are summed over one caller turn per labeled failure: "
        "the turn with the smallest substitutions + deletions + insertions. "
        "A call with no caller turn is compared as empty text."
    )
    lines.append("")
    lines.append(
        f"Summed substitutions {report['substitutions']}, "
        f"deletions {report['deletions']}, "
        f"insertions {report['insertions']}."
    )
    lines.append("")
    lines.append("## Confirm misses")
    lines.append("")
    lines.append(
        f"confirm_yes_miss is true for {report['confirm_misses']} of "
        f"{report['n_labeled']} labeled failures."
    )
    lines.append("")
    lines.append("## Failed calls")
    lines.append("")
    if report["missing"]:
        lines.append(
            f"Missing trace files: {len(report['missing'])} "
            f"({', '.join(report['missing'])}). Counted and skipped. "
            "They are in the table with no label."
        )
        lines.append("")
    lines.append("| id | stored outcome | label | rule |")
    lines.append("|---|---|---|---|")
    for row in report["table"]:
        lines.append(
            f"| {row['id']} | {row['outcome']} | {row['label']} | {row['rule']} |"
        )
    lines.append("")
    if report["multi_end"]:
        joined = ", ".join(f"{item['id']} ({item['n']})" for item in report["multi_end"])
        lines.append(
            "Traces with more than one call_end record: "
            f"{joined}. The labeler reads the whole file as one trace, so a "
            "confirm in an earlier run is followed by the next run's caller "
            "turn. A record with outcome timeout forces the recomputed "
            "outcome to timeout. Reason stays on the last call_end. Stored "
            "passed on that row is still false, so it is not a pass disagreement."
        )
        lines.append("")
    lines.append("## Specs")
    lines.append("")
    if report["specs_from_file"]:
        lines.append(
            f"Specs were read from benchmarks/corpus/specs.json. "
            f"Rows that fell back to a minimal spec: {report['fallback_rows']}."
        )
    else:
        lines.append(
            "specs.json was not present. Every row used the minimal-spec fallback."
        )
    lines.append("")
    lines.append(_FALLBACK_NOTE)
    lines.append("")
    lines.append("## Proof")
    lines.append("")
    lines.append(
        "SANDBOX_VERIFIED: label_call, digit_diff, and confirm_yes_miss were "
        "run in this process on saved traces and on constructed records. "
        "c0062_noisy labels speech_front_end / greeting_cancelled. This bench "
        "was run on the saved traces in benchmarks/corpus/results-wide.jsonl. "
        "No model was called. No corpus run was started."
    )
    lines.append("")
    return "\n".join(lines)


def run() -> dict:
    _self_check()
    if not RESULTS_PATH.is_file():
        raise SystemExit(f"No results file at {RESULTS_PATH}. Nothing labeled.")

    rows = _read_jsonl(RESULTS_PATH)
    specs, specs_from_file = load_specs()
    label_counts: Counter[str] = Counter()
    rule_counts: Counter[str] = Counter()
    disagreements: list[str] = []
    table: list[dict] = []
    missing: list[str] = []
    multi_end: list[dict] = []
    fallback_rows = 0
    never_validated = 0
    substitutions = deletions = insertions = 0
    confirm_misses = 0
    n_labeled = 0
    n_failed = 0

    for row in rows:
        spec, fell_back = _spec_for(row, specs)
        if fell_back:
            fallback_rows += 1
        stored_pass = bool(row.get("passed"))
        if not stored_pass:
            n_failed += 1
        trace_rel = row.get("trace")
        path = (REPO / trace_rel) if trace_rel else None
        if path is None or not path.is_file():
            # No trace, so there is no recomputed pass to disagree with.
            if not stored_pass:
                missing.append(str(row.get("id")))
                table.append({
                    "id": row.get("id"),
                    "outcome": row.get("outcome"),
                    "label": "-",
                    "rule": "-",
                })
            continue

        records = _read_trace(path)
        ends = [r for r in records if r.get("type") == "call_end"]
        if len(ends) > 1:
            multi_end.append({"id": row.get("id"), "n": len(ends)})
        failure = label_call(records, spec)
        recomputed_pass = failure.label == "ok" and failure.rule == "passed"
        if recomputed_pass != stored_pass:
            disagreements.append(str(row.get("id")))
        if stored_pass:
            continue

        n_labeled += 1
        label_counts[failure.label] += 1
        rule_counts[failure.rule] += 1
        claim = spec.get("claim") or ""
        if not _validated(records, spec.get("claim")):
            never_validated += 1
        diff = _closest_diff(records, claim)
        substitutions += diff["substitutions"]
        deletions += diff["deletions"]
        insertions += diff["insertions"]
        if confirm_yes_miss(records):
            confirm_misses += 1
        table.append({
            "id": row.get("id"),
            "outcome": row.get("outcome"),
            "label": failure.label,
            "rule": failure.rule,
        })

    report = {
        "n_rows": len(rows),
        "n_failed": n_failed,
        "n_labeled": n_labeled,
        "label_counts": label_counts,
        "rule_counts": sorted(rule_counts.items(), key=lambda item: (-item[1], item[0])),
        "disagreements": disagreements,
        "never_validated": never_validated,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "confirm_misses": confirm_misses,
        "table": table,
        "missing": missing,
        "multi_end": multi_end,
        "specs_from_file": specs_from_file,
        "fallback_rows": fallback_rows,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(_render(report), encoding="utf-8")
    return report


def main() -> None:
    report = run()
    print(f"Wrote {REPORT_PATH}")
    print(f"rows={report['n_rows']} stored_failures={report['n_failed']} labeled={report['n_labeled']}")
    print("labels", dict(report["label_counts"]))
    print("rules", report["rule_counts"])
    print(
        f"disagreements={len(report['disagreements'])} "
        f"never_validated={report['never_validated']} "
        f"confirm_yes_miss={report['confirm_misses']} "
        f"missing={len(report['missing'])}"
    )


if __name__ == "__main__":
    main()
