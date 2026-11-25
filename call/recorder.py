"""Per-call JSONL recorder and escalation handoff writer.

One file per call, one JSON object per line, flushed on every write: if the
process dies mid-call the log still holds everything up to that point, which
is exactly when you want it. The eval harness reads these back with
`CallRecorder.read` / `summarize`, so the record shapes here are the contract.

Every record carries `type`, `trace_id`, `t_ms` (monotonic ms since
start_call) and `wall` (ISO-8601 UTC). `t_ms` is what to use for latency
arithmetic; `wall` is only for correlating with other logs, since the wall
clock can step.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

# Timing stages summarize() collects per-value lists for.
_STAGES = ("stt_ms", "ttft_ms", "ttfa_ms", "tool_ms")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class CallRecorder:
    def __init__(self, calls_dir: str | Path, handoffs_dir: str | Path, trace_id: str | None = None):
        self.trace_id = trace_id or uuid.uuid4().hex[:12]
        self.calls_dir = Path(calls_dir)
        self.handoffs_dir = Path(handoffs_dir)
        self.calls_dir.mkdir(parents=True, exist_ok=True)
        self.handoffs_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.calls_dir / f"{self.trace_id}.jsonl"
        self._t0 = time.monotonic()  # re-anchored by start_call
        self._turn_index = 0

    # -- low-level -----------------------------------------------------

    def _ms(self, monotonic_s: float) -> int:
        return int(round((monotonic_s - self._t0) * 1000))

    def _write(self, rtype: str, **fields: Any) -> dict[str, Any]:
        record = {
            "type": rtype,
            "trace_id": self.trace_id,
            "t_ms": self._ms(time.monotonic()),
            "wall": _utc_now_iso(),
            **fields,
        }
        # Reopen-append per record: no handle to leak, and writes after
        # end_call (a late timing from a cancelled task) just append.
        # default=str so a stray Path/datetime never loses the record.
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            f.flush()
        return record

    # -- public recording API -----------------------------------------

    def start_call(self, **meta: Any) -> None:
        self._t0 = time.monotonic()
        self._turn_index = 0
        self._write("call_start", **meta)

    def turn(
        self,
        speaker: Literal["caller", "agent"],
        text: str,
        t_start: float,
        t_end: float,
        **extra: Any,
    ) -> int:
        """Record one utterance. t_start/t_end are time.monotonic() values."""
        index = self._turn_index
        self._turn_index += 1
        self._write(
            "turn",
            turn_index=index,
            speaker=speaker,
            text=text,
            t_start_ms=self._ms(t_start),
            t_end_ms=self._ms(t_end),
            **extra,
        )
        return index

    def timing(self, turn_index: int | None, **stages: Any) -> None:
        """Per-turn stage latencies (stt_ms, ttft_ms, ttfa_ms, tool_ms, ...). None values are dropped."""
        self._write(
            "timing",
            turn_index=turn_index,
            **{k: v for k, v in stages.items() if v is not None},
        )

    def event(self, kind: str, **data: Any) -> None:
        """Free-form event: barge_in, reprompt, filler, timeout, retry, escalation, llm_fallback, ..."""
        self._write("event", kind=kind, **data)

    def end_call(self, outcome: str, **data: Any) -> None:
        self._write("call_end", outcome=outcome, **data)

    def write_handoff(
        self,
        claim_number: str | None,
        asked: list[str],
        reason: str,
        **extra: Any,
    ) -> Path:
        """Write the escalation summary a human agent would pick up."""
        handoff_path = self.handoffs_dir / f"{self.trace_id}.json"
        payload: dict[str, Any] = {
            "trace_id": self.trace_id,
            "created": _utc_now_iso(),
            "claim_number": claim_number,
            "asked": list(asked),
            "reason": reason,
            "transcript": self._portable_path(self.path),
            "turns": self._turn_index,
            **extra,
        }
        handoff_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        self.event("handoff", reason=reason, claim_number=claim_number, path=self._portable_path(handoff_path))
        return handoff_path

    @staticmethod
    def _portable_path(p: Path) -> str:
        """Path relative to cwd with forward slashes; never an absolute machine path.

        If p is outside cwd (tmp dirs in tests, a calls_dir elsewhere) fall back
        to the bare file name rather than leaking an absolute path.
        """
        try:
            rel = os.path.relpath(p.resolve(), Path.cwd().resolve())
        except ValueError:  # different drive on Windows
            return p.name
        if rel.startswith(".."):
            return p.name
        return Path(rel).as_posix()

    # -- reading (eval harness) ----------------------------------------

    @staticmethod
    def read(path: str | Path) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    # A call killed mid-write can leave a torn final line; keep the rest.
                    continue
        return records

    @staticmethod
    def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
        turns = [r for r in records if r.get("type") == "turn"]
        stages: dict[str, list[float]] = {k: [] for k in _STAGES}
        for r in records:
            if r.get("type") == "timing":
                for k in _STAGES:
                    if r.get(k) is not None:
                        stages[k].append(r[k])
        events = Counter(r["kind"] for r in records if r.get("type") == "event")
        ends = [r for r in records if r.get("type") == "call_end"]
        return {
            "trace_id": records[0].get("trace_id") if records else None,
            "turns": len(turns),
            "caller_turns": sum(1 for t in turns if t.get("speaker") == "caller"),
            "agent_turns": sum(1 for t in turns if t.get("speaker") == "agent"),
            "stages": stages,
            "events": dict(events),
            "outcome": ends[-1].get("outcome") if ends else None,
            "duration_ms": ends[-1]["t_ms"] if ends else (records[-1]["t_ms"] if records else 0),
        }
