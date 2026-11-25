"""CallRecorder: JSONL shape, timing conversion, handoff file, summary. Filesystem only."""

import json
import os
import time

from call.recorder import CallRecorder


def _recorder(tmp_path, **kw) -> CallRecorder:
    return CallRecorder(tmp_path / "calls", tmp_path / "handoffs", **kw)


def test_dirs_created_and_default_trace_id(tmp_path):
    rec = _recorder(tmp_path)
    assert len(rec.trace_id) == 12
    assert (tmp_path / "calls").is_dir() and (tmp_path / "handoffs").is_dir()
    assert rec.path == tmp_path / "calls" / f"{rec.trace_id}.jsonl"
    assert _recorder(tmp_path, trace_id="abc").trace_id == "abc"


def test_every_record_has_common_fields_and_is_flushed_immediately(tmp_path):
    rec = _recorder(tmp_path, trace_id="t1")
    rec.start_call(caller="test")
    # Read back without closing anything: a crashed call must keep its log.
    first = json.loads(rec.path.read_text(encoding="utf-8").splitlines()[0])
    assert first["type"] == "call_start" and first["caller"] == "test"
    rec.event("barge_in", count=1)
    rec.end_call("resolved")
    records = CallRecorder.read(rec.path)
    assert [r["type"] for r in records] == ["call_start", "event", "call_end"]
    for r in records:
        assert r["trace_id"] == "t1"
        assert isinstance(r["t_ms"], int) and r["wall"].endswith("+00:00")
    assert records[1]["kind"] == "barge_in" and records[2]["outcome"] == "resolved"


def test_turn_indexes_and_relative_ms(tmp_path):
    rec = _recorder(tmp_path)
    rec.start_call()
    base = time.monotonic()
    i0 = rec.turn("caller", "hello", base + 0.5, base + 1.5, stt_confidence=-0.2)
    i1 = rec.turn("agent", "hi there", base + 2.0, base + 3.0)
    assert (i0, i1) == (0, 1)
    turns = [r for r in CallRecorder.read(rec.path) if r["type"] == "turn"]
    assert turns[0]["speaker"] == "caller" and turns[0]["stt_confidence"] == -0.2
    assert abs(turns[0]["t_start_ms"] - 500) < 50 and abs(turns[0]["t_end_ms"] - 1500) < 50
    assert turns[1]["turn_index"] == 1 and turns[1]["text"] == "hi there"


def test_timing_drops_none_values(tmp_path):
    rec = _recorder(tmp_path)
    rec.start_call()
    rec.timing(0, stt_ms=120, ttft_ms=None, ttfa_ms=300)
    rec.timing(None, tool_ms=410)
    t = [r for r in CallRecorder.read(rec.path) if r["type"] == "timing"]
    assert "ttft_ms" not in t[0] and t[0]["stt_ms"] == 120 and t[0]["turn_index"] == 0
    assert t[1]["turn_index"] is None and t[1]["tool_ms"] == 410


def test_write_after_end_call_appends(tmp_path):
    rec = _recorder(tmp_path)
    rec.start_call()
    rec.end_call("hangup")
    rec.timing(0, stt_ms=5)
    assert [r["type"] for r in CallRecorder.read(rec.path)] == ["call_start", "call_end", "timing"]


def test_handoff_contents_and_portable_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rec = CallRecorder("calls", "handoffs", trace_id="h1")
    rec.start_call()
    t = time.monotonic()
    rec.turn("caller", "my claim", t, t + 1)
    path = rec.write_handoff("CLM-1234567", ["claim number"], "api_down", note="x")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert path.name == "h1.json"
    assert data["claim_number"] == "CLM-1234567" and data["asked"] == ["claim number"]
    assert data["reason"] == "api_down" and data["turns"] == 1 and data["note"] == "x"
    assert data["transcript"] == "calls/h1.jsonl"
    events = [r for r in CallRecorder.read(rec.path) if r["type"] == "event"]
    assert events[-1]["kind"] == "handoff"


def test_handoff_never_contains_absolute_path(tmp_path):
    # calls_dir outside cwd: fall back to the bare name rather than leaking a machine path.
    rec = _recorder(tmp_path, trace_id="h2")
    data = json.loads(rec.write_handoff(None, [], "caller_requested").read_text(encoding="utf-8"))
    assert not os.path.isabs(data["transcript"]) and "\\" not in data["transcript"]
    assert str(tmp_path) not in json.dumps(data)
    assert data["claim_number"] is None


def test_summarize(tmp_path):
    rec = _recorder(tmp_path)
    rec.start_call()
    t = time.monotonic()
    rec.turn("caller", "a", t, t)
    rec.turn("agent", "b", t, t)
    rec.timing(0, stt_ms=100, ttft_ms=200)
    rec.timing(1, stt_ms=110, ttfa_ms=300, tool_ms=400)
    rec.event("barge_in")
    rec.event("barge_in")
    rec.event("filler")
    rec.end_call("resolved")
    s = CallRecorder.summarize(CallRecorder.read(rec.path))
    assert s["turns"] == 2 and s["caller_turns"] == 1 and s["agent_turns"] == 1
    assert s["stages"] == {"stt_ms": [100, 110], "ttft_ms": [200], "ttfa_ms": [300], "tool_ms": [400]}
    assert s["events"] == {"barge_in": 2, "filler": 1}
    assert s["outcome"] == "resolved" and s["trace_id"] == rec.trace_id


def test_summarize_unfinished_call_and_torn_line(tmp_path):
    rec = _recorder(tmp_path)
    rec.start_call()
    with open(rec.path, "a", encoding="utf-8") as f:
        f.write('{"type": "turn", "trunc')  # process killed mid-write
    s = CallRecorder.summarize(CallRecorder.read(rec.path))
    assert s["outcome"] is None and s["turns"] == 0
    assert CallRecorder.summarize([])["outcome"] is None
