"""LLMProvider.complete / stream_reply — CI-safe, no network or GROQ key.

The provider is built with __new__ and a fake Groq client; only the shape of
`client.chat.completions.create` is imitated.

Run: .venv\\Scripts\\python.exe -m pytest tests/test_llm_helpers.py -q
"""

import asyncio
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import ModelConfig
from models.llm import LLMProvider


def _chunk(token):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=token))])


def _response(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class FakeClient:
    """Records create() kwargs; behaviour is chosen per test."""

    def __init__(self, tokens=(), content="", block=None, per_chunk=None, error=None):
        self.tokens = list(tokens)
        self.content = content
        self.block = block  # threading.Event the call waits on (simulates a slow API)
        self.per_chunk = per_chunk  # callable run before each yielded chunk
        self.error = error
        self.calls = []
        self.finished = threading.Event()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        if kwargs.get("stream"):
            return self._stream()
        if self.block is not None:
            self.block.wait(timeout=5)
        self.finished.set()
        return _response(self.content)

    def _stream(self):
        try:
            for t in self.tokens:
                if self.per_chunk:
                    self.per_chunk()
                yield _chunk(t)
        finally:
            self.finished.set()


def _provider(client, model="openai/gpt-oss-20b"):
    p = LLMProvider.__new__(LLMProvider)
    p.client = client
    p.config = ModelConfig(llm_model=model)
    return p


async def test_complete_returns_content_and_sends_params():
    client = FakeClient(content="hello")
    out = await _provider(client).complete("sys", "usr", max_tokens=32)
    assert out == "hello"
    kw = client.calls[0]
    assert kw["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
    ]
    assert kw["max_tokens"] == 32
    assert kw["temperature"] == 0.2
    assert kw["extra_body"] == {"reasoning_effort": "low"}
    assert kw["timeout"] == 5.0
    assert "response_format" not in kw


async def test_complete_non_gpt_oss_has_no_reasoning_effort():
    client = FakeClient(content="x")
    await _provider(client, model="llama-3.3-70b-versatile").complete("s", "u")
    assert client.calls[0]["extra_body"] == {}


async def test_complete_json_mode_sets_response_format():
    client = FakeClient(content="{}")
    await _provider(client).complete("s", "u", json_mode=True)
    assert client.calls[0]["response_format"] == {"type": "json_object"}


async def test_complete_none_content_becomes_empty_string():
    client = FakeClient(content=None)
    assert await _provider(client).complete("s", "u") == ""


async def test_complete_times_out_without_waiting_for_the_thread():
    release = threading.Event()
    client = FakeClient(content="late", block=release)
    start = time.monotonic()
    with pytest.raises(asyncio.TimeoutError):
        await _provider(client).complete("s", "u", timeout_s=0.1)
    assert time.monotonic() - start < 1.0  # returned long before the thread did
    release.set()  # let the orphaned thread finish so it doesn't outlive the test
    assert await asyncio.to_thread(client.finished.wait, 2)


async def test_complete_propagates_sdk_errors():
    client = FakeClient(error=RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        await _provider(client).complete("s", "u")


async def test_stream_reply_yields_tokens_statelessly():
    client = FakeClient(tokens=["Hel", "lo", " there"])
    p = _provider(client)
    got = [t async for t in p.stream_reply("sys", "usr")]
    assert got == ["Hel", "lo", " there"]
    kw = client.calls[0]
    assert kw["stream"] is True
    assert kw["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
    ]
    assert kw["max_tokens"] == p.config.llm_max_tokens

    _ = [t async for t in p.stream_reply("sys", "usr", max_tokens=7)]
    assert client.calls[1]["max_tokens"] == 7


async def test_stream_reply_skips_empty_deltas():
    client = FakeClient(tokens=["a", None, "", "b"])
    assert [t async for t in _provider(client).stream_reply("s", "u")] == ["a", "b"]


async def test_stream_reply_raises_pump_errors():
    client = FakeClient(error=RuntimeError("api down"))
    with pytest.raises(RuntimeError, match="api down"):
        async for _ in _provider(client).stream_reply("s", "u"):
            pass


async def test_stream_reply_cancel_mid_stream_does_not_hang():
    # Endless slow stream: cancelling the consumer must return promptly and
    # tell the pump thread to stop.
    client = FakeClient(tokens=["t"] * 10_000, per_chunk=lambda: time.sleep(0.01))
    p = _provider(client)
    seen = []

    async def consume():
        async for t in p.stream_reply("s", "u"):
            seen.append(t)

    task = asyncio.create_task(consume())
    while not seen:
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2)
    # The pump thread notices the stop flag at its next chunk and exits.
    assert await asyncio.to_thread(client.finished.wait, 2)
    assert len(seen) < 10_000


async def test_stream_reply_early_break_stops_pump():
    client = FakeClient(tokens=["t"] * 10_000, per_chunk=lambda: time.sleep(0.005))
    gen = _provider(client).stream_reply("s", "u")
    async for _ in gen:
        break
    await gen.aclose()
    assert await asyncio.to_thread(client.finished.wait, 2)


async def test_generate_stream_still_appends_history_as_before():
    client = FakeClient(tokens=["Hi", " there"])
    p = _provider(client)
    history = []
    got = [t async for t in p.generate_stream("hello", history)]
    assert got == ["Hi", " there"]
    assert history == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "Hi there"},
    ]
    kw = client.calls[0]
    assert kw["messages"][0] == {"role": "system", "content": p.config.llm_system_prompt}
    assert kw["messages"][1:] == [{"role": "user", "content": "hello"}]
    assert kw["temperature"] == 0.7
    assert "timeout" not in kw


async def test_generate_stream_trims_history_in_place():
    client = FakeClient(tokens=["ok"])
    p = _provider(client)
    p.config.llm_max_history_turns = 1
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    _ = [t async for t in p.generate_stream("c", history)]
    assert history == [
        {"role": "user", "content": "c"},
        {"role": "assistant", "content": "ok"},
    ]
