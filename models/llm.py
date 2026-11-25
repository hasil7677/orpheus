import asyncio
import os
import queue
import threading
from typing import AsyncGenerator

from groq import Groq

from config import ModelConfig

_SENTINEL = object()


class LLMProvider:
    """Groq streaming client (the cloud 'brain' in the local+cloud hybrid).

    The Groq SDK's stream is a blocking iterator over network I/O. We pump it
    from a background thread into a queue so the async orchestrator's event
    loop never blocks on it (this matters for barge-in: the loop must stay
    free to notice a cancellation while a Groq response is still streaming in).
    """

    def __init__(self, config: ModelConfig):
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY not set. Copy local/.env.example to local/.env "
                "and add a free key from https://console.groq.com/keys"
            )
        self.client = Groq(api_key=api_key)
        self.config = config

    async def generate_stream(
        self, user_text: str, conversation_history: list[dict]
    ) -> AsyncGenerator[str, None]:
        conversation_history.append({"role": "user", "content": user_text})

        loop = asyncio.get_running_loop()
        q: queue.Queue = queue.Queue()

        def _pump():
            try:
                extra_body = {}
                if "gpt-oss" in self.config.llm_model:
                    # Keep chain-of-thought minimal — a voice assistant needs
                    # fast TTFT, not deliberation, and reasoning tokens would
                    # otherwise delay the first spoken word. Passed via
                    # extra_body since the installed groq SDK predates this
                    # param's typed support.
                    extra_body["reasoning_effort"] = "low"

                stream = self.client.chat.completions.create(
                    model=self.config.llm_model,
                    messages=[
                        {"role": "system", "content": self.config.llm_system_prompt},
                        *conversation_history,
                    ],
                    stream=True,
                    temperature=0.7,
                    max_tokens=self.config.llm_max_tokens,
                    extra_body=extra_body,
                )
                for chunk in stream:
                    token = chunk.choices[0].delta.content
                    if token:
                        loop.call_soon_threadsafe(q.put_nowait, token)
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(q.put_nowait, _SENTINEL)

        threading.Thread(target=_pump, daemon=True).start()

        full_response = ""
        while True:
            item = await loop.run_in_executor(None, q.get)
            if item is _SENTINEL:
                break
            if isinstance(item, Exception):
                raise item
            full_response += item
            yield item

        conversation_history.append({"role": "assistant", "content": full_response})

        # Trim in place (the orchestrator holds this same list across turns) —
        # keep only the most recent N user+assistant pairs so a long-running
        # conversation doesn't grow the request payload unboundedly.
        max_messages = self.config.llm_max_history_turns * 2
        if len(conversation_history) > max_messages:
            del conversation_history[: len(conversation_history) - max_messages]

    def _extra_body(self) -> dict:
        extra_body = {}
        if "gpt-oss" in self.config.llm_model:
            # Same reasoning_effort=low rationale as generate_stream: fast
            # answers matter more than deliberation. Note max_tokens on
            # gpt-oss also has to cover any reasoning tokens, so don't set it
            # tighter than a few dozen.
            extra_body["reasoning_effort"] = "low"
        return extra_body

    async def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 64,
        timeout_s: float = 5.0,
        json_mode: bool = False,
    ) -> str:
        """Stateless, non-streaming one-shot completion (classification / extraction).

        Touches no conversation history. Raises asyncio.TimeoutError after
        timeout_s, or whatever the Groq SDK raises on an API/network failure.

        Caveat: the blocking SDK call runs in a worker thread, and a thread
        cannot be interrupted. On timeout (or if the awaiting task is
        cancelled) the caller gets control back immediately but the thread
        keeps running in the background until the request ends. We pass the
        same timeout to the SDK request so that orphaned thread is bounded
        too (the SDK may retry, so it can outlive timeout_s by a small
        multiple, never indefinitely).
        """
        kwargs = dict(
            model=self.config.llm_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            # Low temperature: this is extraction, not conversation.
            temperature=0.2,
            max_tokens=max_tokens,
            extra_body=self._extra_body(),
            timeout=timeout_s,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        def _call() -> str:
            response = self.client.chat.completions.create(**kwargs)
            return response.choices[0].message.content or ""

        return await asyncio.wait_for(asyncio.to_thread(_call), timeout=timeout_s)

    async def stream_reply(
        self, system: str, user: str, *, max_tokens: int | None = None
    ) -> AsyncGenerator[str, None]:
        """Stateless streaming reply: one system + one user message, no history.

        Same thread -> queue pump idea as generate_stream (which is left
        untouched), but with an asyncio.Queue awaited directly, so cancelling
        the consumer interrupts the wait instead of stranding an executor
        thread on a blocking queue.get(). On close/cancel the pump thread is
        told to stop and exits at its next chunk; it cannot be interrupted
        mid-network-read, so it may linger until the next chunk (or the SDK's
        own timeout) arrives.
        """
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()

        def _post(item):
            try:
                loop.call_soon_threadsafe(q.put_nowait, item)
            except RuntimeError:
                pass  # event loop already closed (shutdown); nobody is listening

        def _pump():
            try:
                stream = self.client.chat.completions.create(
                    model=self.config.llm_model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    stream=True,
                    temperature=0.7,
                    max_tokens=max_tokens or self.config.llm_max_tokens,
                    extra_body=self._extra_body(),
                )
                for chunk in stream:
                    if stop.is_set():
                        break
                    token = chunk.choices[0].delta.content
                    if token:
                        _post(token)
            except Exception as exc:
                _post(exc)
            finally:
                _post(_SENTINEL)

        threading.Thread(target=_pump, daemon=True).start()

        try:
            while True:
                item = await q.get()
                if item is _SENTINEL:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop.set()
