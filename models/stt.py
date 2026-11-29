import re
from dataclasses import dataclass

import gpu_setup  # noqa: F401 — must run before onnxruntime is imported (below)

import numpy as np
from moonshine_onnx import MoonshineOnnxModel, load_tokenizer

from config import ModelConfig

_HALLUCINATION_PATTERNS = re.compile(r"^\s*[\[\(].*[\]\)]\s*$")
_MIN_AUDIO_SECONDS = 0.1  # Moonshine asserts on shorter clips


@dataclass(frozen=True)
class ScoredTranscript:
    """A transcript plus the decoder's own confidence in it.

    mean_logprob / min_logprob are natural-log probabilities of the tokens the
    greedy decoder chose (0.0 = certain, more negative = less sure), over
    n_tokens decoding steps (this includes the final end-of-text step). All
    three are None / 0 when the text came back empty, because there is nothing
    to be confident about.

    Treat this as a WEAK signal: Moonshine confabulates fluently on truncated
    or noisy audio (CLAUDE.md, "The finding"), and a fluent invented sentence
    decodes with high token probabilities too. Low scores are informative;
    high scores are not proof the transcript is right.
    """

    text: str
    mean_logprob: float | None
    min_logprob: float | None
    n_tokens: int


class _LogitTap:
    """Proxy around the decoder InferenceSession that records token confidence.

    MoonshineOnnxModel.generate() throws logits away after taking the argmax,
    and we don't want to fork its decode loop. Instead we wrap the session it
    calls: `run` passes straight through, and — only while `logprobs` is a
    list — notes the log-probability of the argmax token at the last position.
    Everything else (get_inputs, ...) is delegated untouched via __getattr__.

    `logprobs = None` means "tap off": plain transcribe() pays nothing beyond
    one attribute check per decode step.
    """

    def __init__(self, session):
        self._session = session
        self.logprobs: list[float] | None = None

    def run(self, *args, **kwargs):
        outputs = self._session.run(*args, **kwargs)
        if self.logprobs is not None:
            last = np.asarray(outputs[0])[0, -1]
            peak = last.max()
            # log_softmax(argmax) = peak - logsumexp(last) = -log(sum(exp(last - peak))).
            # Subtracting the peak keeps exp() <= 1 so it can't overflow; the
            # sum is the only vocab-sized work (one temporary array per step).
            self.logprobs.append(float(-np.log(np.exp(last - peak, dtype=np.float64).sum())))
        return outputs

    def __getattr__(self, name):
        # Only reached for attributes not found on the proxy itself.
        return getattr(self._session, name)


class SpeechToTextProvider:
    """Moonshine ONNX wrapper. Runs on CPU: moonshine_onnx builds sessions with no GPU provider."""

    def __init__(self, config: ModelConfig):
        self.model = MoonshineOnnxModel(model_name=config.stt_model)
        self.tokenizer = load_tokenizer()
        # Wrap AFTER construction: MoonshineOnnxModel.__init__ reads the
        # decoder's input names from the raw session.
        #
        # Per-call tap state is safe because the orchestrator's _stt_lock
        # serialises every entry into Moonshine; two concurrent generate()
        # calls would interleave their logprobs in the shared list.
        self._tap = _LogitTap(self.model.decoder)
        self.model.decoder = self._tap

    def _decode(self, audio: np.ndarray, record: bool) -> tuple[str, list[float]]:
        """Run Moonshine; return (cleaned text, per-token logprobs if record)."""
        if len(audio) < int(_MIN_AUDIO_SECONDS * 16000):
            return "", []

        # Moonshine wants shape [batch, samples], not a flat 1D array.
        batched = audio[None, ...].astype(np.float32)
        self._tap.logprobs = [] if record else None
        try:
            tokens = self.model.generate(batched)
            logprobs = self._tap.logprobs or []
        finally:
            self._tap.logprobs = None
        text = self.tokenizer.decode_batch(tokens)[0]

        text = text.strip()
        if not text or _HALLUCINATION_PATTERNS.match(text):
            return "", []
        return text, logprobs

    def transcribe(self, audio: np.ndarray) -> str:
        """
        Contract:
        1. Input: variable-length float32 array (the complete utterance), 16kHz mono.
        2. Output: cleaned string transcript, empty string if nothing usable.
        """
        return self._decode(audio, record=False)[0]

    def transcribe_scored(self, audio: np.ndarray) -> ScoredTranscript:
        """Same text as transcribe(), plus the decoder's token confidence.

        Empty text (too-short audio, or filtered as a hallucination) yields
        mean/min None and n_tokens 0. See ScoredTranscript for why the scores
        are a weak signal.
        """
        text, logprobs = self._decode(audio, record=True)
        if not text or not logprobs:
            return ScoredTranscript(text, None, None, 0)
        return ScoredTranscript(
            text=text,
            mean_logprob=float(np.mean(logprobs)),
            min_logprob=float(min(logprobs)),
            n_tokens=len(logprobs),
        )
