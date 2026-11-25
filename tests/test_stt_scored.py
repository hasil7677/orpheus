"""SpeechToTextProvider.transcribe_scored — CI-safe, no model files needed.

The provider is built with __new__ and a fake MoonshineOnnxModel whose
generate() runs the same shape of loop as upstream's (calls decoder.run once
per step, argmax, stop on EOS) against a scripted fake onnxruntime session.
That exercises the real _LogitTap proxy and the real provider code; only the
neural net is faked.

Run: .venv\\Scripts\\python.exe -m pytest tests/test_stt_scored.py -q
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.stt import ScoredTranscript, SpeechToTextProvider, _LogitTap

EOS = 2
VOCAB = 6
AUDIO = np.zeros(16000, dtype=np.float32)  # 1s, above the 0.1s minimum


def _logits_row(logits):
    # decoder output shape is [batch, seq, vocab]; the tap reads [0, -1].
    return np.array(logits, dtype=np.float32).reshape(1, 1, VOCAB)


class FakeSession:
    """Stands in for the decoder InferenceSession; returns scripted logits."""

    def __init__(self, steps):
        self.steps = steps
        self.calls = 0
        self.input_names = ["input_ids"]

    def get_inputs(self):
        return self.input_names

    def run(self, _output_names, _inputs):
        row = self.steps[self.calls]
        self.calls += 1
        return [_logits_row(row), "past-kv-placeholder"]


class FakeModel:
    eos_token_id = EOS

    def __init__(self, session):
        self.decoder = _LogitTap(session)

    def generate(self, _audio):
        tokens = [1]
        for _ in range(192):
            logits, *_ = self.decoder.run(None, {})
            token = int(logits[0, -1].argmax())
            tokens.append(token)
            if token == EOS:
                break
        return [tokens]


class FakeTokenizer:
    def __init__(self, text):
        self.text = text

    def decode_batch(self, _tokens):
        return [self.text]


def _provider(steps, text):
    session = FakeSession(steps)
    model = FakeModel(session)
    p = SpeechToTextProvider.__new__(SpeechToTextProvider)
    p.model = model
    p._tap = model.decoder
    p.tokenizer = FakeTokenizer(text)
    return p, session


def _logprob_of_argmax(row):
    # Independent reference: plain log-softmax in float64.
    row = np.array(row, dtype=np.float64)
    return float(row.max() - np.log(np.exp(row).sum()))


STEPS = [
    [0.0, 0.0, 0.0, 5.0, 0.0, 0.0],  # token 3, confident
    [1.0, 2.0, 0.0, 0.0, 0.0, 0.5],  # token 1, unsure
    [0.0, 0.0, 9.0, 0.0, 0.0, 0.0],  # EOS, very confident
]


def test_scored_values_match_log_softmax():
    p, _ = _provider(STEPS, "hello there")
    out = p.transcribe_scored(AUDIO)

    expected = [_logprob_of_argmax(r) for r in STEPS]
    assert isinstance(out, ScoredTranscript)
    assert out.text == "hello there"
    assert out.n_tokens == 3
    assert math.isclose(out.mean_logprob, float(np.mean(expected)), abs_tol=1e-6)
    assert math.isclose(out.min_logprob, min(expected), abs_tol=1e-6)
    assert out.min_logprob < out.mean_logprob < 0.0


def test_numerically_stable_for_huge_logits():
    # exp(1e4) overflows; the peak-subtracted form must still give ~0.
    steps = [[1e4, 0, 0, 0, 0, 0], [0, 0, 1e4, 0, 0, 0]]
    p, _ = _provider(steps, "ok")
    out = p.transcribe_scored(AUDIO)
    assert math.isfinite(out.mean_logprob)
    assert math.isclose(out.min_logprob, 0.0, abs_tol=1e-9)


def test_transcribe_unchanged_and_does_not_record():
    p, _ = _provider(STEPS, "  hello there  ")
    assert p.transcribe(AUDIO) == "hello there"
    assert p._tap.logprobs is None  # tap is off outside transcribe_scored


def test_scored_text_equals_transcribe_text():
    a, _ = _provider(STEPS, " What is the capital? ")
    b, _ = _provider(STEPS, " What is the capital? ")
    assert a.transcribe_scored(AUDIO).text == b.transcribe(AUDIO)


def test_state_resets_between_calls():
    p, _ = _provider(STEPS + STEPS, "hi")
    first = p.transcribe_scored(AUDIO)
    second = p.transcribe_scored(AUDIO)
    assert first == second  # second call didn't accumulate the first's logprobs
    assert second.n_tokens == 3


def test_hallucination_filter_gives_empty_and_none():
    p, _ = _provider(STEPS, "[BLANK_AUDIO]")
    assert p.transcribe(AUDIO) == ""
    p, _ = _provider(STEPS, "(music)")
    assert p.transcribe_scored(AUDIO) == ScoredTranscript("", None, None, 0)


def test_blank_text_gives_empty_and_none():
    p, _ = _provider(STEPS, "   ")
    assert p.transcribe_scored(AUDIO) == ScoredTranscript("", None, None, 0)


def test_too_short_audio_skips_model():
    p, session = _provider(STEPS, "hello")
    short = np.zeros(100, dtype=np.float32)
    assert p.transcribe(short) == ""
    assert p.transcribe_scored(short) == ScoredTranscript("", None, None, 0)
    assert session.calls == 0


def test_tap_delegates_other_attributes():
    session = FakeSession(STEPS)
    tap = _LogitTap(session)
    assert tap.get_inputs() == ["input_ids"]
    assert tap.input_names == ["input_ids"]
