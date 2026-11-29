"""Telephone-quality simulation.

Why 8 kHz: a PSTN call carries roughly 300-3400 Hz (8 kHz sampling), while the
pipeline runs at 16 kHz and STT models are trained mostly on wideband speech.
A call agent that only ever sees clean 16 kHz audio looks better in eval than
it will on a phone line, so we strip what a phone would strip: the fricative
energy above ~3.4 kHz and the rumble below ~300 Hz.

Two entry points, same channel:
  * PhoneBand      - streaming. The mic path is chunked (512 samples at
                     16 kHz), so the filter keeps its state across chunks;
                     filtering each chunk from zero state would click at
                     every boundary.
  * to_phone_band  - whole files (eval clips, TTS output). Does a true
                     downsample to 8 kHz and back, so aliasing/imaging
                     behaves like a real 8 kHz path, then applies the same
                     band limit.

PhoneBand is the streaming equivalent of the band-limiting step, not of the
resampling round trip: a 300-3400 Hz bandpass already removes everything
above the 8 kHz-rate Nyquist (4 kHz), so at 16 kHz the output matches without
a resampler's per-chunk edge effects.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, cheby2, resample_poly, sosfilt

LOW_HZ = 300.0
HIGH_HZ = 3400.0  # nominal upper passband edge of a phone channel
STOP_HZ = 4000.0  # the 8 kHz-rate Nyquist: must be gone by here
STOP_DB = 55.0
_TELEPHONE_RATE = 8000


def _design(sample_rate: int) -> np.ndarray:
    """300-3400 Hz band as one SOS cascade: Butterworth high-pass + Chebyshev II low-pass.

    A plain Butterworth bandpass cannot do this: with the edge at 3.4 kHz and
    the stop requirement at 4 kHz (a 0.23-octave transition) even a very high
    order only manages ~26 dB averaged over everything above 4 kHz. Chebyshev
    II is flat in the passband (1 kHz untouched) and puts its equiripple
    stopband right where the 8 kHz Nyquist sits.
    """
    stop = min(STOP_HZ, 0.95 * sample_rate / 2)  # keep valid if run on 8 kHz audio
    hp = butter(4, LOW_HZ, btype="high", fs=sample_rate, output="sos")
    lp = cheby2(12, STOP_DB, stop, btype="low", fs=sample_rate, output="sos")
    return np.vstack([hp, lp])


class PhoneBand:
    """Stateful 300-3400 Hz band-limiter for chunked audio."""

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.sos = _design(sample_rate)
        self._zi = np.zeros((self.sos.shape[0], 2))

    def reset(self) -> None:
        self._zi = np.zeros((self.sos.shape[0], 2))

    def process_chunk(self, chunk: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float64)
        if x.size == 0:
            return np.asarray(chunk, dtype=np.float32).copy()
        # Filter in float64 for stability of the high-order low edge; state
        # is carried so consecutive chunks are identical to one long call.
        y, self._zi = sosfilt(self.sos, x, zi=self._zi)
        return y.astype(np.float32)


def to_phone_band(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Whole-signal telephone simulation; output has the same length as input."""
    x = np.asarray(audio, dtype=np.float64)
    n = x.shape[0]
    if n == 0:
        return x.astype(np.float32)
    if sample_rate != _TELEPHONE_RATE:
        # resample_poly applies its own anti-alias lowpass, so content above
        # 4 kHz is discarded rather than folded back in.
        g = int(np.gcd(sample_rate, _TELEPHONE_RATE))
        up_f, down_f = _TELEPHONE_RATE // g, sample_rate // g
        low = resample_poly(x, up_f, down_f)
        x = resample_poly(low, down_f, up_f)
        # Polyphase length rounding can be off by a sample.
        x = x[:n] if x.shape[0] >= n else np.pad(x, (0, n - x.shape[0]))
    y = sosfilt(_design(sample_rate), x)
    return y.astype(np.float32)
