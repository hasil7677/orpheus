"""Mix background noise into speech clips at a target SNR.

Importable module and CLI:

    .venv\\Scripts\\python.exe scripts\\mix_noise.py a.wav b.wav --snr 20 10 5 \\
        --noise babble --out-dir benchmarks\\clips_noisy --seed 0

Writes `<stem>_snr20.wav`, `<stem>_snr10.wav`, ... (16-bit PCM, same sample
rate as the input) into --out-dir (default ./noisy).

--noise kinds:
  white / pink   synthetic, unit RMS
  babble         sum of 4-6 other speech clips (the other INPUT clips are the
                 pool; with a single input you must also pass --noise-file,
                 which then joins the pool)
  file           loop/trim --noise-file (resampled if its rate differs)

How the SNR is defined
----------------------
Signal power is measured over speech-active frames only (20 ms frames above a
threshold relative to the loud frames). Clips almost always carry leading and
trailing room tone; averaging over them would make a "10 dB" clip actually far
noisier during speech than the label says. The noise is scaled so its power
over those same frames hits the target exactly. No VAD model is used here, on
purpose: this must stay importable without torch.
"""

from __future__ import annotations

import argparse
import logging
import sys
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

log = logging.getLogger("mix_noise")

FRAME_MS = 20
# A frame counts as speech if its energy is within this many dB of the loud
# frames (95th percentile, so one click doesn't set the reference).
ACTIVE_RANGE_DB = 30.0
NOISE_KINDS = ("white", "pink", "babble")
PEAK_LIMIT = 0.99


# --------------------------------------------------------------------------
# Noise generation
# --------------------------------------------------------------------------

def _unit_rms(x: np.ndarray) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    return x / rms if rms > 0 else x


def _loop_to_length(x: np.ndarray, n: int, offset: int = 0) -> np.ndarray:
    """Tile x (starting at `offset`) to exactly n samples."""
    if x.shape[0] == 0:
        raise ValueError("cannot loop an empty clip")
    idx = (np.arange(n) + offset) % x.shape[0]
    return x[idx]


def make_noise(
    kind: str,
    n_samples: int,
    sample_rate: int,
    rng: np.random.Generator,
    speech_pool: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Unit-RMS noise of `kind` ("white", "pink", "babble"), float32, n_samples long.

    Babble sums 4-6 randomly offset, looped clips from speech_pool (which must
    be at `sample_rate`). If the pool has fewer clips than that, clips repeat
    at different offsets. Unit RMS means mix_at_snr only has to do the scaling.
    """
    if kind == "white":
        noise = rng.standard_normal(n_samples)
    elif kind == "pink":
        # Shape white noise's spectrum by 1/sqrt(f) so power falls as 1/f.
        spec = np.fft.rfft(rng.standard_normal(n_samples))
        f = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
        f[0] = f[1] if len(f) > 1 else 1.0  # avoid dividing by DC=0
        noise = np.fft.irfft(spec / np.sqrt(f), n=n_samples)
    elif kind == "babble":
        if not speech_pool:
            raise ValueError("babble noise requires a non-empty speech_pool")
        n_voices = int(rng.integers(4, 7))
        noise = np.zeros(n_samples)
        for _ in range(n_voices):
            clip = speech_pool[int(rng.integers(len(speech_pool)))].astype(np.float64)
            # Equalise voices so no single talker dominates the babble.
            clip = _unit_rms(clip)
            noise += _loop_to_length(clip, n_samples, int(rng.integers(max(clip.shape[0], 1))))
    else:
        raise ValueError(f"unknown noise kind {kind!r}; expected one of {NOISE_KINDS}")
    return _unit_rms(noise).astype(np.float32)


# --------------------------------------------------------------------------
# SNR mixing
# --------------------------------------------------------------------------

def _active_mask(speech: np.ndarray, sample_rate: int) -> np.ndarray:
    """Per-sample bool mask of speech-active 20 ms frames (simple energy gate)."""
    frame = max(1, int(sample_rate * FRAME_MS / 1000))
    n = speech.shape[0]
    n_frames = -(-n // frame)  # ceil; the partial tail frame counts too
    padded = np.zeros(n_frames * frame)
    padded[:n] = speech.astype(np.float64)
    energy = (padded.reshape(n_frames, frame) ** 2).mean(axis=1)
    ref = np.percentile(energy, 95)
    if ref <= 0:
        return np.ones(n, dtype=bool)  # all-zero clip: nothing to gate on
    active = energy >= ref * 10 ** (-ACTIVE_RANGE_DB / 10)
    return np.repeat(active, frame)[:n]


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float, sample_rate: int) -> np.ndarray:
    """Add `noise` to `speech` so SNR over speech-active frames equals snr_db.

    Noise is looped or trimmed to the speech length. If the mix would peak
    above 0.99 the whole mix (speech and noise together) is scaled down to
    avoid clipping, which preserves the SNR but lowers the level; a warning
    is logged when that happens.
    """
    speech64 = np.asarray(speech, dtype=np.float64)
    noise64 = _loop_to_length(np.asarray(noise, dtype=np.float64), speech64.shape[0])
    mask = _active_mask(speech64, sample_rate)

    p_speech = float(np.mean(speech64[mask] ** 2))
    p_noise = float(np.mean(noise64[mask] ** 2))
    if p_speech <= 0 or p_noise <= 0:
        raise ValueError("speech or noise has zero power over the active frames")

    # Noise power is measured over the same frames as the speech, so
    # non-stationary noise (babble) still lands exactly on target.
    gain = np.sqrt(p_speech / (p_noise * 10 ** (snr_db / 10)))
    mixed = speech64 + gain * noise64

    peak = float(np.max(np.abs(mixed)))
    if peak > PEAK_LIMIT:
        log.warning("mix peaked at %.2f; scaling down by %.2f to avoid clipping (SNR unchanged)", peak, PEAK_LIMIT / peak)
        mixed *= PEAK_LIMIT / peak
    return mixed.astype(np.float32)


def measure_snr(speech: np.ndarray, mixed: np.ndarray, sample_rate: int) -> float:
    """Achieved SNR in dB over speech-active frames of `speech`.

    The noise is taken as mixed - speech. The one exception is a mix that
    mix_at_snr scaled down to avoid clipping (its peak sits exactly at the
    limit): there the gain of `speech` inside `mixed` is fitted first so the
    reported SNR is still the real one.
    """
    s = np.asarray(speech, dtype=np.float64)
    m = np.asarray(mixed, dtype=np.float64)[: s.shape[0]]
    mask = _active_mask(s, sample_rate)
    s_a, m_a = s[mask], m[mask]
    gain = 1.0
    if np.max(np.abs(m)) >= PEAK_LIMIT - 1e-4:
        gain = float(np.dot(m_a, s_a) / np.dot(s_a, s_a))
    residual = m_a - gain * s_a
    return float(10 * np.log10(np.mean((gain * s_a) ** 2) / np.mean(residual**2)))


# --------------------------------------------------------------------------
# I/O + CLI
# --------------------------------------------------------------------------

def _load_mono(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return audio.mean(axis=1), sr


def _resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst:
        return x
    g = int(np.gcd(src, dst))
    return resample_poly(x, dst // g, src // g).astype(np.float32)


def _noise_for(
    kind: str,
    n: int,
    sr: int,
    rng: np.random.Generator,
    pool: list[np.ndarray],
    noise_file: np.ndarray | None,
) -> np.ndarray:
    if kind == "file":
        assert noise_file is not None
        return _unit_rms(_loop_to_length(noise_file, n, int(rng.integers(max(noise_file.shape[0], 1))))).astype(np.float32)
    return make_noise(kind, n, sr, rng, pool if kind == "babble" else None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="speech WAV file(s)")
    ap.add_argument("--snr", nargs="+", type=float, required=True, help="target SNR(s) in dB")
    ap.add_argument("--noise", choices=[*NOISE_KINDS, "file"], default="pink")
    ap.add_argument("--noise-file", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("noisy"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    if args.noise == "file" and args.noise_file is None:
        ap.error("--noise file requires --noise-file")
    if args.noise == "babble" and len(args.inputs) < 2 and args.noise_file is None:
        ap.error("--noise babble needs a pool of speech: pass at least two input clips, or add --noise-file")

    clips = {p: _load_mono(p) for p in args.inputs}
    extra = _load_mono(args.noise_file) if args.noise_file else None
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for path, (speech, sr) in clips.items():
        pool = [_resample(a, r, sr) for p, (a, r) in clips.items() if p != path]
        noise_file = None
        if extra is not None:
            noise_file = _resample(extra[0], extra[1], sr)
            pool.append(noise_file)
        # Seed per clip name so results don't depend on the order of inputs.
        rng = np.random.default_rng([args.seed, zlib.crc32(path.stem.encode())])
        # One noise draw per clip, reused across SNRs, so the sweep differs in level only.
        noise = _noise_for(args.noise, speech.shape[0], sr, rng, pool, noise_file)
        for snr in args.snr:
            mixed = mix_at_snr(speech, noise, snr, sr)
            label = f"{snr:g}"
            out = args.out_dir / f"{path.stem}_snr{label}.wav"
            sf.write(str(out), mixed, sr, subtype="PCM_16")
            print(f"{out}  (target {snr:g} dB, measured {measure_snr(speech, mixed, sr):.1f} dB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
