"""Telephone-band simulation and noise-mixing tests. Pure numpy/scipy; no models.

scripts/ is not a package, so mix_noise is imported by putting the directory on
sys.path (the same trick the CLI itself uses to run from anywhere).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from audio.phone import PhoneBand, to_phone_band  # noqa: E402
import mix_noise  # noqa: E402

SR = 16000
CHUNK = 512


def _white(n: int = SR * 2, seed: int = 0) -> np.ndarray:
    return (np.random.default_rng(seed).standard_normal(n) * 0.1).astype(np.float32)


def _tone(freq: float, n: int = SR * 2) -> np.ndarray:
    t = np.arange(n) / SR
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _band_energy(x: np.ndarray, lo: float, hi: float) -> float:
    spec = np.abs(np.fft.rfft(x.astype(np.float64))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return float(spec[(f >= lo) & (f <= hi)].sum())


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def _chunked(band: PhoneBand, x: np.ndarray) -> np.ndarray:
    return np.concatenate([band.process_chunk(x[i : i + CHUNK]) for i in range(0, len(x), CHUNK)])


def _fake_speech(seconds: float = 3.0, lead: float = 0.5, tail: float = 0.5, seed: int = 1) -> np.ndarray:
    """Syllable-like bursts of harmonics with silence padding."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    carrier = sum(np.sin(2 * np.pi * 140 * k * t + rng.uniform(0, 6.28)) / k for k in range(1, 8))
    envelope = np.clip(np.sin(2 * np.pi * 3.5 * t), 0, None)
    speech = (0.15 * carrier * envelope).astype(np.float32)
    return np.concatenate([np.zeros(int(lead * SR), np.float32), speech, np.zeros(int(tail * SR), np.float32)])


# --------------------------------------------------------------------------
# audio/phone.py
# --------------------------------------------------------------------------

def test_phoneband_attenuates_above_4k():
    x = _white()
    y = _chunked(PhoneBand(SR), x)
    atten_db = 10 * np.log10(_band_energy(x, 4000, 8000) / _band_energy(y, 4000, 8000))
    assert atten_db > 40


def test_to_phone_band_attenuates_above_4k():
    x = _white()
    y = to_phone_band(x, SR)
    atten_db = 10 * np.log10(_band_energy(x, 4000, 8000) / _band_energy(y, 4000, 8000))
    assert atten_db > 40


def test_one_khz_passes_within_3db():
    x = _tone(1000)
    for y in (_chunked(PhoneBand(SR), x), to_phone_band(x, SR)):
        # skip the filter's start-up transient
        gain_db = 20 * np.log10(_rms(y[SR // 2 :]) / _rms(x[SR // 2 :]))
        assert abs(gain_db) < 3


def test_low_rumble_is_attenuated():
    x = _tone(50)
    y = _chunked(PhoneBand(SR), x)
    assert 20 * np.log10(_rms(y[SR // 2 :]) / _rms(x[SR // 2 :])) < -20


def test_length_and_dtype_preserved():
    x = _white(SR + 123)
    y_whole = to_phone_band(x, SR)
    assert y_whole.shape == x.shape and y_whole.dtype == np.float32
    band = PhoneBand(SR)
    for n in (CHUNK, 100, 1):
        y = band.process_chunk(x[:n])
        assert y.shape == (n,) and y.dtype == np.float32
    # float64 input still comes back float32
    assert band.process_chunk(x[:CHUNK].astype(np.float64)).dtype == np.float32


def test_chunked_matches_whole_signal_filtering():
    from scipy.signal import sosfilt

    x = _white()
    band = PhoneBand(SR)
    reference = sosfilt(band.sos, x.astype(np.float64)).astype(np.float32)
    chunked = _chunked(band, x)
    assert np.max(np.abs(chunked - reference)) < 1e-5


def test_no_discontinuity_at_chunk_boundaries():
    # A pure tone has bounded sample-to-sample steps; a boundary click from
    # reset filter state would show as a step far larger than that.
    x = _tone(1000)
    y = _chunked(PhoneBand(SR), x)
    steps = np.abs(np.diff(y[SR // 2 :]))
    boundary = np.arange(CHUNK - (SR // 2) % CHUNK, len(steps), CHUNK) - 1
    assert steps[boundary].max() <= steps.max() * 1.05 + 1e-6
    assert steps.max() < 2 * np.pi * 1000 / SR * 0.3 * 1.1


def test_reset_clears_state():
    x = _white(CHUNK * 4)
    band = PhoneBand(SR)
    first = _chunked(band, x)
    band.reset()
    np.testing.assert_array_equal(first, _chunked(band, x))


# --------------------------------------------------------------------------
# scripts/mix_noise.py
# --------------------------------------------------------------------------

@pytest.mark.parametrize("snr", [20, 10, 5])
@pytest.mark.parametrize("kind", ["white", "pink"])
def test_mix_hits_target_snr(kind, snr):
    speech = _fake_speech()
    noise = mix_noise.make_noise(kind, len(speech), SR, np.random.default_rng(0))
    mixed = mix_noise.mix_at_snr(speech, noise, snr, SR)
    assert mixed.dtype == np.float32 and len(mixed) == len(speech)
    assert abs(mix_noise.measure_snr(speech, mixed, SR) - snr) < 0.5


def test_silence_padding_does_not_change_snr():
    speech = _fake_speech(lead=0.0, tail=0.0)
    padded = np.concatenate([np.zeros(SR * 3, np.float32), speech, np.zeros(SR * 3, np.float32)])
    noise = mix_noise.make_noise("pink", len(padded), SR, np.random.default_rng(0))
    mixed = mix_noise.mix_at_snr(padded, noise, 10, SR)
    assert abs(mix_noise.measure_snr(padded, mixed, SR) - 10) < 0.5
    # And the noise level matches the unpadded clip's: padding must not make
    # the mix noisier during speech than the label says.
    noise2 = mix_noise.make_noise("pink", len(speech), SR, np.random.default_rng(0))
    unpadded = mix_noise.mix_at_snr(speech, noise2, 10, SR)
    assert abs(mix_noise.measure_snr(speech, unpadded, SR) - 10) < 0.5


def test_babble_hits_target_snr_and_needs_pool():
    pool = [_fake_speech(seed=s) for s in range(2, 5)]
    rng = np.random.default_rng(0)
    speech = _fake_speech()
    noise = mix_noise.make_noise("babble", len(speech), SR, rng, speech_pool=pool)
    mixed = mix_noise.mix_at_snr(speech, noise, 5, SR)
    assert abs(mix_noise.measure_snr(speech, mixed, SR) - 5) < 0.5
    with pytest.raises(ValueError, match="speech_pool"):
        mix_noise.make_noise("babble", 1000, SR, np.random.default_rng(0))
    with pytest.raises(ValueError, match="speech_pool"):
        mix_noise.make_noise("babble", 1000, SR, np.random.default_rng(0), speech_pool=[])


def test_unknown_noise_kind_rejected():
    with pytest.raises(ValueError):
        mix_noise.make_noise("brown", 100, SR, np.random.default_rng(0))


def test_deterministic_given_seed():
    a = mix_noise.make_noise("pink", SR, SR, np.random.default_rng(7))
    b = mix_noise.make_noise("pink", SR, SR, np.random.default_rng(7))
    c = mix_noise.make_noise("pink", SR, SR, np.random.default_rng(8))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_pink_noise_is_pinker_than_white():
    n = SR * 4
    pink = mix_noise.make_noise("pink", n, SR, np.random.default_rng(0))
    assert _band_energy(pink, 100, 1000) > 5 * _band_energy(pink, 4000, 7900) / 4  # per-Hz tilt


def test_loud_mix_is_scaled_to_avoid_clipping_and_keeps_snr():
    speech = _fake_speech() * 6  # peak well above 1 once noise is added
    speech = np.clip(speech, -0.9, 0.9)
    noise = mix_noise.make_noise("white", len(speech), SR, np.random.default_rng(0))
    mixed = mix_noise.mix_at_snr(speech, noise, 0, SR)
    assert np.max(np.abs(mixed)) <= 0.99 + 1e-6
    assert abs(mix_noise.measure_snr(speech, mixed, SR) - 0) < 0.5


def test_noise_shorter_than_speech_is_looped():
    speech = _fake_speech()
    short = mix_noise.make_noise("white", SR // 4, SR, np.random.default_rng(0))
    mixed = mix_noise.mix_at_snr(speech, short, 10, SR)
    assert len(mixed) == len(speech)
    assert abs(mix_noise.measure_snr(speech, mixed, SR) - 10) < 0.5


def _write_clip(path: Path, seed: int) -> np.ndarray:
    audio = _fake_speech(seed=seed)
    sf.write(str(path), audio, SR, subtype="PCM_16")
    return audio


def test_cli_writes_16bit_files_deterministically(tmp_path):
    clip = tmp_path / "clip.wav"
    other = tmp_path / "other.wav"
    _write_clip(clip, 1)
    _write_clip(other, 2)

    outs = []
    for run in ("a", "b"):
        out_dir = tmp_path / run
        rc = mix_noise.main(
            [str(clip), str(other), "--snr", "20", "10", "--noise", "babble", "--out-dir", str(out_dir), "--seed", "3"]
        )
        assert rc == 0
        outs.append(out_dir)

    for name in ("clip_snr20.wav", "clip_snr10.wav", "other_snr20.wav", "other_snr10.wav"):
        assert sf.info(str(outs[0] / name)).subtype == "PCM_16"
        assert sf.info(str(outs[0] / name)).samplerate == SR
        np.testing.assert_array_equal(sf.read(str(outs[0] / name))[0], sf.read(str(outs[1] / name))[0])

    # Verify the written (quantised) file really is at the target SNR.
    mixed, _ = sf.read(str(outs[0] / "clip_snr10.wav"), dtype="float32")
    clean, _ = sf.read(str(clip), dtype="float32")
    assert abs(mix_noise.measure_snr(clean, mixed, SR) - 10) < 0.5


def test_cli_babble_with_single_clip_errors_unless_noise_file(tmp_path, capsys):
    clip = tmp_path / "solo.wav"
    _write_clip(clip, 1)
    with pytest.raises(SystemExit) as exc:
        mix_noise.main([str(clip), "--snr", "10", "--noise", "babble", "--out-dir", str(tmp_path / "o")])
    assert exc.value.code != 0
    assert "pool" in capsys.readouterr().err

    noise_file = tmp_path / "talk.wav"
    sf.write(str(noise_file), _fake_speech(seed=9), 8000, subtype="PCM_16")  # different rate -> resampled
    rc = mix_noise.main(
        [str(clip), "--snr", "10", "--noise", "babble", "--noise-file", str(noise_file), "--out-dir", str(tmp_path / "o")]
    )
    assert rc == 0 and (tmp_path / "o" / "solo_snr10.wav").exists()
