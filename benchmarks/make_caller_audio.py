"""Generate the simulated-caller audio used by eval_call.py.

    .venv\\Scripts\\python.exe benchmarks\\make_caller_audio.py

Writes 16 kHz mono WAVs to benchmarks/clips_call/ using Kokoro with a voice
different from the agent's. These are synthetic, so they are safe to commit
(unlike benchmarks/clips_real/, which is a real person's voice) and the eval
reruns identically without loading Kokoro for the caller side.

What the clips are NOT: a model of real callers. TTS speech has clean
prosody and no hesitation. "Mumbled" here means a claim number with digits
missing and read too fast, which exercises the same validation path, not the
acoustics of a mumble.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from caller_otp import OTP_CLIP, speak_otp

OUT_DIR = REPO / "benchmarks" / "clips_call"
CALLER_VOICE = "am_michael"

# name -> (text, speed)
CLIPS: dict[str, tuple[str, float]] = {
    OTP_CLIP: (speak_otp(), 0.95),
    "hello_claim": ("Hi, I'm calling to check on my claim.", 1.0),
    "claim_clear": ("It's C L M, four eight two nine one seven three.", 0.95),
    "claim_mumbled": ("Uh, it's C L M, four eight, two, nine, something.", 1.4),
    "claim_mumbled2": ("I think it's C L M, four, um, one seven.", 1.4),
    "claim_unknown": ("It's C L M, one one one one one one one.", 0.95),
    "yes": ("Yes, that's right.", 1.0),
    "no_thanks": ("No, that's all. Thank you.", 1.0),
    "interrupt_ok": ("Okay, got it, thanks. That's all I needed.", 1.0),
    "want_human": ("I'd rather talk to a real person, please.", 1.0),
}


def main() -> None:
    from kokoro_onnx import Kokoro

    from models.tts import KOKORO_MODEL_PATH, KOKORO_VOICES_PATH

    kokoro = Kokoro(str(KOKORO_MODEL_PATH), str(KOKORO_VOICES_PATH))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (text, speed) in CLIPS.items():
        samples, sr = kokoro.create(text, voice=CALLER_VOICE, speed=speed, lang="en-us")
        g = np.gcd(sr, 16000)
        audio = resample_poly(samples, 16000 // g, sr // g).astype(np.float32)
        sf.write(OUT_DIR / f"{name}.wav", audio, 16000, subtype="PCM_16")
        print(f"{name:<16} {len(audio) / 16000:5.2f}s  {text}")


if __name__ == "__main__":
    main()
