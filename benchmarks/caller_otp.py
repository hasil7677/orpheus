"""Spoken mock-OTP text for scripted eval callers.

Derived from CallConfig.otp_code so the harness phrase and the authorize gate
stay one source of truth. normalize_claim_number reads digit words the same way
claim numbers do; CallFlow._otp_digits strips the CLM- prefix.
"""

from __future__ import annotations

from config import CallConfig

_DIGIT_WORDS = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
)

# Pre-rendered clip name used by eval_call.py / make_caller_audio.py.
OTP_CLIP = "otp_code"


def speak_otp(code: str | None = None) -> str:
    """'000000' -> 'zero zero zero zero zero zero'."""
    digits = CallConfig().otp_code if code is None else code
    return " ".join(_DIGIT_WORDS[int(d)] for d in digits)
