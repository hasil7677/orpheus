"""Mock claims backend for the call agent.

Stands in for a real HTTP API with the failure modes the controller has to
survive: slow answers, intermittent errors, and a total outage where the
request never returns. Behaviour is seeded so an eval scenario replays the
same sequence of successes/failures every run.
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass

from config import CallConfig


@dataclass(frozen=True)
class ClaimRecord:
    claim_number: str
    status: str
    last_update: str
    adjuster: str
    next_step: str
    amount_approved: float | None = None
    # Who may hear this claim. The call flow checks this before lookup.
    # The mock does not prove identity by itself. OTP does that.
    owner_id: str = "user-1"


class ClaimNotFound(Exception):
    """The backend answered, and no such claim exists."""


class ClaimsAPIError(Exception):
    """The backend failed (5xx-style). Not the same as 'not found'."""


# Deliberately not related to each other by anything a mishearing could
# bridge: a single wrong digit from STT should land on "not found", not on a
# different real claim.
FIXTURES: dict[str, ClaimRecord] = {
    r.claim_number: r
    for r in (
        ClaimRecord("CLM-4829173", "approved", "October 14th", "Maria Lopez",
                    "A payment will be issued within five business days", 2450.0),
        ClaimRecord("CLM-1357902", "under review", "October 28th", "James Carter",
                    "An adjuster is reviewing your photos and will contact you this week"),
        ClaimRecord("CLM-6083715", "awaiting documents", "October 21st", "Priya Shah",
                    "We still need a copy of the repair estimate"),
        ClaimRecord("CLM-2749061", "denied, pending appeal", "September 30th", "Daniel Kim",
                    "Your appeal is scheduled for review by November 15th"),
        ClaimRecord("CLM-9316048", "paid", "October 2nd", "Maria Lopez",
                    "No further action is needed", 1180.5),
    )
}

# Claim number -> owner. Unknown numbers are absent, which is not the same
# as "owned by someone else": a missing claim may still be looked up so the
# caller hears not-found. A known claim with a different owner must not.
OWNERS: dict[str, str] = {number: rec.owner_id for number, rec in FIXTURES.items()}

_NEVER_S = 3600.0  # "down" = longer than any caller or test will wait


class MockClaimsAPI:
    """Async claims lookup with injectable latency, failures and outage.

    `latency_s`, `jitter_s`, `failure_rate` and `down` are plain attributes
    read on every call, so a test or eval scenario can flip them mid-call
    (e.g. API goes down between the first attempt and the retry).
    """

    def __init__(self, cfg: CallConfig, rng: random.Random | None = None) -> None:
        self.latency_s = cfg.api_latency_s
        self.jitter_s = cfg.api_latency_jitter_s
        self.failure_rate = cfg.api_failure_rate
        self.down = cfg.api_down
        self.rng = rng if rng is not None else random.Random(cfg.api_seed)
        self.calls = 0
        self.cancelled = 0

    async def get_claim(self, claim_number: str) -> ClaimRecord:
        self.calls += 1
        # Draw both random numbers up front so the sequence depends only on
        # call count, not on whether an earlier call was cancelled mid-sleep.
        jitter = self.rng.uniform(-self.jitter_s, self.jitter_s)
        fails = self.rng.random() < self.failure_rate
        try:
            if self.down:
                await asyncio.sleep(_NEVER_S)
            await asyncio.sleep(max(0.0, self.latency_s + jitter))
            if fails:
                raise ClaimsAPIError("mock claims backend error")
            record = FIXTURES.get(claim_number.strip().upper())
            if record is None:
                raise ClaimNotFound(claim_number)
            return record
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
