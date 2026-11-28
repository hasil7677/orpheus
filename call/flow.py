"""Call-agent state machine. Pure logic: no I/O, no clock, no models.

CODE decides every transition here. The LLM elsewhere only phrases replies and
proposes a claim-number candidate; whether that candidate is accepted, read
back, looked up or abandoned is decided by these rules, so a call can be
replayed from its transcript and a prompt tweak can't change who gets escalated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from call.claims_api import OWNERS, ClaimRecord
from call.intents import (
    asks_for_human,
    is_closing,
    is_no,
    is_yes,
    normalize_claim_number,
    validate_claim_number,
)
from config import CallConfig


class CallState(Enum):
    GREET = "greet"
    VERIFY = "verify"
    COLLECT = "collect"
    CONFIRM = "confirm"
    LOOKUP = "lookup"
    ANSWER = "answer"
    CLOSE = "close"
    ESCALATE = "escalate"


class EscalationReason(str, Enum):
    CALLER_REQUEST = "caller_request"
    AUTH_FAILED = "auth_failed"
    NOT_AUTHORIZED = "not_authorized"
    SLOT_FAILED = "slot_failed"
    TOOL_FAILURE = "tool_failure"
    REPEATED_BARGE_INS = "repeated_barge_ins"


class ActionKind(Enum):
    SAY = "say"
    LOOKUP = "lookup"
    ESCALATE = "escalate"
    END = "end"


@dataclass
class Action:
    kind: ActionKind
    phrase_key: str | None = None
    data: dict = field(default_factory=dict)
    reason: EscalationReason | None = None


_TERMINAL = (CallState.CLOSE, CallState.ESCALATE)
# A bare "no" answers "anything else?" - but "no, what about my other claim"
# does not, so only a short refusal counts as closing.
_SHORT_NO_WORDS = 3
# Free yes/no re-asks per call when the reply to a read-back is unintelligible.
# Capped so a caller STT can't understand still ends in escalation, not a loop.
_MAX_CONFIRM_REASKS = 1


class CallFlow:
    """Deterministic claim-status call flow.

    Failed slot attempts share ONE counter (`slot_attempts`) across every way
    the claim number can go wrong, because from the caller's side they are all
    the same experience of being asked for the number again:
      - COLLECT: nothing valid heard (empty, unintelligible, wrong length)
      - CONFIRM: caller said "no" (we misheard) or said neither yes nor no
      - LOOKUP: the number was confirmed but no such claim exists
    Reaching cfg.max_slot_attempts escalates with SLOT_FAILED. A "no" at
    CONFIRM counts as a failure rather than a free retry: a caller who keeps
    rejecting our read-back is telling us STT is not working for them, and a
    cap is the only thing that stops an endless read-back loop.

    A valid number with low STT confidence is NOT a failed attempt. It goes to
    CONFIRM with the `confirm_retry` wording; the read-back is the mitigation,
    and silently accepting or silently rejecting it would both be worse.
    """

    def __init__(self, cfg: CallConfig) -> None:
        self.cfg = cfg
        self.state = CallState.GREET
        # Last validated candidate. Pending at CONFIRM, confirmed from LOOKUP on.
        # Cleared when the caller rejects it; kept after not_found so a human
        # picking up the handoff can see what was tried.
        self.claim_number: str | None = None
        self.slot_attempts = 0
        self._preamble_forgiven = False
        self._confirm_reasks = 0
        self._otp_attempts = 0
        # Set only after the mock OTP matches. None means not authenticated.
        self.verified_caller_id: str | None = None
        # Set only by _authorize when this caller may hear this claim.
        self.lookup_allowed = False
        self.barge_ins = 0
        self.reason: EscalationReason | None = None
        self.asked: list[str] = []

    # ------------------------------------------------------------------ entry

    def start(self) -> Action:
        """Ask for the mock code first. The claim greeting plays after it matches."""
        self.state = CallState.VERIFY
        return Action(ActionKind.SAY, "greet_otp")

    def on_utterance(
        self, text: str, stt_confidence: float | None, extracted_claim: str | None
    ) -> Action:
        if self.state in _TERMINAL:
            return self._end()
        if asks_for_human(text):
            self._note("human")
            return self._escalate(
                EscalationReason.CALLER_REQUEST, "escalate_caller_request"
            )

        if self.state is CallState.VERIFY:
            return self._verify(text)
        if self.state in (CallState.GREET, CallState.COLLECT):
            return self._collect(text, stt_confidence, extracted_claim)
        if self.state is CallState.CONFIRM:
            return self._confirm(text, stt_confidence, extracted_claim)
        if self.state is CallState.LOOKUP:
            # Caller spoke while the lookup was pending. The controller cancels
            # and restarts it; mirror that rather than inventing a transition.
            return Action(ActionKind.LOOKUP, None, {"claim": self.claim_number})
        return self._answer_turn(text)

    def on_empty_utterance(self) -> Action | None:
        """Empty/unintelligible STT: a failed attempt wherever a slot is pending."""
        if self.state in _TERMINAL:
            return self._end()
        if self.state is CallState.CONFIRM:
            return self._unclear_confirm() or self._failed_attempt()
        if self.state is CallState.VERIFY:
            return self._otp_failed()
        if self.state in (CallState.GREET, CallState.COLLECT):
            return self._failed_attempt()
        if self.state is CallState.ANSWER:
            # Silence after "anything else?" means they're done.
            return self._close("goodbye")
        return None

    def on_lookup_result(
        self, record: ClaimRecord | None, error: str | None
    ) -> Action:
        """`error` in {None, "not_found", "tool_failure"}; anything else is a tool failure."""
        if self.state in _TERMINAL:
            return self._end()
        if error is None and record is not None:
            self.state = CallState.ANSWER
            # `followup`: the controller speaks PHRASES["anything_else"] after
            # the answer; the flow is then waiting in ANSWER for the reply.
            return Action(
                ActionKind.SAY, "answer", {"claim": record, "followup": "anything_else"}
            )
        if error == "not_authorized":
            return self._escalate(EscalationReason.NOT_AUTHORIZED, "escalate_not_authorized")
        if error == "not_found":
            return self._failed_attempt(key="not_found")
        return self._escalate(EscalationReason.TOOL_FAILURE, "escalate_tool_failure")

    def on_barge_in(self) -> Action | None:
        if self.state in _TERMINAL:
            return None
        self.barge_ins += 1
        if self.barge_ins >= self.cfg.max_barge_ins:
            return self._escalate(
                EscalationReason.REPEATED_BARGE_INS, "escalate_barge_ins"
            )
        return None

    # ------------------------------------------------------------ state logic

    def _otp_digits(self, text: str) -> str | None:
        """Extract a 6-digit OTP attempt from STT text.

        Under babble Moonshine often repeats the spoken code ("zero " x N or a
        long '0000…' run). Wrong codes still fail; a repeated correct code
        must still match.
        """
        candidate = normalize_claim_number(text)
        if candidate is None:
            return None
        digits = candidate.split("-", 1)[-1]
        if not digits:
            return None
        code = self.cfg.otp_code
        if len(digits) == len(code):
            return digits
        if len(digits) > len(code):
            if digits[: len(code)] == code or digits[-len(code) :] == code:
                return code
            return digits[: len(code)]
        return digits

    def _verify(self, text: str) -> Action:
        heard = self._otp_digits(text)
        if heard is not None and heard == self.cfg.otp_code and self.cfg.caller_id:
            self.verified_caller_id = self.cfg.caller_id
            self.state = CallState.COLLECT
            return Action(ActionKind.SAY, "greet")
        return self._otp_failed()

    def _otp_failed(self) -> Action:
        self._otp_attempts += 1
        if self._otp_attempts >= self.cfg.otp_max_attempts:
            return self._escalate(EscalationReason.AUTH_FAILED, "escalate_auth_failed")
        return Action(ActionKind.SAY, "reprompt_otp")

    def _authorize(self) -> Action:
        """Lookup only if this authenticated caller owns the claim.

        An unknown number (no owner row) may still be looked up, so the caller
        can hear not-found. A known claim with a different owner, or a caller
        who never passed the code, never becomes a LOOKUP action and never
        carries a claim record.
        """
        self.lookup_allowed = False
        claim = self.claim_number
        owner = OWNERS.get(claim) if claim else None
        if self.verified_caller_id is None or (
            owner is not None and owner != self.verified_caller_id
        ):
            return self._escalate(EscalationReason.NOT_AUTHORIZED, "escalate_not_authorized")
        self.lookup_allowed = True
        self.state = CallState.LOOKUP
        return Action(ActionKind.LOOKUP, None, {"claim": claim})

    def _collect(
        self, text: str, conf: float | None, extracted: str | None
    ) -> Action:
        candidate = self._pick_candidate(text, extracted)
        if candidate is None:
            # "Hi, I'm calling about my claim" has no digits: the caller is
            # making conversation, not failing to give a number. Re-ask once
            # for free; otherwise a polite preamble plus one mumble would
            # escalate a caller who never actually failed twice.
            if (not self._preamble_forgiven and extracted is None
                    and normalize_claim_number(text) is None):
                self._preamble_forgiven = True
                return Action(ActionKind.SAY, "reprompt_claim")
            return self._failed_attempt()
        return self._offer(candidate, conf)

    def _confirm(
        self, text: str, conf: float | None, extracted: str | None
    ) -> Action:
        if is_yes(text):
            return self._authorize()

        previous = self.claim_number
        fresh = self._pick_candidate(text, extracted)
        if fresh is not None and fresh == previous:
            fresh = None
        # Neither yes nor no, and no new number: STT most likely mangled a short
        # "yes" ("Act.", "Correcti"). Asking for the claim number again is the
        # wrong question and burns an attempt, so re-ask the yes/no once.
        if fresh is None and not is_no(text):
            reask = self._unclear_confirm()
            if reask is not None:
                return reask
        # "no", or still unclear. Both burn an attempt. If the caller also
        # restated a different valid number ("no, it's ... 4174") read that one
        # back straight away instead of making them say it a third time - still
        # bounded, because the attempt was already spent above.
        return self._failed_attempt(replacement=fresh, replacement_conf=conf)

    def _answer_turn(self, text: str) -> Action:
        """After the answer: close on 'that's all', otherwise one scope line, then close."""
        short_no = is_no(text) and len(text.split()) <= _SHORT_NO_WORDS
        if is_closing(text) or short_no:
            return self._close("goodbye")
        self._note("other")
        return self._close("scope_goodbye")

    # --------------------------------------------------------------- helpers

    def _pick_candidate(self, text: str, extracted: str | None) -> str | None:
        """First valid candidate; the transcript's own digits beat the LLM's.

        The LLM can invent a digit that fits the pattern, and a caller who
        hears a plausible read-back may say yes to it. Digits that are literally
        in the transcript are the safer default when the two disagree.
        """
        pattern = self.cfg.claim_pattern
        options = [normalize_claim_number(text)]
        if extracted:
            options += [extracted, normalize_claim_number(extracted)]
        for cand in options:
            if validate_claim_number(cand, pattern):
                return cand
        return None

    def _offer(self, candidate: str, conf: float | None) -> Action:
        self.claim_number = candidate
        self.state = CallState.CONFIRM
        self._note("claim_status")  # they gave a number, so that's what they want
        low = conf is not None and conf < self.cfg.stt_confidence_floor
        return Action(ActionKind.SAY, "confirm_retry" if low else "confirm")

    def _unclear_confirm(self) -> Action | None:
        """One free re-ask of the read-back per call; never treats unclear as yes."""
        if self._confirm_reasks >= _MAX_CONFIRM_REASKS:
            return None
        self._confirm_reasks += 1
        return Action(ActionKind.SAY, "confirm_retry")

    def _failed_attempt(
        self,
        key: str | None = None,
        replacement: str | None = None,
        replacement_conf: float | None = None,
    ) -> Action:
        self.slot_attempts += 1
        if key != "not_found":
            self.claim_number = None  # caller rejected it / it never validated
        if self.slot_attempts >= self.cfg.max_slot_attempts:
            return self._escalate(EscalationReason.SLOT_FAILED, "escalate_slot_failed")
        if replacement is not None:
            return self._offer(replacement, replacement_conf)
        self.state = CallState.COLLECT
        if key is None:
            key = "reprompt_claim" if self.slot_attempts == 1 else "reprompt_slow"
        return Action(ActionKind.SAY, key)

    def _escalate(self, reason: EscalationReason, phrase_key: str) -> Action:
        self.state = CallState.ESCALATE
        self.reason = reason
        return Action(ActionKind.ESCALATE, phrase_key, {}, reason)

    def _close(self, phrase_key: str) -> Action:
        self.state = CallState.CLOSE
        return Action(ActionKind.SAY, phrase_key)

    def _end(self) -> Action:
        return Action(ActionKind.END)

    def _note(self, what: str) -> None:
        if what not in self.asked:
            self.asked.append(what)
