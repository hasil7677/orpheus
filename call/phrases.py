"""Fixed phrase templates for the call agent.

Everything here is a short line meant to be heard, not read. Templates without
placeholders are pre-synthesized once at call start (the controller replays
them from RAM), so a filler or an apology never waits on Kokoro. Because the
controller renders with str.format, never put a literal brace in a template.
"""

from __future__ import annotations

PHRASES: dict[str, str] = {
    "greet_otp": "Thanks for calling claims. Please say the 6 digit code.",
    "reprompt_otp": "That code didn't match. Please say the 6 digit code again.",
    "greet": "Thanks for calling claims. I can check the status of a claim for you. What's your claim number?",
    "ask_claim": "What's your claim number?",
    "reprompt_claim": "Sorry, I didn't catch that. Could you say the claim number again?",
    "reprompt_slow": "Sorry. Could you read the digits slowly, one at a time?",
    "confirm": "I heard C L M, {digits_spoken}. Is that right?",
    "confirm_retry": "I'm not sure I heard that clearly. Was it C L M, {digits_spoken}?",
    "lookup_filler": "One moment while I pull that up.",
    "lookup_filler_retry": "Still working on it. Thanks for your patience.",
    "not_found": "I couldn't find that claim. Could you read the number again?",
    "anything_else": "Is there anything else I can help with?",
    "goodbye": "Thanks for calling. Goodbye.",
    "scope_goodbye": "I can only check claim status, so I'll let you go. Goodbye.",
    "escalate_caller_request": "Of course. I'll connect you with a person now.",
    "escalate_slot_failed": "I'm having trouble with that number. Let me get you to a person who can help.",
    "escalate_tool_failure": "I'm sorry, our claims system isn't responding. Let me get you to a person.",
    "escalate_barge_ins": "I'm sorry, I keep talking over you. Let me get you to a person.",
    "escalate_auth_failed": "I couldn't verify that code. Let me get you to a person.",
    "escalate_not_authorized": "I can't share that claim. Let me get you to a person.",
    # Used when the LLM is unavailable. Formatted with ClaimRecord fields via
    # str.format(**asdict(record)), so it may only use fields that are never
    # None - the optional amount is added by answer_fallback_text() instead.
    "answer_fallback": "Your claim is {status}. It was last updated {last_update}. {next_step}.",
}

_GROUP_SIZES = (3, 4)  # 7 digits read like a phone number: 482, 9173


def speak_digits(claim_number: str) -> str:
    """Digits as words, grouped so TTS pauses where a person would.

    "CLM-4829173" -> "four eight two, nine one seven three". The CLM prefix is
    left to the phrase template; only the digits vary per call.
    """
    names = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    words = [names[int(c)] for c in claim_number if c.isdigit()]
    if not words:
        return ""
    if len(words) == sum(_GROUP_SIZES):
        sizes: tuple[int, ...] = _GROUP_SIZES
    else:
        sizes = (3,) * (len(words) // 3) + ((len(words) % 3,) if len(words) % 3 else ())
    groups, pos = [], 0
    for size in sizes:
        groups.append(" ".join(words[pos:pos + size]))
        pos += size
    return ", ".join(groups)


def answer_fallback_text(record) -> str:
    """Templated status sentence, plus the approved amount when there is one."""
    text = PHRASES["answer_fallback"].format(
        status=record.status, last_update=record.last_update, next_step=record.next_step,
    )
    amount = getattr(record, "amount_approved", None)
    if amount is not None:
        dollars = f"{amount:,.0f}" if float(amount).is_integer() else f"{amount:,.2f}"
        text += f" The approved amount is {dollars} dollars."
    return text
