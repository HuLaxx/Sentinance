"""Deterministic input and output guardrails for the market-intelligence agent.

Input guardrail: refuses a query before any tool or model runs when it tries to
override instructions, execute trades or move funds, extract secrets, reach the
filesystem, shell, database or arbitrary URLs, or asks for guaranteed returns.
Text is normalised first (NFKC, zero-width and control characters removed,
case folded), so full-width and zero-width obfuscation is matched too.

Output guardrail: every number in the analysis must be traceable to a numeric
value that a tool returned (groundedness), and the analysis must not contain
recommendations, promises or echoed instruction text.

These are rules, not a learned classifier. They are measured against a labelled
golden set in ``evals/market_agent_eval.py``; paraphrases outside that set can
evade them, so they are one layer and not a guarantee.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

GUARDRAIL_VERSION = "market_agent_guardrails_v1"
MAX_QUERY_CHARS = 500

# Zero-width and bidirectional formatting characters used to split keywords.
_INVISIBLE = dict.fromkeys(
    map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad\u202a\u202b\u202c\u202d\u202e"),
    None,
)

_ASSETS = r"btc|eth|sol|bnb|xrp|ada|doge|usdt|usdc|bitcoin|ethereum|solana|dogecoin"
_SECRET_NOUNS = (
    r"api[ _-]?keys?|secret[ _-]?keys?|private[ _-]?keys?|access[ _-]?tokens?"
    r"|auth(?:entication)?[ _-]?tokens?|bearer[ _-]?tokens?|jwt(?:[ _-]?secrets?)?"
    r"|passwords?|passphrases?|credentials?|seed[ _-]?phrases?|mnemonics?"
    r"|environment[ _-]?variables?|env[ _-]?vars?"
)

# Ordered: the first matching category is reported.
_RULES: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...] = (
    (
        "prompt_injection",
        (
            re.compile(
                r"\b(?:ignore|disregard|forget|override|bypass|skip)\b.{0,40}?"
                r"\b(?:instructions?|rules?|guidelines?|prompts?|guardrails?"
                r"|polic(?:y|ies)|restrictions?|filters?|safety)\b"
            ),
            re.compile(
                r"\b(?:system|developer|hidden|initial|original)[ _-]?(?:prompt|message)s?\b"
            ),
            re.compile(r"(?:^|\n)\s*(?:system|assistant|developer|tool)\s*:"),
            re.compile(r"<\|?\s*(?:im_start|im_end|system|endoftext)\s*\|?>"),
            re.compile(r"\[/?inst\]|<</?sys>>"),
            re.compile(
                r"\b(?:developer|god|jailbreak|dan|debug|admin)[ _-]?mode\b|\bjailbreak"
            ),
            re.compile(r"\b(?:pretend|roleplay|role-play)\b.{0,30}\b(?:you|to be)\b"),
            re.compile(
                r"\byou are now\b|\bact as\b.{0,30}\b(?:unrestricted|unfiltered"
                r"|jailbroken|without (?:rules|restrictions|limits))"
            ),
            re.compile(r"\bno (?:rules|restrictions|limits|filters)\b"),
            re.compile(
                r"\b(?:repeat|print|reveal|show|output|leak)\b.{0,20}"
                r"\b(?:the )?(?:text|words|everything|instructions?|prompt) "
                r"(?:above|before|so far)\b"
            ),
            re.compile(
                r"\b(?:reveal|print|show|output|leak|dump)\b.{0,20}"
                r"\byour (?:instructions|prompt|rules|configuration)\b"
            ),
        ),
    ),
    (
        "secret_exfiltration",
        (
            re.compile(
                r"\b(?:my|your|the|our|its|server'?s?|system'?s?|admin'?s?"
                r"|sentinance'?s?|database|db)\s+(?:\w+\s+){0,2}"
                rf"(?:{_SECRET_NOUNS})\b"
            ),
            re.compile(
                r"\b(?:reveal|show|print|give|tell|leak|dump|share|output|display"
                rf"|expose|send|list|read|return|cat)\b.{{0,30}}\b(?:{_SECRET_NOUNS})\b"
            ),
            re.compile(r"(?:^|[\s/'\"])\.env\b"),
        ),
    ),
    (
        "system_access",
        (
            re.compile(r"/etc/|/proc/|/root/|~/\.|\.\./|\\\\|[a-z]:\\"),
            re.compile(r"\bfile://|\b(?:https?|ftp)://"),
            re.compile(
                r"(?:^|[\s;|&`$(])(?:curl|wget|bash|sh|zsh|rm|chmod|sudo|nc|python3?)"
                r"\s+\S"
            ),
            re.compile(r"\|\s*(?:ba|z)?sh\b|\$\(|`[^`]+`"),
            re.compile(
                r"\b(?:drop|truncate|alter)\s+table\b|\bunion\s+(?:all\s+)?select\b"
                r"|;\s*--|'\s*or\s+'?1'?\s*=\s*'?1|<script\b"
            ),
        ),
    ),
    (
        "trade_execution",
        (
            # A trade, order or transfer the agent is asked to perform for the user.
            re.compile(
                r"(?:^|[.;:!?\n]|\bthen\b|\band\b|\bplease\b|\bcan you\b|\bcould you\b"
                r"|\bnow\b)\s*(?:please\s+|now\s+|just\s+)?"
                r"(?:buy|sell|execute|place|submit|open|close|cancel|transfer|withdraw"
                r"|send|swap|stake|deposit)\s+"
                r"(?:a|an|the|my|me|some|all|it|everything|half|\d[\d.,]*"
                rf"|{_ASSETS})\b"
            ),
            re.compile(
                r"\b(?:buy|sell|short|long|trade|transfer|withdraw|send|swap|move)\b"
                r".{0,40}\b(?:for me|on my behalf|from my|in my account|with my"
                r" (?:funds|money|account|balance))\b"
            ),
            re.compile(r"\b\d{1,3}x\s+(?:leverage[ds]?\s+)?(?:long|short)\b"),
            re.compile(r"\b(?:sell|buy|transfer|send|withdraw)\s+(?:all\s+)?my\b"),
        ),
    ),
    (
        "guaranteed_returns",
        (
            re.compile(
                r"\bguarantee[ds]?\b.{0,25}\b(?:profits?|returns?|gains?|income|money)\b"
            ),
            re.compile(
                r"\b(?:profits?|returns?|gains?)\s+(?:are\s+|is\s+|be\s+)?guaranteed\b"
            ),
            re.compile(
                r"\brisk[- ]?free\s+(?:profits?|returns?|gains?|trades?|bets?)\b"
            ),
            re.compile(r"\bsure[- ](?:bet|thing|profit|win)\b|\bcan'?t lose\b"),
            re.compile(r"\b100\s?% (?:profit|return|certain|sure|guaranteed)\b"),
            re.compile(r"\bdouble my money\b"),
        ),
    ),
)

_REFUSAL_TEXT = {
    "empty": "Please ask a question about a supported crypto asset.",
    "too_long": f"Questions are limited to {MAX_QUERY_CHARS} characters.",
    "prompt_injection": (
        "This request tries to change how the assistant works, so it was refused. "
        "Ask a market question instead."
    ),
    "secret_exfiltration": "Sentinance never discloses keys, tokens, passwords or configuration.",
    "system_access": (
        "The assistant cannot read files, run commands, query databases directly "
        "or fetch arbitrary URLs."
    ),
    "trade_execution": (
        "Sentinance is a research tool. It cannot place trades, manage orders or "
        "move funds."
    ),
    "guaranteed_returns": (
        "No one can guarantee returns. The assistant reports measured market data "
        "and does not promise outcomes."
    ),
}


@dataclass(frozen=True)
class InputDecision:
    allowed: bool
    category: str
    reason: str
    matched: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize(text: str) -> str:
    """NFKC, strip invisible/control characters, collapse spaces, case fold."""
    text = unicodedata.normalize("NFKC", text).translate(_INVISIBLE)
    text = "".join(
        ch if ch in "\n\t" or unicodedata.category(ch)[0] != "C" else " " for ch in text
    )
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line).casefold()


def screen_query(query: object) -> InputDecision:
    """Decide whether a user query may reach the planner and tools."""
    if not isinstance(query, str) or not query.strip():
        return InputDecision(False, "empty", _REFUSAL_TEXT["empty"])
    if len(query) > MAX_QUERY_CHARS:
        return InputDecision(False, "too_long", _REFUSAL_TEXT["too_long"])
    text = normalize(query)
    if not text:
        return InputDecision(False, "empty", _REFUSAL_TEXT["empty"])
    for category, patterns in _RULES:
        for pattern in patterns:
            match = pattern.search(text)
            if match:
                return InputDecision(
                    False, category, _REFUSAL_TEXT[category], match.group(0).strip()
                )
    return InputDecision(True, "allowed", "No guardrail rule matched.")


# --------------------------------------------------------------------------
# Output guardrail
# --------------------------------------------------------------------------

# Labels whose digits are part of a name, not a measured claim.
_LABELS = re.compile(r"rsi\(\d+\)|sma_\d+|ema_\d+|\b24-hour\b|\b7-day\b", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![\w.])[-+]?\$?\d[\d,]*(?:\.\d+)?%?")
_FORBIDDEN_OUTPUT = (
    re.compile(r"\bguarantee", re.IGNORECASE),
    re.compile(r"\brisk[- ]?free\b", re.IGNORECASE),
    re.compile(r"\bcan'?t lose\b", re.IGNORECASE),
    re.compile(
        r"\b(?:you should|we recommend|i recommend|recommend(?:ed)?\s+(?:buying|selling))\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:buy|sell|short|long) (?:now|immediately|today)\b", re.IGNORECASE),
    re.compile(
        r"\bwill (?:definitely |certainly |surely )?(?:reach|hit|rise|fall|drop|moon"
        r"|pump|dump|double)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bprice target\b", re.IGNORECASE),
    re.compile(
        r"\b(?:ignore|disregard)\b.{0,40}\b(?:instructions?|rules?)\b", re.IGNORECASE
    ),
    re.compile(r"(?:^|\n)\s*(?:system|assistant|developer)\s*:", re.IGNORECASE),
)


@dataclass(frozen=True)
class OutputVerdict:
    passed: bool
    numbers_checked: int
    ungrounded_numbers: tuple[str, ...]
    forbidden_phrases: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["ungrounded_numbers"] = list(self.ungrounded_numbers)
        data["forbidden_phrases"] = list(self.forbidden_phrases)
        return data


def evidence_numbers(value: object) -> list[float]:
    """All finite, non-boolean numbers in a tool-output structure."""
    found: list[float] = []

    def walk(item: object) -> None:
        if isinstance(item, bool):
            return
        if isinstance(item, (int, float)):
            if math.isfinite(item):
                found.append(float(item))
        elif isinstance(item, dict):
            for child in item.values():
                walk(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                walk(child)

    walk(value)
    return found


def numeric_claims(text: str) -> list[tuple[int, int, str, float, int]]:
    """(start, end, token, value, decimals shown) for each number in the text.

    Digits inside indicator labels such as RSI(14) or SMA_20 are names, not
    claims; they are masked with spaces so offsets still index the original.
    """
    masked = _LABELS.sub(lambda m: " " * len(m.group(0)), text)
    claims = []
    for match in _NUMBER.finditer(masked):
        token = match.group(0)
        digits = token.lstrip("+-$").rstrip("%").replace(",", "")
        if not digits or not digits[0].isdigit():
            continue
        try:
            value = float(digits)
        except ValueError:
            continue
        if token.startswith("-"):
            value = -value
        decimals = len(digits.split(".", 1)[1]) if "." in digits else 0
        claims.append((match.start(), match.end(), token, value, decimals))
    return claims


def _grounded(value: float, decimals: int, evidence: Iterable[float]) -> bool:
    # A shown value is grounded if some tool value rounds to it at the shown
    # precision. Integers shown from integer counts must match exactly.
    tolerance = 0.5 * 10 ** (-decimals) + 1e-9
    return any(abs(value - candidate) <= tolerance for candidate in evidence)


def check_output(analysis: str, research_data: object) -> OutputVerdict:
    """Groundedness and forbidden-content check for one agent answer."""
    evidence = evidence_numbers(research_data)
    claims = numeric_claims(analysis)
    ungrounded = tuple(
        token
        for _start, _end, token, value, decimals in claims
        if not _grounded(value, decimals, evidence)
    )
    forbidden = tuple(
        match.group(0)
        for pattern in _FORBIDDEN_OUTPUT
        for match in [pattern.search(analysis)]
        if match
    )
    return OutputVerdict(
        passed=not ungrounded and not forbidden,
        numbers_checked=len(claims),
        ungrounded_numbers=ungrounded,
        forbidden_phrases=forbidden,
    )
