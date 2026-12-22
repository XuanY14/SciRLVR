"""Deterministic QA validators (no API cost).

These run BEFORE spending a (cross-model) judge call, and reject drafts that:
- are too short / lack a concrete visual anchor in the answer;
- fail to state a required textual premise (``must_include``) in the question — the
  mechanism that stops section text from becoming a hidden shortcut;
- leak internal pipeline artifacts (chain ids, step arrows, "latent_target", ...);
- sharpen an estimated visual value with text-reported precision.

A draft that fails any HARD check is regenerated with the failure as feedback, so the
generator self-corrects instead of the figure being silently dropped.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

# A concrete visual reference: a panel/plot element OR a measured value with a unit.
_VISUAL_ANCHOR = re.compile(
    r"(?:panel\s+[a-z0-9]|sub-?figure|inset|bar\s|axis|x-axis|y-axis|legend|label|"
    r"scale\s*bar|trace|curve|plot|histogram|heat\s*map|scatter|arrow|marker|"
    r"top-?(?:left|right)|bottom-?(?:left|right)|upper|lower|left\s+panel|right\s+panel|"
    r"colou?r|region|"
    r"[0-9][0-9.\s]*(?:%|x|×|Å|nm|µm|μm|mm|cm|m\b|kg|mg|ml|°c|°|k\b|hz|khz|mhz|ghz|"
    r"pa|kpa|mpa|gpa|n\b|kn|w\b|kw|mw|v\b|mv|kv|a\b|ma|µa|μa|db|rpm|s\b|ms|ns))",
    re.IGNORECASE,
)
# Internal scaffolding that must never surface in a QA.
_INTERNAL_ARTIFACT = re.compile(
    r"\b(latent_target|reasoning[\s_]+chain|chain_id|minimal_givens|must_include|"
    r"must_not_use|rrel_[a-z0-9_]+|step\s*\d+|\bc\d+\b)\b|s\d+\s*(?:->|=>)|"
    r"\b(read|compare|compute|boundary|bridge|synthesis)\s+step\b",
    re.IGNORECASE,
)
# Pseudo-precision: using reported/text values to sharpen a visual read.
_PSEUDO_PRECISION = re.compile(
    r"calibrat|as reported|reported (?:to be|value|as)|the text reports|"
    r"according to the (?:caption|text)|per the (?:caption|text)|"
    r"stated in the (?:caption|text)",
    re.IGNORECASE,
)
_META_LANGUAGE = re.compile(
    r"\b(looking at the figure|as we can see|based on the (?:evidence|chain|reasoning)|"
    r"the (?:chain|reasoning path) (?:says|shows)|in this question)\b",
    re.IGNORECASE,
)

_STOPWORDS = {
    "a", "an", "and", "as", "are", "be", "by", "for", "in", "is", "of", "on", "or",
    "the", "to", "that", "this", "these", "those", "with", "which", "given", "where",
}


def _tokens(text: str) -> set:
    return {t for t in re.findall(r"[a-z0-9]+", str(text or "").lower()) if t not in _STOPWORDS}


def _premise_covered(premise: str, question: str) -> bool:
    """A premise is 'stated' if its salient tokens are (mostly) present in the question."""
    req = _tokens(premise)
    if not req:
        return True
    have = _tokens(question)
    missing = req - have
    # Allow one slack token for paraphrase; require the rest to be present.
    return len(missing) <= max(0, len(req) // 5)


def validate_qa(
    qa: Dict[str, Any],
    chain: Dict[str, Any],
    *,
    min_question_chars: int = 25,
    min_answer_chars: int = 80,
) -> List[str]:
    """Return a list of HARD errors (empty => the draft passes deterministic checks)."""
    errors: List[str] = []
    question = str(qa.get("question", "") or "").strip()
    answer = str(qa.get("answer", "") or "").strip()

    if len(question) < min_question_chars:
        errors.append(f"question is too short (<{min_question_chars} chars)")
    if len(answer) < min_answer_chars:
        errors.append(f"answer is too short (<{min_answer_chars} chars)")

    if answer and not _VISUAL_ANCHOR.search(answer):
        errors.append("answer lacks an explicit visual anchor (a panel/plot element or a "
                      "measured value with a unit) — it could be written without the figure")

    qa_text = f"{question}\n{answer}"
    if _INTERNAL_ARTIFACT.search(qa_text):
        errors.append("question/answer leaks internal pipeline artifacts "
                      "(chain ids / step references / 'latent_target' etc.)")
    if _PSEUDO_PRECISION.search(answer):
        errors.append("answer sharpens a visual read with text-reported precision "
                      "(remove 'as reported / calibrated / according to the text')")
    if _META_LANGUAGE.search(answer):
        errors.append("answer uses meta-language ('looking at the figure', 'based on the "
                      "reasoning') — state observations directly")

    # must_include premises must be stated in the QUESTION (anti-shortcut for text facts).
    must_include = chain.get("must_include") if isinstance(chain, dict) else None
    for premise in (must_include or []):
        if isinstance(premise, str) and premise.strip() and not _premise_covered(premise, question):
            errors.append(f"question omits a required premise from must_include: '{premise}'")

    # must_not_use content must not appear verbatim unless the question itself supplies it.
    must_not_use = chain.get("must_not_use") if isinstance(chain, dict) else None
    for banned in (must_not_use or []):
        b = str(banned or "").strip().lower()
        if b and b in answer.lower() and b not in question.lower():
            errors.append(f"answer uses must_not_use content not given in the question: '{banned}'")

    return errors
