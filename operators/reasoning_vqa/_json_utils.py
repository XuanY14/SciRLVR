"""Tolerant JSON extraction for (V)LM responses.

Responses are sometimes wrapped in ``` fences, prefixed with prose, or trail a
stop token. We try, in order: an ``<answer>`` body when present, plain
``json.loads``, strip fences, then the substring between the first ``{``/``[``
and the last close. Always returns ``default`` instead of raising.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

_FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*|\s*```\s*$", re.MULTILINE)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)


def _parse_json_text(candidate: str) -> Optional[Any]:
    candidate = candidate.strip()
    if not candidate:
        return None
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    stripped = _FENCE_RE.sub("", candidate).strip()
    if stripped and stripped != candidate:
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            candidate = stripped

    first = -1
    for ch in "{[":
        idx = candidate.find(ch)
        if idx >= 0 and (first == -1 or idx < first):
            first = idx
    if first == -1:
        return None
    last = max(candidate.rfind("}"), candidate.rfind("]"))
    if last <= first:
        return None
    try:
        return json.loads(candidate[first:last + 1])
    except json.JSONDecodeError:
        return None


def extract_json(text: Any, default: Any = None) -> Any:
    if default is None:
        default = {}
    if isinstance(text, (dict, list)):
        return text
    if not isinstance(text, str) or not text.strip():
        return default

    candidate = text.strip()
    # A think block often contains its own JSON draft. Parsing from the first
    # brace to the last brace then spans both and fails. The answer body is
    # the object the model actually returned.
    answers = list(_ANSWER_RE.finditer(candidate))
    if answers:
        parsed = _parse_json_text(answers[-1].group(1))
        if parsed is not None:
            return parsed

    parsed = _parse_json_text(candidate)
    if parsed is not None:
        return parsed
    return default
