"""Retry wrappers around the LLM/VLM servings.

Transient API failures (connection resets, 5xx) should not waste a whole stage,
so each batch call is retried a few times with backoff. Returns a list aligned
with the inputs (``None`` for any item still missing after the final attempt).
"""

from __future__ import annotations

import time
from typing import Any, Callable, List, Optional


def _aligned(out: Any, n: int) -> List[Optional[str]]:
    out = list(out) if isinstance(out, (list, tuple)) else []
    if len(out) < n:
        out = out + [None] * (n - len(out))
    return out[:n]


def call_with_retry(
    fn: Callable[[], Any],
    n_inputs: int,
    logger=None,
    stage: str = "?",
    retries: int = 3,
    backoff: float = 5.0,
) -> List[Optional[str]]:
    """Run ``fn`` (a no-arg batch call), retrying on exception/empty output."""
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            out = _aligned(fn(), n_inputs)
        except Exception as e:  # noqa: BLE001
            last_err = e
            if logger:
                logger.warning(f"{stage} call attempt {attempt}/{retries} failed: {e}")
            out = [None] * n_inputs
        # Success if at least one non-empty response came back.
        if any(r for r in out):
            return out
        if attempt < retries:
            time.sleep(backoff * attempt)
    if logger and last_err:
        logger.error(f"{stage} call failed after {retries} attempts: {last_err}")
    return [None] * n_inputs
