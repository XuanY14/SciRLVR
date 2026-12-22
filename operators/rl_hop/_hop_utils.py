"""Deterministic helpers for RL programs (no API cost)."""

from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Tuple

from prompts.rl_hop import (
    CHOICE_KERNELS,
    HOP_KERNELS,
    MAX_ANSWER_ALIASES,
    MIN_CHOICE_OPTIONS,
    normalize_kernel,
)

_NUMBER_TOKEN = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z")

_NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
_PUNCT_RE = re.compile(r"[^a-z0-9]+")
_OPTION_ID_RE = re.compile(r"^[a-z][a-z0-9]*_a[1-9]\d*$", re.IGNORECASE)

_TRUE_TOKENS = {"true", "t", "yes", "y", "1"}
_FALSE_TOKENS = {"false", "f", "no", "n", "0"}
_OPEN_PROMPT_RE = re.compile(
    r"\b(explain|describe|discuss|interpret|analyze|analyse|elaborate|"
    r"in your own words|why do you think|list all possible)\b",
    re.IGNORECASE,
)


def split_kv(s: str) -> Tuple[Optional[str], str]:
    s = str(s or "").strip()
    if not re.match(r"^(?:Q|S[1-9]\d*)\s*=", s):
        return None, s
    qid, val = s.split("=", 1)
    return qid.strip() or None, val.strip()


def extract_numbers(value_str: str) -> List[float]:
    out: List[float] = []
    for m in _NUM_RE.findall(str(value_str or "")):
        try:
            out.append(float(m))
        except ValueError:
            continue
    return out


def _norm_text(s: str) -> str:
    return _PUNCT_RE.sub(" ", str(s or "").lower()).strip()


def _alias_key(s: str) -> str:
    return " ".join(str(s or "").split()).casefold()


def _strip_answer_value(value: Any, qid: str = "") -> str:
    s = str(value or "").strip()
    if s.startswith("<answer>") and s.endswith("</answer>") and s.count("<answer>") == 1:
        s = s[8:-9].strip()
    elif s.startswith("\\boxed{") and s.endswith("}"):
        s = s[7:-1].strip()
    key_qid, key_val = split_kv(s)
    if key_qid:
        if qid and key_qid != qid:
            return ""
        return key_val
    return s


def _parse_numeric_answer(value: str):
    s = str(value or "").strip()
    if s.startswith("[") and s.endswith("]"):
        parsed = json.loads(s)
        if not isinstance(parsed, list) or not parsed:
            raise ValueError("expected a nonempty numeric list")
        out = []
        for item in parsed:
            token = str(item).strip()
            if not _NUMBER_TOKEN.fullmatch(token):
                raise ValueError("numeric list items must be numbers")
            out.append(Decimal(token))
        return out
    if not _NUMBER_TOKEN.fullmatch(s):
        raise ValueError("numeric answer must contain only one number")
    return Decimal(s)


def numeric_fill_matches(question: Dict[str, Any], candidate: str) -> bool:
    qid = str(question.get("qid") or "").strip()
    gold = _strip_answer_value(question.get("answer_key", ""), qid)
    value = _strip_answer_value(candidate, qid)
    if not gold or not value or value.strip().upper() == "UNKNOWN":
        return False
    try:
        return _parse_numeric_answer(gold) == _parse_numeric_answer(value)
    except (ValueError, TypeError, InvalidOperation, json.JSONDecodeError):
        aliases = question.get("answer_aliases") or []
        return any(_alias_key(value) == _alias_key(str(alias)) for alias in aliases)


def normalize_bool(s: str) -> Optional[str]:
    t = _norm_text(s)
    if t in _TRUE_TOKENS:
        return "true"
    if t in _FALSE_TOKENS:
        return "false"
    return None


def parse_choice_ids(value_str: str) -> Optional[List[str]]:
    """Parse one option id or a bracketed list of option ids."""
    value = str(value_str or "").strip()
    if not value:
        return None
    starts_list = value.startswith("[")
    ends_list = value.endswith("]")
    if starts_list != ends_list:
        return None
    if starts_list:
        body = value[1:-1].strip()
        if not body:
            return None
        ids = [part.strip() for part in body.split(",") if part.strip()]
    else:
        if "," in value:
            return None
        ids = [value]
    if any(not option_id or not _OPTION_ID_RE.fullmatch(option_id) for option_id in ids):
        return None
    return ids


def coerce_answer_options(opts: Any, qid: str) -> Optional[Dict[str, str]]:
    if opts in (None, {}, []):
        return None
    if isinstance(opts, dict):
        raw = {str(k): str(v) for k, v in opts.items()}
        if raw and all(re.fullmatch(r"A[1-9]\d*", k, re.I) for k in raw):
            return {f"{qid}_{k.upper()}": v for k, v in raw.items()}
        return raw
    if isinstance(opts, list):
        out: Dict[str, str] = {}
        for i, item in enumerate(opts, start=1):
            if isinstance(item, dict) and ("id" in item or "text" in item):
                oid = str(item.get("id") or f"{qid}_A{i}")
                out[oid] = str(item.get("text") or item.get("instruction") or "")
            else:
                out[f"{qid}_A{i}"] = str(item)
        return out
    return None


def canonicalize_question(q: Dict[str, Any], expected_id: str) -> Dict[str, Any]:
    """Normalize aliases, option dicts, and answer_key / answer_format."""
    out = dict(q)
    out["qid"] = expected_id
    out["kernel"] = normalize_kernel(out.get("kernel"))
    kernel = out["kernel"]
    opts = coerce_answer_options(out.get("answer_options"), expected_id)
    key = out.get("answer_key")
    if isinstance(key, list):
        ids = [str(x).strip() for x in key if str(x).strip()]
        out["answer_key"] = f"{expected_id}={ids[0]}" if len(ids) == 1 else (
            f"{expected_id}=[{','.join(ids)}]"
        )
    key_s = str(out.get("answer_key") or "").strip()
    key_qid, key_val = split_kv(key_s)
    if key_qid is None and key_val:
        out["answer_key"] = f"{expected_id}={key_val}"
        key_qid, key_val = expected_id, key_val
    if kernel in CHOICE_KERNELS and isinstance(opts, dict):
        expected_ids = [f"{expected_id}_A{i}" for i in range(1, len(opts) + 1)]
        correct = parse_choice_ids(key_val) or []
        ordered = [oid for oid in expected_ids if oid in {c for c in correct}]
        # also match case-insensitively
        if not ordered:
            lower_map = {str(k).upper(): k for k in opts}
            ordered = []
            for c in correct:
                hit = lower_map.get(c.upper())
                if hit and hit in expected_ids:
                    ordered.append(hit)
            ordered = [oid for oid in expected_ids if oid in set(ordered)]
        if len(ordered) == 1:
            out["answer_key"] = f"{expected_id}={ordered[0]}"
            out["answer_format"] = f"{expected_id}=<option_id>"
        elif len(ordered) > 1:
            out["answer_key"] = f"{expected_id}=[{','.join(ordered)}]"
            out["answer_format"] = f"{expected_id}=[<option_id>,...]"
        out["answer_options"] = opts
        # Legacy kernel "choice" -> split by #correct (do not guess when kernel is already split).
        if kernel == "choice":
            out["kernel"] = "multi_choice" if len(ordered) >= 2 else "single_choice"
            kernel = out["kernel"]
    elif kernel == "true_false":
        out["answer_options"] = None
        out["answer_format"] = f"{expected_id}=<true|false>"
        nb = normalize_bool(key_val)
        if nb:
            out["answer_key"] = f"{expected_id}={nb}"
    elif kernel == "numeric_fill":
        out["answer_options"] = None
        nums = extract_numbers(key_val)
        if out.get("answer_spec") and out.get("answer_format"):
            pass  # v2 format includes declared slots/units; do not erase it.
        elif len(nums) <= 1:
            out["answer_format"] = f"{expected_id}=<number>"
        else:
            inner = ",".join(["<number>"] * len(nums))
            out["answer_format"] = f"{expected_id}=[{inner}]"
        out["answer_aliases"] = _coerce_aliases(out.get("answer_aliases"))
    if isinstance(out.get("answer_spec"), dict):
        kind = out["answer_spec"].get("type")
        out["value_type"] = "ordered_tokens" if kind in ("tuple", "set") else (
            "number" if kind in ("integer_count", "printed_number", "estimated_number", "computed_number") else "label")
    vt = str(out.get("value_type") or "").strip().lower()
    if vt in ("number", "short_string", "label", "ordered_tokens"):
        out["value_type"] = vt
    elif "value_type" in out:
        out.pop("value_type", None)
    return out


def _coerce_aliases(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return []
    out: List[str] = []
    seen = set()
    for item in raw:
        s = str(item or "").strip()
        if not s:
            continue
        key = _alias_key(s)
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def answer_matches(question: Dict[str, Any], candidate: str, *, rtol: float = 0.05) -> bool:
    kernel = normalize_kernel(question.get("kernel"))
    if kernel == "numeric_fill":
        return numeric_fill_matches(question, candidate)
    expected_qid = str(question.get("qid", "")).strip()
    key_qid, key_val = split_kv(question.get("answer_key", ""))
    cand_qid, cand_val = split_kv(candidate)
    if expected_qid and key_qid and key_qid != expected_qid:
        return False
    if expected_qid and cand_qid and cand_qid != expected_qid:
        return False
    if not cand_val or cand_val.strip().upper() == "UNKNOWN":
        return False
    if kernel in CHOICE_KERNELS:
        key_ids = parse_choice_ids(key_val)
        cand_ids = parse_choice_ids(cand_val)
        if not key_ids or not cand_ids:
            return False
        key_norm = [oid.upper() for oid in key_ids]
        cand_norm = [oid.upper() for oid in cand_ids]
        if len(set(key_norm)) != len(key_norm) or len(set(cand_norm)) != len(cand_norm):
            return False
        valid_ids = {str(oid).upper() for oid in (question.get("answer_options") or {})}
        if valid_ids and (not set(key_norm).issubset(valid_ids) or not set(cand_norm).issubset(valid_ids)):
            return False
        return set(key_norm) == set(cand_norm)
    if kernel == "true_false":
        kb, cb = normalize_bool(key_val), normalize_bool(cand_val)
        return kb is not None and kb == cb
    return _norm_text(key_val) == _norm_text(cand_val)


def check_choice_options(q: Dict[str, Any], expected_id: str, **_kwargs: Any) -> List[str]:
    """Structural option checks only (no anti-shortcut / must-look-at-figure)."""
    opts = q.get("answer_options")
    if not isinstance(opts, dict) or len(opts) < 2:
        return []
    errs: List[str] = []
    norms = [_norm_text(str(t)) for t in opts.values()]
    if any(not n for n in norms):
        errs.append(f"{expected_id}: answer_options contains an empty option")
    if len(set(norms)) < len(norms):
        errs.append(f"{expected_id}: options contain duplicates; all options must be distinct.")
    return errs


def validate_question(q: Dict[str, Any], expected_id: str, *, is_main: bool) -> List[str]:
    errs: List[str] = []
    if not isinstance(q, dict):
        return [f"{expected_id}: not an object"]
    q = canonicalize_question(q, expected_id)
    qid = str(q.get("qid", "")).strip()
    if qid != expected_id:
        errs.append(f"qid '{qid}' should be '{expected_id}'")
    kernel = q.get("kernel")
    if kernel not in HOP_KERNELS:
        errs.append(f"{expected_id}: kernel '{kernel}' not in {HOP_KERNELS}")
    if not str(q.get("instruction", "")).strip():
        errs.append(f"{expected_id}: empty instruction")
    if not str(q.get("answer_format", "")).strip():
        errs.append(f"{expected_id}: empty answer_format")

    if not is_main:
        expected_index = int(expected_id[1:]) if expected_id[1:].isdigit() else None
        si = q.get("step_index")
        if expected_index is not None and si not in (expected_index, str(expected_index), None):
            try:
                if int(si) != expected_index:
                    errs.append(f"{expected_id}: step_index '{si}' should be {expected_index}")
            except (TypeError, ValueError):
                errs.append(f"{expected_id}: step_index '{si}' should be {expected_index}")

    key = str(q.get("answer_key", "")).strip()
    key_qid, key_val = split_kv(key)
    if not key or not key_val:
        errs.append(f"{expected_id}: empty/unparseable answer_key")
    elif key_qid and key_qid != qid:
        errs.append(f"{expected_id}: answer_key prefix '{key_qid}' != qid '{qid}'")

    opts = q.get("answer_options")
    if kernel in CHOICE_KERNELS:
        n_opts = len(opts) if isinstance(opts, dict) else 0
        if not isinstance(opts, dict) or n_opts < MIN_CHOICE_OPTIONS:
            errs.append(
                f"{expected_id}: choice needs at least {MIN_CHOICE_OPTIONS} "
                f"answer_options, got {n_opts}"
            )
        else:
            expected_option_ids = [f"{expected_id}_A{i}" for i in range(1, len(opts) + 1)]
            if set(opts) != set(expected_option_ids):
                errs.append(
                    f"{expected_id}: option ids must be contiguous "
                    f"{expected_option_ids[0]}..{expected_option_ids[-1]}"
                )
            errs.extend(check_choice_options(q, expected_id))
            correct_ids = parse_choice_ids(key_val) if key_val else None
            if not correct_ids:
                if kernel == "multi_choice":
                    errs.append(
                        f"{expected_id}: multi_choice answer_key must be a bracketed list "
                        "of two or more option ids"
                    )
                else:
                    errs.append(
                        f"{expected_id}: single_choice answer_key must be exactly one option id"
                    )
            else:
                n_correct = len(set(correct_ids))
                if n_correct != len(correct_ids):
                    errs.append(f"{expected_id}: answer_key repeats a correct option id")
                unknown = [oid for oid in correct_ids if oid not in opts]
                if unknown:
                    errs.append(f"{expected_id}: answer_key contains unknown option ids {unknown}")
                if n_correct == len(opts):
                    errs.append(f"{expected_id}: cannot mark ALL options correct")
                if kernel == "single_choice":
                    if n_correct != 1:
                        errs.append(
                            f"{expected_id}: single_choice must have EXACTLY ONE correct option, "
                            f"got {n_correct}"
                        )
                    elif str(key_val).strip().startswith("["):
                        errs.append(
                            f"{expected_id}: single_choice answer_key must be a scalar option id, "
                            "not a list"
                        )
                elif kernel == "multi_choice":
                    if n_correct < 2:
                        errs.append(
                            f"{expected_id}: multi_choice must have TWO OR MORE correct options, "
                            f"got {n_correct}"
                        )
                    if not str(key_val).strip().startswith("["):
                        errs.append(
                            f"{expected_id}: multi_choice answer_key must be a bracketed list"
                        )
                ordered = [oid for oid in expected_option_ids if oid in set(correct_ids)]
                if n_correct > 1 and correct_ids != ordered:
                    errs.append(
                        f"{expected_id}: multi-answer ids must follow answer_options order"
                    )
    elif kernel == "true_false":
        if opts not in (None, {}, []):
            errs.append(f"{expected_id}: true_false must have answer_options=null")
        if key_val and normalize_bool(key_val) is None:
            errs.append(f"{expected_id}: true_false answer_key must be true/false")
    elif kernel == "numeric_fill":
        if opts not in (None, {}, []):
            errs.append(f"{expected_id}: numeric_fill must have answer_options=null")
        if key_val and not extract_numbers(key_val):
            errs.append(f"{expected_id}: numeric_fill answer_key has no number")
        aliases = _coerce_aliases(q.get("answer_aliases"))
        if len(aliases) > MAX_ANSWER_ALIASES:
            errs.append(
                f"{expected_id}: numeric_fill has more than {MAX_ANSWER_ALIASES} aliases"
            )
        if _OPEN_PROMPT_RE.search(str(q.get("instruction") or "")):
            errs.append(f"{expected_id}: instruction looks open-ended (not closed fill)")
    return errs


def parse_one_question_payload(raw: Any, expected_id: str, *, is_main: bool) -> Tuple[Optional[Dict[str, Any]], Optional[str], List[str]]:
    """Extract {preamble, question} from a compiler JSON payload."""
    if not isinstance(raw, dict) or not raw:
        return None, None, ["empty/invalid JSON"]
    q = raw.get("question")
    if not isinstance(q, dict) and isinstance(raw.get("qid"), str):
        q = {k: v for k, v in raw.items() if k != "preamble"}
    if not isinstance(q, dict):
        return None, None, ["missing question object"]
    q = canonicalize_question(q, expected_id)
    if not is_main:
        q["step_index"] = int(expected_id[1:]) if expected_id.startswith("S") else q.get("step_index")
    else:
        q["step_index"] = None
    preamble = raw.get("preamble")
    if preamble is not None:
        preamble = str(preamble).strip() or None
    errs = validate_question(q, expected_id, is_main=is_main)
    if errs:
        return None, preamble, errs
    return q, preamble, []


def validate_program(program: Dict[str, Any], *, min_steps: int = 2) -> List[str]:
    errs: List[str] = []
    if not isinstance(program, dict):
        return ["program is not an object"]
    if not str(program.get("preamble", "")).strip():
        errs.append("empty preamble")
    main = program.get("main_question")
    if not isinstance(main, dict):
        errs.append("missing main_question")
    else:
        errs.extend(validate_question(main, "Q", is_main=True))
    steps = program.get("step_questions")
    if not isinstance(steps, list) or len(steps) < min_steps:
        return errs + [f"need >= {min_steps} step_questions (one per reasoning step)"]
    for i, q in enumerate(steps, start=1):
        errs.extend(validate_question(q, f"S{i}", is_main=False))
    return errs


def finalize_program(program: Dict[str, Any], chain: Dict[str, Any], program_id: str) -> Dict[str, Any]:
    preamble = str(program.get("preamble", "")).strip()
    main = canonicalize_question(dict(program.get("main_question") or {}), "Q")
    main["qid"] = "Q"
    main["step_index"] = None
    steps_out: List[Dict[str, Any]] = []
    for i, q in enumerate(program.get("step_questions") or [], start=1):
        if not isinstance(q, dict):
            continue
        qo = canonicalize_question(dict(q), f"S{i}")
        qo["qid"] = f"S{i}"
        qo["step_index"] = i
        steps_out.append(qo)
    return {
        "program_id": program_id,
        "chain_id": chain.get("chain_id"),
        "preamble": preamble,
        "main_question": main,
        "step_questions": steps_out,
        "n_steps": len(steps_out),
        "latent_target": chain.get("latent_target"),
        "source_steps": chain.get("steps") or [],
        "minimal_givens": [g for g in (chain.get("minimal_givens") or []) if str(g).strip()],
    }


def iter_questions(program: Dict[str, Any]):
    main = program.get("main_question")
    if isinstance(main, dict):
        yield "main", main
    for q in program.get("step_questions") or []:
        if isinstance(q, dict):
            yield "step", q
