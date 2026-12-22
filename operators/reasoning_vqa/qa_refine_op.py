"""Stage 7 — generate, validate, judge, and refine one QA per reasoning chain.

Each (figure, chain) runs a feedback loop:

    draft = generate(chain[, feedback])
    errs  = deterministic_validate(draft)
    if errs:  feedback = errs; retry
    verdict = judge(draft)
    if hard_pass(verdict): keep
    else: feedback = verdict.feedback; retry

A draft is kept only after the deterministic checks and a cross-model judge
with a factual floor and boundary gate. Failed drafts are regenerated with the
failure as feedback, up to ``max_attempts`` rounds.

The operator owns two servings (generator and cross-model verifier). Both are
used only inside this stage.
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any, Dict, List, Optional

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC, LLMServingABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage

from prompts.reasoning_vqa import GenerateQAPrompt, JudgeQAPrompt, build_figure_meta_text

from ._json_utils import extract_json
from ._serving_utils import call_with_retry
from ._qa_validate import validate_qa


@OPERATOR_REGISTRY.register()
class QARefineOp(OperatorABC):
    """Generate → deterministic-validate → cross-model judge → refine, per chain."""

    def __init__(
        self,
        llm_serving: LLMServingABC,
        verifier_serving: LLMServingABC,
        gen_prompt_template: Optional[GenerateQAPrompt] = None,
        judge_prompt_template: Optional[JudgeQAPrompt] = None,
        images_base_dir: Optional[str] = None,
        max_qa_per_figure: int = 4,
        max_attempts: int = 3,
        min_score: float = 0.7,
        factual_floor: float = 0.8,
        min_kept_qa: int = 1,
        request_timeout: int = 1500,
        use_strict_schema: bool = False,
    ) -> None:
        self.logger = get_logger()
        self.llm_serving = llm_serving                 # generator VLM
        self.verifier_serving = verifier_serving       # cross-model judge VLM
        self.gen_prompt = gen_prompt_template or GenerateQAPrompt()
        self.judge_prompt = judge_prompt_template or JudgeQAPrompt()
        self.images_base_dir = images_base_dir
        self.max_qa_per_figure = int(max_qa_per_figure)
        self.max_attempts = max(1, int(max_attempts))
        self.min_score = float(min_score)
        self.factual_floor = float(factual_floor)
        self.min_kept_qa = int(min_kept_qa)
        self.request_timeout = int(request_timeout)
        self.use_strict_schema = bool(use_strict_schema)

    @staticmethod
    def get_desc(lang: str = "en") -> str:
        return ("Stage7 VQA generate+refine: per chain generate->validate->cross-model judge->"
                "retry-with-feedback; kept only past factual floor + boundary gate.")

    def _resolve_image(self, row: Dict[str, Any]) -> Optional[str]:
        p = row.get("image_path") or row.get("group_image_path")
        if not p:
            return None
        if not os.path.isabs(p) and self.images_base_dir:
            p = os.path.join(self.images_base_dir, p)
        return p if os.path.isfile(p) else None

    @staticmethod
    def _coerce_chains(v: Any) -> List[Dict[str, Any]]:
        if isinstance(v, list):
            return [c for c in v if isinstance(c, dict)]
        parsed = extract_json(v, default=[]) if isinstance(v, str) else []
        return [c for c in parsed if isinstance(c, dict)] if isinstance(parsed, list) else []

    @staticmethod
    def _clean_qa(parsed: Any, chain: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not isinstance(parsed, dict):
            return None
        q = str(parsed.get("question", "")).strip()
        a = str(parsed.get("answer", "")).strip()
        if not q or not a:
            return None
        steps = chain.get("steps")
        return {
            "question": q,
            "answer": a,
            "qa_type": str(parsed.get("qa_type", "")).strip() or "component_identification",
            "modality_dependency": str(parsed.get("modality_dependency", "image_only")).strip(),
            "chain_id": chain.get("chain_id"),
            "latent_target": chain.get("latent_target"),
            "reasoning_steps": steps if isinstance(steps, list) else [],
            "reasoning_chain": chain,
        }

    def _hard_pass(self, verdict: Dict[str, Any]) -> bool:
        if not bool(verdict.get("accepted")):
            return False
        if not bool(verdict.get("boundary_pass", True)):
            return False
        try:
            score = float(verdict.get("score", 0.0))
        except (TypeError, ValueError):
            return False
        try:
            factual = float(verdict.get("factual_correctness", verdict.get("score", 0.0)))
        except (TypeError, ValueError):
            factual = 0.0
        return score >= self.min_score and factual >= self.factual_floor

    def run(
        self,
        storage: DataFlowStorage,
        input_keep_key: str = "chain_keep",
        input_chains_key: str = "reasoning_chains",
        output_qa_key: str = "verified_qa",
        output_drop_key: str = "verified_drop_figure",
        output_reason_key: str = "verify_reason",
    ) -> str:
        self.logger.info("Running QARefineOp (Stage 7) ...")
        df: pd.DataFrame = storage.read("dataframe")
        if df.empty or (len(df) == 1 and df.iloc[0].get("_empty")):
            self.logger.warning("Empty input; skipping Stage 7.")
            return storage.write(df)

        gate_col = input_keep_key if input_keep_key in df.columns else None

        verified: List[List[Dict[str, Any]]] = [[] for _ in range(len(df))]
        drops: List[bool] = [True] * len(df)
        reasons: List[str] = ["skipped-by-gate"] * len(df)

        gen_system = self.gen_prompt.build_system_prompt()
        gen_schema = self.gen_prompt.build_json_schema()
        judge_system = self.judge_prompt.build_system_prompt()
        judge_schema = self.judge_prompt.build_json_schema()

        # Build one task per (figure, chain). Each task carries its own feedback/state.
        tasks: List[Dict[str, Any]] = []
        for pos, row_s in df.iterrows():
            row = row_s.to_dict()
            if gate_col is not None and not bool(row.get(gate_col)):
                continue
            img = self._resolve_image(row)
            if not img:
                reasons[pos] = "image-missing"
                continue
            chains = self._coerce_chains(row.get(input_chains_key))[: self.max_qa_per_figure]
            if not chains:
                reasons[pos] = "no-chain"
                continue
            gen_meta = build_figure_meta_text(row, include_section=True)
            judge_meta = build_figure_meta_text(row, include_section=False)
            for ch in chains:
                tasks.append({
                    "pos": pos, "img": img, "chain": ch,
                    "gen_meta": gen_meta, "judge_meta": judge_meta,
                    "feedback": None, "status": "active", "attempt": 0,
                })

        n_fig = len({t["pos"] for t in tasks})
        gen_model = getattr(self.llm_serving, "model_name", "?")
        judge_model = getattr(self.verifier_serving, "model_name", "?")
        self.logger.info(f"Stage 7 refining {len(tasks)} chains over {n_fig} figures "
                         f"(gen={gen_model}, judge={judge_model}, max_attempts={self.max_attempts}).")

        n_judge_calls = 0
        for attempt in range(1, self.max_attempts + 1):
            active = [t for t in tasks if t["status"] == "active"]
            if not active:
                break
            self.logger.info(f"Stage 7 attempt {attempt}/{self.max_attempts}: {len(active)} active chains.")

            # 1) Generate (batch).
            gen_prompts = [
                self.gen_prompt.build_user_prompt(t["gen_meta"], t["chain"], feedback=t["feedback"])
                for t in active
            ]
            gen_imgs = [t["img"] for t in active]
            gen_resp = call_with_retry(
                lambda: self.llm_serving.generate_from_input_one_image(
                    image_paths=gen_imgs, text_prompts=gen_prompts,
                    system_prompt=gen_system, timeout=self.request_timeout,
                    json_schema=gen_schema if self.use_strict_schema else None,
                ),
                n_inputs=len(gen_imgs), logger=self.logger, stage="Stage 7 gen",
            )

            # 2) Deterministic validation; collect drafts that earn a (paid) judge call.
            judge_pool: List[Dict[str, Any]] = []
            for t, resp in zip(active, gen_resp):
                t["attempt"] = attempt
                qa = self._clean_qa(extract_json(resp, default={}), t["chain"]) if resp else None
                if not qa:
                    t["feedback"] = "Previous output was empty or not valid JSON; produce a complete QA."
                    continue
                errs = validate_qa(qa, t["chain"])
                if errs:
                    t["feedback"] = "Deterministic checks failed:\n- " + "\n- ".join(errs)
                    continue
                t["_draft"] = qa
                judge_pool.append(t)

            if not judge_pool:
                continue

            # 3) Cross-model judge (batch).
            judge_prompts = [self.judge_prompt.build_user_prompt(t["judge_meta"], t["_draft"]) for t in judge_pool]
            judge_imgs = [t["img"] for t in judge_pool]
            n_judge_calls += len(judge_imgs)
            judge_resp = call_with_retry(
                lambda: self.verifier_serving.generate_from_input_one_image(
                    image_paths=judge_imgs, text_prompts=judge_prompts,
                    system_prompt=judge_system, timeout=self.request_timeout,
                    json_schema=judge_schema if self.use_strict_schema else None,
                ),
                n_inputs=len(judge_imgs), logger=self.logger, stage="Stage 7 judge",
            )

            # 4) Decide: keep hard-passes; carry critique forward for the rest.
            for t, resp in zip(judge_pool, judge_resp):
                verdict = extract_json(resp, default={}) if resp else {}
                if self._hard_pass(verdict):
                    qa = dict(t["_draft"])
                    qa["verification"] = {
                        "accepted": True,
                        "score": float(verdict.get("score", 0.0) or 0.0),
                        "factual_correctness": float(
                            verdict.get("factual_correctness", verdict.get("score", 0.0)) or 0.0),
                        "boundary_pass": bool(verdict.get("boundary_pass", True)),
                        "reason": str(verdict.get("reason", "")),
                        "attempts": attempt,
                    }
                    verified[t["pos"]].append(qa)
                    t["status"] = "done"
                else:
                    fb = str(verdict.get("feedback", "") or verdict.get("reason", "")).strip()
                    t["feedback"] = fb or "The QA was rejected as too shallow / not hard multi-hop; re-aim it at the chain's synthesis step."
                t.pop("_draft", None)

        # Dedup per figure + finalize keep/drop.
        n_kept = 0
        total_kept = 0
        touched = {t["pos"] for t in tasks}
        for pos in range(len(df)):
            if pos not in touched:
                continue
            seen: set = set()
            uniq: List[Dict[str, Any]] = []
            for qa in verified[pos]:
                sig = "".join(c for c in qa["question"].lower() if c.isalnum())[:80]
                if sig in seen:
                    continue
                seen.add(sig)
                uniq.append(qa)
            verified[pos] = uniq
            if len(uniq) >= self.min_kept_qa:
                drops[pos] = False
                reasons[pos] = "ok"
                n_kept += 1
                total_kept += len(uniq)
            else:
                reasons[pos] = "all-qa-rejected"

        df[output_qa_key] = verified
        df[output_drop_key] = drops
        df[output_reason_key] = reasons
        out_path = storage.write(df)
        self.logger.info(f"Stage 7 done: {n_kept}/{len(df)} figures kept, {total_kept} verified QA "
                         f"({n_judge_calls} judge calls). output={out_path}")
        return output_qa_key
