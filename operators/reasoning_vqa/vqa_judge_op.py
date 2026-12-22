"""Stage 8 — verify each QA individually with a cross-model VLM.

One LLM call per QA. The verifier sees the figure and one Q&A and returns
{accepted, score, reason}. Accepted QA are kept; a figure with at least one
accepted QA survives.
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

from prompts.reasoning_vqa import JudgeQAPrompt, build_figure_meta_text

from ._json_utils import extract_json
from ._serving_utils import call_with_retry


@OPERATOR_REGISTRY.register()
class VQAJudgeOp(OperatorABC):
    """Verify one QA per call; keep the accepted ones."""

    def __init__(
        self,
        llm_serving: LLMServingABC,
        prompt_template: Optional[JudgeQAPrompt] = None,
        images_base_dir: Optional[str] = None,
        min_score: float = 0.7,
        min_kept_qa: int = 1,
        request_timeout: int = 1200,
        use_strict_schema: bool = False,
    ) -> None:
        self.logger = get_logger()
        self.llm_serving = llm_serving
        self.prompt_template = prompt_template or JudgeQAPrompt()
        self.images_base_dir = images_base_dir
        self.min_score = float(min_score)
        self.min_kept_qa = int(min_kept_qa)
        self.request_timeout = int(request_timeout)
        self.use_strict_schema = bool(use_strict_schema)

    @staticmethod
    def get_desc(lang: str = "en") -> str:
        return "Stage8 cross-model verification: one LLM call per QA, keep accepted ones."

    def _resolve_image(self, row: Dict[str, Any]) -> Optional[str]:
        p = row.get("image_path") or row.get("group_image_path")
        if not p:
            return None
        if not os.path.isabs(p) and self.images_base_dir:
            p = os.path.join(self.images_base_dir, p)
        return p if os.path.isfile(p) else None

    def run(
        self,
        storage: DataFlowStorage,
        input_qa_key: str = "qa_items",
        input_drop_key: str = "qa_drop_figure",
        output_qa_key: str = "verified_qa",
        output_drop_key: str = "verified_drop_figure",
        output_reason_key: str = "verify_reason",
    ) -> str:
        self.logger.info("Running VQAJudgeOp (Stage 8) ...")
        df: pd.DataFrame = storage.read("dataframe")
        if df.empty or (len(df) == 1 and df.iloc[0].get("_empty")):
            self.logger.warning("Empty input; skipping Stage 8.")
            return storage.write(df)

        verified: List[List[Dict[str, Any]]] = [[] for _ in range(len(df))]
        drops: List[bool] = [True] * len(df)
        reasons: List[str] = ["skipped"] * len(df)

        system_prompt = self.prompt_template.build_system_prompt()
        schema = self.prompt_template.build_json_schema()

        # Fan out: one task per (figure, qa).
        image_paths: List[str] = []
        prompts: List[str] = []
        task_pos: List[int] = []
        task_qa: List[Dict[str, Any]] = []
        for pos, row_s in df.iterrows():
            row = row_s.to_dict()
            if bool(row.get(input_drop_key, True)):
                continue
            qa_items = row.get(input_qa_key) or []
            if not isinstance(qa_items, list) or not qa_items:
                reasons[pos] = "no-qa"
                continue
            img = self._resolve_image(row)
            if not img:
                reasons[pos] = "image-missing"
                continue
            meta = build_figure_meta_text(row, include_section=False)
            for qa in qa_items:
                if isinstance(qa, dict):
                    prompts.append(self.prompt_template.build_user_prompt(meta, qa))
                    image_paths.append(img)
                    task_pos.append(pos)
                    task_qa.append(qa)

        n_fig = len({p for p in task_pos})
        self.logger.info(f"Stage 8 verifying {len(prompts)} QA (1 per call) over {n_fig} figures "
                         f"(model={getattr(self.llm_serving, 'model_name', '?')}).")

        responses: List[Optional[str]] = []
        if image_paths:
            responses = call_with_retry(
                lambda: self.llm_serving.generate_from_input_one_image(
                    image_paths=image_paths,
                    text_prompts=prompts,
                    system_prompt=system_prompt,
                    timeout=self.request_timeout,
                    json_schema=schema if self.use_strict_schema else None,
                ),
                n_inputs=len(image_paths), logger=self.logger, stage="Stage 8",
            )

        per_row_total: Dict[int, int] = defaultdict(int)
        for pos, qa, resp in zip(task_pos, task_qa, responses):
            per_row_total[pos] += 1
            verdict = extract_json(resp, default={}) if resp is not None else {}
            try:
                score = float(verdict.get("score", 0.0))
            except (TypeError, ValueError):
                score = 0.0
            if bool(verdict.get("accepted")) and score >= self.min_score:
                kept = dict(qa)
                kept["verification"] = {
                    "accepted": True,
                    "score": score,
                    "reason": str(verdict.get("reason", "")),
                }
                verified[pos].append(kept)

        n_kept = 0
        total_kept_qa = 0
        for pos in range(len(df)):
            if per_row_total.get(pos, 0) == 0:
                continue
            kept_items = verified[pos]
            if len(kept_items) >= self.min_kept_qa:
                drops[pos] = False
                reasons[pos] = "ok"
                n_kept += 1
                total_kept_qa += len(kept_items)
            else:
                reasons[pos] = "all-qa-rejected"

        df[output_qa_key] = verified
        df[output_drop_key] = drops
        df[output_reason_key] = reasons
        out_path = storage.write(df)
        self.logger.info(f"Stage 8 done: {n_kept}/{len(df)} figures kept, {total_kept_qa} verified QA. "
                         f"output={out_path}")
        return output_qa_key
