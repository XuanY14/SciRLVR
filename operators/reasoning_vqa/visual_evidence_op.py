"""Stage 2 — extract a visual evidence graph from each figure image (VLM)."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC, LLMServingABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage

from prompts.reasoning_vqa import VisualEvidencePrompt, build_figure_meta_text

from ._json_utils import extract_json
from ._serving_utils import call_with_retry


@OPERATOR_REGISTRY.register()
class VisualEvidenceOp(OperatorABC):
    """Mine vis units / relations / control-layer from the figure image."""

    def __init__(
        self,
        llm_serving: LLMServingABC,
        prompt_template: Optional[VisualEvidencePrompt] = None,
        images_base_dir: Optional[str] = None,
        min_vis: int = 2,
        request_timeout: int = 900,
        use_strict_schema: bool = False,
    ) -> None:
        self.logger = get_logger()
        self.llm_serving = llm_serving
        self.prompt_template = prompt_template or VisualEvidencePrompt()
        self.images_base_dir = images_base_dir
        self.min_vis = int(min_vis)
        self.request_timeout = int(request_timeout)
        self.use_strict_schema = bool(use_strict_schema)

    @staticmethod
    def get_desc(lang: str = "en") -> str:
        return "Stage2 visual evidence graph extraction from the figure image (VLM)."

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
        input_keep_key: str = "vqa_keep",
        output_key: str = "visual_evidence",
        output_reason_key: str = "visual_evidence_reason",
    ) -> str:
        self.logger.info("Running VisualEvidenceOp (Stage 2) ...")
        df: pd.DataFrame = storage.read("dataframe")
        if df.empty or (len(df) == 1 and df.iloc[0].get("_empty")):
            self.logger.warning("Empty input; skipping Stage 2.")
            return storage.write(df)

        gate_col = input_keep_key if input_keep_key in df.columns else None
        results: List[Dict[str, Any]] = [{} for _ in range(len(df))]
        reasons: List[str] = ["skipped"] * len(df)

        system_prompt = self.prompt_template.build_system_prompt()
        schema = self.prompt_template.build_json_schema()

        image_paths: List[str] = []
        prompts: List[str] = []
        idxs: List[int] = []
        for pos, row_s in df.iterrows():
            row = row_s.to_dict()
            if gate_col is not None and not bool(row.get(gate_col)):
                reasons[pos] = "filtered-out"
                continue
            img = self._resolve_image(row)
            if not img:
                reasons[pos] = "image-missing"
                continue
            meta = build_figure_meta_text(row, include_section=False)
            prompts.append(self.prompt_template.build_user_prompt(meta))
            image_paths.append(img)
            idxs.append(pos)

        self.logger.info(f"Stage 2 analyzing {len(idxs)}/{len(df)} figures "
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
                n_inputs=len(image_paths), logger=self.logger, stage="Stage 2",
            )

        n_ok = 0
        for pos, resp in zip(idxs, responses):
            if resp is None:
                reasons[pos] = "vlm-no-response"
                continue
            parsed = extract_json(resp, default={})
            if not isinstance(parsed, dict) or not parsed.get("vis"):
                reasons[pos] = "parse-failed-or-empty"
                continue
            if len(parsed.get("vis") or []) < self.min_vis:
                reasons[pos] = f"too-few-vis:{len(parsed.get('vis') or [])}"
                # keep it anyway; downstream can still try
            results[pos] = parsed
            reasons[pos] = "ok"
            n_ok += 1

        df[output_key] = results
        df[output_reason_key] = reasons
        out_path = storage.write(df)
        self.logger.info(f"Stage 2 done: {n_ok}/{len(df)} with evidence. output={out_path}")
        return output_key
