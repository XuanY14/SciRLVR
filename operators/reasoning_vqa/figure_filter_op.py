"""Stage 1 — admission filter: drop figures unfit for visual-reasoning VQA (VLM).

A single VLM call judges whether a figure is suitable for VQA. Unsuitable
figures (low quality, decorative, caption-answerable, no visual hinge) are
flagged ``vqa_keep=False`` so later stages skip them.
"""

from __future__ import annotations

import os
from collections import Counter
from typing import Any, Dict, List, Optional

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC, LLMServingABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage

from prompts.reasoning_vqa import (
    FIGURE_TYPES_REJECTED,
    FigureFilterPrompt,
    build_figure_meta_text,
)

from ._json_utils import extract_json
from ._serving_utils import call_with_retry


@OPERATOR_REGISTRY.register()
class FigureFilterOp(OperatorABC):
    """Gate each figure for VQA suitability before the reasoning pipeline."""

    def __init__(
        self,
        llm_serving: LLMServingABC,
        prompt_template: Optional[FigureFilterPrompt] = None,
        images_base_dir: Optional[str] = None,
        min_score: float = 0.5,
        keep_on_error: bool = True,
        request_timeout: int = 900,
        use_strict_schema: bool = False,
        reject_types: Optional[List[str]] = None,
    ) -> None:
        self.logger = get_logger()
        self.llm_serving = llm_serving
        self.prompt_template = prompt_template or FigureFilterPrompt()
        self.images_base_dir = images_base_dir
        self.min_score = float(min_score)
        self.keep_on_error = bool(keep_on_error)
        self.request_timeout = int(request_timeout)
        self.use_strict_schema = bool(use_strict_schema)
        # Figure types dropped regardless of the model's `suitable` flag — inherently
        # tabular / decorative / pure text-or-math (table / photo / equation_or_text).
        # Flowchart / timeline / concept_diagram are NOT here: they are kept when
        # graphical and dropped only when the model flags them `text_only`.
        types = FIGURE_TYPES_REJECTED if reject_types is None else reject_types
        self.reject_types = {str(t).strip().lower() for t in types}

    @staticmethod
    def get_desc(lang: str = "en") -> str:
        return "Stage1 figure admission filter: gate low-quality / unsuitable figures before reasoning (VLM)."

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
        output_keep_key: str = "vqa_keep",
        output_score_key: str = "filter_score",
        output_type_key: str = "figure_type",
        output_reason_key: str = "filter_reason",
    ) -> str:
        self.logger.info("Running FigureFilterOp (Stage 1) ...")
        df: pd.DataFrame = storage.read("dataframe")
        if df.empty or (len(df) == 1 and df.iloc[0].get("_empty")):
            self.logger.warning("Empty input; skipping Stage 1.")
            return storage.write(df)

        keeps: List[bool] = [False] * len(df)
        scores: List[float] = [0.0] * len(df)
        ftypes: List[str] = [""] * len(df)
        reasons: List[str] = ["skipped"] * len(df)

        system_prompt = self.prompt_template.build_system_prompt()
        schema = self.prompt_template.build_json_schema()

        image_paths: List[str] = []
        prompts: List[str] = []
        idxs: List[int] = []
        for pos, row_s in df.iterrows():
            row = row_s.to_dict()
            img = self._resolve_image(row)
            if not img:
                reasons[pos] = "image-missing"
                continue
            meta = build_figure_meta_text(row, include_section=False)
            prompts.append(self.prompt_template.build_user_prompt(meta))
            image_paths.append(img)
            idxs.append(pos)

        self.logger.info(f"Stage 1 filtering {len(idxs)}/{len(df)} figures "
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
                n_inputs=len(image_paths), logger=self.logger, stage="Stage 1",
            )

        for pos, resp in zip(idxs, responses):
            if resp is None:
                # Conservative default on API failure (don't silently lose data).
                keeps[pos] = self.keep_on_error
                reasons[pos] = "filter-no-response-kept" if self.keep_on_error else "filter-no-response-dropped"
                continue
            v = extract_json(resp, default={})
            if not isinstance(v, dict):
                keeps[pos] = self.keep_on_error
                reasons[pos] = "parse-failed-kept" if self.keep_on_error else "parse-failed-dropped"
                continue
            try:
                score = float(v.get("score", 0.0))
            except (TypeError, ValueError):
                score = 0.0
            ftype = str(v.get("figure_type", ""))
            ftype_norm = ftype.strip().lower()
            scores[pos] = score
            ftypes[pos] = ftype
            # Hard type blocklist (tabular / decorative / pure text-or-math) takes
            # precedence over the model's suitability vote.
            if ftype_norm in self.reject_types:
                keeps[pos] = False
                reasons[pos] = f"type-blocked:{ftype_norm}"
                continue
            # Text-only diagrams (e.g. a pure-text flowchart) are dropped; graphical
            # flowcharts / timelines / complex concept diagrams pass to the normal vote.
            if bool(v.get("text_only")):
                keeps[pos] = False
                reasons[pos] = "text-only-diagram"
                continue
            suitable = bool(v.get("suitable")) and score >= self.min_score
            keeps[pos] = suitable
            reasons[pos] = str(v.get("reason", "")) or ("kept" if suitable else "dropped")

        df[output_keep_key] = keeps
        df[output_score_key] = scores
        df[output_type_key] = ftypes
        df[output_reason_key] = reasons
        out_path = storage.write(df)

        n_keep = sum(1 for k in keeps if k)
        type_counts = Counter(ftypes[i] for i in range(len(df)) if keeps[i] and ftypes[i])
        self.logger.info(f"Stage 1 done: kept {n_keep}/{len(df)} figures for VQA "
                         f"(dropped {len(df) - n_keep}). kept types={dict(type_counts)}. output={out_path}")
        return output_keep_key
