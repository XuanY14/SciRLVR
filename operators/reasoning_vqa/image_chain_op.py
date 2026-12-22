"""Stage 3 — collapse visual evidence into one image reasoning chain (VLM).

The visual evidence graph is reasoned, using the figure only, into a single
ordered chain that reaches a visual conclusion. Later fused with the section
reasoning chain.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC, LLMServingABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage

from prompts.reasoning_vqa import ImageChainPrompt, build_figure_meta_text

from ._json_utils import extract_json
from ._serving_utils import call_with_retry


@OPERATOR_REGISTRY.register()
class ImageChainOp(OperatorABC):
    """Build the image reasoning chain from visual evidence."""

    def __init__(
        self,
        llm_serving: LLMServingABC,
        prompt_template: Optional[ImageChainPrompt] = None,
        images_base_dir: Optional[str] = None,
        min_steps: int = 1,
        request_timeout: int = 1200,
        use_strict_schema: bool = False,
    ) -> None:
        self.logger = get_logger()
        self.llm_serving = llm_serving
        self.prompt_template = prompt_template or ImageChainPrompt()
        self.images_base_dir = images_base_dir
        self.min_steps = int(min_steps)
        self.request_timeout = int(request_timeout)
        self.use_strict_schema = bool(use_strict_schema)

    @staticmethod
    def get_desc(lang: str = "en") -> str:
        return "Stage3 image reasoning chain: collapse visual evidence into one image-only chain (VLM)."

    def _resolve_image(self, row: Dict[str, Any]) -> Optional[str]:
        p = row.get("image_path") or row.get("group_image_path")
        if not p:
            return None
        if not os.path.isabs(p) and self.images_base_dir:
            p = os.path.join(self.images_base_dir, p)
        return p if os.path.isfile(p) else None

    @staticmethod
    def _coerce(v: Any) -> Dict[str, Any]:
        if isinstance(v, dict):
            return v
        return extract_json(v, default={}) if isinstance(v, str) else {}

    def run(
        self,
        storage: DataFlowStorage,
        input_visual_key: str = "visual_evidence",
        output_key: str = "image_chain",
        output_reason_key: str = "image_chain_reason",
    ) -> str:
        self.logger.info("Running ImageChainOp (Stage 3) ...")
        df: pd.DataFrame = storage.read("dataframe")
        if df.empty or (len(df) == 1 and df.iloc[0].get("_empty")):
            self.logger.warning("Empty input; skipping Stage 3.")
            return storage.write(df)

        results: List[Dict[str, Any]] = [{} for _ in range(len(df))]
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
            ev = self._coerce(row.get(input_visual_key))
            if not ev.get("vis"):
                reasons[pos] = "no-visual-evidence"
                continue
            meta = build_figure_meta_text(row, include_section=False)
            prompts.append(self.prompt_template.build_user_prompt(meta, ev))
            image_paths.append(img)
            idxs.append(pos)

        self.logger.info(f"Stage 3 building image chains for {len(idxs)}/{len(df)} figures "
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
                n_inputs=len(image_paths), logger=self.logger, stage="Stage 3",
            )

        n_ok = 0
        for pos, resp in zip(idxs, responses):
            if resp is None:
                reasons[pos] = "vlm-no-response"
                continue
            parsed = extract_json(resp, default={})
            if not isinstance(parsed, dict):
                reasons[pos] = "parse-failed"
                continue
            steps = parsed.get("steps") or []
            if not str(parsed.get("latent_target") or "").strip() or len(steps) < self.min_steps:
                reasons[pos] = "empty-chain"
                continue
            results[pos] = parsed
            reasons[pos] = "ok"
            n_ok += 1

        df[output_key] = results
        df[output_reason_key] = reasons
        out_path = storage.write(df)
        self.logger.info(f"Stage 3 done: {n_ok}/{len(df)} image chains. output={out_path}")
        return output_key
