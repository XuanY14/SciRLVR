"""Stage 4 — mine reasoning assets from the section text (text-only LLM).

Text counterpart of Stage 2. No image is sent, so the model uses only what the
surrounding section asserts.

The operator accepts either a text LLM serving (``APILLMServing_request`` with
``generate_from_input``) or a VLM serving (``APIVLMServing_openai`` with
``generate_from_input`` for plain text). Rows without section text are skipped
with an empty asset bank so the pipeline still completes.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC, LLMServingABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage

from prompts.reasoning_vqa import SectionAssetPrompt, build_section_text_block

from ._json_utils import extract_json
from ._serving_utils import call_with_retry


@OPERATOR_REGISTRY.register()
class SectionAssetOp(OperatorABC):
    """Extract textual reasoning assets from the surrounding section text."""

    def __init__(
        self,
        llm_serving: LLMServingABC,
        prompt_template: Optional[SectionAssetPrompt] = None,
        min_section_chars: int = 200,
        use_strict_schema: bool = False,
    ) -> None:
        self.logger = get_logger()
        self.llm_serving = llm_serving
        self.prompt_template = prompt_template or SectionAssetPrompt()
        self.min_section_chars = int(min_section_chars)
        self.use_strict_schema = bool(use_strict_schema)

    @staticmethod
    def get_desc(lang: str = "en") -> str:
        return "Stage4 section reasoning-asset mining from section body text (text-only LLM)."

    def _generate(self, prompts: List[str], system_prompt: str, schema: Dict[str, Any]) -> List[Optional[str]]:
        schema_arg = schema if self.use_strict_schema else None
        # Prefer the text serving signature; fall back gracefully.
        try:
            return self.llm_serving.generate_from_input(
                user_inputs=prompts,
                system_prompt=system_prompt,
                json_schema=schema_arg,
            )
        except TypeError:
            # APIVLMServing_openai.generate_from_input(user_inputs, system_prompt, json_schema)
            return self.llm_serving.generate_from_input(prompts, system_prompt, schema_arg)

    def run(
        self,
        storage: DataFlowStorage,
        input_section_text_key: str = "section_text",
        input_keep_key: str = "vqa_keep",
        output_key: str = "section_assets",
        output_reason_key: str = "section_assets_reason",
    ) -> str:
        self.logger.info("Running SectionAssetOp (Stage 4) ...")
        df: pd.DataFrame = storage.read("dataframe")
        if df.empty or (len(df) == 1 and df.iloc[0].get("_empty")):
            self.logger.warning("Empty input; skipping Stage 4.")
            return storage.write(df)

        gate_col = input_keep_key if input_keep_key in df.columns else None
        results: List[Dict[str, Any]] = [{} for _ in range(len(df))]
        reasons: List[str] = ["skipped"] * len(df)

        system_prompt = self.prompt_template.build_system_prompt()
        schema = self.prompt_template.build_json_schema()

        prompts: List[str] = []
        idxs: List[int] = []
        for pos, row_s in df.iterrows():
            row = row_s.to_dict()
            if gate_col is not None and not bool(row.get(gate_col)):
                reasons[pos] = "filtered-out"
                continue
            section_text = str(row.get(input_section_text_key) or "")
            if len(section_text) < self.min_section_chars:
                results[pos] = {"assets": []}
                reasons[pos] = f"section-too-short:{len(section_text)}"
                continue
            block = build_section_text_block(row)
            prompts.append(self.prompt_template.build_user_prompt(block))
            idxs.append(pos)

        self.logger.info(f"Stage 4 mining {len(idxs)}/{len(df)} sections "
                         f"(model={getattr(self.llm_serving, 'model_name', '?')}).")

        responses: List[Optional[str]] = []
        if prompts:
            responses = call_with_retry(
                lambda: self._generate(prompts, system_prompt, schema),
                n_inputs=len(prompts), logger=self.logger, stage="Stage 4",
            )

        n_ok = 0
        n_empty = 0
        for pos, resp in zip(idxs, responses):
            if resp is None:
                reasons[pos] = "llm-no-response"
                continue
            parsed = extract_json(resp, default={})
            assets = parsed.get("assets") if isinstance(parsed, dict) else None
            if not isinstance(assets, list):
                reasons[pos] = "parse-failed"
                continue
            results[pos] = parsed
            reasons[pos] = "ok"
            if assets:
                n_ok += 1
            else:
                n_empty += 1

        df[output_key] = results
        df[output_reason_key] = reasons
        out_path = storage.write(df)
        self.logger.info(
            f"Stage 4 done: {n_ok}/{len(df)} with section assets "
            f"({n_empty} empty lists). output={out_path}"
        )
        return output_key
