"""Stage 5 — collapse textual reasoning assets into ONE section reasoning chain.

Text-only counterpart of :class:`ImageChainOp`: the section reasoning assets are
reasoned (no image) into a single ordered chain plus a small glossary
(``key_terms``) the figure side may need. Later fused with the image chain.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC, LLMServingABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage

from prompts.reasoning_vqa import SectionChainPrompt

from ._json_utils import extract_json
from ._serving_utils import call_with_retry


@OPERATOR_REGISTRY.register()
class SectionChainOp(OperatorABC):
    """Build the section reasoning chain from text assets."""

    def __init__(
        self,
        llm_serving: LLMServingABC,
        prompt_template: Optional[SectionChainPrompt] = None,
        min_steps: int = 1,
        use_strict_schema: bool = False,
    ) -> None:
        self.logger = get_logger()
        self.llm_serving = llm_serving
        self.prompt_template = prompt_template or SectionChainPrompt()
        self.min_steps = int(min_steps)
        self.use_strict_schema = bool(use_strict_schema)

    @staticmethod
    def get_desc(lang: str = "en") -> str:
        return "Stage5 section reasoning chain: collapse text assets into one text-only chain (text LLM)."

    @staticmethod
    def _coerce(v: Any) -> Dict[str, Any]:
        if isinstance(v, dict):
            return v
        return extract_json(v, default={}) if isinstance(v, str) else {}

    def _generate(self, prompts: List[str], system_prompt: str, schema: Dict[str, Any]) -> List[Optional[str]]:
        schema_arg = schema if self.use_strict_schema else None
        try:
            return self.llm_serving.generate_from_input(
                user_inputs=prompts,
                system_prompt=system_prompt,
                json_schema=schema_arg,
            )
        except TypeError:
            return self.llm_serving.generate_from_input(prompts, system_prompt, schema_arg)

    def run(
        self,
        storage: DataFlowStorage,
        input_section_key: str = "section_assets",
        output_key: str = "section_chain",
        output_reason_key: str = "section_chain_reason",
    ) -> str:
        self.logger.info("Running SectionChainOp (Stage 5) ...")
        df: pd.DataFrame = storage.read("dataframe")
        if df.empty or (len(df) == 1 and df.iloc[0].get("_empty")):
            self.logger.warning("Empty input; skipping Stage 5.")
            return storage.write(df)

        results: List[Dict[str, Any]] = [{} for _ in range(len(df))]
        reasons: List[str] = ["skipped"] * len(df)

        system_prompt = self.prompt_template.build_system_prompt()
        schema = self.prompt_template.build_json_schema()

        prompts: List[str] = []
        idxs: List[int] = []
        for pos, row_s in df.iterrows():
            row = row_s.to_dict()
            sa = self._coerce(row.get(input_section_key))
            if not sa.get("assets"):
                reasons[pos] = "no-section-assets"
                continue
            prompts.append(self.prompt_template.build_user_prompt(sa, str(row.get("section_title", ""))))
            idxs.append(pos)

        self.logger.info(f"Stage 5 building section chains for {len(idxs)}/{len(df)} figures "
                         f"(model={getattr(self.llm_serving, 'model_name', '?')}).")

        responses: List[Optional[str]] = []
        if prompts:
            responses = call_with_retry(
                lambda: self._generate(prompts, system_prompt, schema),
                n_inputs=len(prompts), logger=self.logger, stage="Stage 5",
            )

        n_ok = 0
        for pos, resp in zip(idxs, responses):
            if resp is None:
                reasons[pos] = "llm-no-response"
                continue
            parsed = extract_json(resp, default={})
            if not isinstance(parsed, dict):
                reasons[pos] = "parse-failed"
                continue
            steps = parsed.get("steps") or []
            if not str(parsed.get("latent_target") or "").strip() or len(steps) < self.min_steps:
                reasons[pos] = "empty-chain"
                continue
            parsed.setdefault("key_terms", [])
            results[pos] = parsed
            reasons[pos] = "ok"
            n_ok += 1

        df[output_key] = results
        df[output_reason_key] = reasons
        out_path = storage.write(df)
        self.logger.info(f"Stage 5 done: {n_ok}/{len(df)} section chains. output={out_path}")
        return output_key
