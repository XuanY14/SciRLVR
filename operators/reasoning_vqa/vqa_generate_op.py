"""Stage 7 — generate exactly one QA per reasoning chain (VLM).

Each LLM call produces a single QA. A figure with N reasoning chains from
Stage 6 therefore makes N separate generation calls.
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC, LLMServingABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage

from prompts.reasoning_vqa import GenerateQAPrompt, build_figure_meta_text

from ._json_utils import extract_json
from ._serving_utils import call_with_retry


@OPERATOR_REGISTRY.register()
class VQAGenerateOp(OperatorABC):
    """One reasoning chain -> one QA (one LLM call each)."""

    def __init__(
        self,
        llm_serving: LLMServingABC,
        prompt_template: Optional[GenerateQAPrompt] = None,
        images_base_dir: Optional[str] = None,
        max_qa_per_figure: int = 4,
        request_timeout: int = 1500,
        use_strict_schema: bool = False,
    ) -> None:
        self.logger = get_logger()
        self.llm_serving = llm_serving
        self.prompt_template = prompt_template or GenerateQAPrompt()
        self.images_base_dir = images_base_dir
        self.max_qa_per_figure = int(max_qa_per_figure)
        self.request_timeout = int(request_timeout)
        self.use_strict_schema = bool(use_strict_schema)

    @staticmethod
    def get_desc(lang: str = "en") -> str:
        return "Stage7 VQA generation: one LLM call per reasoning chain, one QA each."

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
            # The reasoning steps this QA was built from (carried from the fuse stage).
            "reasoning_steps": steps if isinstance(steps, list) else [],
            "reasoning_chain": chain,
        }

    def run(
        self,
        storage: DataFlowStorage,
        input_keep_key: str = "chain_keep",
        input_chains_key: str = "reasoning_chains",
        output_qa_key: str = "qa_items",
        output_drop_key: str = "qa_drop_figure",
        output_reason_key: str = "qa_reason",
    ) -> str:
        self.logger.info("Running VQAGenerateOp (Stage 7) ...")
        df: pd.DataFrame = storage.read("dataframe")
        if df.empty or (len(df) == 1 and df.iloc[0].get("_empty")):
            self.logger.warning("Empty input; skipping Stage 7.")
            return storage.write(df)

        gate_col = input_keep_key if input_keep_key in df.columns else None

        qa_lists: List[List[Dict[str, Any]]] = [[] for _ in range(len(df))]
        drops: List[bool] = [True] * len(df)
        reasons: List[str] = ["skipped-by-gate"] * len(df)

        system_prompt = self.prompt_template.build_system_prompt()
        schema = self.prompt_template.build_json_schema()

        # Fan out: one task per (figure, chain).
        image_paths: List[str] = []
        prompts: List[str] = []
        task_pos: List[int] = []          # row index for each task
        task_chain: List[Dict[str, Any]] = []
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
            meta = build_figure_meta_text(row, include_section=True)
            for ch in chains:
                prompts.append(self.prompt_template.build_user_prompt(meta, ch))
                image_paths.append(img)
                task_pos.append(pos)
                task_chain.append(ch)

        n_fig = len({p for p in task_pos})
        self.logger.info(f"Stage 7 generating {len(prompts)} QA (1 per chain) over "
                         f"{n_fig} figures (model={getattr(self.llm_serving, 'model_name', '?')}).")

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
                n_inputs=len(image_paths), logger=self.logger, stage="Stage 7",
            )

        per_row_fail: Dict[int, int] = defaultdict(int)
        per_row_total: Dict[int, int] = defaultdict(int)
        seen_q: Dict[int, set] = defaultdict(set)
        for pos, ch, resp in zip(task_pos, task_chain, responses):
            per_row_total[pos] += 1
            if resp is None:
                per_row_fail[pos] += 1
                continue
            qa = self._clean_qa(extract_json(resp, default={}), ch)
            if not qa:
                per_row_fail[pos] += 1
                continue
            sig = "".join(c for c in qa["question"].lower() if c.isalnum())[:80]
            if sig in seen_q[pos]:
                continue
            seen_q[pos].add(sig)
            qa_lists[pos].append(qa)

        n_kept = 0
        total_qa = 0
        for pos in range(len(df)):
            if not gate_col or per_row_total.get(pos, 0) == 0:
                continue
            items = qa_lists[pos]
            if items:
                drops[pos] = False
                reasons[pos] = "ok"
                n_kept += 1
                total_qa += len(items)
            else:
                reasons[pos] = "no-qa-emitted"

        df[output_qa_key] = qa_lists
        df[output_drop_key] = drops
        df[output_reason_key] = reasons
        out_path = storage.write(df)
        self.logger.info(f"Stage 7 done: {n_kept}/{len(df)} figures, {total_qa} QA. output={out_path}")
        return output_qa_key
