"""Stage 6 — fuse the image chain and section chain into image-text chains (VLM).

One call per figure produces a small set of distinct image-text reasoning chains,
each with a different question angle. Each kept chain later drives one compile or
QA call.

After each fuse call, a chain is kept only if it has at least ``min_steps`` steps,
a transformation hop (compare/compute/boundary), a terminal ``synthesis``, and at
least one image-grounded step. The step-count threshold is not written into the
prompt. A figure with no qualifying chain is retried up to ``max_attempts`` times,
then dropped (``chain_keep=False``).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC, LLMServingABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage

from prompts.reasoning_vqa import (
    STEP_TRANSFORM_KINDS,
    InduceChainsPrompt,
    build_figure_meta_text,
)

from ._json_utils import extract_json
from ._serving_utils import call_with_retry


@OPERATOR_REGISTRY.register()
class InduceChainsOp(OperatorABC):
    """Fuse the image chain and section chain into N image-text chains."""

    def __init__(
        self,
        llm_serving: LLMServingABC,
        prompt_template: Optional[InduceChainsPrompt] = None,
        images_base_dir: Optional[str] = None,
        n_chains: int = 3,
        min_steps: int = 5,
        max_attempts: int = 3,
        request_timeout: int = 1500,
        use_strict_schema: bool = False,
    ) -> None:
        self.logger = get_logger()
        self.llm_serving = llm_serving
        self.n_chains = int(n_chains)
        self.prompt_template = prompt_template or InduceChainsPrompt(n_chains=self.n_chains)
        self.images_base_dir = images_base_dir
        # Step-count threshold is not mentioned in the prompt.
        self.min_steps = max(1, int(min_steps))
        self.max_attempts = max(1, int(max_attempts))
        self.request_timeout = int(request_timeout)
        self.use_strict_schema = bool(use_strict_schema)

    @staticmethod
    def get_desc(lang: str = "en") -> str:
        return ("Stage6 fuse the image chain + section chain into several image-text reasoning chains; "
                "retry shallow results and drop the figure if no deep-enough chain is found.")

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

    def _parse_chains(self, resp: Optional[str]) -> Tuple[List[Dict[str, Any]], str]:
        """Return (deep-enough chains, failure_reason). reason is '' on success."""
        if resp is None:
            return [], "vlm-no-response"
        parsed = extract_json(resp, default={})
        if not isinstance(parsed, dict):
            return [], "parse-failed"
        raw = parsed.get("chains")
        if not isinstance(raw, list) or not raw:
            return [], "no-chain-returned"
        kept: List[Dict[str, Any]] = []
        n_raw = 0
        for i, ch in enumerate(raw):
            if not isinstance(ch, dict):
                continue
            n_raw += 1
            if not str(ch.get("latent_target") or "").strip():
                continue
            if not self._is_hard_chain(ch):
                continue
            ch.setdefault("chain_id", f"c{i + 1}")
            ch.setdefault("minimal_givens", [])
            ch.setdefault("must_include", [])
            ch.setdefault("must_not_use", [])
            kept.append(ch)
        if kept:
            return kept, ""
        return [], ("too-shallow" if n_raw else "no-valid-chain")

    def _is_hard_chain(self, ch: Dict[str, Any]) -> bool:
        """Keep a chain only if it meets the step-count and reasoning-shape checks.

        A chain is admitted only if it has enough steps, a transformation hop
        (compare/compute/boundary), a terminal ``synthesis``, and at least one
        image-grounded step.
        """
        steps = [s for s in (ch.get("steps") or []) if isinstance(s, dict)]
        if len(steps) < self.min_steps:
            return False
        kinds = [str(s.get("kind", "")).strip().lower() for s in steps]
        modalities = {str(s.get("modality", "")).strip().lower() for s in steps}
        has_transform = any(k in STEP_TRANSFORM_KINDS for k in kinds)
        has_synthesis = "synthesis" in kinds
        has_visual = bool(modalities & {"visual", "cross_modal"})
        return has_transform and has_synthesis and has_visual

    def _fuse_batch(self, image_paths: List[str], prompts: List[str],
                    system_prompt: str, schema: Dict[str, Any]) -> List[Optional[str]]:
        if not image_paths:
            return []
        return call_with_retry(
            lambda: self.llm_serving.generate_from_input_one_image(
                image_paths=image_paths,
                text_prompts=prompts,
                system_prompt=system_prompt,
                timeout=self.request_timeout,
                json_schema=schema if self.use_strict_schema else None,
            ),
            n_inputs=len(image_paths), logger=self.logger, stage="Stage 6",
        )

    def run(
        self,
        storage: DataFlowStorage,
        input_image_chain_key: str = "image_chain",
        input_section_chain_key: str = "section_chain",
        output_key: str = "reasoning_chains",
        output_keep_key: str = "chain_keep",
        output_reason_key: str = "chain_reason",
    ) -> str:
        self.logger.info("Running InduceChainsOp (Stage 6) ...")
        df: pd.DataFrame = storage.read("dataframe")
        if df.empty or (len(df) == 1 and df.iloc[0].get("_empty")):
            self.logger.warning("Empty input; skipping Stage 6.")
            return storage.write(df)

        results: List[List[Dict[str, Any]]] = [[] for _ in range(len(df))]
        keeps: List[bool] = [False] * len(df)
        reasons: List[str] = ["skipped"] * len(df)

        system_prompt = self.prompt_template.build_system_prompt()
        schema = self.prompt_template.build_json_schema()

        # Build one fuse task per eligible figure; pending holds (pos, img, prompt).
        pending: List[Tuple[int, str, str]] = []
        for pos, row_s in df.iterrows():
            row = row_s.to_dict()
            img = self._resolve_image(row)
            if not img:
                reasons[pos] = "image-missing"
                continue
            image_chain = self._coerce(row.get(input_image_chain_key))
            section_chain = self._coerce(row.get(input_section_chain_key))
            if not image_chain.get("steps"):
                reasons[pos] = "no-image-chain"
                continue
            meta = build_figure_meta_text(row, include_section=False)
            prompt = self.prompt_template.build_user_prompt(meta, image_chain, section_chain)
            pending.append((pos, img, prompt))

        self.logger.info(
            f"Stage 6 inducing chains for {len(pending)}/{len(df)} figures "
            f"(model={getattr(self.llm_serving, 'model_name', '?')}, "
            f"min_steps={self.min_steps}, max_attempts={self.max_attempts})."
        )

        # Semantic retry loop: re-fuse figures that returned only shallow / invalid chains.
        for attempt in range(1, self.max_attempts + 1):
            if not pending:
                break
            image_paths = [t[1] for t in pending]
            prompts = [t[2] for t in pending]
            responses = self._fuse_batch(image_paths, prompts, system_prompt, schema)
            retry: List[Tuple[int, str, str]] = []
            for (pos, img, prompt), resp in zip(pending, responses):
                chains, fail = self._parse_chains(resp)
                if chains:
                    results[pos] = chains
                    keeps[pos] = True
                    reasons[pos] = "ok" if attempt == 1 else f"ok-attempt{attempt}"
                else:
                    reasons[pos] = fail
                    retry.append((pos, img, prompt))
            if retry and attempt < self.max_attempts:
                self.logger.info(f"Stage 6 attempt {attempt}: {len(retry)} figures lacked a "
                                 f"deep-enough chain; retrying.")
            pending = retry

        # Anything still pending exhausted its retries -> drop the figure.
        n_dropped_shallow = 0
        for pos, _img, _prompt in pending:
            keeps[pos] = False
            results[pos] = []
            reasons[pos] = f"{reasons[pos]}-after-{self.max_attempts}-attempts"
            n_dropped_shallow += 1

        n_ok = sum(1 for k in keeps if k)
        total_chains = sum(len(c) for c in results)
        df[output_key] = results
        df[output_keep_key] = keeps
        df[output_reason_key] = reasons
        out_path = storage.write(df)
        self.logger.info(
            f"Stage 6 done: {n_ok}/{len(df)} figures kept, {total_chains} chains "
            f"(dropped {n_dropped_shallow} for no deep-enough chain after retries). "
            f"output={out_path}"
        )
        return output_key
