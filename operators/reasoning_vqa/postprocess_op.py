"""Stage 8 — flatten verified figures + QA into a training-ready dataset.

Writes (in ``output_dir``):
- ``vqa_dataset.jsonl``       — one row per verified QA (training-ready).
- ``figures_with_chain.jsonl``— one row per figure (evidence + section assets +
  reasoning chain + QA + verdicts), for inspection / re-runs.
- ``summary.json``            — stage funnel + qa-type / modality / domain mix.

This is a terminal aggregator: each call reads the *full* upstream cache so the
final outputs reflect the whole dataset, not just the last batch slice.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage


@OPERATOR_REGISTRY.register()
class ReasoningVQAPostprocessOp(OperatorABC):

    def __init__(self, output_dir: str, images_base_dir: Optional[str] = None) -> None:
        self.logger = get_logger()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.images_base_dir = images_base_dir

    @staticmethod
    def get_desc(lang: str = "en") -> str:
        return "Stage8 postprocess: flatten verified figures + QA into a training-ready dataset."

    @staticmethod
    def _coerce(v: Any) -> Dict[str, Any]:
        if isinstance(v, dict):
            return v
        if isinstance(v, str):
            try:
                return json.loads(v)
            except Exception:
                return {}
        return {}

    def _abs_image(self, p: Optional[str]) -> Optional[str]:
        if not p:
            return p
        if os.path.isabs(p) or not self.images_base_dir:
            return p
        return os.path.join(self.images_base_dir, p)

    def _load_full_dataframe(self, storage: DataFlowStorage) -> pd.DataFrame:
        slice_df = storage.read("dataframe")
        full_df = None
        try:
            buf = getattr(storage, "_dataframe_buffer", None)
            step = getattr(storage, "operator_step", None)
            if buf is not None and step in buf:
                full_df = buf[step].copy()
        except Exception:  # noqa: BLE001
            full_df = None
        if full_df is None or len(full_df) == 0:
            try:
                file_path = storage._get_cache_file_path(storage.operator_step)
                full_df = pd.read_json(file_path, lines=True)
            except Exception:  # noqa: BLE001
                full_df = slice_df
        return full_df

    def run(
        self,
        storage: DataFlowStorage,
        input_qa_key: str = "verified_qa",
        input_drop_key: str = "verified_drop_figure",
        input_chains_key: str = "reasoning_chains",
        input_visual_key: str = "visual_evidence",
        input_section_key: str = "section_assets",
        dataset_filename: str = "vqa_dataset.jsonl",
        figures_filename: str = "figures_with_chain.jsonl",
        summary_filename: str = "summary.json",
    ) -> str:
        self.logger.info("Running ReasoningVQAPostprocessOp (Stage 8) ...")
        df: pd.DataFrame = self._load_full_dataframe(storage)
        self.logger.info(f"Loaded {len(df)} rows (full upstream cache).")

        # Fallbacks if verification was skipped.
        if input_qa_key not in df.columns and "qa_items" in df.columns:
            self.logger.warning(f"'{input_qa_key}' missing; using unverified 'qa_items'.")
            input_qa_key = "qa_items"
            input_drop_key = "qa_drop_figure" if "qa_drop_figure" in df.columns else input_drop_key

        dataset_path = self.output_dir / dataset_filename
        figures_path = self.output_dir / figures_filename
        summary_path = self.output_dir / summary_filename

        n_total = len(df)
        n_visual = n_section = n_chain = n_qa = n_verified = 0
        n_chains_total = 0
        n_filter_kept = 0
        has_filter = "vqa_keep" in df.columns
        domain_counter: Counter[str] = Counter()
        qa_type_counter: Counter[str] = Counter()
        modality_counter: Counter[str] = Counter()
        chain_reason_counter: Counter[str] = Counter()
        qa_reason_counter: Counter[str] = Counter()
        verify_reason_counter: Counter[str] = Counter()
        filter_reason_counter: Counter[str] = Counter()
        figure_type_counter: Counter[str] = Counter()

        flat_rows: List[Dict[str, Any]] = []
        figure_rows: List[Dict[str, Any]] = []

        for _, row_s in df.iterrows():
            row = row_s.to_dict()
            domain = str(row.get("domain", "?"))
            domain_counter[domain] += 1

            kept_by_filter = (not has_filter) or bool(row.get("vqa_keep"))
            if has_filter:
                if kept_by_filter:
                    n_filter_kept += 1
                    figure_type_counter[str(row.get("figure_type", "") or "?")] += 1
                else:
                    filter_reason_counter[str(row.get("filter_reason", "n/a")) or "n/a"] += 1

            visual = self._coerce(row.get(input_visual_key))
            section = self._coerce(row.get(input_section_key))
            image_chain = self._coerce(row.get("image_chain"))
            section_chain = self._coerce(row.get("section_chain"))
            chains = row.get(input_chains_key)
            if not isinstance(chains, list):
                chains = []
            chains = [c for c in chains if isinstance(c, dict)]
            if visual.get("vis"):
                n_visual += 1
            if section.get("assets"):
                n_section += 1
            if chains:
                n_chain += 1
                n_chains_total += len(chains)

            chain_reason_counter[str(row.get("chain_reason", "n/a")) or "n/a"] += 1
            qa_reason_counter[str(row.get("qa_reason", "n/a")) or "n/a"] += 1
            verify_reason_counter[str(row.get("verify_reason", "n/a")) or "n/a"] += 1

            gen_qa = row.get("qa_items") or []
            if isinstance(gen_qa, list) and gen_qa and not bool(row.get("qa_drop_figure", True)):
                n_qa += 1

            qa_items = row.get(input_qa_key) or []
            drop_flag = bool(row.get(input_drop_key, True))
            kept = (not drop_flag) and isinstance(qa_items, list) and bool(qa_items)
            if kept:
                n_verified += 1

            figure_rows.append({
                "sample_id": row.get("sample_id"),
                "domain": domain,
                "token": row.get("token"),
                "figure_key": row.get("figure_key"),
                "page": row.get("page"),
                "image_path": row.get("image_path"),
                "abs_image_path": self._abs_image(row.get("image_path")),
                "caption": row.get("caption"),
                "contexts": row.get("contexts"),
                "section_title": row.get("section_title"),
                "section_text": row.get("section_text"),
                "vqa_keep": row.get("vqa_keep", True),
                "figure_type": row.get("figure_type"),
                "filter_score": row.get("filter_score"),
                "filter_reason": row.get("filter_reason"),
                "visual_evidence": visual,
                "image_chain": image_chain,
                "section_assets": section,
                "section_chain": section_chain,
                "reasoning_chains": chains,
                "qa_items": qa_items if isinstance(qa_items, list) else [],
                "chain_reason": row.get("chain_reason"),
                "qa_reason": row.get("qa_reason"),
                "verify_reason": row.get("verify_reason"),
            })

            if not kept:
                continue
            for qa in qa_items:
                if not isinstance(qa, dict):
                    continue
                qt = str(qa.get("qa_type", "?"))
                qa_type_counter[qt] += 1
                modality_counter[str(qa.get("modality_dependency", "?"))] += 1
                flat_rows.append({
                    "sample_id": row.get("sample_id"),
                    "domain": domain,
                    "token": row.get("token"),
                    "figure_key": row.get("figure_key"),
                    "page": row.get("page"),
                    "image_path": row.get("image_path"),
                    "abs_image_path": self._abs_image(row.get("image_path")),
                    "caption": row.get("caption"),
                    "section_title": row.get("section_title"),
                    "question": qa.get("question"),
                    "answer": qa.get("answer"),
                    "qa_type": qa.get("qa_type"),
                    "modality_dependency": qa.get("modality_dependency"),
                    "reasoning_steps": (
                        qa.get("reasoning_steps")
                        or (qa.get("reasoning_chain") or {}).get("steps")
                        or []
                    ),
                    "reasoning_chain": qa.get("reasoning_chain") or {},
                    "verification": qa.get("verification") or {},
                })

        with open(dataset_path, "w", encoding="utf-8") as f:
            for r in flat_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(figures_path, "w", encoding="utf-8") as f:
            for r in figure_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        summary = {
            "counts": {
                "total_figures": n_total,
                "filter_enabled": has_filter,
                "kept_after_filter": n_filter_kept if has_filter else n_total,
                "dropped_by_filter": (n_total - n_filter_kept) if has_filter else 0,
                "with_visual_evidence": n_visual,
                "with_section_assets": n_section,
                "figures_with_chains": n_chain,
                "total_reasoning_chains": n_chains_total,
                "with_generated_qa": n_qa,
                "kept_after_verify": n_verified,
                "total_verified_qa": len(flat_rows),
            },
            "by_domain": dict(domain_counter),
            "by_figure_type_kept": dict(figure_type_counter),
            "by_qa_type": dict(qa_type_counter),
            "by_modality_dependency": dict(modality_counter),
            "filter_drop_reasons": dict(filter_reason_counter.most_common(30)),
            "chain_reasons": dict(chain_reason_counter.most_common(30)),
            "qa_reasons": dict(qa_reason_counter.most_common(30)),
            "verify_reasons": dict(verify_reason_counter.most_common(30)),
            "outputs": {
                "vqa_dataset": str(dataset_path),
                "figures_with_chain": str(figures_path),
            },
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        storage.write(df)
        self.logger.info(
            f"Stage 8 done: kept {n_verified}/{n_total} figures, {len(flat_rows)} QA rows. "
            f"dataset={dataset_path}, summary={summary_path}"
        )
        return str(dataset_path)
