"""Stage 9 (RL) — flatten verified RL programs into a training-ready RL dataset.

Each kept program yields one row for the main question and one row per step
question. Every row is an independently gradeable sample
(image + question_text + answer_key + kernel).

Writes (in ``output_dir``):
- ``rl_dataset.jsonl``           — one row per question (main or step); the trainable samples.
- ``figures_with_programs.jsonl`` — one row per figure (chains + programs) for inspection.
- ``summary.json``               — stage funnel + kernel / role / domain mix.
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
class RLHopPostprocessOp(OperatorABC):

    def __init__(self, output_dir: str, images_base_dir: Optional[str] = None) -> None:
        self.logger = get_logger()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.images_base_dir = images_base_dir

    @staticmethod
    def get_desc(lang: str = "en") -> str:
        return ("Stage9(RL) postprocess: flatten verified RL programs into a training-ready RL "
                "dataset (one row per main/step question).")

    @staticmethod
    def _paper_figure_ids(domain: str, figure_key: Any) -> Dict[str, str]:
        """Split a 4-part figure_key into the paper and the figure.

        figure_key is ``{domain}|{paper_token}|{figure_label}|p{page}``.
        ``paper_id`` is ``{domain}|{paper_token}``. ``figure_id`` is the whole
        figure_key, because the label alone repeats inside a paper when the
        same figure number occurs on another page.
        """
        fk = str(figure_key or "")
        parts = fk.split("|")
        dom = str(domain or "")
        if len(parts) != 4 or parts[0] != dom or not all(parts):
            raise ValueError(f"cannot derive paper/figure ids from {fk!r} domain={dom!r}")
        return {"paper_id": f"{parts[0]}|{parts[1]}", "figure_id": fk}

    @staticmethod
    def _question_record(q: Dict[str, Any], *, with_step_index: bool) -> Dict[str, Any]:
        """A single question as structured JSON fields (no concatenated text blob)."""
        rec: Dict[str, Any] = {
            "qid": q.get("qid"),
            "kernel": q.get("kernel"),
            "question": str(q.get("instruction", "")).strip(),
            "options": q.get("answer_options"),
            "answer_format": q.get("answer_format"),
            "answer_key": q.get("answer_key"),
        }
        if with_step_index:
            rec = {"qid": rec["qid"], "step_index": q.get("step_index"), **{k: v for k, v in rec.items() if k != "qid"}}
        for name in ("answer_spec", "answer_aliases", "value_type", "depends_on", "source_step_indices", "evidence"):
            if name in q:
                rec[name] = q[name]
        return rec

    def _abs_image(self, p: Optional[str]) -> Optional[str]:
        if not p:
            return p
        if os.path.isabs(p) or not self.images_base_dir:
            return p
        return os.path.join(self.images_base_dir, p)

    def _load_full_dataframe(self, storage: DataFlowStorage, slice_df: pd.DataFrame) -> pd.DataFrame:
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
        input_programs_key: str = "verified_programs",
        input_drop_key: str = "verify_drop_figure",
        dataset_filename: str = "rl_dataset.jsonl",
        figures_filename: str = "figures_with_programs.jsonl",
        summary_filename: str = "summary.json",
    ) -> str:
        self.logger.info("Running RLHopPostprocessOp (Stage 9, RL) ...")
        batch = storage.read("dataframe")
        batch_size = getattr(storage, "batch_size", None)
        if batch_size and (storage.batch_step + 1) * batch_size < storage.record_count:
            storage.write(batch)
            return str(self.output_dir / dataset_filename)
        df = self._load_full_dataframe(storage, batch)
        self.logger.info(f"Loaded {len(df)} rows (full upstream cache).")

        dataset_path = self.output_dir / dataset_filename
        figures_path = self.output_dir / figures_filename
        summary_path = self.output_dir / summary_filename

        n_total = len(df)
        n_compiled = n_verified = n_final = 0
        n_programs_compiled = n_programs_verified = 0
        n_verified_in_compile = 0
        domain_counter: Counter[str] = Counter()
        main_kernel_counter: Counter[str] = Counter()
        kernel_counter: Counter[str] = Counter()
        role_counter: Counter[str] = Counter()
        nsteps_counter: Counter[str] = Counter()
        compile_reason_counter: Counter[str] = Counter()
        verify_reason_counter: Counter[str] = Counter()

        flat_rows: List[Dict[str, Any]] = []
        figure_rows: List[Dict[str, Any]] = []

        for _, row_s in df.iterrows():
            row = row_s.to_dict()
            domain = str(row.get("domain", "?"))
            domain_counter[domain] += 1

            compiled = row.get("rl_programs") or []
            verified = row.get("verified_programs") or []
            if isinstance(compiled, list) and compiled and not bool(row.get("compile_drop_figure", True)):
                n_compiled += 1
                n_programs_compiled += len(compiled)
                n_verified_in_compile += sum(isinstance(p, dict) and (p.get("verification") or {}).get("passed") is True
                                             for p in compiled)
            if isinstance(verified, list) and verified and not bool(row.get("verify_drop_figure", True)):
                n_verified += 1
                n_programs_verified += len(verified)

            compile_reason_counter[str(row.get("compile_reason", "n/a")) or "n/a"] += 1
            verify_reason_counter[str(row.get("verify_reason", "n/a")) or "n/a"] += 1

            programs = row.get(input_programs_key) or []
            if not isinstance(programs, list):
                programs = []
            drop_flag = bool(row.get(input_drop_key, True))
            kept = (not drop_flag) and bool(programs)
            if kept:
                n_final += 1

            ids = self._paper_figure_ids(domain, row.get("figure_key"))
            figure_rows.append({
                "sample_id": row.get("sample_id"),
                "domain": domain,
                "paper_id": ids["paper_id"],
                "figure_id": ids["figure_id"],
                "figure_key": row.get("figure_key"),
                "image_path": row.get("image_path"),
                "abs_image_path": self._abs_image(row.get("image_path")),
                "caption": row.get("caption"),
                "section_title": row.get("section_title"),
                "reasoning_chains": row.get("reasoning_chains") or [],
                "rl_programs": compiled,
                "verified_programs": verified,
                "compile_reason": row.get("compile_reason"),
                "verify_reason": row.get("verify_reason"),
            })

            if not kept:
                continue
            for prog in programs:
                if not isinstance(prog, dict):
                    continue
                main = prog.get("main_question") or {}
                steps = prog.get("step_questions") or []
                nsteps_counter[str(prog.get("n_steps", len(steps)))] += 1
                main_kernel_counter[str(main.get("kernel", "?"))] += 1
                kernel_counter[str(main.get("kernel", "?"))] += 1
                role_counter["main"] += 1

                hops: List[Dict[str, Any]] = []
                for q in steps:
                    if not isinstance(q, dict):
                        continue
                    kernel_counter[str(q.get("kernel", "?"))] += 1
                    role_counter["step"] += 1
                    hops.append(self._question_record(q, with_step_index=True))

                # One row per chain/program: the chain's overall (main) question at the
                # top level + every step sub-question under "hops". The question is kept as
                # structured JSON fields (question / options / answer_format / answer_key),
                # not a concatenated text blob — `preamble` carries the shared figure setup.
                ids = self._paper_figure_ids(domain, row.get("figure_key"))
                row_out = {
                    "sample_id": row.get("sample_id"),
                    "domain": domain,
                    "paper_id": ids["paper_id"],
                    "figure_id": ids["figure_id"],
                    "figure_key": row.get("figure_key"),
                    "image_path": row.get("image_path"),
                    "abs_image_path": self._abs_image(row.get("image_path")),
                    "caption": row.get("caption"),
                    "section_title": row.get("section_title"),
                    "program_id": prog.get("program_id"),
                    "chain_id": prog.get("chain_id"),
                    "preamble": prog.get("preamble", ""),
                }
                row_out.update(self._question_record(main, with_step_index=False))
                row_out["hops"] = hops
                row_out["n_steps"] = prog.get("n_steps", len(hops))
                row_out["minimal_givens"] = prog.get("minimal_givens") or []
                flat_rows.append(row_out)

        with open(dataset_path, "w", encoding="utf-8") as f:
            for r in flat_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(figures_path, "w", encoding="utf-8") as f:
            for r in figure_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        summary = {
            "counts": {
                "total_figures": n_total,
                "figures_compiled": n_compiled,
                "programs_compiled": n_programs_compiled,
                "figures_verified": n_verified,
                "programs_verified": n_programs_verified,
                "programs_verified_during_compile": n_verified_in_compile,
                "figures_final": n_final,
                "rl_samples": len(flat_rows),                    # one row per chain/program
                "total_questions": role_counter.get("main", 0) + role_counter.get("step", 0),
                "main_questions": role_counter.get("main", 0),
                "step_questions": role_counter.get("step", 0),
            },
            "by_domain": dict(domain_counter),
            "by_main_kernel": dict(main_kernel_counter),
            "by_kernel": dict(kernel_counter),
            "by_role": dict(role_counter),
            "by_n_steps": dict(nsteps_counter),
            "compile_reasons": dict(compile_reason_counter.most_common(30)),
            "verify_reasons": dict(verify_reason_counter.most_common(30)),
            "outputs": {"rl_dataset": str(dataset_path),
                        "figures_with_programs": str(figures_path)},
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        storage.write(batch)
        self.logger.info(f"Stage 9 (RL) done: kept {n_final}/{n_total} figures, {len(flat_rows)} "
                         f"RL samples (1 per chain; {role_counter.get('main', 0)} main + "
                         f"{role_counter.get('step', 0)} step questions). dataset={dataset_path}")
        return str(dataset_path)
