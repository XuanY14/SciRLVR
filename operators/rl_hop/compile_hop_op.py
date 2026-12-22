"""Stage 7 (RL) — compile each reasoning chain into an RL PROGRAM.

One LLM call writes EXACTLY ONE question: hop S1..Sn in order, then the MAIN
question Q. Each draft is contract-checked; failures retry with feedback.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC, LLMServingABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage

from prompts.reasoning_vqa import build_figure_meta_text
from prompts.rl_hop import CompileRLProgramPrompt

from operators.reasoning_vqa._json_utils import extract_json
from operators.reasoning_vqa._serving_utils import call_with_retry
from ._hop_utils import finalize_program, parse_one_question_payload


@OPERATOR_REGISTRY.register()
class CompileRLProgramOp(OperatorABC):
    """Reasoning chain -> RL program (one LLM call per hop, then main)."""

    def __init__(
        self,
        llm_serving: LLMServingABC,
        prompt_template: Optional[CompileRLProgramPrompt] = None,
        images_base_dir: Optional[str] = None,
        max_programs_per_figure: int = 4,
        max_attempts: int = 3,
        min_steps: int = 2,
        request_timeout: int = 1800,
        use_strict_schema: bool = False,
    ) -> None:
        self.logger = get_logger()
        self.llm_serving = llm_serving
        self.prompt_template = prompt_template or CompileRLProgramPrompt()
        self.images_base_dir = images_base_dir
        self.max_programs_per_figure = int(max_programs_per_figure)
        self.max_attempts = max(1, int(max_attempts))
        self.min_steps = int(min_steps)
        self.request_timeout = int(request_timeout)
        self.use_strict_schema = bool(use_strict_schema)

    @staticmethod
    def get_desc(lang: str = "en") -> str:
        return ("Stage7(RL) compile one question per call (S1..Sn then main Q), "
                "with deterministic check + retry.")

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

    def _generate_batch(self, prompts: List[str], imgs: List[str], system: str, schema, label: str) -> List[Optional[str]]:
        return call_with_retry(
            lambda: self.llm_serving.generate_from_input_one_image(
                image_paths=imgs, text_prompts=prompts, system_prompt=system,
                timeout=self.request_timeout,
                json_schema=schema if self.use_strict_schema else None,
            ),
            n_inputs=len(imgs), logger=self.logger, stage=label, retries=1,
        )

    def _fill_questions(
        self,
        jobs: List[Dict[str, Any]],
        *,
        role: str,
        hop_index: Optional[int],
        system: str,
        schema,
    ) -> None:
        pending = [j for j in jobs if j["status"] == "active"]
        if role == "hop":
            pending = [j for j in pending if len(j["steps"]) >= int(hop_index or 0)]
        if not pending:
            return
        for j in pending:
            j["q_status"] = "active"
            j["feedback"] = None

        expected_id = "Q" if role == "main" else f"S{hop_index}"
        label = f"Stage 7 (RL) {expected_id}"
        is_main = role == "main"

        for attempt in range(1, self.max_attempts + 1):
            active = [j for j in pending if j["q_status"] == "active"]
            if not active:
                break
            self.logger.info(f"{label} attempt {attempt}/{self.max_attempts}: {len(active)} active.")
            prompts: List[str] = []
            imgs: List[str] = []
            for j in active:
                if is_main:
                    user = self.prompt_template.build_main_user_prompt(
                        j["meta"], j["chain"], previous=j["step_questions"],
                        feedback=j["feedback"],
                    )
                else:
                    user = self.prompt_template.build_hop_user_prompt(
                        j["meta"], j["chain"], hop_index=int(hop_index),
                        previous=j["step_questions"], feedback=j["feedback"],
                    )
                prompts.append(user)
                imgs.append(j["img"])
            resp = self._generate_batch(prompts, imgs, system, schema, label)
            for j, r in zip(active, resp):
                parsed = extract_json(r, default={}) if r else {}
                q, preamble, errs = parse_one_question_payload(
                    parsed, expected_id, is_main=is_main,
                )
                if not is_main and hop_index == 1 and q is not None and not preamble:
                    errs = list(errs) + ["S1 must include a non-empty preamble"]
                    q = None
                if errs or q is None:
                    j["feedback"] = "Contract errors:\n- " + "\n- ".join((errs or ["empty/invalid JSON"])[:12])
                    continue
                if is_main:
                    j["main_question"] = q
                else:
                    if hop_index == 1:
                        j["preamble"] = preamble
                    j["step_questions"].append(q)
                j["q_status"] = "done"

        for j in pending:
            if j["q_status"] != "done":
                j["status"] = "failed"
                j["fail_reason"] = f"no-valid-{expected_id}"

    def run(
        self,
        storage: DataFlowStorage,
        input_keep_key: str = "chain_keep",
        input_chains_key: str = "reasoning_chains",
        output_programs_key: str = "rl_programs",
        output_drop_key: str = "compile_drop_figure",
        output_reason_key: str = "compile_reason",
    ) -> str:
        self.logger.info("Running CompileRLProgramOp (Stage 7, RL, hopwise) ...")
        df: pd.DataFrame = storage.read("dataframe")
        if df.empty or (len(df) == 1 and df.iloc[0].get("_empty")):
            self.logger.warning("Empty input; skipping Stage 7 (RL).")
            return storage.write(df)

        gate_col = input_keep_key if input_keep_key in df.columns else None
        programs: List[List[Dict[str, Any]]] = [[] for _ in range(len(df))]
        drops: List[bool] = [True] * len(df)
        reasons: List[str] = ["skipped-by-gate"] * len(df)

        system_prompt = self.prompt_template.build_system_prompt()
        schema = self.prompt_template.build_json_schema()

        jobs: List[Dict[str, Any]] = []
        for pos, row_s in df.iterrows():
            row = row_s.to_dict()
            if gate_col is not None and not bool(row.get(gate_col)):
                continue
            img = self._resolve_image(row)
            if not img:
                reasons[pos] = "image-missing"
                continue
            chains = self._coerce_chains(row.get(input_chains_key))[: self.max_programs_per_figure]
            if not chains:
                reasons[pos] = "no-chain"
                continue
            meta = build_figure_meta_text(row, include_section=True)
            for ci, ch in enumerate(chains):
                steps = [s for s in (ch.get("steps") or []) if isinstance(s, dict)]
                if len(steps) < self.min_steps:
                    continue
                jobs.append({
                    "pos": pos,
                    "img": img,
                    "meta": meta,
                    "chain": ch,
                    "steps": steps,
                    "pid": f"{row.get('sample_id', pos)}::c{ci}",
                    "preamble": None,
                    "step_questions": [],
                    "main_question": None,
                    "status": "active",
                    "fail_reason": "",
                    "feedback": None,
                    "q_status": "active",
                })

        n_fig = len({j["pos"] for j in jobs})
        max_hops = max((len(j["steps"]) for j in jobs), default=0)
        self.logger.info(
            f"Stage 7 (RL) hopwise compiling {len(jobs)} chains over {n_fig} figures "
            f"(max_hops={max_hops}, model={getattr(self.llm_serving, 'model_name', '?')}, "
            f"max_attempts={self.max_attempts})."
        )

        for hop_i in range(1, max_hops + 1):
            self._fill_questions(
                jobs, role="hop", hop_index=hop_i, system=system_prompt, schema=schema,
            )
        for j in jobs:
            if j["status"] == "active" and len(j["step_questions"]) != len(j["steps"]):
                j["status"] = "failed"
                j["fail_reason"] = "incomplete-hops"
        self._fill_questions(
            jobs, role="main", hop_index=None, system=system_prompt, schema=schema,
        )

        n_kept = 0
        total = 0
        touched = {j["pos"] for j in jobs}
        for j in jobs:
            if j["status"] != "active" or not j.get("main_question") or not j.get("preamble"):
                continue
            assembled = {
                "preamble": j["preamble"],
                "main_question": j["main_question"],
                "step_questions": j["step_questions"],
            }
            programs[j["pos"]].append(finalize_program(assembled, j["chain"], j["pid"]))
            j["status"] = "done"

        for pos in range(len(df)):
            if pos not in touched:
                continue
            if programs[pos]:
                drops[pos] = False
                reasons[pos] = "ok"
                n_kept += 1
                total += len(programs[pos])
            else:
                reasons[pos] = "no-valid-program"

        df[output_programs_key] = programs
        df[output_drop_key] = drops
        df[output_reason_key] = reasons
        out_path = storage.write(df)
        self.logger.info(
            f"Stage 7 (RL) done: {n_kept}/{len(df)} figures, {total} RL programs. output={out_path}"
        )
        return output_programs_key
