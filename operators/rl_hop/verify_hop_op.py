"""Stage 8 (RL) — verify every question's answer against the image (cross-model VLM).

A second model re-derives each main and step answer from the figure. A question
passes only when the verifier agrees and the derived answer matches the proposed
key. A program is kept only if the main question passes and a configurable
fraction of the step questions pass.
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
from prompts.rl_hop import VerifyRLProgramPrompt

from operators.reasoning_vqa._json_utils import extract_json
from operators.reasoning_vqa._serving_utils import call_with_retry
from ._hop_utils import answer_matches, iter_questions


@OPERATOR_REGISTRY.register()
class VerifyRLProgramOp(OperatorABC):
    """Cross-model answer verification, one LLM call per RL program."""

    def __init__(
        self,
        llm_serving: LLMServingABC,
        prompt_template: Optional[VerifyRLProgramPrompt] = None,
        images_base_dir: Optional[str] = None,
        min_pass_fraction: float = 1.0,
        request_timeout: int = 1500,
        use_strict_schema: bool = False,
    ) -> None:
        self.logger = get_logger()
        self.llm_serving = llm_serving
        self.prompt_template = prompt_template or VerifyRLProgramPrompt()
        self.images_base_dir = images_base_dir
        self.min_pass_fraction = float(min_pass_fraction)
        self.request_timeout = int(request_timeout)
        self.use_strict_schema = bool(use_strict_schema)

    @staticmethod
    def get_desc(lang: str = "en") -> str:
        return ("Stage8(RL) cross-model answer verification: re-derive every question (main + "
                "each step) from the image and match the key; keep only programs that pass.")

    def _resolve_image(self, row: Dict[str, Any]) -> Optional[str]:
        p = row.get("image_path") or row.get("group_image_path")
        if not p:
            return None
        if not os.path.isabs(p) and self.images_base_dir:
            p = os.path.join(self.images_base_dir, p)
        return p if os.path.isfile(p) else None

    def _judge_program(self, program: Dict[str, Any], verdict: Dict[str, Any]) -> Dict[str, Any]:
        """Combine verifier verdict + deterministic check into a per-question pass map."""
        v_by_id = {}
        for q in (verdict.get("questions") or []):
            if isinstance(q, dict) and q.get("qid"):
                v_by_id[str(q["qid"])] = q

        per_q = []
        main_ok = False
        n_steps = 0
        n_steps_pass = 0
        for role, q in iter_questions(program):
            qid = str(q.get("qid"))
            vq = v_by_id.get(qid, {})
            model_ans = str(vq.get("model_answer", ""))
            agreed = bool(vq.get("correct"))
            matches = answer_matches(q, model_ans) if model_ans else False
            ok = agreed and matches  # verifier must AGREE and produce a matching answer
            per_q.append({"qid": qid, "role": role, "passed": ok, "verifier_correct": agreed,
                          "verifier_matches_key": matches, "model_answer": model_ans,
                          "reason": str(vq.get("reason", ""))})
            if role == "main":
                main_ok = ok
            else:
                n_steps += 1
                n_steps_pass += int(ok)

        step_frac = (n_steps_pass / n_steps) if n_steps else 1.0
        kept = main_ok and step_frac >= self.min_pass_fraction
        return {"kept": kept, "main_passed": main_ok, "n_steps": n_steps,
                "n_steps_pass": n_steps_pass, "step_pass_fraction": round(step_frac, 3),
                "per_question": per_q, "summary": str(verdict.get("summary", ""))}

    def run(
        self,
        storage: DataFlowStorage,
        input_programs_key: str = "rl_programs",
        input_drop_key: str = "compile_drop_figure",
        output_programs_key: str = "verified_programs",
        output_drop_key: str = "verify_drop_figure",
        output_reason_key: str = "verify_reason",
    ) -> str:
        self.logger.info("Running VerifyRLProgramOp (Stage 8, RL) ...")
        df: pd.DataFrame = storage.read("dataframe")
        if df.empty or (len(df) == 1 and df.iloc[0].get("_empty")):
            self.logger.warning("Empty input; skipping Stage 8 (RL).")
            return storage.write(df)

        kept_programs: List[List[Dict[str, Any]]] = [[] for _ in range(len(df))]
        drops: List[bool] = [True] * len(df)
        reasons: List[str] = ["skipped"] * len(df)

        system_prompt = self.prompt_template.build_system_prompt()
        schema = self.prompt_template.build_json_schema()

        image_paths: List[str] = []
        prompts: List[str] = []
        task_pos: List[int] = []
        task_prog: List[Dict[str, Any]] = []
        for pos, row_s in df.iterrows():
            row = row_s.to_dict()
            if bool(row.get(input_drop_key, True)):
                continue
            progs = row.get(input_programs_key) or []
            if not isinstance(progs, list) or not progs:
                reasons[pos] = "no-program"
                continue
            img = self._resolve_image(row)
            if not img:
                reasons[pos] = "image-missing"
                continue
            meta = build_figure_meta_text(row, include_section=False)
            for prog in progs:
                if isinstance(prog, dict):
                    prompts.append(self.prompt_template.build_user_prompt(meta, prog))
                    image_paths.append(img)
                    task_pos.append(pos)
                    task_prog.append(prog)

        n_fig = len({p for p in task_pos})
        self.logger.info(f"Stage 8 (RL) verifying {len(prompts)} programs over {n_fig} figures "
                         f"(model={getattr(self.llm_serving, 'model_name', '?')}).")

        responses: List[Optional[str]] = []
        if image_paths:
            responses = call_with_retry(
                lambda: self.llm_serving.generate_from_input_one_image(
                    image_paths=image_paths, text_prompts=prompts, system_prompt=system_prompt,
                    timeout=self.request_timeout,
                    json_schema=schema if self.use_strict_schema else None,
                ),
                n_inputs=len(image_paths), logger=self.logger, stage="Stage 8 (RL)",
            )

        seen_rows = set()
        for pos, prog, resp in zip(task_pos, task_prog, responses):
            seen_rows.add(pos)
            verdict = extract_json(resp, default={}) if resp is not None else {}
            result = self._judge_program(prog, verdict)
            if result["kept"]:
                out = dict(prog)
                out["verification"] = result
                kept_programs[pos].append(out)

        n_kept = 0
        total = 0
        for pos in range(len(df)):
            if pos not in seen_rows:
                continue
            if kept_programs[pos]:
                drops[pos] = False
                reasons[pos] = "ok"
                n_kept += 1
                total += len(kept_programs[pos])
            else:
                reasons[pos] = "all-programs-failed-verify"

        df[output_programs_key] = kept_programs
        df[output_drop_key] = drops
        df[output_reason_key] = reasons
        out_path = storage.write(df)
        self.logger.info(f"Stage 8 (RL) done: {n_kept}/{len(df)} figures kept, {total} verified "
                         f"programs. output={out_path}")
        return output_programs_key
