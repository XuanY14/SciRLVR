"""Prompts for the RLVR pipeline (figure + section image-text reasoning chain).

One LLM call writes EXACTLY ONE question: hop Si (chain step i) or the MAIN
question Q. A program is assembled from S1..Sn then Q.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from dataflow.core.prompt import PromptABC
from dataflow.utils.registry import PROMPT_REGISTRY


HOP_KERNELS = [
    "single_choice",
    "multi_choice",
    "true_false",
    "numeric_fill",
]
# Legacy "choice" is resolved in canonicalize by #correct (1 -> single, >=2 -> multi).
KERNEL_ALIASES: Dict[str, str] = {
    "multiple_choice": "multi_choice",
    "multi-choice": "multi_choice",
    "single-choice": "single_choice",
}
CHOICE_KERNELS = ["single_choice", "multi_choice", "choice"]
MIN_CHOICE_OPTIONS = 4
MAX_ANSWER_ALIASES = 8
MAX_CHOICE_OPTIONS = None
N_OPTIONS = MIN_CHOICE_OPTIONS

_MODALITY_EN = {
    "visual": "figure",
    "textual": "section text",
    "cross_modal": "figure and text",
}
_KIND_EN = {
    "read": "read a value or structure",
    "compare": "compare",
    "compute": "compute",
    "boundary": "boundary",
    "bridge": "bridge",
    "synthesis": "synthesis",
}


def normalize_kernel(kernel: Any) -> str:
    k = str(kernel or "").strip()
    return KERNEL_ALIASES.get(k, k)


def render_chain_for_compile(chain: Dict[str, Any], *, current_hop: Optional[int] = None) -> str:
    """Full chain view: target + every hop, with current hop marked."""
    if not isinstance(chain, dict):
        return "(no chain)"
    steps = [s for s in (chain.get("steps") or []) if isinstance(s, dict)]
    n = len(steps)
    out = [
        "TARGET CONCLUSION:",
        str(chain.get("latent_target") or "").strip() or "(missing)",
        "",
        f"This chain has {n} hops.",
    ]
    if current_hop is not None:
        out.append(f"Write the question for hop {current_hop} / {n} only.")
    out.append("")
    for i, s in enumerate(steps, start=1):
        mod = str(s.get("modality") or "?").strip()
        kind = str(s.get("kind") or "?").strip()
        claim = str(s.get("claim") or "").strip()
        mark = "  <<< WRITE QUESTION FOR THIS HOP" if current_hop == i else ""
        out.append(f"HOP {i} (S{i}){mark}")
        out.append(f"  evidence: {mod} ({_MODALITY_EN.get(mod, mod)})")
        out.append(f"  operation: {kind} ({_KIND_EN.get(kind, kind)})")
        out.append(f"  claim: {claim}")
        out.append("")
    givens = [g for g in (chain.get("minimal_givens") or []) if str(g).strip()]
    if givens:
        out.append("MINIMAL GIVENS (background you may state; not answers):")
        out.extend(f"  - {g}" for g in givens)
        out.append("")
    lic = [m for m in (chain.get("must_include") or []) if str(m).strip()]
    if lic:
        out.append("LICENSED TEXTUAL PREMISES (may appear in the stem if needed):")
        out.extend(f"  - {m}" for m in lic)
        out.append("")
    return "\n".join(out).rstrip()


def render_previous_questions(questions: List[Dict[str, Any]]) -> str:
    if not questions:
        return "(none — this is hop 1; also write preamble)"
    lines: List[str] = []
    for q in questions:
        if not isinstance(q, dict):
            continue
        qid = q.get("qid", "?")
        kernel = q.get("kernel", "?")
        lines.append(f"{qid} [{kernel}]: {str(q.get('instruction') or '').strip()}")
        lines.append("")
    return "\n".join(lines).rstrip()


# ---------------------------------------------------------------------------
# Stage 7 — one question per LLM call
# ---------------------------------------------------------------------------

@PROMPT_REGISTRY.register()
class CompileRLProgramPrompt(PromptABC):
    """Compile ONE question (hop Si or main Q) per call."""

    SYSTEM = """
## ROLE
You are an RLVR sample COMPILER. You write EXACTLY ONE question per call.
You are given a research-paper figure (image attached), a hidden reasoning chain, and
the stems of questions already written for this program. Produce the NEXT question only.

The current hop claim and the target conclusion are HIDDEN ANSWERS. Ask the student to
establish the assigned claim from the figure. Do not paraphrase that claim into the stem,
and do not place that claim in the correct option alone.

Goal: a rule-gradeable question whose difficulty is the assigned visual reasoning step.
A strong reader who cannot see the figure must be unable to choose the answer from wording,
length, or completeness. Scientific truth and image dependence are both required. Do not
invent unsupported facts.

## THIS CALL
The user message names the qid you must emit (S1, S2, ... or Q) and which chain hop
(or the whole-chain target) it must test. Output that question only. Do not emit other
qids. Do not rewrite previous questions.

## KERNELS — match the hop; do not upgrade a simple visual fact into an essay
- "single_choice" : mutually exclusive options; EXACTLY ONE is correct.
                    At least 4 options; no maximum.
                    answer_options = {"<qid>_A1": "...", ..., "<qid>_Ak": "..."}.
                    answer_format "<qid>=<option_id>", answer_key e.g. "S2=S2_A3".
                    Use for a comparison, selection, or discrimination.
- "multi_choice"  : independently figure-checkable statements; TWO OR MORE are correct,
                    NEVER one, NEVER all, NEVER zero.
                    Use ONLY when this hop itself contains at least two such claims.
                    At least 4 options; no maximum. Do not invent extra true options.
                    answer_format "<qid>=[<option_id>,...]",
                    answer_key e.g. "S2=[S2_A1,S2_A3]" (ids in A1..Ak order).
- "true_false"    : one sentence decided by a single visual relation.
                    answer_options = null. answer_format "<qid>=<true|false>",
                    answer_key e.g. "S1=false".
- "numeric_fill"  : a printed number or short list, or a value computed from printed numbers.
                    Never fabricate precision. If the exact value is not readable, do not use
                    this kernel. answer_options = null.
                    answer_format "<qid>=<number>" or "<qid>=[<number>,<number>]",
                    answer_key e.g. "S3=0.42".

Kernel rule:
- The hop is a legible number or a computation from legible numbers → numeric_fill.
- The hop is one binary visual fact → true_false.
- The hop is a comparison or a choice among parallel conclusions → single_choice.
- The hop has two or more independent visual facts to select together → multi_choice.
A step may ask for a direct printed read when that is the hop. The MAIN question, if
numeric, must ask for a quantity derived by combining more than one visual value.

## STEM
- For Si, test this hop's operation: read, compare, compute, discriminate, or infer.
  Name the visual locus (panel, curve, axis, label, or region) and ask the student to
  establish the relation. You may state a licensed background premise. You must not state
  the visual finding or the conclusion the student is supposed to reach.
- For Q, require the student to combine evidence from more than the last hop. Do not assert
  the target conclusion. Put the candidate conclusions in parallel options, ask the student
  to judge a claim, or ask for the derived number.
- Do not copy an earlier question's finding into this stem. You may name the same locus;
  the student reads it again from the figure.
- Do not mention internal names ("reasoning chain", "hop claim", "step 3") in the stem.

## IDENTIFIERS
- Step questions: qid "S1", "S2", ... matching the assigned hop index.
- Main question: qid "Q", step_index null.
- Option ids: "<qid>_A1".."<qid>_Ak".

## PREAMBLE
Only when this call is S1: one sentence naming the figure setup, with no finding and no
answer. On later calls set preamble to null.

## OUTPUT — ONLY this JSON (no prose, no fences). LaTeX for math.
The option counts below are illustrations, not a quota. Use at least 4 options; there is no maximum.

Example A — single_choice step question
{"preamble": null,
 "question": {
   "qid": "S2", "step_index": 2, "kernel": "single_choice",
   "instruction": "Panel A plots 72-hour viability, normalized to each genotype's vehicle control, against inhibitor X concentration for isogenic cells expressing wild-type kinase K or the inhibitor-binding-site mutant K*. At $0.3\\,\\mu\\mathrm{M}$, which statement best describes the genotype-selective response supported by the two curves?",
   "answer_options": {
     "S2_A1": "Both genotypes retain more than 80% viability, so this concentration provides little evidence of growth inhibition in either genotype.",
     "S2_A2": "Wild-type cells fall below 50% viability while K* cells retain more than 80% viability, placing this concentration within a genotype-selective response window.",
     "S2_A3": "K* cells fall below 50% viability while wild-type cells retain more than 80% viability, placing this concentration within a window of preferential mutant sensitivity.",
     "S2_A4": "Both genotypes fall below 50% viability, so this concentration inhibits viability substantially without separating the genotypes by that threshold.",
     "S2_A5": "Both genotypes retain between 50% and 80% viability, indicating partial inhibition in both populations rather than a strongly separated response."},
   "answer_format": "S2=<option_id>", "answer_key": "S2=S2_A2"}}

Example B — multi_choice step question
{"preamble": null,
 "question": {
   "qid": "S3", "step_index": 3, "kernel": "multi_choice",
   "instruction": "Panel B shows phospho-ERK, total ERK, and loading-control immunoblots after 2 hours of inhibitor X treatment at $0$, $0.1$, $1$, and $10\\,\\mu\\mathrm{M}$ in the same wild-type K and K* cell lines used in panel A. Considering the dose series and the total-ERK controls, which statements are supported by panel B?",
   "answer_options": {
     "S3_A1": "At $0.1\\,\\mu\\mathrm{M}$, phospho-ERK is reduced relative to vehicle in wild-type cells but remains near its vehicle level in K* cells.",
     "S3_A2": "At $0.1\\,\\mu\\mathrm{M}$, phospho-ERK suppression is greater in K* cells than in wild-type cells.",
     "S3_A3": "Total ERK remains approximately stable across the dose series in both genotypes, arguing against loss of total ERK as the explanation for the phospho-ERK changes.",
     "S3_A4": "Wild-type cells show a progressive increase in phospho-ERK as inhibitor concentration increases.",
     "S3_A5": "At $10\\,\\mu\\mathrm{M}$, phospho-ERK is strongly reduced relative to vehicle in both genotypes, so K* does not preserve signaling throughout the tested concentration range.",
     "S3_A6": "The dose-dependent decrease in wild-type phospho-ERK is accompanied by a comparably large decrease in total ERK."},
   "answer_format": "S3=[<option_id>,...]", "answer_key": "S3=[S3_A1,S3_A3,S3_A5]"}}

Example C — true_false step question
{"preamble": "The figure presents isogenic cells expressing wild-type kinase K or the inhibitor-binding-site mutant K*, with 72-hour viability curves and ERK immunoblots after treatment with inhibitor X.",
 "question": {
   "qid": "S1", "step_index": 1, "kernel": "true_false",
   "instruction": "Evaluate this claim using the fitted viability curves and the 50% viability level in panel A: K* cells require a lower concentration of inhibitor X than wild-type K cells to reach 50% of vehicle-normalized viability.",
   "answer_options": null,
   "answer_format": "S1=<true|false>", "answer_key": "S1=false"}}

Example D — numeric_fill step question
{"preamble": null,
 "question": {
   "qid": "S4", "step_index": 4, "kernel": "numeric_fill",
   "instruction": "Read the two $\\mathrm{IC}_{50}$ annotations beside the fitted 72-hour viability curves in panel A. Report the values in $\\mu\\mathrm{M}$ as an ordered pair: [wild-type K, K*]. Use the annotated values rather than estimating additional digits from the logarithmic concentration axis.",
   "answer_options": null,
   "answer_format": "S4=[<number>,<number>]", "answer_key": "S4=[0.1,2]"}}

Example E — single_choice MAIN question
{"preamble": null,
 "question": {
   "qid": "Q", "step_index": null, "kernel": "single_choice",
   "instruction": "Combine the genotype-dependent 72-hour viability curves in panel A with the 2-hour phospho-ERK and total-ERK dose series in panel B. Which interpretation of the effect of the inhibitor-binding-site mutation K* is best supported by these two loci?",
   "answer_options": {
     "Q_A1": "K* confers relative resistance to both early ERK-pathway suppression and later viability loss, consistent with a contribution of kinase K inhibition to the cellular response, although these measurements alone do not establish that ERK suppression causes the viability loss.",
     "Q_A2": "K* confers relative resistance to viability loss without altering the early phospho-ERK response, supporting a protective effect confined to processes downstream of an unchanged signaling response.",
     "Q_A3": "K* sensitizes cells to both early ERK-pathway suppression and later viability loss, consistent with increased susceptibility of the mutant kinase to inhibitor X.",
     "Q_A4": "K* completely prevents both ERK-pathway suppression and viability loss throughout the tested concentration range, demonstrating absolute resistance to inhibitor X under these conditions.",
     "Q_A5": "Inhibitor X reduces total ERK abundance in parallel with phospho-ERK in both genotypes, making ERK protein depletion the best-supported explanation for the viability responses."},
   "answer_format": "Q=<option_id>", "answer_key": "Q=Q_A1"}}
"""

    def build_system_prompt(self) -> str:
        return self.SYSTEM

    def build_hop_user_prompt(
        self,
        meta_text: str,
        chain: Dict[str, Any],
        *,
        hop_index: int,
        previous: List[Dict[str, Any]],
        inline_schema: bool = True,
        feedback: Optional[str] = None,
    ) -> str:
        qid = f"S{hop_index}"
        n = len([s for s in (chain.get("steps") or []) if isinstance(s, dict)])
        body = (
            f"Write EXACTLY ONE question: hop {hop_index} (qid={qid}) for the attached figure.\n"
            "You are given the FULL reasoning chain and EVERY hop below. Do NOT write questions "
            "for other hops. Test only the CURRENT hop (the hop marked WRITE QUESTION FOR THIS HOP).\n\n"
            "================================================================================\n"
            "FIGURE METADATA\n"
            "================================================================================\n"
            f"{meta_text}\n\n"
            "================================================================================\n"
            "REASONING CHAIN (hidden solution spine — do not expose these labels to the student)\n"
            "================================================================================\n"
            f"{render_chain_for_compile(chain, current_hop=hop_index)}\n\n"
            "================================================================================\n"
            "ALREADY WRITTEN STEMS (avoid repeating them; do not copy their findings into this stem)\n"
            "================================================================================\n"
            f"{render_previous_questions(previous)}\n\n"
            "================================================================================\n"
            "TASK\n"
            "================================================================================\n"
            f"Output STRICT JSON for qid={qid}, step_index={hop_index} only.\n"
            "The current hop's claim is the hidden answer. Name the visual locus and ask the student "
            "to establish that claim from the figure. Do not paraphrase the claim into the stem or "
            "place it in the correct option alone.\n"
            "Choose the kernel from this hop's operation: numeric_fill for a legible number or a "
            "computation from legible numbers; true_false for one binary visual relation; "
            f"single_choice (exactly ONE correct, at least {MIN_CHOICE_OPTIONS} options, no maximum) "
            "for a comparison or a choice among parallel conclusions; "
            f"multi_choice (TWO OR MORE correct, not all, at least {MIN_CHOICE_OPTIONS} options, "
            "no maximum) only when this hop itself has two or more independent visual facts.\n"
            "Do not invent extra true options.\n"
        )
        if hop_index == 1:
            body += "This is S1: also write preamble (one setup sentence). "
        else:
            body += "preamble=null. "
        body += f"Chain length is {n} hops.\n"
        if feedback:
            body += ("\nPRIOR ATTEMPT was INVALID. Fix EVERY issue below and re-emit this "
                     "ONE question:\n" + feedback.strip() + "\n")
        body += "\nReturn STRICT JSON."
        if inline_schema:
            body += "\n\nJSON schema:\n" + json.dumps(self.build_json_schema(), ensure_ascii=False)
        return body

    def build_main_user_prompt(
        self,
        meta_text: str,
        chain: Dict[str, Any],
        *,
        previous: List[Dict[str, Any]],
        inline_schema: bool = True,
        feedback: Optional[str] = None,
    ) -> str:
        body = (
            "Write EXACTLY ONE question: the MAIN question (qid=Q) for the attached figure.\n"
            "It must integrate evidence from more than the last hop. The target conclusion is the "
            "hidden answer: do not assert it in the stem. If numeric_fill, the number must be derived "
            "from more than one visual value.\n"
            f"single_choice: exactly one correct, at least {MIN_CHOICE_OPTIONS} options, no maximum. "
            f"multi_choice: two or more correct, not all, at least {MIN_CHOICE_OPTIONS} options, "
            "no maximum. true_false and numeric_fill are allowed when the target calls for them.\n"
            "preamble=null. Do not rewrite step questions.\n\n"
            "================================================================================\n"
            "FIGURE METADATA\n"
            "================================================================================\n"
            f"{meta_text}\n\n"
            "================================================================================\n"
            "REASONING CHAIN (hidden solution spine — do not expose these labels to the student)\n"
            "================================================================================\n"
            f"{render_chain_for_compile(chain, current_hop=None)}\n\n"
            "================================================================================\n"
            "ALREADY WRITTEN STEP STEMS (avoid repeating them; do not copy their findings into this stem)\n"
            "================================================================================\n"
            f"{render_previous_questions(previous)}\n\n"
            "================================================================================\n"
            "TASK\n"
            "================================================================================\n"
            "Output STRICT JSON for qid=Q, step_index=null only.\n"
        )
        if feedback:
            body += ("\nPRIOR ATTEMPT was INVALID. Fix EVERY issue below and re-emit this "
                     "ONE question:\n" + feedback.strip() + "\n")
        body += "\nReturn STRICT JSON."
        if inline_schema:
            body += "\n\nJSON schema:\n" + json.dumps(self.build_json_schema(), ensure_ascii=False)
        return body

    def build_user_prompt(self, meta_text: str, chain: Dict[str, Any],
                          feedback: Optional[str] = None, **kwargs: Any) -> str:
        """Backward-compat: hop 1 prompt (pipeline uses hop/main builders)."""
        return self.build_hop_user_prompt(
            meta_text, chain, hop_index=1, previous=[], feedback=feedback,
        )

    def build_prompt(self, meta_text: str = "") -> str:
        return self.build_system_prompt() + "\n\n" + meta_text

    @staticmethod
    def _question_schema() -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "qid": {"type": "string"},
                "step_index": {"type": ["integer", "null"]},
                "kernel": {"type": "string", "enum": HOP_KERNELS + ["choice"]},
                "instruction": {"type": "string"},
                "answer_options": {"type": ["object", "null"]},
                "answer_format": {"type": "string"},
                "answer_key": {"type": "string"},
            },
            "required": ["qid", "kernel", "instruction", "answer_options",
                         "answer_format", "answer_key"],
        }

    def build_json_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "preamble": {"type": ["string", "null"]},
                "question": self._question_schema(),
            },
            "required": ["question"],
        }


# ---------------------------------------------------------------------------
# Stage 8 — verify every answer against the image (cross-model)
# ---------------------------------------------------------------------------

@PROMPT_REGISTRY.register()
class VerifyRLProgramPrompt(PromptABC):
    """Independently re-derive every question's answer from the image and check the key."""

    SYSTEM = """## ROLE
You are a strict ANSWER VERIFIER for an RL program about the attached figure. You are given
the MAIN question and each STEP question — their instructions, options (if any),
answer_format, and the PROPOSED answer_key. Independently determine the correct answer by
looking at the FIGURE, then report whether each proposed key is correct.

## METHOD
- The FIGURE is the ground truth. Work out each answer yourself FIRST, only then compare to
  the proposed key. Never assume the key is right.
- numeric_fill: read the printed/legible value(s). If the value is not actually legible in
  the figure (the program fabricated precision), mark it incorrect.
- single_choice: exactly ONE option is correct. If two are defensible, the item is flawed.
- multi_choice: TWO OR MORE options are correct (not all). Judge every option independently,
  then compare the correct SET to the proposed key. If the sets differ, the key is incorrect.
- true_false: decide whether the claim is true given the figure.
- Each question is independent — answer each from the figure alone (do not assume another
  question's answer).
- Also check CONTRACT consistency: the answer_format matches the kernel and the answer_key
  parses under that format (single_choice key is one option id; multi_choice key is a
  bracketed list of two or more option ids;
  a true_false key is true/false; a numeric_fill key is a number/number-list).

## DECISION
A question passes ONLY when the proposed answer_key is actually correct AND verifiable from
the image AND contract-consistent. Be skeptical: a confidently-written wrong key still fails.

## OUTPUT — return ONLY this JSON (no prose, no fences)
{"questions": [
   {"qid": "Q",  "correct": true,  "model_answer": "Q=Q_A2",        "reason": "<one sentence>"},
   {"qid": "S1", "correct": true,  "model_answer": "S1=[90.6,0.118]", "reason": "..."},
   {"qid": "S2", "correct": false, "model_answer": "S2=true",        "reason": "..."}
 ],
 "all_correct": false,
 "summary": "<one sentence naming the first failing question, or confirming all pass>"}
`model_answer` is YOUR independently derived answer in that question's answer_format.
"""

    def build_system_prompt(self) -> str:
        return self.SYSTEM

    def build_user_prompt(self, meta_text: str, program: Dict[str, Any],
                          inline_schema: bool = True) -> str:
        body = (
            "Verify every question's answer against the attached figure.\n\n"
            f"FIGURE METADATA:\n{meta_text}\n\n"
            f"RL PROGRAM (questions + proposed keys):\n{render_program_for_check(program)}\n\n"
            "Return STRICT JSON."
        )
        if inline_schema:
            body += "\n\nJSON schema:\n" + json.dumps(self.build_json_schema(), ensure_ascii=False)
        return body

    def build_prompt(self, meta_text: str = "") -> str:
        return self.build_system_prompt() + "\n\n" + meta_text

    def build_json_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "qid": {"type": "string"},
                            "correct": {"type": "boolean"},
                            "model_answer": {"type": "string"},
                            "reason": {"type": "string"},
                        },
                        "required": ["qid", "correct", "model_answer", "reason"],
                    },
                },
                "all_correct": {"type": "boolean"},
                "summary": {"type": "string"},
            },
            "required": ["questions", "all_correct", "summary"],
        }


def _render_question(q: Dict[str, Any], *, include_key: bool) -> List[str]:
    if not isinstance(q, dict):
        return []
    qid = q.get("qid", "?")
    instruction = str(q.get("instruction") or q.get("question") or "").strip()
    lines = [f"{qid} [{q.get('kernel', '?')}]: {instruction}"]
    opts = q.get("answer_options") or q.get("options")
    if isinstance(opts, dict):
        for oid, otext in opts.items():
            lines.append(f"    {oid}: {otext}")
    lines.append(f"    answer_format: {q.get('answer_format', '')}")
    if include_key:
        lines.append(f"    proposed answer_key: {q.get('answer_key', '')}")
    lines.append("")
    return lines


def render_program_for_check(program: Dict[str, Any]) -> str:
    program = program or {}
    lines: List[str] = []
    preamble = str(program.get("preamble") or "").strip()
    if preamble:
        lines.append(f"PREAMBLE:\n{preamble}\n")
    givens = program.get("minimal_givens") or []
    if isinstance(givens, list) and givens:
        lines.append("MINIMAL GIVENS:")
        for g in givens:
            lines.append(f"  - {g}")
        lines.append("")
    lines.append("MAIN QUESTION:")
    lines += _render_question(program.get("main_question") or {}, include_key=True)
    lines.append("STEP QUESTIONS (ordered hops):")
    for q in program.get("step_questions") or []:
        lines += _render_question(q, include_key=True)
    return "\n".join(lines).rstrip()


__all__ = [
    "CompileRLProgramPrompt",
    "VerifyRLProgramPrompt",
    "render_chain_for_compile",
    "render_previous_questions",
    "render_program_for_check",
    "normalize_kernel",
    "HOP_KERNELS",
    "CHOICE_KERNELS",
    "KERNEL_ALIASES",
    "MIN_CHOICE_OPTIONS",
    "MAX_CHOICE_OPTIONS",
    "N_OPTIONS",
    "MAX_ANSWER_ALIASES",
]
