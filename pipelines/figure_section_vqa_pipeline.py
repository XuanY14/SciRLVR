"""Image-text reasoning-chain VQA pipeline (figure + section).

Builds an image-text reasoning chain over the figure and its section text, then
writes VQA grounded in that chain.

Stages (chained inside one ``BatchedPipelineABC``)::

    Stage 0  LoadFiguresOp            normalize figure rows + attach section text
    Stage 1  FigureFilterOp           VLM: drop low-quality / VQA-unfit figures
    Stage 2  VisualEvidenceOp         VLM: visual evidence (vis+rels) from the image
    Stage 3  ImageChainOp             VLM: image reasoning chain
    Stage 4  SectionAssetOp           text-LLM: reasoning assets from the section
    Stage 5  SectionChainOp           text-LLM: section reasoning chain
    Stage 6  InduceChainsOp           VLM: fuse the two chains -> N image-text chains
                                      (drops shallow chains; retries, else drops figure)
    Stage 7  QARefineOp               per chain: generate -> deterministic-validate ->
                                      cross-model judge -> retry-with-feedback
    Stage 8  ReasoningVQAPostprocessOp flatten -> vqa_dataset.jsonl + summary

The image side runs evidence -> image reasoning chain. The text side runs
assets -> section reasoning chain. The two chains are fused into image-text
reasoning chains. Each QA is generated, validated, and judged in its own call.
A rejected draft is regenerated with the critique as feedback.

Input: a figure-level ``.jsonl`` (one row per figure) built by
``tools/build_reasoning_input.py``.

Example::

    python tools/build_reasoning_input.py --out ./data/reasoning_input.jsonl \\
        --domains 01_mechanical_engineering --limit 5
    export DF_API_KEY=...
    export DF_API_URL=https://your-endpoint/v1
    export DF_MODEL_NAME=your-vlm-model
    python pipelines/figure_section_vqa_pipeline.py \\
        --entry ./data/reasoning_input.jsonl \\
        --output ./reasoning_vqa_output --batch-size 5
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from dataflow.pipeline import BatchedPipelineABC
from dataflow.serving import APILLMServing_request
from dataflow.serving.api_vlm_serving_openai import APIVLMServing_openai
from dataflow.utils.storage import BatchedFileStorage

from operators.reasoning_vqa import (
    LoadFiguresOp,
    FigureFilterOp,
    VisualEvidenceOp,
    ImageChainOp,
    SectionAssetOp,
    SectionChainOp,
    InduceChainsOp,
    VQAGenerateOp,
    QARefineOp,
    ReasoningVQAPostprocessOp,
)
from prompts.reasoning_vqa import (
    FigureFilterPrompt,
    VisualEvidencePrompt,
    ImageChainPrompt,
    SectionAssetPrompt,
    SectionChainPrompt,
    InduceChainsPrompt,
    GenerateQAPrompt,
    JudgeQAPrompt,
)

DEFAULT_API_URL = os.environ.get("DF_API_URL") or ""
DEFAULT_MODEL = os.environ.get("DF_MODEL_NAME") or ""
DEFAULT_VERIFY_MODEL = os.environ.get("DF_VERIFY_MODEL_NAME") or DEFAULT_MODEL
DEFAULT_OUTPUT = str(_REPO_ROOT / "reasoning_vqa_output")
DEFAULT_CACHE = str(_REPO_ROOT / "reasoning_vqa_cache")


class FigureSectionVQAPipeline(BatchedPipelineABC):
    def __init__(
        self,
        entry_file_name: str,
        output_dir: str = DEFAULT_OUTPUT,
        cache_path: str = DEFAULT_CACHE,
        images_base_dir: str = None,
        api_url: str = DEFAULT_API_URL,
        api_key_env: str = "DF_API_KEY",
        filter_model: str = DEFAULT_MODEL,
        visual_model: str = DEFAULT_MODEL,
        image_chain_model: str = DEFAULT_MODEL,
        section_model: str = DEFAULT_MODEL,
        fuse_model: str = DEFAULT_MODEL,
        vqa_model: str = DEFAULT_MODEL,
        verifier_model: str = DEFAULT_VERIFY_MODEL,
        # concurrency
        filter_max_workers: int = 4,
        visual_max_workers: int = 4,
        section_max_workers: int = 4,
        fuse_max_workers: int = 2,
        vqa_max_workers: int = 2,
        verifier_max_workers: int = 2,
        # timeouts
        filter_timeout: int = 900,
        visual_timeout: int = 900,
        section_timeout: int = 600,
        fuse_timeout: int = 1500,
        vqa_timeout: int = 1800,
        verifier_timeout: int = 1500,
        # knobs
        n_chains: int = 3,
        max_qa_per_figure: int = 4,
        fuse_min_steps: int = 5,
        fuse_max_attempts: int = 3,
        filter_min_score: float = 0.5,
        run_filter: bool = True,
        verifier_min_score: float = 0.7,
        verifier_min_kept_qa: int = 1,
        refine_max_attempts: int = 3,
        factual_floor: float = 0.8,
        run_verifier: bool = True,
        use_strict_schema: bool = False,
    ) -> None:
        super().__init__()
        self.run_verifier = bool(run_verifier)
        self.run_filter = bool(run_filter)
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        self.storage = BatchedFileStorage(
            first_entry_file_name=entry_file_name,
            cache_path=cache_path,
            cache_type="jsonl",
        )

        # ---- servings (vision + text) ------------------------------------
        text_api_url = api_url.rstrip("/") + "/chat/completions"

        self.llm_filter = APIVLMServing_openai(
            api_url=api_url, key_name_of_api_key=api_key_env,
            model_name=filter_model, max_workers=filter_max_workers,
            timeout=filter_timeout, temperature=0.0,
        )
        self.llm_visual = APIVLMServing_openai(
            api_url=api_url, key_name_of_api_key=api_key_env,
            model_name=visual_model, max_workers=visual_max_workers,
            timeout=visual_timeout, temperature=0.0,
        )
        # Dedicated instance: the pipeline closes a serving's HTTP client when it
        # switches servings, so a VLM instance must NOT be reused across two
        # non-consecutive stages. image-chain and fuse therefore get separate ones.
        self.llm_image_chain = APIVLMServing_openai(
            api_url=api_url, key_name_of_api_key=api_key_env,
            model_name=image_chain_model, max_workers=fuse_max_workers,
            timeout=fuse_timeout, temperature=0.1,
        )
        self.llm_section = APILLMServing_request(
            api_url=text_api_url, key_name_of_api_key=api_key_env,
            model_name=section_model, max_workers=section_max_workers,
            read_timeout=section_timeout, temperature=0.0,
        )
        self.llm_fuse = APIVLMServing_openai(
            api_url=api_url, key_name_of_api_key=api_key_env,
            model_name=fuse_model, max_workers=fuse_max_workers,
            timeout=fuse_timeout, temperature=0.1,
        )
        self.llm_vqa = APIVLMServing_openai(
            api_url=api_url, key_name_of_api_key=api_key_env,
            model_name=vqa_model, max_workers=vqa_max_workers,
            timeout=vqa_timeout, temperature=0.2,
        )
        self.llm_verifier = APIVLMServing_openai(
            api_url=api_url, key_name_of_api_key=api_key_env,
            model_name=verifier_model, max_workers=verifier_max_workers,
            timeout=verifier_timeout, temperature=0.0,
        )

        # ---- operators ---------------------------------------------------
        self.loader = LoadFiguresOp(images_base_dir=images_base_dir)
        self.figure_filter = FigureFilterOp(
            llm_serving=self.llm_filter, prompt_template=FigureFilterPrompt(),
            images_base_dir=images_base_dir, min_score=filter_min_score,
            request_timeout=filter_timeout, use_strict_schema=use_strict_schema,
        )
        self.visual_evidence = VisualEvidenceOp(
            llm_serving=self.llm_visual, prompt_template=VisualEvidencePrompt(),
            images_base_dir=images_base_dir, request_timeout=visual_timeout,
            use_strict_schema=use_strict_schema,
        )
        self.image_chain = ImageChainOp(
            llm_serving=self.llm_image_chain, prompt_template=ImageChainPrompt(),
            images_base_dir=images_base_dir, request_timeout=fuse_timeout,
            use_strict_schema=use_strict_schema,
        )
        self.section_asset = SectionAssetOp(
            llm_serving=self.llm_section, prompt_template=SectionAssetPrompt(),
            use_strict_schema=use_strict_schema,
        )
        self.section_chain = SectionChainOp(
            llm_serving=self.llm_section, prompt_template=SectionChainPrompt(),
            use_strict_schema=use_strict_schema,
        )
        self.fuse_chain = InduceChainsOp(
            llm_serving=self.llm_fuse, prompt_template=InduceChainsPrompt(n_chains=n_chains),
            images_base_dir=images_base_dir, n_chains=n_chains,
            min_steps=fuse_min_steps, max_attempts=fuse_max_attempts,
            request_timeout=fuse_timeout, use_strict_schema=use_strict_schema,
        )
        # No-verifier (cheap) path: generate only, no judge / refine loop.
        self.vqa_generator = VQAGenerateOp(
            llm_serving=self.llm_vqa, prompt_template=GenerateQAPrompt(),
            images_base_dir=images_base_dir, max_qa_per_figure=max_qa_per_figure,
            request_timeout=vqa_timeout, use_strict_schema=use_strict_schema,
        )
        # Main path: generate -> deterministic-validate -> cross-model judge -> refine.
        # Owns BOTH the generator and the cross-model verifier servings; both are used
        # only inside this stage, so between-stage serving cleanup never closes them.
        self.qa_refine = QARefineOp(
            llm_serving=self.llm_vqa,
            verifier_serving=self.llm_verifier,
            gen_prompt_template=GenerateQAPrompt(),
            judge_prompt_template=JudgeQAPrompt(),
            images_base_dir=images_base_dir,
            max_qa_per_figure=max_qa_per_figure,
            max_attempts=refine_max_attempts,
            min_score=verifier_min_score,
            factual_floor=factual_floor,
            min_kept_qa=verifier_min_kept_qa,
            request_timeout=vqa_timeout,
            use_strict_schema=use_strict_schema,
        )
        self.postprocess = ReasoningVQAPostprocessOp(
            output_dir=self.output_dir, images_base_dir=images_base_dir,
        )

    def forward(self):
        self.loader.run(storage=self.storage.step())
        if self.run_filter:
            self.figure_filter.run(storage=self.storage.step())
        self.visual_evidence.run(storage=self.storage.step())
        self.image_chain.run(storage=self.storage.step())
        self.section_asset.run(storage=self.storage.step())
        self.section_chain.run(storage=self.storage.step())
        self.fuse_chain.run(storage=self.storage.step())
        if self.run_verifier:
            # generate -> validate -> judge -> refine, all in one stage.
            self.qa_refine.run(storage=self.storage.step())
            self.postprocess.run(
                storage=self.storage.step(),
                input_qa_key="verified_qa",
                input_drop_key="verified_drop_figure",
            )
        else:
            self.vqa_generator.run(storage=self.storage.step())
            self.postprocess.run(
                storage=self.storage.step(),
                input_qa_key="qa_items",
                input_drop_key="qa_drop_figure",
            )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--entry", required=True, help="figure-level input .jsonl")
    p.add_argument("--output", default=DEFAULT_OUTPUT)
    p.add_argument("--cache", default=DEFAULT_CACHE)
    p.add_argument("--images-base-dir", default=None,
                   help="Resolves relative image paths (ignored when absolute).")
    p.add_argument("--api-url", default=DEFAULT_API_URL)
    p.add_argument("--api-key-env", default="DF_API_KEY")
    p.add_argument("--filter-model", default=DEFAULT_MODEL)
    p.add_argument("--visual-model", default=DEFAULT_MODEL)
    p.add_argument("--image-chain-model", default=DEFAULT_MODEL)
    p.add_argument("--section-model", default=DEFAULT_MODEL)
    p.add_argument("--fuse-model", default=DEFAULT_MODEL)
    p.add_argument("--vqa-model", default=DEFAULT_MODEL)
    p.add_argument("--verifier-model", default=DEFAULT_VERIFY_MODEL)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--n-chains", type=int, default=3,
                   help="distinct reasoning chains induced per figure (=> up to this many QA)")
    p.add_argument("--max-qa-per-figure", type=int, default=4,
                   help="cap on QA generated per figure (one LLM call each)")
    p.add_argument("--fuse-min-steps", type=int, default=5,
                   help="hidden multi-hop depth bar: chains with fewer steps are dropped "
                        "(not exposed in the prompt)")
    p.add_argument("--fuse-max-attempts", type=int, default=3,
                   help="re-fuse attempts before dropping a figure that yields no deep-enough chain")
    p.add_argument("--filter-min-score", type=float, default=0.5,
                   help="min suitability score to keep a figure (Stage 1)")
    p.add_argument("--no-filter", action="store_true", help="skip the figure admission filter")
    p.add_argument("--verifier-min-score", type=float, default=0.7,
                   help="min judge score to keep a QA (also the refine-loop pass bar)")
    p.add_argument("--refine-max-attempts", type=int, default=3,
                   help="generate->judge->regenerate rounds per chain before giving up")
    p.add_argument("--factual-floor", type=float, default=0.8,
                   help="min judge factual_correctness to keep a QA (hard floor)")
    p.add_argument("--no-verifier", action="store_true",
                   help="skip the judge+refine loop (generate-only, cheap mode)")
    p.add_argument("--use-strict-schema", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--visual-max-workers", type=int, default=4)
    p.add_argument("--section-max-workers", type=int, default=4)
    p.add_argument("--fuse-max-workers", type=int, default=2)
    p.add_argument("--vqa-max-workers", type=int, default=2)
    p.add_argument("--verifier-max-workers", type=int, default=2)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if not args.api_url:
        print("[figure_section_vqa] --api-url or DF_API_URL is empty.", file=sys.stderr)
        sys.exit(1)
    if not args.vqa_model:
        print("[figure_section_vqa] --vqa-model or DF_MODEL_NAME is empty.", file=sys.stderr)
        sys.exit(1)
    if not os.environ.get(args.api_key_env):
        print(f"[figure_section_vqa] ${args.api_key_env} is empty. "
              f"export {args.api_key_env}=<your-api-key>", file=sys.stderr)
        sys.exit(1)

    pipe = FigureSectionVQAPipeline(
        entry_file_name=args.entry,
        output_dir=args.output,
        cache_path=args.cache,
        images_base_dir=args.images_base_dir,
        api_url=args.api_url,
        api_key_env=args.api_key_env,
        filter_model=args.filter_model,
        visual_model=args.visual_model,
        image_chain_model=args.image_chain_model,
        section_model=args.section_model,
        fuse_model=args.fuse_model,
        vqa_model=args.vqa_model,
        verifier_model=args.verifier_model,
        visual_max_workers=args.visual_max_workers,
        section_max_workers=args.section_max_workers,
        fuse_max_workers=args.fuse_max_workers,
        vqa_max_workers=args.vqa_max_workers,
        verifier_max_workers=args.verifier_max_workers,
        n_chains=args.n_chains,
        max_qa_per_figure=args.max_qa_per_figure,
        fuse_min_steps=args.fuse_min_steps,
        fuse_max_attempts=args.fuse_max_attempts,
        filter_min_score=args.filter_min_score,
        run_filter=not args.no_filter,
        verifier_min_score=args.verifier_min_score,
        refine_max_attempts=args.refine_max_attempts,
        factual_floor=args.factual_floor,
        run_verifier=not args.no_verifier,
        use_strict_schema=args.use_strict_schema,
    )
    pipe.compile()
    pipe.forward(batch_size=args.batch_size, resume_from_last=not args.no_resume)
