"""Image-text reasoning-chain to RLVR pipeline (figure + section).

Stages 0-6 build an image-text reasoning chain. The RL stages then turn each chain
into one main question over the whole chain and one question per reasoning step.
Questions use single choice, multi choice, true/false, or numeric fill.

Stages (chained inside one ``BatchedPipelineABC``)::

    Stage 0  LoadFiguresOp            normalize figure rows + attach section text
    Stage 1  FigureFilterOp           VLM: drop low-quality / VQA-unfit figures
    Stage 2  VisualEvidenceOp         VLM: visual evidence (vis+rels)
    Stage 3  ImageChainOp             VLM: image reasoning chain
    Stage 4  SectionAssetOp           text-LLM: section reasoning assets
    Stage 5  SectionChainOp           text-LLM: section reasoning chain
    Stage 6  InduceChainsOp           VLM: fuse -> N image-text reasoning chains
    Stage 7  CompileRLProgramOp       VLM: chain -> main question + one sub-question per step
    Stage 8  VerifyRLProgramOp        cross-model VLM: re-derive + check every answer
    Stage 9  RLHopPostprocessOp       flatten -> rl_dataset.jsonl + summary

Each VLM serving instance is used in exactly one stage (filter / visual / image-chain /
fuse / compile / verify) to avoid the framework's between-stage client-close issue.

Example::

    export DF_API_KEY=...
    export DF_API_URL=https://your-endpoint/v1
    export DF_MODEL_NAME=your-vlm-model
    python pipelines/figure_section_rl_pipeline.py \\
        --entry ./data/reasoning_input.jsonl \\
        --output ./reasoning_rl_output --batch-size 5
"""

from __future__ import annotations

import argparse
import hashlib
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
)
from operators.rl_hop import (
    CompileRLProgramOp,
    VerifyRLProgramOp,
    RLHopPostprocessOp,
)
from prompts.reasoning_vqa import (
    FigureFilterPrompt,
    VisualEvidencePrompt,
    ImageChainPrompt,
    SectionAssetPrompt,
    SectionChainPrompt,
    InduceChainsPrompt,
)
from prompts.rl_hop import (
    CompileRLProgramPrompt,
    VerifyRLProgramPrompt,
)

DEFAULT_API_URL = os.environ.get("DF_API_URL") or ""
DEFAULT_MODEL = os.environ.get("DF_MODEL_NAME") or ""
DEFAULT_VERIFY_MODEL = os.environ.get("DF_VERIFY_MODEL_NAME") or DEFAULT_MODEL
DEFAULT_OUTPUT = str(_REPO_ROOT / "reasoning_rl_output")
DEFAULT_CACHE = str(_REPO_ROOT / "reasoning_rl_cache")


class FigureSectionRLPipeline(BatchedPipelineABC):
    def __init__(
        self,
        entry_file_name: str,
        output_dir: str = None,
        cache_path: str = None,
        images_base_dir: str = None,
        api_url: str = DEFAULT_API_URL,
        api_key_env: str = "DF_API_KEY",
        filter_model: str = DEFAULT_MODEL,
        visual_model: str = DEFAULT_MODEL,
        image_chain_model: str = DEFAULT_MODEL,
        section_model: str = DEFAULT_MODEL,
        fuse_model: str = DEFAULT_MODEL,
        compile_model: str = DEFAULT_MODEL,
        verify_model: str = DEFAULT_VERIFY_MODEL,
        # concurrency
        filter_max_workers: int = 4,
        visual_max_workers: int = 4,
        section_max_workers: int = 4,
        fuse_max_workers: int = 2,
        compile_max_workers: int = 2,
        verify_max_workers: int = 2,
        # timeouts
        filter_timeout: int = 900,
        visual_timeout: int = 900,
        section_timeout: int = 600,
        fuse_timeout: int = 1500,
        compile_timeout: int = 1800,
        verify_timeout: int = 1500,
        # knobs
        n_chains: int = 3,
        max_programs_per_figure: int = 4,
        fuse_min_steps: int = 5,
        fuse_max_attempts: int = 3,
        compile_max_attempts: int = 3,
        compile_min_steps: int = 2,
        filter_min_score: float = 0.5,
        run_filter: bool = True,
        verify_min_pass_fraction: float = 1.0,
        run_verify: bool = True,
        use_strict_schema: bool = False,
        from_chains: bool = False,
    ) -> None:
        super().__init__()
        namespace = ""
        if from_chains and (output_dir is None or cache_path is None):
            entry = Path(entry_file_name)
            fingerprint = hashlib.sha256()
            with entry.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    fingerprint.update(block)
            namespace = f"{entry.stem}_chains_default_{fingerprint.hexdigest()[:12]}"
        output_dir = output_dir or str(Path(DEFAULT_OUTPUT) / namespace)
        cache_path = cache_path or str(Path(DEFAULT_CACHE) / namespace)
        self.from_chains = from_chains
        self.run_filter = bool(run_filter)
        self.run_verify = bool(run_verify)
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        self.storage = BatchedFileStorage(
            first_entry_file_name=entry_file_name,
            cache_path=cache_path,
            cache_type="jsonl",
        )

        text_api_url = api_url.rstrip("/") + "/chat/completions"

        # ---- servings (each VLM instance used in exactly one stage) -------
        if not self.from_chains:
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
        self.llm_compile = APIVLMServing_openai(
            api_url=api_url, key_name_of_api_key=api_key_env,
            model_name=compile_model, max_workers=compile_max_workers,
            timeout=compile_timeout, temperature=0.2,
        )
        self.llm_verify = APIVLMServing_openai(
            api_url=api_url, key_name_of_api_key=api_key_env,
            model_name=verify_model, max_workers=verify_max_workers,
            timeout=verify_timeout, temperature=0.0,
        )

        # ---- operators ---------------------------------------------------
        if not self.from_chains:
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
        self.compile_hop = CompileRLProgramOp(
            llm_serving=self.llm_compile, prompt_template=CompileRLProgramPrompt(),
            images_base_dir=images_base_dir, max_programs_per_figure=max_programs_per_figure,
            max_attempts=compile_max_attempts, min_steps=compile_min_steps,
            request_timeout=compile_timeout, use_strict_schema=use_strict_schema,
        )
        self.verify_hop = VerifyRLProgramOp(
            llm_serving=self.llm_verify, prompt_template=VerifyRLProgramPrompt(),
            images_base_dir=images_base_dir, min_pass_fraction=verify_min_pass_fraction,
            request_timeout=verify_timeout, use_strict_schema=use_strict_schema,
        )
        self.postprocess = RLHopPostprocessOp(
            output_dir=self.output_dir, images_base_dir=images_base_dir,
        )

    def forward(self):
        if not self.from_chains:
            self.loader.run(storage=self.storage.step())
            if self.run_filter:
                self.figure_filter.run(storage=self.storage.step())
            self.visual_evidence.run(storage=self.storage.step())
            self.image_chain.run(storage=self.storage.step())
            self.section_asset.run(storage=self.storage.step())
            self.section_chain.run(storage=self.storage.step())
            self.fuse_chain.run(storage=self.storage.step())
        self.compile_hop.run(storage=self.storage.step())
        if self.run_verify:
            self.verify_hop.run(storage=self.storage.step())
            self.postprocess.run(
                storage=self.storage.step(),
                input_programs_key="verified_programs", input_drop_key="verify_drop_figure",
            )
        else:
            self.postprocess.run(
                storage=self.storage.step(),
                input_programs_key="rl_programs", input_drop_key="compile_drop_figure",
            )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--entry", required=True, help="figure-level input .jsonl")
    p.add_argument("--from-chains", action="store_true", help="entry is a Stage 6 figure JSONL with reasoning_chains; start at compilation")
    p.add_argument("--output", help="output directory")
    p.add_argument("--cache", help="DataFlow cache for this run; use a fresh directory when changing models or settings")
    p.add_argument("--images-base-dir", default=None)
    p.add_argument("--api-url", default=DEFAULT_API_URL)
    p.add_argument("--api-key-env", default="DF_API_KEY")
    p.add_argument("--filter-model", default=DEFAULT_MODEL)
    p.add_argument("--visual-model", default=DEFAULT_MODEL)
    p.add_argument("--image-chain-model", default=DEFAULT_MODEL)
    p.add_argument("--section-model", default=DEFAULT_MODEL)
    p.add_argument("--fuse-model", default=DEFAULT_MODEL)
    p.add_argument("--compile-model", default=DEFAULT_MODEL)
    p.add_argument("--verify-model", default=DEFAULT_VERIFY_MODEL)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--n-chains", type=int, default=3,
                   help="distinct reasoning chains per figure (=> up to this many RL programs)")
    p.add_argument("--max-programs-per-figure", type=int, default=4)
    p.add_argument("--fuse-min-steps", type=int, default=5)
    p.add_argument("--fuse-max-attempts", type=int, default=3)
    p.add_argument("--compile-max-attempts", type=int, default=3,
                   help="re-compile attempts before dropping a chain that fails the contract")
    p.add_argument("--compile-min-steps", type=int, default=2,
                   help="minimum step sub-questions required per program")
    p.add_argument("--filter-min-score", type=float, default=0.5)
    p.add_argument("--no-filter", action="store_true")
    p.add_argument("--verify-min-pass-fraction", type=float, default=1.0,
                   help="fraction of STEP questions that must verify (main must always pass)")
    p.add_argument("--no-verify", action="store_true",
                   help="skip Stage 8 answer verification")
    p.add_argument("--use-strict-schema", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--visual-max-workers", type=int, default=4)
    p.add_argument("--section-max-workers", type=int, default=4)
    p.add_argument("--fuse-max-workers", type=int, default=2)
    p.add_argument("--compile-max-workers", type=int, default=2)
    p.add_argument("--verify-max-workers", type=int, default=2)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if not args.api_url:
        print("[figure_section_rl] --api-url or DF_API_URL is empty.", file=sys.stderr)
        sys.exit(1)
    if not args.compile_model:
        print("[figure_section_rl] --compile-model or DF_MODEL_NAME is empty.", file=sys.stderr)
        sys.exit(1)
    if not os.environ.get(args.api_key_env):
        print(f"[figure_section_rl] ${args.api_key_env} is empty. "
              f"export {args.api_key_env}=<your-api-key>", file=sys.stderr)
        sys.exit(1)

    pipe = FigureSectionRLPipeline(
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
        compile_model=args.compile_model,
        verify_model=args.verify_model,
        visual_max_workers=args.visual_max_workers,
        section_max_workers=args.section_max_workers,
        fuse_max_workers=args.fuse_max_workers,
        compile_max_workers=args.compile_max_workers,
        verify_max_workers=args.verify_max_workers,
        n_chains=args.n_chains,
        max_programs_per_figure=args.max_programs_per_figure,
        fuse_min_steps=args.fuse_min_steps,
        fuse_max_attempts=args.fuse_max_attempts,
        compile_max_attempts=args.compile_max_attempts,
        compile_min_steps=args.compile_min_steps,
        filter_min_score=args.filter_min_score,
        run_filter=not args.no_filter,
        verify_min_pass_fraction=args.verify_min_pass_fraction,
        run_verify=not args.no_verify,
        use_strict_schema=args.use_strict_schema,
        from_chains=args.from_chains,
    )
    pipe.compile()
    pipe.forward(batch_size=args.batch_size, resume_from_last=not args.no_resume)
