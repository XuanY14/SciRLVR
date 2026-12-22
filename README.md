# SciRLVR-265K

[**Dataset on Hugging Face**](https://huggingface.co/datasets/XuY14/SciRLVR-265K)

SciRLVR-265K contains 265,785 verifiable questions grouped into 39,116 multi-hop sets from 6,281 research papers across 13 disciplines. The benchmark comprises 400 main questions from separate papers.

This repository contains the synthesis pipeline. To work with the released questions and figures, follow the download instructions on the dataset page. To synthesize new examples, supply your own figure and text records as described below.

## Synthesis code

This directory follows the DataFlow-DP layout. Pipelines, operators, prompts, and helpers live at the repo root. Run the scripts in `pipelines/` directly. Model calls use DataFlow API serving: `dataflow.serving.api_vlm_serving_openai.APIVLMServing_openai` and `dataflow.serving.APILLMServing_request`.

```
operators/    DataFlow operators
pipelines/    BatchedPipelineABC pipelines
prompts/      PromptABC prompts
utils/        section splitting and UniParser path helpers
data/         input jsonl
tools/        sampling and input jsonl builders
```

## Stages

0. Load each figure and its section text
1. Figure admission filter
2. Visual evidence
3. Image reasoning chain
4. Section reasoning assets
5. Section reasoning chain
6. Fuse into image-text reasoning chains
7. Compile each chain into 1 main question and one question per step
8. Answer verification. The example below skips this stage with `--no-verify`. Remove that flag and set `DF_VERIFY_MODEL_NAME` to enable it.
9. Write `rl_dataset.jsonl`

The released data uses the default compiler: single choice, multi choice, true/false, and numeric fill. Each figure keeps at most 3 chains and 4 programs. Choice questions have at least 4 options.

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
export DF_API_KEY=...
export DF_API_URL=https://your-endpoint/v1
export DF_MODEL_NAME=your-vlm-model
PYTHONPATH=. python pipelines/figure_section_rl_pipeline.py \
  --entry ./data/reasoning_input.jsonl \
  --output ./outputs/reasoning_rl \
  --cache ./cache_reasoning_rl \
  --api-url "$DF_API_URL" \
  --compile-model "$DF_MODEL_NAME" \
  --no-verify
```

Each input jsonl row is one figure, with the same fields as `tools/sample_capfig_entries.py`. Sample Cap.Fig figure-caption directories with that script first. Stage models can be set separately with `--filter-model`, `--compile-model`, and the other model flags. The verifier model can also be set with `DF_VERIFY_MODEL_NAME`.
