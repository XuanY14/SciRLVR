# SciRLVR-265K

**Multi-hop scientific reasoning from research papers**

[Dataset](https://huggingface.co/datasets/XuY14/SciRLVR-265K) · [Training questions](https://huggingface.co/datasets/XuY14/SciRLVR-265K/viewer/questions/train) · [Test set](https://huggingface.co/datasets/XuY14/SciRLVR-265K/viewer/questions/test) · [Synthesis code](https://github.com/XuanY14/SciRLVR-265K) · [Figure credits](https://github.com/XuanY14/SciRLVR-265K/blob/main/assets/credits.md)

SciRLVR pairs scientific figures with questions about the evidence behind a research claim. Each set links intermediate observations to a main question, with a verifiable answer for each step.

| Split | Papers | Figures | Questions |
|:--|--:|--:|--:|
| Train | 6,281 | 13,078 | 265,785 |
| Test | 400 | 400 | 400 |

The training split contains **39,116 question sets** across **13 disciplines**. Each test question comes from a different paper held out from training.

[![Disciplinary composition and examples of scientific figures](assets/composition.png)](assets/composition.png)

## How the questions are built

The pipeline extracts visual observations and textual premises separately, links them into a multi-hop argument, and generates questions with answer keys. It supports single-choice, multiple-select, true/false and numerical answers.

[![From the source paper to a verifiable question set](assets/method.png)](assets/method.png)

## Worked example · Chemistry

Which pathway has the lower activation barrier? The six supporting questions connect energy readings to the structures of the palladium complexes. The main question asks what the computed barriers imply about the competing pathways.

[![Palladium reaction pathways, six inferences and the complete main question](assets/case.png)](assets/case.png)

## Load the questions

```python
from datasets import load_dataset

data = load_dataset("XuY14/SciRLVR-265K", "questions")
train, test = data["train"], data["test"]
print(test[0]["question"], test[0]["options"])
```

| Configuration | Split | Contents |
|:--|:--|:--|
| `questions` (default) | `train`, `test` | Individual questions with `options` and `answer_key` |
| `programs` | `train` | Complete sets with ordered supporting questions in `hops` |
| `benchmark` | `test` | Original 400 questions with letter-based answers |

The default test split preserves the original question text, option order and correct choices. It maps A, B, … to `Q_A1`, `Q_A2`, … to match the training format. Use the [original benchmark](https://huggingface.co/datasets/XuY14/SciRLVR-265K/resolve/main/data/bench/bench.jsonl) for letter-based evaluation. The `image` field is a relative path. Download the figure archives separately.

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
