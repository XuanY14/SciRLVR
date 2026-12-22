[![SciRLVR-265K: A Dataset of Verifiable Multi-Hop Questions for Reinforcement Learning in Multimodal Scientific Reasoning](assets/cover.png)](assets/cover.png)

<p align="center">
  <a href="https://huggingface.co/datasets/XuY14/SciRLVR-265K"><b>Hugging Face</b></a> &nbsp; · &nbsp;
  <a href="https://huggingface.co/datasets/XuY14/SciRLVR-265K/viewer/questions/test"><b>400-question test set</b></a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="#results">Results</a> &nbsp; · &nbsp;
  <a href="#synthesis">Synthesis</a>
</p>

**Which reaction pathway has the lower activation barrier?** A peak height is only half the calculation. The model must find the preceding intermediate on each pathway, subtract its energy, and relate the two barriers to the proposed mechanism.

SciRLVR turns arguments like this into linked questions. Each intermediate answer has a key, so a training run can score individual steps as well as the final conclusion.

## Dataset

The training set spans **13 disciplines** and draws on **6,281 papers**. It contains 226,669 supporting questions and 39,116 main questions. The 400 test questions come from 400 additional papers, one question per paper.

[![Question distribution and scientific figures across 13 disciplines](assets/composition.png)](assets/composition.png)

## Quick start

To inspect one complete question set, install `datasets` and run the following example. Streaming reads the first record without downloading the figure archives.

```python
from datasets import load_dataset

sets = load_dataset("XuY14/SciRLVR-265K", "programs", split="train", streaming=True)
record = next(iter(sets))
print(record["image"], record["preamble"])
for question in [*record["hops"], record]:
    print(question["qid"], question["question"], question["options"])
    print(question["answer_key"])
```

[Load a test question with its image](https://huggingface.co/datasets/XuY14/SciRLVR-265K#open-a-test-example) · [Download all files](https://huggingface.co/datasets/XuY14/SciRLVR-265K/tree/main/data) · [Browse the training sets](https://huggingface.co/datasets/XuY14/SciRLVR-265K/viewer/programs/train)

## Results

All three models improved in each of the 13 disciplines. At evaluation time the models saw the main question and its figure without the supporting questions.

| Model | In-domain accuracy | Gain (pp) | External mean | Gain (pp) |
|:--|--:|--:|--:|--:|
| Qwen3-VL-4B-Instruct | 34.0 → **50.5** | +16.5 | 67.2 → **69.6** | +2.4 |
| Qwen3-VL-8B-Instruct | 52.5 → **65.2** | +12.7 | 69.4 → **71.4** | +2.0 |
| Gemma-3-4B-IT | 38.8 → **69.8** | +31.0 | 48.3 → **50.8** | +2.5 |

Each row compares the same model before and after GSPO training on 16,384 inputs from SciRLVR. Scores are percentages. The external mean weights MMMU-Pro, MathVista, MathVerse, MMBench, ArXivQA, EMMA and RealWorldQA equally.

## Synthesis

[UniParser output and text processing](utils/) → [Evidence extraction](operators/) → [Question generation](prompts/) → [Pipeline](pipelines/figure_section_rl_pipeline.py)

[![Five stages of question synthesis, from source paper to answer keys](assets/method.png)](assets/method.png)

<details>
<summary><strong>Run the pipeline on your own papers</strong></summary>

This directory follows the DataFlow-DP layout. Pipelines, operators, prompts, and helpers live at the repo root. Run the scripts in `pipelines/` directly. Model calls use DataFlow API serving: `dataflow.serving.api_vlm_serving_openai.APIVLMServing_openai` and `dataflow.serving.APILLMServing_request`.

```
operators/    DataFlow operators
pipelines/    BatchedPipelineABC pipelines
prompts/      PromptABC prompts
utils/        section splitting and UniParser path helpers
data/         input jsonl
tools/        sampling and input jsonl builders
```

### Stages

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

### Install

```bash
pip install -r requirements.txt
```

### Run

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

</details>

## Worked example

In the chemistry example, the two barriers are **32.1 − 17.0 = 15.1** and **9.0 − 2.7 = 6.3 kcal/mol**. The main question asks what the lower barrier implies for the role of the dinuclear pathway. The cover illustrates the barrier heights schematically.

[![Six linked inferences about competing reaction pathways and the main question](assets/case.png)](assets/case.png)

[Figure sources and licenses](assets/credits.md) · [Data format](https://huggingface.co/datasets/XuY14/SciRLVR-265K/blob/main/data/README.md) · [Report an issue](https://github.com/XuanY14/SciRLVR-265K/issues)
