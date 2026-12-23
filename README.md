# SciRLVR-265K

## Overview

The [DataFlow](https://github.com/OpenDCAI/DataFlow) pipeline pairs each scientific figure with the passage that discusses it. It links visual observations to the authors' reasoning and generates a main question, supporting questions, and an answer key for each.

[![SciRLVR question synthesis pipeline](assets/method.png)](assets/method.png)

[Dataset on Hugging Face](https://huggingface.co/datasets/XuY14/SciRLVR-265K) · [Prompts](prompts/) · [Figure credits](assets/credits.md)

## Usage

### Installation

```bash
git clone https://github.com/XuanY14/SciRLVR-265K.git
cd SciRLVR-265K
python -m pip install -r requirements.txt
```

### Input

Start with parsed papers. Each line of the input JSONL file describes one figure, including its image path, caption, and section text. For papers in the Cap.Fig format, [the sampler](tools/sample_capfig_entries.py) builds this file from a domain directory. For example, if your files are under `/path/to/figures/physics/`, run

```bash
python tools/sample_capfig_entries.py \
  --image-caption-root /path/to/figures \
  --domains physics --n 10 --out-dir ./data
```

### Question synthesis

Set the endpoint and model names for an OpenAI-compatible API. The generation model must accept images.

```bash
export DF_API_URL="https://your-endpoint/v1"
export DF_API_KEY="your-api-key"
export DF_MODEL_NAME="your-generation-model"
export DF_VERIFY_MODEL_NAME="your-verification-model"

PYTHONPATH=. python pipelines/figure_section_rl_pipeline.py \
  --entry ./data/physics_10_reasoning.jsonl \
  --output ./outputs/physics \
  --cache ./cache/physics
```

To skip answer verification, add `--no-verify`. Use a fresh cache directory when changing models or settings.

### Output

Under `outputs/physics/`, `rl_dataset.jsonl` contains one row per question. Use `figures_with_programs.jsonl` to inspect complete question sets and `summary.json` to check how many examples passed each stage.
