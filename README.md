# SciRLVR-265K

[Dataset on Hugging Face](https://huggingface.co/datasets/XuY14/SciRLVR-265K) · [Test split](https://huggingface.co/datasets/XuY14/SciRLVR-265K/viewer/questions/test)

## Overview

The [DataFlow](https://github.com/OpenDCAI/DataFlow) pipeline pairs each scientific figure with the passage that discusses it. It links visual observations to the authors' reasoning and generates a main question, supporting questions, and an answer key for each.

[![SciRLVR question synthesis pipeline](assets/method.png)](assets/method.png)

[Prompts](prompts/) · [Figure credits](assets/credits.md)

## Usage

### Installation

```bash
git clone https://github.com/XuanY14/SciRLVR-265K.git
cd SciRLVR-265K
python -m pip install -r requirements.txt
```

### Extract figures from PDFs

For a paper at `pdfs/physics/paper01.pdf`, create `data/pdf_input.jsonl` with one record per paper. The following example uses the bundled [UniParser client](UniParser-Tools/) to parse the PDF.

```bash
mkdir -p data
echo '{"domain":"physics","stem":"paper01"}' > data/pdf_input.jsonl
export UNIPARSER_API_KEY="your-uniparser-key"
python run_pipeline.py --entry ./data/pdf_input.jsonl \
  --pdf-root ./pdfs --json-root ./pdf_parser \
  --output ./figures --parse-pdfs
```

If you already have `pdf_parser/physics/paper01.json`, omit `--parse-pdfs` and the API key.

### Prepare figure records

The [sampler](tools/sample_capfig_entries.py) selects up to ten figures in this example. Each record includes the image path, caption, and corresponding section text.

```bash
python tools/sample_capfig_entries.py \
  --image-caption-root ./figures \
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
