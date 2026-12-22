"""Caption + section annotation pipeline (Step 02 + Step 03).

Expects a ``.jsonl`` with **one row per PDF** (Step 01 already done — only
``pdf_parser/*.json`` + ``pdfs/*.pdf`` are required).

Example::

    python run_pipeline.py \\
        --entry data/input.10.1002_we.2824.jsonl \\
        --output ./output \\
        --dpi 150
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from dataflow.pipeline import BatchedPipelineABC
from dataflow.utils.storage import BatchedFileStorage

# Register operators
import operators  # noqa: F401
from operators import CaptionExtractionOp, SectionAnnotationOp

DEFAULT_PDF_ROOT = "pdfs"
DEFAULT_JSON_ROOT = "pdf_parser"
DEFAULT_OUTPUT_ROOT = "caption_section_output"
DEFAULT_CACHE = "caption_section_cache"


class CaptionSectionPipeline(BatchedPipelineABC):
  """Step 02 caption extraction → Step 03 section annotation."""

  def __init__(
      self,
      entry_file_name: str,
      output_root: str = DEFAULT_OUTPUT_ROOT,
      cache_path: str = DEFAULT_CACHE,
      pdf_root: str = DEFAULT_PDF_ROOT,
      json_root: str = DEFAULT_JSON_ROOT,
      dpi: int = 300,
      caption_workers: int = 1,
      skip_existing: bool = True,
      copy_pdf: bool = True,
  ) -> None:
    super().__init__()
    self.output_root = output_root
    os.makedirs(self.output_root, exist_ok=True)

    self.storage = BatchedFileStorage(
        first_entry_file_name=entry_file_name,
        cache_path=cache_path,
        cache_type="jsonl",
    )

    self.caption_extractor = CaptionExtractionOp(
        pdf_root=pdf_root,
        json_root=json_root,
        output_root=output_root,
        dpi=dpi,
        log_level="ERROR",
        skip_existing=skip_existing,
        copy_pdf=copy_pdf,
        max_workers=caption_workers,
        organize_by_domain=True,
    )

    self.section_annotator = SectionAnnotationOp(output_root=output_root)

  def forward(self):
    # Step 02 — one row per PDF → fan-out to one row per figure
    self.caption_extractor.run(storage=self.storage.step())
    # Step 03 — add section_index / section_title + write *_sections.json
    self.section_annotator.run(storage=self.storage.step())
