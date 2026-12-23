"""Caption + section annotation pipeline (Step 01 optional, then Step 02 + Step 03).

Default input is one row per PDF. If ``pdf_parser/*.json`` already exists, Step 01
is skipped. Pass ``parse_pdfs=True`` to call UniParser and write those JSON files.

Example::

    python run_pipeline.py \\
        --entry data/input.jsonl \\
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
from operators import CaptionExtractionOp, PdfParseOp, SectionAnnotationOp

DEFAULT_PDF_ROOT = "pdfs"
DEFAULT_JSON_ROOT = "pdf_parser"
DEFAULT_OUTPUT_ROOT = "caption_section_output"
DEFAULT_CACHE = "caption_section_cache"


class CaptionSectionPipeline(BatchedPipelineABC):
    """Optional Step 01 PDF parse → Step 02 caption extraction → Step 03 section annotation."""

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
        parse_pdfs: bool = False,
        uniparser_host: str = None,
        uniparser_api_key: str = None,
    ) -> None:
        super().__init__()
        self.output_root = output_root
        os.makedirs(self.output_root, exist_ok=True)
        self.parse_pdfs = bool(parse_pdfs)

        self.storage = BatchedFileStorage(
            first_entry_file_name=entry_file_name,
            cache_path=cache_path,
            cache_type="jsonl",
        )

        self.pdf_parser = None
        if self.parse_pdfs:
            self.pdf_parser = PdfParseOp(
                pdf_root=pdf_root,
                json_root=json_root,
                host=uniparser_host,
                api_key=uniparser_api_key,
                skip_existing=skip_existing,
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
        if self.pdf_parser is not None:
            # Step 01 — one row per PDF → pages_dict JSON
            self.pdf_parser.run(storage=self.storage.step())
        # Step 02 — one row per PDF → fan-out to one row per figure
        self.caption_extractor.run(storage=self.storage.step())
        # Step 03 — add section_index / section_title + write *_sections.json
        self.section_annotator.run(storage=self.storage.step())
