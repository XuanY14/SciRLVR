#!/usr/bin/env python3
"""CLI entry for PDF parse, caption-section extraction, and section annotation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.append(str(_ROOT))

from pipelines.caption_section_pipeline import (
    DEFAULT_CACHE,
    DEFAULT_JSON_ROOT,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PDF_ROOT,
    CaptionSectionPipeline,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--entry", required=True, help="Input .jsonl (one row per PDF)")
    p.add_argument("--output", default=DEFAULT_OUTPUT_ROOT, help="Figure PNG + sections JSON root")
    p.add_argument("--cache", default=DEFAULT_CACHE)
    p.add_argument("--pdf-root", default=DEFAULT_PDF_ROOT)
    p.add_argument("--json-root", default=DEFAULT_JSON_ROOT)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--workers", type=int, default=1, help="Parallel PDF workers for Step 02")
    p.add_argument("--no-skip-existing", action="store_true")
    p.add_argument("--no-copy-pdf", action="store_true")
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument(
        "--parse-pdfs",
        action="store_true",
        help="Run Step 01: parse PDFs with UniParser before caption extraction",
    )
    p.add_argument("--uniparser-host", default=None, help="UniParser host; default UNIPARSER_HOST or https://uniparser.dp.tech/")
    args = p.parse_args()

    pipe = CaptionSectionPipeline(
        entry_file_name=args.entry,
        output_root=args.output,
        cache_path=args.cache,
        pdf_root=args.pdf_root,
        json_root=args.json_root,
        dpi=args.dpi,
        caption_workers=args.workers,
        skip_existing=not args.no_skip_existing,
        copy_pdf=not args.no_copy_pdf,
        parse_pdfs=args.parse_pdfs,
        uniparser_host=args.uniparser_host,
    )
    pipe.compile()
    pipe.forward(batch_size=args.batch_size, resume_from_last=True)
    print(f"Done. Output root: {args.output}")
    print(f"Cache: {args.cache}")


if __name__ == "__main__":
    main()
