"""Step 03 — annotate each figure with its top-level section (index + title).

Writes ``{output_root}/{domain}/{token}_sections.json`` as the lookup table.
Updates each on-disk ``Page.*.json`` with ``section_index`` / ``section_title``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage

from utils.section_extraction import (
    build_top_level_sections,
    find_section_for_figure,
    sections_to_serializable,
)


@OPERATOR_REGISTRY.register()
class SectionAnnotationOp(OperatorABC):
    """Figure rows in → same rows with section_index / section_title / sections_json_path."""

    def __init__(self, output_root: str) -> None:
        self.logger = get_logger()
        self.output_root = Path(output_root)

    @staticmethod
    def get_desc(lang: str = "en") -> str:
        return "Step03 top-level section annotation per figure."

    def run(self, storage: DataFlowStorage) -> str:
        self.logger.info("Running SectionAnnotationOp (Step 03) ...")
        df: pd.DataFrame = storage.read("dataframe")
        if df.empty or (len(df) == 1 and df.iloc[0].get("_empty")):
            self.logger.warning("Empty input; skipping Step 03.")
            return storage.write(df)

        updated_rows: List[Dict[str, Any]] = df.to_dict(orient="records")

        # Group figure rows by parser json (one sections file per PDF).
        groups: Dict[str, List[int]] = defaultdict(list)
        for pos, row in enumerate(updated_rows):
            jp = row.get("json_path")
            if jp:
                groups[str(jp)].append(pos)

        for json_path, indices in groups.items():
            pages, sections = build_top_level_sections(json_path)
            serial = sections_to_serializable(sections)

            # Determine sections.json path from first row's output_dir / token.
            sample = updated_rows[indices[0]]
            token = sample.get("token") or "unknown"
            output_dir = sample.get("output_dir")
            if output_dir:
                manual_dir = Path(output_dir)
                sections_path = manual_dir.parent / f"{token}_sections.json"
            else:
                domain = sample.get("domain") or ""
                sections_path = self.output_root / domain / f"{token}_sections.json"
            sections_path.parent.mkdir(parents=True, exist_ok=True)
            sections_path.write_text(
                json.dumps(serial, ensure_ascii=False, indent=4), encoding="utf-8"
            )
            self.logger.info(f"Wrote sections lookup: {sections_path} ({len(serial)} sections)")

            for pos in indices:
                row = updated_rows[pos]
                page = row.get("page")
                keyword = row.get("keyword") or ""
                try:
                    page_idx = int(page)
                except (TypeError, ValueError):
                    page_idx = 0

                sec = find_section_for_figure(sections, pages, page_idx, str(keyword))
                row["sections_json_path"] = str(sections_path)
                if sec is None:
                    row["section_index"] = None
                    row["section_title"] = None
                else:
                    row["section_index"] = sec["index"]
                    row["section_title"] = sec["title"]

                meta_path = row.get("figure_metadata_path")
                if not meta_path and row.get("output_dir") and row.get("figure_file"):
                    meta_path = str(Path(row["output_dir"]) / row["figure_file"])
                if meta_path and Path(meta_path).is_file():
                    try:
                        info = json.loads(Path(meta_path).read_text(encoding="utf-8"))
                        info["section_index"] = row["section_index"]
                        info["section_title"] = row["section_title"]
                        Path(meta_path).write_text(
                            json.dumps(info, ensure_ascii=False, indent=4), encoding="utf-8"
                        )
                    except Exception as e:  # noqa: BLE001
                        self.logger.warning(f"failed to update {meta_path}: {e}")

                updated_rows[pos] = row

        out_df = pd.DataFrame(updated_rows)
        out_path = storage.write(out_df)
        self.logger.info(f"Step 03 wrote {len(out_df)} rows to {out_path}")
        return "section_index"
