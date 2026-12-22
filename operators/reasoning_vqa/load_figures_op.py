"""Stage 0 — load / normalize extracted figure rows for the reasoning pipeline.

Input rows describe figures already extracted by the caption-section step (one
row per figure). Each row is expected to carry at least an ``image_path`` and a
``figure_metadata_path`` (the ``Page.*-Group.*-Cap.*.json`` written by Step 02).
This operator:

- resolves the image path to an absolute, existing file;
- ensures ``caption`` / ``contexts`` are normalized;
- fills ``section_text`` by looking it up from the figure's
  ``{token}_sections.json`` via ``section_index`` (when not already present);
- drops rows whose image is missing.

It is intentionally cheap (no API). Use ``tools/build_reasoning_input.py`` to
build the entry ``.jsonl`` from an ``output/`` tree.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage


@lru_cache(maxsize=256)
def _load_sections(sections_json_path: str) -> Dict[int, Dict[str, Any]]:
    try:
        data = json.loads(Path(sections_json_path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    out: Dict[int, Dict[str, Any]] = {}
    if isinstance(data, list):
        for sec in data:
            if isinstance(sec, dict) and sec.get("index") is not None:
                try:
                    out[int(sec["index"])] = sec
                except (TypeError, ValueError):
                    continue
    return out


def resolve_section_text(
    sections_json_path: Optional[str],
    section_index: Any,
    section_title: Optional[str] = None,
) -> str:
    """Look up the full section body text for a figure."""
    if not sections_json_path or not os.path.isfile(sections_json_path):
        return ""
    sections = _load_sections(sections_json_path)
    if not sections:
        return ""
    sec = None
    try:
        sec = sections.get(int(section_index))
    except (TypeError, ValueError):
        sec = None
    if sec is None and section_title:
        for s in sections.values():
            if str(s.get("title", "")).strip() == str(section_title).strip():
                sec = s
                break
    if sec is None:
        return ""
    return str(sec.get("section_text") or "")


@OPERATOR_REGISTRY.register()
class LoadFiguresOp(OperatorABC):
    """Normalize figure rows + attach section body text."""

    def __init__(self, images_base_dir: Optional[str] = None, require_section_text: bool = False) -> None:
        self.logger = get_logger()
        self.images_base_dir = images_base_dir
        self.require_section_text = bool(require_section_text)

    @staticmethod
    def get_desc(lang: str = "en") -> str:
        return "Stage0 loader: normalize figure rows and attach section body text."

    def _abs_image(self, p: Optional[str]) -> Optional[str]:
        if not p:
            return None
        if not os.path.isabs(p) and self.images_base_dir:
            p = os.path.join(self.images_base_dir, p)
        return p if os.path.isfile(p) else None

    @staticmethod
    def _norm_contexts(v: Any) -> List[str]:
        if isinstance(v, str):
            v = [v]
        if not isinstance(v, list):
            return []
        return [str(c).strip() for c in v if str(c).strip()]

    @staticmethod
    def _norm_caption(v: Any) -> str:
        if isinstance(v, list):
            return " ".join(str(c).strip() for c in v if str(c).strip())
        return str(v or "").strip()

    def run(
        self,
        storage: DataFlowStorage,
        output_section_text_key: str = "section_text",
    ) -> str:
        self.logger.info("Running LoadFiguresOp (Stage 0) ...")
        df: pd.DataFrame = storage.read("dataframe")
        self.logger.info(f"Loaded {len(df)} input figure rows.")

        rows: List[Dict[str, Any]] = []
        n_missing_img = 0
        n_missing_sec = 0
        for pos, row_s in df.iterrows():
            row = row_s.to_dict()
            img = self._abs_image(row.get("image_path") or row.get("group_image_path"))
            if not img:
                n_missing_img += 1
                continue
            row["image_path"] = img
            row["caption"] = self._norm_caption(row.get("caption") or row.get("captions"))
            row["contexts"] = self._norm_contexts(row.get("contexts"))

            section_text = str(row.get(output_section_text_key) or "")
            if not section_text:
                section_text = resolve_section_text(
                    row.get("sections_json_path"),
                    row.get("section_index"),
                    row.get("section_title"),
                )
            row[output_section_text_key] = section_text
            if not section_text:
                n_missing_sec += 1
                if self.require_section_text:
                    continue

            if not row.get("sample_id"):
                row["sample_id"] = (
                    f"{row.get('domain', '?')}|{row.get('token', row.get('stem', '?'))}|"
                    f"{row.get('keyword', '?')}|p{row.get('page', '?')}"
                )
            if not row.get("figure_key"):
                row["figure_key"] = row["sample_id"]
            rows.append(row)

        if not rows:
            self.logger.warning("LoadFiguresOp produced 0 usable rows.")
            out_path = storage.write(pd.DataFrame([{"_empty": True}]))
            return output_section_text_key

        out_path = storage.write(pd.DataFrame(rows))
        self.logger.info(
            f"Stage 0 kept {len(rows)} rows (dropped {n_missing_img} missing-image; "
            f"{n_missing_sec} had no section text). output={out_path}"
        )
        return output_section_text_key
