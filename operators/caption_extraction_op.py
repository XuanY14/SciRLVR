"""Step 02 — figure/caption pair extraction (UniParser pages_dict + PDF)."""

from __future__ import annotations

import json
import os
import shutil
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage

from utils.uniparser_path import ensure_uniparser_on_path


def _token_from_pages_dict(json_path: Path) -> str:
    with open(json_path, "r", encoding="utf-8") as f:
        pages = json.load(f)
    if not pages or not pages[0]:
        raise ValueError(f"empty pages_dict: {json_path}")
    return pages[0][0]["token"]


def _process_one_pdf(
    pdf_path: str,
    json_path: str,
    output_root: str,
    dpi: int,
    log_level: str,
    skip_existing: bool,
    copy_pdf: bool,
    domain_subdir: Optional[str],
) -> Dict[str, Any]:
    ensure_uniparser_on_path()
    try:
        from uniparser_tools.tools.caption_extraction.main import main as caption_main
    except Exception as e:  # noqa: BLE001
        return {
            "status": "error",
            "pdf_path": pdf_path,
            "json_path": json_path,
            "error": f"import uniparser_tools failed: {e}",
            "figures": [],
        }

    pdf_p = Path(pdf_path)
    json_p = Path(json_path)
    if not pdf_p.is_file():
        return {"status": "error", "pdf_path": pdf_path, "json_path": json_path,
                "error": "pdf not found", "figures": []}
    if not json_p.is_file():
        return {"status": "error", "pdf_path": pdf_path, "json_path": json_path,
                "error": "pages_dict json not found", "figures": []}

    try:
        token = _token_from_pages_dict(json_p)
    except Exception as e:  # noqa: BLE001
        return {"status": "error", "pdf_path": pdf_path, "json_path": json_path,
                "error": f"token-read: {e}", "figures": []}

    out_root = Path(output_root)
    manual_dir = out_root / domain_subdir / f"{token}_manual" if domain_subdir else out_root / f"{token}_manual"
    global_marker = manual_dir / f"{token}_global_info.json"

    if skip_existing and global_marker.is_file():
        rows: List[Dict[str, Any]] = []
        for jpath in sorted(manual_dir.glob("Page.*-Group.*-Cap.*.json")):
            try:
                info = json.loads(jpath.read_text(encoding="utf-8"))
            except Exception:
                continue
            prefix = str(jpath)[: -len(".json")]
            keyword = info.get("keywords", [""])[0] if info.get("keywords") else ""
            stem = jpath.stem
            page = group = ""
            parts = stem.split("-")
            if parts:
                page = parts[0].replace("Page.", "")
            if len(parts) > 1:
                group = parts[1].replace("Group.", "")
            page_int = int(page) if page.isdigit() else None
            rows.append({
                "token": token,
                "figure_file": jpath.name,
                "figure_metadata_path": str(jpath),
                "keyword": keyword,
                "page": page_int if page_int is not None else page,
                "group": group,
                "image_path": prefix + ".image.png",
                "caption_image_path": prefix + ".caption.png",
                "group_image_path": prefix + ".group.png",
                "caption": " ".join(info.get("captions", []) or []),
                "contexts": info.get("contexts", []),
                "subfigures_info": info.get("subfigures_info", []),
                "image_concat_type": info.get("image_concat_type"),
                "image_size": info.get("image_size"),
                "group_size": info.get("group_size"),
                "output_dir": str(manual_dir),
            })
        return {"status": "skipped", "pdf_path": pdf_path, "json_path": json_path,
                "token": token, "figures": rows, "num_figures": len(rows)}

    try:
        result = caption_main(
            token=token,
            pdf_path=str(pdf_p),
            json_path=str(json_p),
            save_dir=None,
            dpi=dpi,
            log_level=log_level,
        )
    except Exception:
        return {"status": "error", "pdf_path": pdf_path, "json_path": json_path,
                "token": token, "error": traceback.format_exc(), "figures": []}

    if not result:
        return {"status": "error", "pdf_path": pdf_path, "json_path": json_path,
                "token": token, "error": "caption_main returned None", "figures": []}

    extracted = result.get("extracted") or {}
    global_info = dict(result.get("global_info") or {})
    global_info["source_pdf_path"] = str(pdf_p)
    global_info["source_json_path"] = str(json_p)

    manual_dir.mkdir(parents=True, exist_ok=True)
    figures: List[Dict[str, Any]] = []
    for k, item in extracted.items():
        try:
            token_p, page_s, group_s = k.split("#")
        except ValueError:
            token_p, page_s, group_s = token, "000", "00"
        keyword = item.keywords[0] if item.keywords else "?"
        f_prefix = f"Page.{page_s}-Group.{group_s}-Cap.{keyword}"
        img_p = manual_dir / f"{f_prefix}.image.png"
        cap_p = manual_dir / f"{f_prefix}.caption.png"
        grp_p = manual_dir / f"{f_prefix}.group.png"
        try:
            item.main_image.save(img_p)
            item.caption_image.save(cap_p)
            item.group_image.save(grp_p)
        except Exception:
            continue

        meta_path = manual_dir / f"{f_prefix}.json"
        info = {
            "group_size": list(item.group_image.size),
            "image_size": list(item.main_image.size),
            "image_concat_type": getattr(item.image_concat_type, "value", str(item.image_concat_type)),
            "captions": item.captions,
            "contexts": item.contexts,
            "keywords": item.keywords,
            "subfigures_info": item.subfigures_info,
            "task": {"token": token, "pdf_path": str(pdf_p), "json_path": str(json_p)},
        }
        meta_path.write_text(json.dumps(info, ensure_ascii=False, indent=4), encoding="utf-8")

        page_int = int(page_s) if str(page_s).isdigit() else None
        figures.append({
            "token": token,
            "figure_file": meta_path.name,
            "figure_metadata_path": str(meta_path),
            "keyword": keyword,
            "page": page_int if page_int is not None else page_s,
            "group": group_s,
            "image_path": str(img_p),
            "caption_image_path": str(cap_p),
            "group_image_path": str(grp_p),
            "caption": " ".join(item.captions or []),
            "contexts": list(item.contexts or []),
            "subfigures_info": list(item.subfigures_info or []),
            "image_concat_type": info["image_concat_type"],
            "image_size": info["image_size"],
            "group_size": info["group_size"],
            "output_dir": str(manual_dir),
        })

    global_marker.write_text(json.dumps(global_info, ensure_ascii=False, indent=4), encoding="utf-8")

    if copy_pdf:
        try:
            dest = manual_dir / pdf_p.name
            if not (dest.is_file() and dest.stat().st_size == pdf_p.stat().st_size):
                shutil.copy2(pdf_p, dest)
        except Exception:
            pass

    return {
        "status": "ok",
        "pdf_path": pdf_path,
        "json_path": json_path,
        "token": token,
        "figures": figures,
        "num_figures": len(figures),
        "extract_ratio": result.get("extract_ratio"),
    }


@OPERATOR_REGISTRY.register()
class CaptionExtractionOp(OperatorABC):
    """One PDF row in → one figure row out (fan-out)."""

    def __init__(
        self,
        pdf_root: str,
        json_root: str,
        output_root: str,
        dpi: int = 300,
        log_level: str = "ERROR",
        skip_existing: bool = True,
        copy_pdf: bool = False,
        max_workers: int = 1,
        organize_by_domain: bool = True,
    ) -> None:
        self.logger = get_logger()
        self.pdf_root = pdf_root
        self.json_root = json_root
        self.output_root = output_root
        self.dpi = int(dpi)
        self.log_level = str(log_level)
        self.skip_existing = bool(skip_existing)
        self.copy_pdf = bool(copy_pdf)
        self.max_workers = int(max_workers)
        self.organize_by_domain = bool(organize_by_domain)
        Path(output_root).mkdir(parents=True, exist_ok=True)
        ensure_uniparser_on_path()

    @staticmethod
    def get_desc(lang: str = "en") -> str:
        return "Step02 caption extraction from UniParser JSON + PDF."

    def _resolve_paths(self, row: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        pdf_path = row.get("pdf_path")
        json_path = row.get("json_path")
        domain = row.get("domain")
        if pdf_path and not os.path.isabs(pdf_path):
            pdf_path = os.path.abspath(pdf_path)
        if json_path and not os.path.isabs(json_path):
            json_path = os.path.abspath(json_path)
        if not pdf_path or not json_path:
            stem = row.get("stem") or row.get("doi")
            if not stem or not domain:
                return None, None, domain
            stem = str(stem).replace("/", "_")
            pdf_path = pdf_path or str(Path(self.pdf_root) / domain / f"{stem}.pdf")
            json_path = json_path or str(Path(self.json_root) / domain / f"{stem}.json")
        return pdf_path, json_path, domain

    def run(self, storage: DataFlowStorage) -> str:
        self.logger.info("Running CaptionExtractionOp (Step 02) ...")
        df: pd.DataFrame = storage.read("dataframe")
        carry_keys = ["domain", "stem", "doi", "venue", "venue_kind", "paper_id"]
        tasks: List[Tuple[int, Dict[str, Any], str, str, Optional[str]]] = []
        for idx, row in df.iterrows():
            row_d = row.to_dict()
            pdf_path, json_path, domain = self._resolve_paths(row_d)
            if not pdf_path or not json_path:
                self.logger.warning(f"row {idx}: cannot resolve paths")
                continue
            subdir = domain if (self.organize_by_domain and domain) else None
            tasks.append((idx, row_d, pdf_path, json_path, subdir))

        results: Dict[int, Dict[str, Any]] = {}

        def _args(t):
            _, _, pdf_path, json_path, subdir = t
            return (pdf_path, json_path, self.output_root, self.dpi,
                    self.log_level, self.skip_existing, self.copy_pdf, subdir)

        if self.max_workers <= 1 or len(tasks) <= 1:
            for t in tasks:
                results[t[0]] = _process_one_pdf(*_args(t))
        else:
            with ProcessPoolExecutor(max_workers=self.max_workers) as pool:
                fut_map = {pool.submit(_process_one_pdf, *_args(t)): t[0] for t in tasks}
                for fut in as_completed(fut_map):
                    results[fut_map[fut]] = fut.result()

        out_rows: List[Dict[str, Any]] = []
        for idx, row_d, pdf_path, json_path, _ in tasks:
            res = results.get(idx, {})
            if res.get("status") not in ("ok", "skipped"):
                self.logger.warning(f"caption failed: {res.get('error', '')[:200]}")
                continue
            for fig in res.get("figures", []):
                out = {k: row_d.get(k) for k in carry_keys if k in row_d}
                out["pdf_path"] = pdf_path
                out["json_path"] = json_path
                out["caption_extraction_status"] = res.get("status")
                out.update(fig)
                out["figure_key"] = (
                    f"{out.get('domain','?')}|{out.get('stem', out.get('token','?'))}"
                    f"|{out.get('keyword','?')}|p{out.get('page','?')}"
                )
                out_rows.append(out)

        if not out_rows:
            out_path = storage.write(pd.DataFrame([{"_empty": True}]))
            self.logger.warning(f"No figures; placeholder at {out_path}")
            return "image_path"

        out_path = storage.write(out_rows)
        self.logger.info(f"Step 02 wrote {len(out_rows)} figure rows to {out_path}")
        return "image_path"
