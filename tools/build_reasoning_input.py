#!/usr/bin/env python3
"""Build a figure-level entry .jsonl for the figure_section_vqa pipeline.

Scans an extracted ``output/`` tree (the caption-section step output) of the form::

    output/<domain>/<token>_manual/Page.*-Group.*-Cap.*.json   (+ .image.png)
    output/<domain>/<token>_sections.json

and emits one row per figure with the image path, caption, contexts, the
figure's section (index + title) and the **full section body text** resolved
from ``{token}_sections.json``.

Usage::

    python tools/build_reasoning_input.py \\
        --output-root ./output \\
        --out ./data/reasoning_input.jsonl \\
        --domains 01_mechanical_engineering \\
        --limit 20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

_PKG_ROOT = Path(__file__).resolve().parents[1]


def _load_sections(sections_path: Path) -> Dict[int, Dict[str, Any]]:
    try:
        data = json.loads(sections_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: Dict[int, Dict[str, Any]] = {}
    if isinstance(data, list):
        for s in data:
            if isinstance(s, dict) and s.get("index") is not None:
                try:
                    out[int(s["index"])] = s
                except (TypeError, ValueError):
                    continue
    return out


def _parse_page_group(stem: str) -> (Optional[int], str):
    page: Optional[int] = None
    group = ""
    parts = stem.split("-")
    if parts and parts[0].startswith("Page."):
        p = parts[0].replace("Page.", "")
        page = int(p) if p.isdigit() else None
    if len(parts) > 1 and parts[1].startswith("Group."):
        group = parts[1].replace("Group.", "")
    return page, group


def build_rows(
    output_root: Path,
    domains: Optional[List[str]] = None,
    limit_per_domain: Optional[int] = None,
    one_pdf_per_domain: bool = False,
    tokens: Optional[List[str]] = None,
    figures_per_pdf: Optional[int] = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    domain_dirs = sorted(d for d in output_root.iterdir() if d.is_dir())
    if domains:
        wanted = set(domains)
        domain_dirs = [d for d in domain_dirs if d.name in wanted]

    for ddir in domain_dirs:
        n_in_domain = 0
        if tokens:
            manual_dirs = []
            for tok in tokens:
                mdir = ddir / f"{tok}_manual"
                if mdir.is_dir():
                    manual_dirs.append(mdir)
        else:
            manual_dirs = sorted(ddir.glob("*_manual"))
        if one_pdf_per_domain and manual_dirs:
            manual_dirs = manual_dirs[:1]
        for mdir in manual_dirs:
            n_in_pdf = 0
            token = mdir.name[: -len("_manual")] if mdir.name.endswith("_manual") else mdir.name
            sections_path = ddir / f"{token}_sections.json"
            sections = _load_sections(sections_path)
            for meta_path in sorted(mdir.glob("Page.*-Group.*-Cap.*.json")):
                try:
                    info = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                prefix = str(meta_path)[: -len(".json")]
                image_path = prefix + ".image.png"
                if not Path(image_path).is_file():
                    image_path = prefix + ".group.png"
                if not Path(image_path).is_file():
                    continue
                page, group = _parse_page_group(meta_path.stem)
                keyword = (info.get("keywords") or [""])[0]
                section_index = info.get("section_index")
                section_title = info.get("section_title")
                section_text = ""
                if section_index is not None:
                    try:
                        sec = sections.get(int(section_index))
                        if sec:
                            section_text = str(sec.get("section_text") or "")
                            section_title = section_title or sec.get("title")
                    except (TypeError, ValueError):
                        pass

                rows.append({
                    "sample_id": f"{ddir.name}|{token}|{keyword}|p{page}",
                    "domain": ddir.name,
                    "token": token,
                    "keyword": keyword,
                    "page": page,
                    "group": group,
                    "image_path": image_path,
                    "group_image_path": prefix + ".group.png",
                    "figure_metadata_path": str(meta_path),
                    "sections_json_path": str(sections_path),
                    "caption": " ".join(info.get("captions") or []),
                    "contexts": info.get("contexts") or [],
                    "subfigures_info": info.get("subfigures_info") or [],
                    "image_concat_type": info.get("image_concat_type"),
                    "image_size": info.get("image_size"),
                    "group_size": info.get("group_size"),
                    "section_index": section_index,
                    "section_title": section_title,
                    "section_text": section_text,
                    "figure_key": f"{ddir.name}|{token}|{keyword}|p{page}",
                })
                n_in_domain += 1
                n_in_pdf += 1
                if figures_per_pdf and n_in_pdf >= figures_per_pdf:
                    break
                if limit_per_domain and not one_pdf_per_domain and n_in_domain >= limit_per_domain:
                    break
            if limit_per_domain and not one_pdf_per_domain and n_in_domain >= limit_per_domain:
                break
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-root", default=str(_PKG_ROOT / "output"),
                   help="Root of the extracted output/ tree.")
    p.add_argument("--out", required=True, help="Destination entry .jsonl path.")
    p.add_argument("--domains", nargs="*", default=None,
                   help="Restrict to these domain folder names (default: all).")
    p.add_argument("--limit", type=int, default=None,
                   help="Max figures per domain (for small-batch tests). Ignored with --one-pdf-per-domain.")
    p.add_argument("--one-pdf-per-domain", action="store_true",
                   help="Take only the first PDF (_manual dir) per domain and include ALL its figures.")
    p.add_argument("--random-pdfs", type=int, default=None,
                   help="Randomly sample this many PDFs per domain (requires --seed).")
    p.add_argument("--seed", type=int, default=42,
                   help="RNG seed for --random-pdfs.")
    p.add_argument("--figures-per-pdf", type=int, default=None,
                   help="Max figures to include per PDF (after sorting by page).")
    args = p.parse_args()

    tokens: Optional[List[str]] = None
    if args.random_pdfs:
        import random
        rng = random.Random(args.seed)
        root = Path(args.output_root)
        domain_dirs = sorted(d for d in root.iterdir() if d.is_dir())
        if args.domains:
            wanted = set(args.domains)
            domain_dirs = [d for d in domain_dirs if d.name in wanted]
        tokens = []
        for ddir in domain_dirs:
            manuals = sorted(ddir.glob("*_manual"))
            if not manuals:
                continue
            k = min(args.random_pdfs, len(manuals))
            picked = rng.sample(manuals, k)
            tokens.extend(m.name[:-len("_manual")] for m in picked)

    rows = build_rows(
        Path(args.output_root), args.domains, args.limit, args.one_pdf_per_domain,
        tokens=tokens, figures_per_pdf=args.figures_per_pdf,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_sec = sum(1 for r in rows if r.get("section_text"))
    print(f"Wrote {len(rows)} figure rows to {out_path} ({n_sec} with section text).")


if __name__ == "__main__":
    main()
