#!/usr/bin/env python3
"""Random-sample Cap.Fig* figures per domain and write pipeline entry jsonl + meta."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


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


def _parse_page_group(stem: str) -> Tuple[Optional[int], str]:
    page: Optional[int] = None
    group = ""
    parts = stem.split("-")
    if parts and parts[0].startswith("Page."):
        p = parts[0].replace("Page.", "")
        page = int(p) if p.isdigit() else None
    if len(parts) > 1 and parts[1].startswith("Group."):
        group = parts[1].replace("Group.", "")
    return page, group


def _row_from_meta(ddir: Path, meta_path: Path) -> Optional[Dict[str, Any]]:
    try:
        info = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    prefix = str(meta_path)[: -len(".json")]
    image_path = prefix + ".image.png"
    if not Path(image_path).is_file():
        image_path = prefix + ".group.png"
    if not Path(image_path).is_file():
        return None
    mdir = meta_path.parent
    token = mdir.name[: -len("_manual")] if mdir.name.endswith("_manual") else mdir.name
    sections_path = ddir / f"{token}_sections.json"
    sections = _load_sections(sections_path)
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
    fk = f"{ddir.name}|{token}|{keyword}|p{page}"
    return {
        "sample_id": fk,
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
        "figure_key": fk,
    }


def sample_domain(
    source: Path,
    n: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    # Prefer Cap.Fig* json that have a sibling .image.png
    pool = list(source.glob("*_manual/Page.*-Group.*-Cap.Fig*.json"))
    rng = random.Random(seed)
    rng.shuffle(pool)
    rows: List[Dict[str, Any]] = []
    papers = set()
    for meta in pool:
        if len(rows) >= n:
            break
        row = _row_from_meta(source, meta)
        if not row:
            continue
        rows.append(row)
        papers.add(row["token"])
    meta = {
        "n": len(rows),
        "seed": seed,
        "domain": source.name,
        "source": str(source),
        "pool_kind": "Cap.Fig",
        "candidate_pool": len(pool),
        "n_cap_fig": len(pool),
        "n_papers": len(papers),
        "n_with_section_text": sum(1 for r in rows if r.get("section_text")),
    }
    return rows, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-caption-root", required=True)
    ap.add_argument("--domains", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed-base", type=int, default=60, help="seed = seed_base + domain_index")
    ap.add_argument("--out-dir", required=True, help="Directory for *.jsonl and *.meta.json")
    args = ap.parse_args()

    root = Path(args.image_caption_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, domain in enumerate(args.domains):
        source = root / domain
        if not source.is_dir():
            raise SystemExit(f"missing domain dir: {source}")
        seed = args.seed_base + i
        short = domain.split("_", 1)[1] if "_" in domain else domain
        out = out_dir / f"{short}_{args.n}_reasoning.jsonl"
        meta_path = out_dir / f"{short}_{args.n}_reasoning.meta.json"
        rows, meta = sample_domain(source, args.n, seed)
        meta["out"] = str(out)
        meta["note"] = (
            f"Random Cap.Fig* sample n={args.n} seed={seed} for hopwise RL synthesis"
        )
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        print(
            f"{domain}: wrote {len(rows)}/{args.n} seed={seed} "
            f"pool={meta['candidate_pool']} section={meta['n_with_section_text']} -> {out}"
        )
        if len(rows) < args.n:
            print(f"  WARNING: only {len(rows)} Cap.Fig available")


if __name__ == "__main__":
    main()
