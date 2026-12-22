"""Top-level section splitting and figure→section mapping (Step 03 core logic)."""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple

_NUM_PREFIX_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)*)\s*[|.\-:、\s]")

_OBVIOUS_TOP_TITLE_PATTERNS = [
    r"^abstract\b",
    r"^keywords?\b",
    r"^introduction\b",
    r"^background\b",
    r"^related\s+work\b",
    r"^literature\s+review\b",
    r"^methods?\b",
    r"^methodology\b",
    r"^materials?\s*(?:and|&)\s*methods?\b",
    r"^experimental?(?:\s+(?:section|setup|methods?|details|procedure))?\b",
    r"^model(?:l?ing)?\b",
    r"^numerical\s+(?:method|model|simulation|approach|framework)\b",
    r"^mathematical\s+(?:formulation|model|framework)\b",
    r"^theoretical\s+(?:framework|background|model|analysis)\b",
    r"^computational\s+(?:method|details|framework|model)\b",
    r"^proposed\s+(?:method|approach|framework|model)\b",
    r"^approach\b",
    r"^results?\b",
    r"^results?\s+(?:and|&)\s+discussion\b",
    r"^discussions?\b",
    r"^conclusions?\b",
    r"^conclusions?\s+(?:and|&)\s+(?:outlook|future\s+work|discussion|remarks?)\b",
    r"^summary\b",
    r"^acknowledg(?:e)?ments?\b",
    r"^references?\b",
    r"^bibliography\b",
    r"^appendix\b",
    r"^supplementary(?:\s+(?:information|materials?))?\b",
    r"^supporting\s+information\b",
    r"^orcid\b",
    r"^peer\s+review\b",
    r"^declarations?\b",
    r"^author\s+contributions?\b",
    r"^funding\b",
    r"^conflicts?\s+of\s+interest\b",
    r"^data\s+availability\b",
    r"^list\s+of\s+(?:symbols|notations?|abbreviations?|figures?|tables?)\b",
    r"^nomenclature\b",
    r"^摘要$",
    r"^关键词$",
    r"^引言$",
    r"^前言$",
    r"^导言$",
    r"^方法$",
    r"^实验$",
    r"^材料(?:与|和)方法$",
    r"^模型$",
    r"^建模$",
    r"^仿真$",
    r"^结果$",
    r"^讨论$",
    r"^结论$",
    r"^总结$",
    r"^致谢$",
    r"^参考文献$",
    r"^附录",
]
_OBVIOUS_TOP_TITLE_REGEX = [re.compile(p, re.I) for p in _OBVIOUS_TOP_TITLE_PATTERNS]

_CAPTION_TYPES = {
    "imagecaption",
    "figurecaption",
    "tablecaption",
    "expressioncaption",
    "imagefootnote",
    "tablefootnote",
    "caption",
}


def _strip_numbering(text: str) -> str:
    text = (text or "").strip()
    m = _NUM_PREFIX_RE.match(text)
    if m:
        text = text[m.end():].strip()
    return text


def _level_of(text: str) -> Optional[int]:
    m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)*)", text or "")
    return None if not m else m.group(1).count(".") + 1


def _is_obvious_top_unnumbered(text: str) -> bool:
    norm = _strip_numbering(text).lower().strip()
    return any(p.match(norm) for p in _OBVIOUS_TOP_TITLE_REGEX)


def build_top_level_sections(json_path: str) -> Tuple[List, List[Dict]]:
    """Split parser pages_dict into top-level sections."""
    with open(json_path, "r", encoding="utf-8") as f:
        pages = json.load(f)

    titles_all = [it for page in pages for it in page if it.get("type") == "title"]
    has_numbering = any(_level_of(t.get("text", "")) == 1 for t in titles_all)
    obvious_count = sum(1 for t in titles_all if _is_obvious_top_unnumbered(t.get("text", "")))

    if has_numbering:

        def is_top_title(text: str) -> bool:
            lv = _level_of(text)
            return (lv == 1) or (lv is None and _is_obvious_top_unnumbered(text))

    elif obvious_count >= 2:

        def is_top_title(text: str) -> bool:
            return _is_obvious_top_unnumbered(text)

    else:

        def is_top_title(text: str) -> bool:
            return True

    sections: List[Dict] = []
    cur: Optional[Dict] = None

    for p_idx, page in enumerate(pages):
        for item in sorted(page, key=lambda x: x.get("order", 0)):
            itype = item.get("type", "")
            text = (item.get("text") or "").strip()
            order = item.get("order", 0)

            if itype == "title":
                if is_top_title(text):
                    if cur is not None:
                        cur["end"] = (p_idx, order)
                        sections.append(cur)
                    cur = {
                        "title": text,
                        "start": (p_idx, order),
                        "end": None,
                        "subsection_titles": [],
                        "paragraphs": [],
                    }
                else:
                    if cur is not None:
                        cur["subsection_titles"].append(text)
                        cur["paragraphs"].append(f"### {text}")
            elif itype == "paragraph" and text:
                if cur is not None:
                    cur["paragraphs"].append(text)

    if cur is not None:
        cur["end"] = (10**9, 10**9)
        sections.append(cur)

    for i, s in enumerate(sections):
        s["index"] = i
        s["section_text"] = "\n\n".join(s["paragraphs"])

    return pages, sections


def sections_to_serializable(sections: List[Dict]) -> List[Dict]:
    return [
        {
            "index": s["index"],
            "title": s["title"],
            "start_page": s["start"][0],
            "start_order": s["start"][1],
            "end_page": None if s["end"][0] >= 10**8 else s["end"][0],
            "end_order": None if s["end"][1] >= 10**8 else s["end"][1],
            "subsection_titles": s["subsection_titles"],
            "section_text": s["section_text"],
        }
        for s in sections
    ]


def _walk_with_top_order(item: Dict, top_order: Optional[int] = None):
    own_order = item.get("order", 0)
    if top_order is None:
        top_order = own_order
    yield top_order, item
    for sub in item.get("items") or []:
        yield from _walk_with_top_order(sub, top_order)


def _keyword_to_pattern(keyword: str) -> Optional[re.Pattern]:
    k = (keyword or "").strip()
    m = re.match(r"^([A-Za-z]+)(\$)?(\d+[a-z]?)$", k)
    if not m:
        return None
    word, sup, num = m.groups()
    word_lc = word.lower()
    if word_lc.startswith("fig"):
        word_re = r"(?:Fig(?:\.|ure)?)"
    elif word_lc.startswith("tab"):
        word_re = r"(?:Tab(?:\.|le)?)"
    elif word_lc.startswith("sch"):
        word_re = r"(?:Sch(?:eme)?\.?)"
    elif word_lc.startswith("chart"):
        word_re = r"Chart"
    else:
        word_re = re.escape(word)
    sup_re = r"S\s*" if sup else r""
    return re.compile(rf"(?i)\b{word_re}\s*\.?\s*{sup_re}{re.escape(num)}\b")


def _find_top_order_in_page(pages, page_idx: int, pattern: re.Pattern) -> Optional[int]:
    if not (0 <= page_idx < len(pages)):
        return None
    for item in pages[page_idx]:
        for top_o, sub in _walk_with_top_order(item):
            itype = sub.get("type", "")
            text = (sub.get("text") or "").strip()
            if itype in _CAPTION_TYPES and pattern.search(text):
                return top_o
    for item in pages[page_idx]:
        for top_o, sub in _walk_with_top_order(item):
            text = (sub.get("text") or "").strip()
            if text and pattern.search(text[:80]):
                return top_o
    return None


def find_section_for_figure(
    sections: List[Dict],
    pages: List,
    page_idx: int,
    keyword: str,
) -> Optional[Dict]:
    pattern = _keyword_to_pattern(keyword)
    if pattern is None:
        candidates = [s for s in sections if s["start"][0] <= page_idx]
        return candidates[-1] if candidates else None

    coord = None
    top_o = _find_top_order_in_page(pages, page_idx, pattern)
    if top_o is not None:
        coord = (page_idx, top_o)
    else:
        for delta in (-1, 1, -2, 2):
            pi = page_idx + delta
            top_o = _find_top_order_in_page(pages, pi, pattern)
            if top_o is not None:
                coord = (pi, top_o)
                break

    if coord is None:
        candidates = [s for s in sections if s["start"][0] <= page_idx]
        return candidates[-1] if candidates else None

    for s in sections:
        if s["start"] <= coord < s["end"]:
            return s
    candidates = [s for s in sections if s["start"] <= coord]
    return candidates[-1] if candidates else None
