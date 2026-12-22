"""Prompts for the figure+section image-text reasoning-chain VQA pipeline.

- Image side: visual evidence (vis+rels) -> image reasoning chain.
- Text side: section reasoning assets -> section reasoning chain.
- Fuse: image chain + section chain -> N image-text reasoning chains.
- QA: one chain in, one QA out.
- Judge: one QA in, accept/score/reason.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from dataflow.core.prompt import PromptABC
from dataflow.utils.registry import PROMPT_REGISTRY


# Visual observability of an image-chain step.
OBSERVABILITY = ["exact_labeled", "axis_estimated", "relational"]
# Where a fused step / QA draws its evidence.
STEP_MODALITY = ["visual", "textual", "cross_modal"]
# Reasoning role of a fused-chain step. A kept chain must contain at least one
# TRANSFORM kind and terminate in `synthesis`.
STEP_KINDS = ["read", "compare", "compute", "boundary", "bridge", "synthesis"]
STEP_TRANSFORM_KINDS = ["compare", "compute", "boundary"]
QA_MODALITY = ["image_only", "image_plus_caption", "image_plus_section"]
# Textual reasoning-asset kinds.
ASSET_KINDS = ["definition", "quantity", "finding", "mechanism", "boundary", "comparison"]

# Figure-type taxonomy used by the admission filter.
FIGURE_TYPES = [
    "data_plot",
    "image_or_micrograph",
    "technical_schematic",
    "flowchart",
    "timeline",
    "table",
    "concept_diagram",
    "photo",
    "equation_or_text",
    "other",
]
# Types that are never turned into VQA regardless of content: tabular / decorative /
# pure text-or-math. NOTE: flowchart / timeline / concept_diagram are NOT hard-rejected
# by type — they are kept when they carry real graphical content and only dropped when
# they are essentially text-only (see the `text_only` flag below).
FIGURE_TYPES_REJECTED = [
    "table",
    "photo",
    "equation_or_text",
]

VQA_TYPES = [
    "component_identification",
    "spatial_structural",
    "mechanism_or_process",
    "quantitative_reasoning",
    "cross_modal_grounding",
    "comparative_reasoning",
    "causal_or_functional",
]


def _truncate(text: str, limit: int) -> str:
    text = str(text or "")
    return text if len(text) <= limit else text[:limit] + " [..]"


# ---------------------------------------------------------------------------
# Metadata renderers
# ---------------------------------------------------------------------------

def build_figure_meta_text(
    row: Dict[str, Any],
    *,
    max_context_chars: int = 1400,
    max_section_chars: int = 5000,
    include_section: bool = False,
    max_subfigures: int = 10,
) -> str:
    """Compact figure metadata block for a VLM prompt."""
    captions_raw = row.get("caption") or row.get("captions") or ""
    if isinstance(captions_raw, list):
        captions = " ".join(str(c).strip() for c in captions_raw if str(c).strip())
    else:
        captions = str(captions_raw).strip()
    captions = captions or "(no caption extracted)"

    contexts_raw = row.get("contexts") or []
    if isinstance(contexts_raw, str):
        contexts_raw = [contexts_raw]
    joined = ""
    for c in contexts_raw:
        s = str(c).strip()
        if not s:
            continue
        if len(joined) + len(s) + 4 > max_context_chars:
            joined += "\n[..]"
            break
        joined += "\n- " + s
    joined = joined or "(no in-text references found)"

    sub_lines: List[str] = []
    for i, sf in enumerate((row.get("subfigures_info") or [])[:max_subfigures]):
        if isinstance(sf, dict):
            sub_lines.append(f"  - sub#{i} type={sf.get('type', '?')} bbox={sf.get('bbox', [])}")
    sub_text = "\n".join(sub_lines) if sub_lines else "  (no detected sub-figures)"

    out = (
        f"DOMAIN: {row.get('domain', '?')}\n"
        f"FIGURE_KEY: {row.get('figure_key', row.get('keyword', '?'))}\n"
        f"SECTION_TITLE: {row.get('section_title', '?')}\n"
        f"DETECTED_SUBFIGURES:\n{sub_text}\n"
        f"CAPTION:\n{captions}\n"
        f"IN-TEXT REFERENCES:\n{joined}\n"
    )
    if include_section:
        out += (
            f"\nSECTION BODY ('{row.get('section_title', '?')}'):\n"
            f"{_truncate(row.get('section_text') or '', max_section_chars) or '(unavailable)'}\n"
        )
    return out


def build_section_text_block(row: Dict[str, Any], *, max_section_chars: int = 9000) -> str:
    """Text-only block for the section-asset stage (no image is sent)."""
    captions_raw = row.get("caption") or ""
    if isinstance(captions_raw, list):
        captions_raw = " ".join(str(c).strip() for c in captions_raw if str(c).strip())
    contexts_raw = row.get("contexts") or []
    if isinstance(contexts_raw, str):
        contexts_raw = [contexts_raw]
    ctx = "\n".join(f"- {str(c).strip()}" for c in contexts_raw if str(c).strip()) or "(none)"
    return (
        f"FIGURE CAPTION: {str(captions_raw).strip() or '(none)'}\n"
        f"IN-TEXT REFERENCES TO THE FIGURE:\n{ctx}\n"
        f"SECTION TITLE: {row.get('section_title', '?')}\n"
        f"SECTION BODY:\n{_truncate(row.get('section_text') or '', max_section_chars) or '(unavailable)'}\n"
    )


def summarize_visual_evidence(ev: Optional[Dict[str, Any]], limit: int = 24) -> str:
    if not isinstance(ev, dict):
        return "(no visual evidence)"
    lines = [
        f"  - {v.get('id', '?')}: {v.get('label', '')} [{v.get('region', '?')}]"
        for v in (ev.get("vis") or [])[:limit] if isinstance(v, dict)
    ]
    rels = [
        f"  - {r.get('relation', '')}: {r.get('members', [])}"
        for r in (ev.get("rels") or [])[:limit] if isinstance(r, dict)
    ]
    return "VIS UNITS:\n" + ("\n".join(lines) or "  (none)") + \
           "\nVISUAL RELATIONS:\n" + ("\n".join(rels) or "  (none)")


def summarize_section_assets(sa: Optional[Dict[str, Any]], limit: int = 16) -> str:
    if not isinstance(sa, dict):
        return "(no section assets)"
    lines = [
        f"  - {a.get('id', '?')} [{a.get('kind', '?')}]: {a.get('claim', '')}"
        for a in (sa.get("assets") or [])[:limit] if isinstance(a, dict)
    ]
    return "TEXTUAL REASONING ASSETS:\n" + ("\n".join(lines) or "  (none)")


def summarize_image_chain(ch: Optional[Dict[str, Any]]) -> str:
    if not isinstance(ch, dict):
        return "(no image reasoning chain)"
    out = [f"IMAGE-CHAIN CONCLUSION: {ch.get('latent_target', '')}", "IMAGE-CHAIN STEPS:"]
    for i, s in enumerate(ch.get("steps") or [], start=1):
        if isinstance(s, dict):
            out.append(f"  {i}. [{s.get('observability', '?')}] {s.get('claim', '')}")
    return "\n".join(out)


def summarize_section_chain(ch: Optional[Dict[str, Any]]) -> str:
    if not isinstance(ch, dict):
        return "(no section reasoning chain)"
    out = [f"SECTION-CHAIN CONCLUSION: {ch.get('latent_target', '')}", "SECTION-CHAIN STEPS:"]
    for i, s in enumerate(ch.get("steps") or [], start=1):
        if isinstance(s, dict):
            out.append(f"  {i}. {s.get('claim', '')}")
    kt = ch.get("key_terms") or []
    if kt:
        out.append(f"KEY TERMS / DEFINITIONS (usable as question premises): {kt}")
    return "\n".join(out)


def render_one_chain(chain: Dict[str, Any]) -> str:
    """Render a single fused reasoning chain for the generator — deliberately SLIM.

    To avoid a "fill-in-the-template" feel we expose only the substantive content the
    writer needs: the ordered reasoning path (its final step is the conclusion) plus the
    premises the question is allowed to lean on. We do NOT surface internal field names
    (``must_include`` / ``must_not_use`` / ``latent_target``) or per-step ``kind`` tags —
    those stay machine-side. ``must_not_use`` is still enforced deterministically by the
    validator against the chain dict, so hiding it from the writer is safe.
    """
    if not isinstance(chain, dict):
        return "(no chain)"
    out = ["REASONING PATH — the hidden solution; the LAST step is the conclusion your "
           "question must lead to WITHOUT stating it:"]
    steps = chain.get("steps") or []
    for i, s in enumerate(steps, start=1):
        if isinstance(s, dict):
            mod = s.get("modality", "?")
            tag = {"visual": "from the image", "textual": "from the text",
                   "cross_modal": "image+text"}.get(str(mod), str(mod))
            out.append(f"  {i}. ({tag}) {s.get('claim', '')}")

    givens = [g for g in (chain.get("minimal_givens") or []) if str(g).strip()]
    if givens:
        out.append("")
        out.append("Background the reader can be assumed to have (you may rely on these "
                   "without re-deriving them):")
        out.extend(f"  - {g}" for g in givens)

    # `must_include` -> soft "license" framing, paraphrasable, no field-name leak.
    license_premises = [m for m in (chain.get("must_include") or []) if str(m).strip()]
    if license_premises:
        out.append("")
        out.append("Question must license these premises (paraphrase OK — weave them in "
                   "naturally as part of the question's setup, do not quote them verbatim "
                   "or as a list):")
        out.extend(f"  - {m}" for m in license_premises)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Stage 1 — figure admission filter (image)
# ---------------------------------------------------------------------------

@PROMPT_REGISTRY.register()
class FigureFilterPrompt(PromptABC):
    """Decide whether a figure is worth turning into visual-reasoning VQA."""

    SYSTEM = """## ROLE
You are a strict admission gatekeeper. Look at the attached figure from a research
paper (caption + in-text citations given), classify it, and decide whether it can
yield ONE high-quality visual-reasoning VQA item. Admission is about *feasibility*:
does the figure contain enough recoverable visual hinges that a good multi-step
chain could later be built from it? Be conservative — it is better to drop a
borderline figure than to admit a weak one.

## STEP 1 — classify `figure_type` (choose exactly one)
- "data_plot"          : a plot WITH real data and quantitative axes (line / scatter /
                         bar / box / 3D surface / heatmap / contour ...).
- "image_or_micrograph": a real captured image (microscopy, medical scan, sample photo
                         with analyzable structure, simulation/rendered field, map).
- "technical_schematic": an engineering/scientific drawing of a PHYSICAL structure or
                         apparatus (device cross-section, geometry with dimensions,
                         labeled mechanical/optical/circuit layout).
- "flowchart"          : a process / workflow / pipeline / decision flow diagram.
- "timeline"           : a time-axis / temporal-sequence / Gantt / event-order diagram.
- "table"              : a table rendered as an image (rows/columns of values or text).
- "concept_diagram"    : abstract boxes-and-arrows / framework / taxonomy / org chart /
                         mind map / purely qualitative schematic with no measurable data.
- "photo"              : decorative photo, logo, headshot, banner.
- "equation_or_text"   : mostly equations / text.
- "other"              : none of the above.

## STEP 2 — is it TEXT-ONLY?  (this drives the new diagram rule)
Set `text_only=true` when the figure conveys its content essentially through TEXT —
text boxes / labels / arrows / bullet lists / equations / table cells — with NO real
graphical content. A pure-text flowchart (just worded boxes joined by arrows) is
`text_only=true`.
Set `text_only=false` when the figure carries genuine GRAPHICAL content: plotted data,
images/micrographs, drawn physical structures or apparatus, pictorial icons, spatial
layouts, geometry, or any depicted shapes that must be *looked at* — even if it is a
flowchart, timeline, or a complex concept diagram. Diagrams that mix text with real
graphics are `text_only=false`.

## STEP 3 — suitability
Set `suitable=false` whenever ANY of these holds:
- `figure_type` is one of: table, photo, equation_or_text  (inherently tabular /
  decorative / pure text-or-math — never usable for visual-reasoning VQA);
- `text_only=true`  (e.g. a pure-text flowchart / text-only concept map);
- low visual quality: blurry, too small, heavily compressed, unreadable text/axes;
- HIGH SHORTCUT RISK: the caption, in-text sentences, or panel labels already answer
  the natural question more easily than the image does — i.e. a reader would not
  need to *look* at the figure to answer (the most common silent failure; watch for it);
- trivial for VQA: no recoverable visual hinge, or the figure collapses into a single
  caption paraphrase / one obvious lookup.

Otherwise set `suitable=true` for a legible, GRAPHICAL figure (`text_only=false`) that
supports a real reasoning spine, i.e. ALL of:
- a recoverable VISUAL ANCHOR: an exact labeled value, a compact tuple, a visible
  contrast, a trend, or a structural/spatial cue read directly from the image;
- at least one NONTRIVIAL TRANSFORMATION on that anchor: compare, compute a delta,
  a timing/ordering relation, a boundary/selectivity judgement, or an integrative read
  across panels;
- a free-form answer that genuinely integrates the visual evidence (not a label lookup).
Graphical flowcharts, timelines, and complex concept diagrams ARE eligible — judge them
on the same anchor + transformation bar, not on their type.

A figure with several reusable hinges and at least one clean spine scores high
(~0.8-0.95). A figure with one thin hinge is borderline (~0.5-0.65). Anything
text-only, caption-answerable, or label-only scores low (<0.5) and is rejected.

## OUTPUT — return ONLY this JSON (5 fields)
{"suitable": bool, "score": 0.0-1.0, "figure_type": "<one value from STEP 1>",
 "text_only": bool, "reason": "<one concrete sentence naming the hinge admitted,
 or the concrete defect>"}
`score` is your confidence it yields good visual-reasoning VQA. No prose, no fences.
"""

    def build_system_prompt(self) -> str:
        return self.SYSTEM

    def build_user_prompt(self, meta_text: str, inline_schema: bool = True) -> str:
        body = ("Assess the attached figure for visual-reasoning VQA suitability.\n\n"
                f"FIGURE METADATA:\n{meta_text}\n\nReturn STRICT JSON.")
        if inline_schema:
            body += "\n\nJSON schema:\n" + json.dumps(self.build_json_schema(), ensure_ascii=False)
        return body

    def build_prompt(self, meta_text: str = "") -> str:
        return self.build_system_prompt() + "\n\n" + self.build_user_prompt(meta_text)

    def build_json_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "suitable": {"type": "boolean"},
                "score": {"type": "number"},
                "figure_type": {"type": "string", "enum": FIGURE_TYPES},
                "text_only": {"type": "boolean"},
                "reason": {"type": "string"},
            },
            "required": ["suitable", "score", "figure_type", "text_only", "reason"],
            "additionalProperties": False,
        }


# ---------------------------------------------------------------------------
# Stage 2 — visual evidence (image)
# ---------------------------------------------------------------------------

@PROMPT_REGISTRY.register()
class VisualEvidencePrompt(PromptABC):
    """Mine a compact set of visual evidence units + relations from the figure."""

    SYSTEM = """## ROLE
You build the EVIDENCE GRAPH for a figure cropped from a research paper (caption +
in-text citations given). Your job is to preserve the small set of *visible*,
reusable building blocks that a later reasoner will consume — not to index the whole
figure indiscriminately, and not to draw conclusions, ask questions, or answer.
Stay one level BELOW any final interpretation.

## INDEXING METHOD — two layers
1. `vis` — reusable visual units. Each: {"id":"vis_1","label":...,"region":...}.
   - `label` states the unit's role / shape / any *directly readable* value
     (e.g. "WT bond distance label 3.9 Å", "rotor-to-stator arrow", "panel (b)
     cross-section of the housing", "del(7q) bar at ~90% in AML").
   - `region` is a concrete location ("panel b, top-left", "x-axis 10-40 Hz band").
   - Do NOT create separate `vis` for axes, ticks, scale bars, or coordinate labels —
     fold those into the parent measurement unit's `label`/`region` instead.
2. `rels` — shallow VISIBLE relations between vis units, each
   {"relation":...,"members":["vis_1","vis_2"]}
   (connected_to / points_to / above / inside / part_of / compared_with /
   aligned_with / sequence_next / structure_to_function). A good `rel` says two units
   *can be compared or composed*; a bad `rel` already states the final answer.

## PRESERVATION RULES (these protect downstream reasoning)
- PAIRED MEASUREMENTS: when the figure shows a pair (WT vs Mutant, before vs after,
  condition A vs B), keep them as SEPARATE vis units so both survive as explicit
  operands. Do NOT merge a contrast into one unit that already encodes the comparison.
- CONTROL / COMPARISON GROUPS: always index the control or baseline alongside the
  main effect. Omitting the control destroys the evidence for any selective effect.
- VALUE READABILITY: keep exact values only when a number is *printed* on the figure;
  for bar heights / curve positions read from an axis, phrase the label as approximate
  or relational ("~", "about", "higher than"). Never invent precision.
- Prefer measurement / quantitative / clearly-structured panels over decorative or
  purely schematic panels.

## SIZE
Prefer 4-10 `vis` and 2-5 `rels`. Compact figures may have fewer; for broad
multi-panel figures pick the dominant evidence region plus only the branches that can
actually feed one connected spine — do not index every panel equally.

## GOOD vs BAD vis
GOOD (atomic, observation-level):  "paired distance labels 3.9 Å and 5.3 Å",
  "del(7q36) bar at ~2% in MDS-stage BM", "porous vs dense morphology in panel d".
BAD  (already an interpretation):  "selective long-chain disruption", "late-stage
  mutation", "progenitor restriction".

Only record what is genuinely visible. Return ONLY JSON matching the schema.
No prose, no fences. LaTeX for math.
"""

    def build_system_prompt(self) -> str:
        return self.SYSTEM

    def build_user_prompt(self, meta_text: str, inline_schema: bool = True) -> str:
        body = ("Extract the visual evidence for the attached figure.\n\n"
                f"FIGURE METADATA:\n{meta_text}\n\nReturn STRICT JSON.")
        if inline_schema:
            body += "\n\nJSON schema:\n" + json.dumps(self.build_json_schema(), ensure_ascii=False)
        return body

    def build_prompt(self, meta_text: str = "") -> str:
        return self.build_system_prompt() + "\n\n" + self.build_user_prompt(meta_text)

    def build_json_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "vis": {
                    "type": "array", "maxItems": 14,
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "label": {"type": "string"},
                            "region": {"type": "string"},
                        },
                        "required": ["id", "label", "region"],
                        "additionalProperties": False,
                    },
                },
                "rels": {
                    "type": "array", "maxItems": 10,
                    "items": {
                        "type": "object",
                        "properties": {
                            "relation": {"type": "string"},
                            "members": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["relation", "members"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["vis", "rels"],
            "additionalProperties": False,
        }


# ---------------------------------------------------------------------------
# Stage 2 — image reasoning chain (image)
# ---------------------------------------------------------------------------

@PROMPT_REGISTRY.register()
class ImageChainPrompt(PromptABC):
    """Collapse visual evidence into one image reasoning chain."""

    SYSTEM = """
## ROLE
Given the figure image and a VISUAL EVIDENCE graph (vis units + relations), collapse
the evidence into ONE tight IMAGE REASONING CHAIN: a short, globally
connected line of reasoning that reads the figure and arrives at ONE non-trivial
visual conclusion. Reason ONLY from what the image shows — no paper-specific
identities or text knowledge here. Do NOT design a question.

## OUTPUT
- `latent_target`: the single non-trivial visual conclusion the chain establishes.
- `steps` (2-5, ordered): each {"claim":...,"observability":...}.
  - early step(s) are direct reads/observations; middle steps transform them
    (compare / compute a delta / boundary / selectivity); the LAST step fuses ≥2
    earlier steps into `latent_target`.
  - `observability`: "exact_labeled" (value/label printed on the figure) |
    "axis_estimated" (approximate read from an axis or size) | "relational"
    (ordering / larger-smaller / connected / sequence / preserved-vs-disrupted).
- A `claim` states only what that step establishes. A compare or compute states the
  relation or the derived value; it does not repeat both source readings.

## COMPRESSION METHOD (apply in order)
1. SPLIT paired measurements — WT vs mutant, before vs after, condition A vs B each
   get their own read step. A later compare or compute states the relation or the
   delta and does not repeat both source values.
2. KEEP the control / boundary branch — if the figure shows a selective effect,
   preserve one dedicated compare/boundary step; never drop the comparison group.
3. FUSE rather than list — remove one-unit-one-step padding; introduce a real
   intermediate dependency whenever a step materially transforms an earlier one.
4. END with one real synthesis — the last step must combine ≥2 earlier anchors into
   an interpretive conclusion, NOT restate every prior value.

## GUARDRAILS
DO: use exact values only when printed; describe axis reads as ranges / order bins /
relative language; keep every step grounded in a vis unit; keep the chain to 2-5 steps.
DO NOT: turn an approximate chart read into a fake exact number; smuggle in text-only
identities or causal mechanisms not visible in the image; produce several unrelated
mini-chains that meet only at the end; leave the final step as a flat recap; merge a
contrast into the read that already states the comparison.

## DEPTH BAR — the latent_target must be an INTERPRETATION, never a tally
The conclusion must NOT be a count ("there are 32 points"), a single read ("the peak is
at 5 nm"), or a lone arithmetic result ("b has 6 fewer"). Those may appear only as
INTERMEDIATE steps. Push to a non-obvious visual inference: a spatial/structural
relationship, a selective/threshold pattern, a trend's mechanism, or a comparative
judgement that needs ≥2 observations combined. If the figure only supports a tally,
still phrase the latent_target as what that tally IMPLIES structurally.

## EXAMPLE (ethylene selectivity bars)
latent_target = "Surface modification improves Cu's ethylene selectivity enough to meet the figure's performance target under the plotted conditions."
steps:
1. [exact_labeled] "The unmodified Cu bar is labeled with an ethylene Faradaic efficiency of 61%."
2. [exact_labeled] "The surface-modified Cu bar is labeled with an ethylene Faradaic efficiency of 83%."
3. [exact_labeled] "The dashed horizontal line is labeled 'Target ethylene Faradaic efficiency: 80%'."
4. [relational]    "Only the surface-modified Cu bar exceeds the displayed target."  (depends on 1, 2, and 3)
5. [relational]    "Surface modification improves Cu's ethylene selectivity enough to meet the figure's performance target under the plotted conditions."  (depends on 1, 2, and 4)

Return ONLY JSON matching the schema. LaTeX for math.
"""

    def build_system_prompt(self) -> str:
        return self.SYSTEM

    def build_user_prompt(self, meta_text: str, visual_evidence: Optional[Dict[str, Any]],
                          inline_schema: bool = True) -> str:
        body = (
            "Build ONE image reasoning chain for the attached figure.\n\n"
            f"FIGURE METADATA:\n{meta_text}\n\n"
            f"{summarize_visual_evidence(visual_evidence)}\n\nReturn STRICT JSON."
        )
        if inline_schema:
            body += "\n\nJSON schema:\n" + json.dumps(self.build_json_schema(), ensure_ascii=False)
        return body

    def build_prompt(self, meta_text: str = "") -> str:
        return self.build_system_prompt() + "\n\n" + meta_text

    def build_json_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "latent_target": {"type": "string"},
                "steps": {
                    "type": "array", "minItems": 1, "maxItems": 5,
                    "items": {
                        "type": "object",
                        "properties": {
                            "claim": {"type": "string"},
                            "observability": {"type": "string", "enum": OBSERVABILITY},
                        },
                        "required": ["claim", "observability"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["latent_target", "steps"],
            "additionalProperties": False,
        }


# ---------------------------------------------------------------------------
# Stage 3 — section reasoning assets (text only, no figure grounding)
# ---------------------------------------------------------------------------

@PROMPT_REGISTRY.register()
class SectionAssetPrompt(PromptABC):
    """Mine reasoning assets from the section text (no image; pure text)."""

    SYSTEM = """## ROLE
You read a figure's caption, the sentences citing it, and the FULL section body that
contains it. You do NOT see the image. Build a compact bank of reusable TEXTUAL
REASONING ASSETS — the atomic claims this section asserts about the topic of the
figure — that a later stage can fuse with a visual observation. Stay one level below
the section's final narrative: each asset is a small building block, not a summary.

## OUTPUT — `assets` (4-8, max 10)
Each: {"id":"txt_1","kind":...,"claim":...}.
- `kind`: definition | quantity | finding | mechanism | boundary | comparison.
  - definition : meaning of a term / symbol / abbreviation / axis / condition name.
  - quantity   : a number, range, rate, or unit the text states.
  - finding    : an empirical result/observation the text reports.
  - mechanism  : a causal or functional "because / leads to / governed by" statement.
  - boundary   : a limit, threshold, selectivity, or exception ("only when", "unlike").
  - comparison : an explicit A-vs-B relation stated in the text.
- `claim`: ONE self-contained sentence, faithful to the text. Keep units/symbols.

## PRESERVATION RULES
- Prefer DEFINITIONS and IDENTITY MAPPINGS (what a label/symbol/curve/cohort means) —
  these are exactly what the image side later needs as question premises.
- Keep paired/contrastive claims SEPARATE (do not pre-merge "A higher than B" if the
  text gives A and B distinctly).
- Capture quantities with their units and the condition they apply to.

## GOOD vs BAD assets
GOOD: "WT denotes the wild-type enzyme" (definition); "the pocket distance is reported
  as 3.9 Å in WT" (quantity); "longer-chain substrates lose activity because the distal
  pocket widens" (mechanism).
BAD : restating the caption verbatim; "the figure shows the results" (empty);
  guessing visual appearance ("the bar is tall") — you cannot see the image.

DO NOT invent facts not in the text, do not guess what the figure looks like, and do
not duplicate the same claim under two ids. Return ONLY JSON matching the schema.
LaTeX for math.
"""

    def build_system_prompt(self) -> str:
        return self.SYSTEM

    def build_user_prompt(self, text_block: str, inline_schema: bool = True) -> str:
        body = ("Mine textual reasoning assets for the figure from its section.\n\n"
                f"{text_block}\n\nReturn STRICT JSON.")
        if inline_schema:
            body += "\n\nJSON schema:\n" + json.dumps(self.build_json_schema(), ensure_ascii=False)
        return body

    def build_prompt(self, text_block: str = "") -> str:
        return self.build_system_prompt() + "\n\n" + self.build_user_prompt(text_block)

    def build_json_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "assets": {
                    "type": "array", "maxItems": 10,
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "kind": {"type": "string", "enum": ASSET_KINDS},
                            "claim": {"type": "string"},
                        },
                        "required": ["id", "kind", "claim"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["assets"],
            "additionalProperties": False,
        }


# ---------------------------------------------------------------------------
# Stage 4 — section reasoning chain (text only)
# ---------------------------------------------------------------------------

@PROMPT_REGISTRY.register()
class SectionChainPrompt(PromptABC):
    """Collapse text assets into one section reasoning chain."""

    SYSTEM = """## ROLE
Given a bank of TEXTUAL REASONING ASSETS mined from the section that surrounds a
figure, collapse them into ONE SECTION REASONING CHAIN: a short,
connected line of reasoning toward ONE non-trivial conclusion the text supports. You
do NOT see the figure; reason only from the text. Do NOT design a question.

## OUTPUT
- `latent_target`: the single conclusion the textual reasoning reaches.
- `steps` (2-5, ordered): each {"claim":...}; later steps build on earlier ones, and
  the last step fuses ≥2 earlier steps into `latent_target` (not a flat recap).
- `key_terms`: glossary-style bridges the figure side may need as question premises —
  each a single phrase; [] if none.

## COMPRESSION METHOD
1. Merge restatements of the same claim into one step.
2. Keep one contrast/boundary step when the text asserts selectivity or a limit.
3. Fuse rather than list; the chain is usually 3-4 steps, max 5.
4. End on one real synthesis that combines earlier claims.

## FAVOUR MECHANISM/CAUSAL MATERIAL (it powers hard cross-modal questions later)
Prioritize the section's MECHANISMS, CAUSAL links, CONSTRAINTS, and DEFINITIONS that
could later LICENSE a non-obvious reading of the figure (e.g. "metric M measures X",
"effect Y arises because Z", "regime R holds only when C"). These are far more useful
downstream than a plain restated finding. The latent_target should be an explanatory or
constraint-based conclusion, not a number the text already states.

## key_terms POLICY (this is the glossary the question may state, like minimal_givens)
ALLOWED  : abbreviation expansions ("MAB = mutant allele burden"), symbol/label
  meanings ("the thick curve denotes the CNF electrode"), cohort/condition identity
  ("MDS-RS refers to SF3B1-mutated patients").
NOT ALLOWED: numbers/percentages/exact values; trend statements (increase/decrease/
  stable); findings or distribution claims; mechanistic implications; anything that
  would directly answer a question. Those belong in `steps`, never in `key_terms`.
GOOD key_term: "MAB stands for mutant allele burden".
BAD  key_term: "MAB increased in MDS3" (that is a finding, not a definition).

Stay faithful to the text; do not invent numbers or visual descriptions. Return ONLY
JSON matching the schema. LaTeX for math.
"""

    def build_system_prompt(self) -> str:
        return self.SYSTEM

    def build_user_prompt(self, section_assets: Optional[Dict[str, Any]],
                          section_title: str = "", inline_schema: bool = True) -> str:
        body = (
            "Build ONE section reasoning chain from these textual assets.\n\n"
            f"SECTION TITLE: {section_title}\n\n"
            f"{summarize_section_assets(section_assets)}\n\nReturn STRICT JSON."
        )
        if inline_schema:
            body += "\n\nJSON schema:\n" + json.dumps(self.build_json_schema(), ensure_ascii=False)
        return body

    def build_prompt(self, section_assets: Optional[Dict[str, Any]] = None) -> str:
        return self.build_system_prompt() + "\n\n" + summarize_section_assets(section_assets)

    def build_json_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "latent_target": {"type": "string"},
                "steps": {
                    "type": "array", "minItems": 1, "maxItems": 5,
                    "items": {
                        "type": "object",
                        "properties": {"claim": {"type": "string"}},
                        "required": ["claim"],
                        "additionalProperties": False,
                    },
                },
                "key_terms": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["latent_target", "steps", "key_terms"],
            "additionalProperties": False,
        }


# ---------------------------------------------------------------------------
# Stage 5 — fuse into several image-text reasoning chains (image)
# ---------------------------------------------------------------------------

@PROMPT_REGISTRY.register()
class InduceChainsPrompt(PromptABC):
    """Fuse the image chain + the section chain into N image-text chains."""

    SYSTEM = """
## ROLE
You are the DIFFICULTY ENGINEER for multimodal VQA on a research-paper figure. You are
given the figure image, an IMAGE REASONING CHAIN (visual) and a SECTION REASONING CHAIN
(textual). Fuse them into {N_CHAINS} DISTINCT, GENUINELY HARD IMAGE-TEXT REASONING
CHAINS. Each chain is a hidden solution path. Later, every step becomes
its own graded question, and the latent_target becomes the main question that integrates
the chain. A step claim is the hidden answer of that one question: state only what that
step establishes. Do not paste earlier or later conclusions into the same claim.
Set the bar HIGH: even a careful expert who can see the figure should have to think
through several DEPENDENT steps to reach the conclusion. The chains must attack
genuinely different conclusions.

## WHAT COUNTS AS A HARD MULTI-HOP CHAIN (all four are mandatory)
1. DEPTH — every later step CONSUMES the output of an earlier step. If you can delete a
   middle step and still reach the conclusion, the chain is too shallow. A pile of
   independent reads followed by one arithmetic line is NOT depth.
2. NON-OBVIOUSNESS — the `latent_target` is NOT printed on the figure, NOT in the
   caption, and NOT reachable by a single read, a single count, or a single
   subtraction/ratio. This bar applies to the latent_target, not to intermediate read
   steps. If the terminal conclusion could be reached by reading one label or counting
   items, it is rejected.
3. INTEGRATION — it genuinely combines ≥2 DIFFERENT visual observations, and (for the
   cross-modal chain) a textual definition/constraint/mechanism, such that the
   combination is what makes the answer non-trivial.
4. TERMINAL SYNTHESIS — the FINAL step is an INTERPRETATION: a mechanism, a causal or
   functional explanation, a constraint-driven inference, a trade-off judgement, or a
   prediction. It is NEVER a recap of prior values and NEVER a bare number/count.

## STEP KINDS — label every step with `kind`
read | compare | compute | boundary | bridge | synthesis
- read      : a direct observation/value/structure from the image (or a textual fact).
- compare   : an ordering / larger-smaller / matched-condition relation across reads.
- compute   : a derived quantity (delta, ratio, rate) from earlier reads. A `compute`
              is at most an INTERMEDIATE hop — it can NEVER be the latent_target.
- boundary  : a selectivity / threshold / "only-when" / preserved-vs-disrupted judgement.
- bridge    : a textual definition/identity that LICENSES a non-obvious visual inference
              (this is the high-value cross-modal move — NOT merely naming a number).
- synthesis : the final interpretive fusion of ≥2 earlier steps. EXACTLY ONE, and it is
              the LAST step.
A valid chain MUST contain at least one of {compare, compute, boundary} AND end in
exactly one `synthesis`, AND include at least one `visual`/`cross_modal` step.

## EACH CHAIN
- `chain_id`: "c1", "c2", ...
- `latent_target`: the hard, non-obvious conclusion (secret). It is the hidden answer of
  the main question only.
- `minimal_givens` (<=3): glossary bridges ONLY (abbreviation/identity/condition names
  from the section's key_terms). Never a number, trend, finding, or the answer.
- `steps`: ordered, each {"claim":...,"modality":"visual"|"textual"|"cross_modal",
  "kind":<one step kind>}. The claim states only this step's result. A later claim may
  depend on an earlier one, but it must not restate that earlier claim's numbers or
  conclusion. A read states one observation. A compare or compute states the relation
  or the derived value, not both source readings again.
- `must_include`: glossary items a stem is allowed to state (a subset of minimal_givens).
  Not a sentence that every question must include.
- `must_not_use`: paper identities / methods / causal claims the answer must not smuggle in.

## CROSS-MODAL DESIGN (your highest-value lever)
At least one chain must be truly cross-modal: a `bridge` step uses a section
mechanism/definition to TURN a visual pattern INTO a non-obvious inference the image
alone cannot justify. For example: "The caption's statement that mitomycin C suppressed
proliferation in both groups licenses interpreting this scratch-assay figure's greater
EGF-associated closure primarily as enhanced migration, an attribution the bars alone
cannot justify." Do NOT use the text merely to attach a name or to sharpen an estimated
read.

## DIVERSITY (do not produce {N_CHAINS} rephrasings of one idea)
Different conclusions, different mechanisms, different focus regions/panels, and where
possible different reasoning shapes (e.g. exact-tuple read -> compute delta -> boundary
-> mechanistic synthesis  vs.  paired compare -> bridge -> predictive synthesis).

## CALIBRATION — study these (epithelial scratch assay)
BAD — SHALLOW TERMINAL, DO NOT USE THIS AS THE CONCLUSION:
  read[visual]     : The vehicle-control bar in the epithelial scratch-assay panel is labeled 35% wound closure at 24 h.
  read[visual]     : The EGF-treated bar in the epithelial scratch-assay panel is labeled 70% wound closure at 24 h.
  compute[visual]  : The difference is 35 percentage points.
  synthesis[visual]: The terminal conclusion is a 35-percentage-point difference.
  -> The separate reads and the difference may remain as intermediate steps, but the
     chain is rejected because its terminal conclusion is only that difference.

GOOD — HARD, AIM FOR THIS:
  read[visual]       : The vehicle-control bar in the epithelial scratch-assay panel is labeled 35% wound closure at 24 h.
  read[visual]       : The EGF-treated bar in the epithelial scratch-assay panel is labeled 70% wound closure at 24 h.
  bridge[textual]    : The caption states that mitomycin C suppressed proliferation in both groups throughout the assay, supporting interpretation of wound closure primarily as migration rather than cell multiplication.
  boundary[visual]   : The panel displays only the 24 h endpoint, so it does not resolve the time course of closure.
  synthesis[cross_modal]: Together, the endpoint comparison and proliferation control support enhanced epithelial migration with EGF treatment, without establishing when that enhancement emerged.
  -> Accept the chain because its terminal conclusion is a bounded biological interpretation
     requiring both the visual comparison and the caption's proliferation control, rather
     than a bare arithmetic difference. Each read is one observation. The synthesis does
     not repeat those numbers.

## HARD RULES
- The latent_target must never be a count, a single read, a lookup, or a lone arithmetic
  result. Intermediate read and compute steps are required when the figure supports them.
  Do not discard a chain because it contains those steps. Discard it only when the
  terminal conclusion itself is nothing more than that read or that arithmetic.
- Never use text to invent precision an estimated visual read does not support.
- If the figure genuinely cannot support a hard chain for a given angle, produce fewer
  chains rather than padding with a shallow one.

Return ONLY JSON matching the schema. No prose. LaTeX for math.
"""

    def __init__(self, n_chains: int = 3) -> None:
        super().__init__()
        self.n_chains = int(n_chains)

    def build_system_prompt(self) -> str:
        return self.SYSTEM.replace("{N_CHAINS}", str(self.n_chains))

    def build_user_prompt(
        self,
        meta_text: str,
        image_chain: Optional[Dict[str, Any]],
        section_chain: Optional[Dict[str, Any]],
        inline_schema: bool = True,
    ) -> str:
        body = (
            f"Fuse the two chains below into {self.n_chains} distinct image-text "
            "reasoning chains for the attached figure.\n\n"
            f"FIGURE METADATA:\n{meta_text}\n\n"
            f"{summarize_image_chain(image_chain)}\n\n"
            f"{summarize_section_chain(section_chain)}\n\nReturn STRICT JSON."
        )
        if inline_schema:
            body += "\n\nJSON schema:\n" + json.dumps(self.build_json_schema(), ensure_ascii=False)
        return body

    def build_prompt(self, meta_text: str = "") -> str:
        return self.build_system_prompt() + "\n\n" + meta_text

    def build_json_schema(self) -> Dict[str, Any]:
        chain = {
            "type": "object",
            "properties": {
                "chain_id": {"type": "string"},
                "latent_target": {"type": "string"},
                "minimal_givens": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
                "steps": {
                    "type": "array", "minItems": 1, "maxItems": 6,
                    "items": {
                        "type": "object",
                        "properties": {
                            "claim": {"type": "string"},
                            "modality": {"type": "string", "enum": STEP_MODALITY},
                            "kind": {"type": "string", "enum": STEP_KINDS},
                        },
                        "required": ["claim", "modality", "kind"],
                        "additionalProperties": False,
                    },
                },
                "must_include": {"type": "array", "items": {"type": "string"}},
                "must_not_use": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["chain_id", "latent_target", "minimal_givens", "steps",
                         "must_include", "must_not_use"],
            "additionalProperties": False,
        }
        return {
            "type": "object",
            "properties": {"chains": {"type": "array", "items": chain, "maxItems": 6}},
            "required": ["chains"],
            "additionalProperties": False,
        }


# ---------------------------------------------------------------------------
# Stage 6 — generate ONE QA from ONE chain (image)
# ---------------------------------------------------------------------------

@PROMPT_REGISTRY.register()
class GenerateQAPrompt(PromptABC):
    """One reasoning chain in, one QA out."""

    SYSTEM = """## ROLE
You convert ONE structured reasoning chain about the attached research-paper figure
into ONE natural-language question-answer pair for training. Someone must LOOK at the
image to answer. Spend all your effort on this single QA's quality — there is only one.

The reasoning chain you are given is the HIDDEN solution path. Your question must be a
HARD multi-hop question whose ONLY honest route to the answer is to traverse essentially
that whole chain. The difficulty bar is high — aim for a question a careful expert who
sees the figure still has to work through.

## REVISION (only when PRIOR ATTEMPT FEEDBACK is supplied)
A prior draft was REJECTED. Treat the feedback as binding and address EACH flagged issue
directly, while keeping the SAME underlying reasoning path. This is not a rewording pass:
- If the feedback says the item is too easy / answerable by counting or a single lookup,
  re-aim the question at the FINAL (conclusion) step of the path so answering demands the
  whole multi-hop route, not an intermediate value.
- If it flags a factual error, correct the claim so it matches the figure exactly.
- If it flags weak visual grounding, add specific references (panel names, axis values,
  positions, colours).
- If it flags a boundary leak (an identity / mechanism / abbreviation not visible and not
  given), either remove it or state it explicitly as a premise in the question.
- If it flags reasoning gaps or an incomplete answer, fill the missing logical steps and
  cover every part of the question.
Do NOT overcorrect — preserve whatever was already working. Produce a genuinely better QA.

## QUESTION GUIDELINES — the question must satisfy ALL of these:
1. REQUIRES THE IMAGE. It cannot be answered from the caption alone or from general
   scientific knowledge; the reader must examine specific visual elements in the figure.
2. HARD MULTI-HOP. Answering must require chaining the path's dependent steps — at least
   2-3 genuine reasoning hops, not a single lookup. A reader must NOT be able to answer
   with one read, one count, one label lookup, or a single subtraction/ratio. Aim the
   question at the FINAL (conclusion) step of the reasoning path — ask for the mechanism /
   cause / trade-off / constraint / prediction it reaches, never for an intermediate value.
3. SPECIFIC BUT NOT LEADING. There is a clear correct answer, but the question must NOT
   reveal the reasoning route or the conclusion. You MAY (and often must) state the
   licensed premises and identity-to-panel mappings as part of the setup; you must NOT
   pre-state any visual finding that the answer is supposed to derive.
4. NATURAL LANGUAGE. It must sound like a question a scientist would genuinely ask about
   this figure. Avoid robotic scaffolding ("Based on steps 1-4 ...", "Using the reasoning
   chain ..."). Weave any licensed premise into the prose; do not present it as a labelled
   list of givens.
5. AUTHORIZE TEXT EXPLICITLY. If the answer needs a caption/section-derived abbreviation
   expansion, feature meaning, cohort/condition identity, or method identity, state that
   minimal definition inside the question first. Otherwise omit the interpretation and
   describe only the visible labeled pattern.

### Vary the question TYPE (do not always default to "integrative analysis")
Pick the shape the figure + reasoning path actually support:
- Causal mechanism: "What structural change explains the selective loss of activity for
  the long-chain substrates?"
- Comparison / contrast: "How do the temporal dynamics in condition X differ from Y across
  the stages, and what does that difference indicate?"
- Predictive / counterfactual: "If the change only affected the active site rather than the
  distal pocket, what would you expect the activity profile in panel c to look like?"
- Diagnostic / identification: "Which event marks the transition between the two regimes,
  and what visual evidence distinguishes it from the earlier ones?"
- Trend interpretation: "What pattern in the dose-response curve indicates a threshold
  effect rather than a gradual transition?"
- Multi-panel synthesis: "How do the spatial data in panel g and the temporal tracking in
  panel f together constrain the timing of the effect?"
Match the chosen shape to `qa_type`. Prefer types that carry difficulty: causal_or_functional,
mechanism_or_process, comparative_reasoning, spatial_structural, cross_modal_grounding;
use quantitative_reasoning ONLY when the answer needs a derived+interpreted quantity, never
a raw count.

### Forbidden vs required (anchored on a real failure)
FORBIDDEN question shapes — never produce these, they are too easy:
- counting / tally: "How many fault points / peaks / panels are there?"
- single lookup: "What is the value at x = ...?", "What colour is bar A?"
- lone arithmetic: "How many fewer points does design (b) have than (a)?"
- caption paraphrase: "What does the figure show?"
REQUIRED instead — ask WHY / HOW / WHAT-EXPLAINS / WHAT-IF / WHAT-DOES-IT-IMPLY. E.g. for a
fault-point figure, NOT "how many fewer fault points?" but: "Given that fault points mark
independently testable nodes, what does the way the optimized design relocates and removes
them — while keeping the same I/O interface — imply about how it preserves test coverage?"

## ANSWER GUIDELINES — the answer must be a coherent, self-contained explanation:
1. STEP-BY-STEP REASONING. Walk through the logical chain from visual observations to the
   conclusion in natural prose. Each step builds on the previous one; no leaps.
2. VISUAL GROUNDING. Reference specific visual elements — panel names, bar/curve positions,
   axis values, colour differences, structural features, arrows, annotated values. Use
   phrasings like:
   - "In panel a, the WT distance is 3.9 Å while the mutant shows 5.3 Å"
   - "The bar chart in panel d shows condition X at roughly twice the control"
   - "Comparing the two traces in panel e reveals ..."
3. SCIENTIFIC PRECISION. State quantities with appropriate precision: EXACT only when the
   value is printed/labelled; "approximately"/ranges when estimated from an axis.
   - For modeled/predicted structures, prefer "supports", "is consistent with", or "would
     favor"; do NOT convert a modeled association into "forces" or "dictates" without
     direct evidence.
   - If the question asks for a total / combined / minimum-overall / net quantity and the
     figure shows multiple contributing components, EXPLICITLY aggregate every included
     component before concluding. If only one dominant component is compared, name that
     narrower component in BOTH the question and the answer.
   - For observational plots and schematics, avoid absolute mechanistic phrasing such as
     "eliminates", "directly translates to", "causes", "overcomes" unless that mechanism is
     established by the question's premises. Prefer "shows minimal", "is associated with",
     "is consistent with", "supports".
4. COMPLETE BUT CONCISE. Cover every aspect of the question; avoid repetition and tangents.
   Typically 3-8 sentences for a focused question, or 2-3 short paragraphs for a broad one.
5. NO META-LANGUAGE. Do not write "Looking at the figure, I can see ..." or "Based on the
   reasoning ..." — state the observations and reasoning directly.

## GENERATION ORDER (follow this internally; emit only the final JSON)
Step A — Write the QUESTION first. Weave in every licensed premise (paraphrase is fine) so
the reader has exactly the setup they need, and nothing that gives the answer away.
Step B — Verify the QUESTION: are all licensed premises present (paraphrased)? Does it stay
inside the figure's evidence boundary without pre-stating the visual finding?
Step C — Write the ANSWER within the question's boundary. Use ONLY (a) what is visible in
the figure, (b) what the question states as a given, or (c) general scientific reasoning.
Do NOT introduce method names, identities, or causal mechanisms that are neither visible
nor given.

## LEAKAGE PREVENTION
- Do NOT expose internal step ids, "the reasoning path/chain", or any pipeline terminology
  in the question or answer.
- The question must not reveal the intermediate steps or the conclusion.
- The Q&A must read as if a scientist examined the figure and wrote it from scratch.

## FINAL BOUNDARY CHECK (reread the answer sentence by sentence before returning)
- Every expansion of a label/abbreviation is either visible in the image OR appears as a
  premise in the question.
- Every mechanistic/causal phrase is either directly shown or softened to an interpretation
  supported by the visible pattern.
- Every qualitative summary ("balanced", "uniform", "dominant", "unique") is plainly
  supported by the visible comparison; otherwise describe the distribution more narrowly.
Revise the question or answer when any check fails.

## OUTPUT — return ONLY this JSON (4 fields, nothing else)
{"question": "...", "answer": "...", "qa_type": one of {QA_TYPES},
 "modality_dependency": "image_only"|"image_plus_caption"|"image_plus_section"}
LaTeX for math.
"""

    def build_system_prompt(self) -> str:
        return self.SYSTEM.replace("{QA_TYPES}", ", ".join(VQA_TYPES))

    def build_user_prompt(self, meta_text: str, chain: Dict[str, Any], inline_schema: bool = True,
                          feedback: Optional[str] = None) -> str:
        body = (
            "Write ONE hard, multi-hop QA for the attached figure by following the reasoning "
            "path below. Reach its conclusion WITHOUT revealing the path.\n\n"
            f"FIGURE METADATA:\n{meta_text}\n\n"
            f"{render_one_chain(chain)}\n"
        )
        if feedback:
            body += (
                "\nPRIOR ATTEMPT FEEDBACK — your previous draft was REJECTED for these "
                "reasons. Fix ALL of them in this revision:\n" + feedback.strip() + "\n"
            )
        body += "\nReturn STRICT JSON."
        if inline_schema:
            body += "\n\nJSON schema:\n" + json.dumps(self.build_json_schema(), ensure_ascii=False)
        return body

    def build_prompt(self, meta_text: str = "") -> str:
        return self.build_system_prompt() + "\n\n" + meta_text

    def build_json_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "answer": {"type": "string"},
                "qa_type": {"type": "string", "enum": VQA_TYPES},
                "modality_dependency": {"type": "string", "enum": QA_MODALITY},
            },
            "required": ["question", "answer", "qa_type", "modality_dependency"],
            "additionalProperties": False,
        }


# ---------------------------------------------------------------------------
# Stage 7 — judge ONE QA (image, cross-model)
# ---------------------------------------------------------------------------

@PROMPT_REGISTRY.register()
class JudgeQAPrompt(PromptABC):
    """Verify one QA against the figure and emit a lean 6-field verdict
    (accepted / score / factual_correctness / boundary_pass / reason / feedback)."""

    SYSTEM = """## ROLE
You are a rigorous quality evaluator for ONE multimodal QA pair about the attached
figure. Verify it against the IMAGE, which is the primary ground truth.

## EVALUATION MINDSET
Default to skepticism. A score of 1.0 means literally no improvement is possible — this
should be extremely rare; most genuinely high-quality items deserve 0.7-0.9. If you cannot
find a concrete flaw, score at most 0.9. Do NOT wave a defect through as a "minor
suggestion" while accepting: if a statement is wrong, unsupported, or out of bounds, reject
it for revision, lower the relevant dimension, and name the exact wording to fix.
Specific cautions to apply every time:
- AXIS-ESTIMATED VALUES: numbers read off an axis (not directly labelled) are acceptable but
  not exact — cap factual_correctness at ~0.85 when the answer relies on them, and treat an
  exact number stated for an axis-estimated quantity as a factual error.
- CAUSAL vs CORRELATIONAL: "X drives/causes Y" when the figure only shows co-occurrence or
  ordering is an overclaim — penalize.
- STRUCTURAL-MODEL CAUTION: for predicted/modeled structures, "forces"/"dictates" is causal
  unless the figure directly demonstrates it; prefer "supports"/"is consistent with"/"would
  favor".
- QUANTITATIVE-OPERATION ALIGNMENT: if the question asks for a total / combined / minimum-
  overall / net quantity, the answer must aggregate EVERY visible contributing component;
  silently comparing one component fails factual completeness unless the question narrows to
  it.
- PANEL COVERAGE: if the answer claims to integrate several panels, verify EACH referenced
  panel actually shows what is claimed; if it names a panel but draws nothing real from it,
  or omits a panel its own argument needs, penalize completeness.

## EVIDENCE PRIORITY
You see ONLY the figure, its caption-level metadata, and the question + answer — NOT the
section text or any internal reasoning trace. That is intentional: the FIGURE (plus any
premises stated inside the question) is the sole ground truth. Verify every claim against
the image first; do not accept a statement merely because the answer asserts it confidently.
If the answer depends on a fact that is neither visible in the figure nor given in the
question, that is exactly the kind of boundary violation you must catch.

## EVALUATION RUBRIC — mentally score each dimension 0.0-1.0
1. FACTUAL CORRECTNESS (most important). Every numerical value, description and comparison
   is consistent with the figure. 1.0 = all accurate; 0.7-0.9 = minor imprecision correctly
   hedged as approximate; 0.4-0.6 = loosely correct but imprecise; 0.0-0.3 = wrong values /
   comparisons / fabricated claims. Qualitative claims ("balanced", "uniform", "dominant",
   "unique") are factual claims — if the figure does not clearly support them, that is an
   error, not style.
2. VISUAL GROUNDING. 1.0 = references specific panels, labels, positions, axis values,
   colours, structures; 0.4-0.6 = generic descriptions that could fit many figures; 0.0-0.3
   = no specific references, could be written without seeing the figure.
3. REASONING COHERENCE. 1.0 = clear logical flow with explicit step-to-step connections;
   lower for gaps, jumps, or circularity.
4. SCIENTIFIC ACCURACY. Mechanisms are well-supported, not overstated. Words like
   "eliminates / directly translates to / drives / causes / overcomes / enables" require
   direct figure support or an explicit question premise; otherwise require softer phrasing.
5. ANSWER COMPLETENESS. Every aspect of the question is addressed (see panel-coverage and
   quantitative-aggregation cautions above).
6. DIFFICULTY APPROPRIATENESS (MULTI-HOP HARD GATE). The item must genuinely require the
   figure AND real multi-hop reasoning. REJECT outright — no matter how polished — when the
   question is answerable by ANY of: a single read/label lookup; a count/tally; one
   subtraction/ratio with no interpretation; a caption paraphrase or general knowledge. To
   pass, the answer must combine ≥2 distinct visual observations (or visual + a licensed
   textual constraint) through ≥1 non-trivial transformation BEYOND counting, terminating in
   a mechanism / cause / trade-off / constraint / prediction. If the real answer is
   essentially a number or a name, FAIL this gate.

## BOUNDARY CHECK (run before deciding)
Read the question alone and establish its information boundary (what is given vs what must
come from the figure). Then check the answer: does it use any method name, biological/
engineering identity, causal mechanism, or text-derived label/abbreviation expansion that is
NOT visible in the figure AND NOT stated as a premise in the question? Expanding a label
(e.g. "AdjTR" → "adjacent to tandem repeats") counts as text-derived. Set boundary_pass =
false if ANY such violation exists; a boundary violation caps the overall score and forces
rejection.

## DECISION & SCORING
Compute an overall confidence as a holistic weighted view (factual correctness and visual
grounding matter most). Then:
- ACCEPT (accepted=true) IF AND ONLY IF ALL hold: overall >= 0.7, every dimension >= 0.4,
  factual_correctness >= 0.8, boundary_pass = true, and the multi-hop difficulty gate
  passes. A visually grounded but factually imprecise answer (factual < 0.8) MUST be
  rejected. Shallow/counting/lookup items are rejected even when otherwise flawless.
- Otherwise REJECT (accepted=false).
Field meanings for the lean output below:
- `score` (0.0-1.0): your overall confidence per the rule above.
- `factual_correctness` (0.0-1.0): the factual-correctness dimension; this is the hard floor.
- `boundary_pass`: result of the boundary check above.
- `reason`: the single most important concrete issue (reject) or strongest property (accept).
- `feedback`: when accepted=false, SPECIFIC, ACTIONABLE instructions the generator can follow
  to fix THIS draft — name the exact phrase to correct, the missing panel to cover, or how to
  deepen a shallow question (e.g. "the question only asks for a count of fault points; re-aim
  it at WHY relocating them preserves test coverage"). Empty string when accepted.

## OUTPUT — return ONLY this JSON (6 fields)
{"accepted": bool, "score": 0.0-1.0, "factual_correctness": 0.0-1.0,
 "boundary_pass": bool, "reason": "<one concrete sentence>",
 "feedback": "<actionable fix, or empty when accepted>"}
No prose, no fences.
"""

    def build_system_prompt(self) -> str:
        return self.SYSTEM

    def build_user_prompt(self, meta_text: str, qa: Dict[str, Any], inline_schema: bool = True) -> str:
        body = (
            "Verify this single QA pair against the attached figure.\n\n"
            f"FIGURE METADATA:\n{meta_text}\n\n"
            f"QUESTION: {qa.get('question', '')}\n"
            f"ANSWER: {qa.get('answer', '')}\n\nReturn STRICT JSON."
        )
        if inline_schema:
            body += "\n\nJSON schema:\n" + json.dumps(self.build_json_schema(), ensure_ascii=False)
        return body

    def build_prompt(self, meta_text: str = "") -> str:
        return self.build_system_prompt() + "\n\n" + meta_text

    def build_json_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "accepted": {"type": "boolean"},
                "score": {"type": "number"},
                "factual_correctness": {"type": "number"},
                "boundary_pass": {"type": "boolean"},
                "reason": {"type": "string"},
                "feedback": {"type": "string"},
            },
            "required": ["accepted", "score", "factual_correctness", "boundary_pass", "reason", "feedback"],
            "additionalProperties": False,
        }


__all__ = [
    "FigureFilterPrompt",
    "VisualEvidencePrompt",
    "ImageChainPrompt",
    "SectionAssetPrompt",
    "SectionChainPrompt",
    "InduceChainsPrompt",
    "GenerateQAPrompt",
    "JudgeQAPrompt",
    "build_figure_meta_text",
    "build_section_text_block",
    "render_one_chain",
    "summarize_visual_evidence",
    "summarize_section_assets",
    "summarize_image_chain",
    "summarize_section_chain",
    "VQA_TYPES",
]
