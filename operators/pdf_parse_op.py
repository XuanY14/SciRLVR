"""Step 01 — parse each PDF with UniParser and write pages_dict JSON."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage

from utils.uniparser_path import ensure_uniparser_on_path

DEFAULT_HOST = "https://uniparser.dp.tech/"
TOKEN_RE = re.compile(r"^[-\._?=&a-zA-Z0-9]{1,128}$")


def _valid_token(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    token = str(value).replace("/", "_")
    if TOKEN_RE.match(token):
        return token
    return None


def _pages_dict_ok(json_path: Path) -> bool:
    if not json_path.is_file() or json_path.stat().st_size <= 0:
        return False
    try:
        pages = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return bool(pages and pages[0] and isinstance(pages[0][0], dict) and pages[0][0].get("token"))


@OPERATOR_REGISTRY.register()
class PdfParseOp(OperatorABC):
    """One PDF row in → same row with json_path pointing at pages_dict JSON."""

    def __init__(
        self,
        pdf_root: str,
        json_root: str,
        host: Optional[str] = None,
        api_key: Optional[str] = None,
        skip_existing: bool = True,
        poll_seconds: float = 2.0,
        poll_attempts: int = 60,
    ) -> None:
        self.logger = get_logger()
        self.pdf_root = pdf_root
        self.json_root = json_root
        self.host = host or os.environ.get("UNIPARSER_HOST") or DEFAULT_HOST
        self.api_key = api_key or os.environ.get("UNIPARSER_API_KEY")
        self.skip_existing = bool(skip_existing)
        self.poll_seconds = float(poll_seconds)
        self.poll_attempts = int(poll_attempts)
        Path(json_root).mkdir(parents=True, exist_ok=True)
        ensure_uniparser_on_path()

    @staticmethod
    def get_desc(lang: str = "en") -> str:
        return "Step01 parse PDF with UniParser and write pages_dict JSON."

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

    def _client(self):
        if not self.api_key:
            raise RuntimeError("UNIPARSER_API_KEY is required for Step 01 PDF parse")
        from uniparser_tools.api.clients import UniParserClient

        return UniParserClient(host=self.host, api_key=self.api_key)

    def _fetch_pages_dict(self, client, token: str) -> List[Any]:
        last: Dict[str, Any] = {}
        for _ in range(max(1, self.poll_attempts)):
            last = client.get_result(token, pages_dict=True) or {}
            status = last.get("status")
            pages = last.get("pages_dict")
            if status == "success" and pages:
                return pages
            if status == "error":
                raise RuntimeError(last.get("message") or last.get("description") or str(last))
            time.sleep(self.poll_seconds)
        raise RuntimeError(f"UniParser result not ready for token {token}: {last}")

    def _parse_one(self, client, pdf_path: str, json_path: str, token: Optional[str]) -> str:
        from uniparser_tools.common.constant import ParseMode, ParseModeTextual

        pdf_p = Path(pdf_path)
        json_p = Path(json_path)
        if not pdf_p.is_file():
            raise FileNotFoundError(f"pdf not found: {pdf_path}")
        if self.skip_existing and _pages_dict_ok(json_p):
            return "skipped"

        trigger = client.trigger_file(
            file_path=str(pdf_p),
            token=token,
            textual=ParseModeTextual.DigitalExported,
            table=ParseMode.OCRFast,
            molecule=ParseMode.OCRFast,
            chart=ParseMode.DumpBase64,
            figure=ParseMode.DumpBase64,
            expression=ParseMode.DumpBase64,
            equation=ParseMode.OCRFast,
        )
        if not trigger or trigger.get("status") != "success":
            raise RuntimeError(f"trigger_file failed: {trigger}")
        result_token = trigger.get("token") or token
        if not result_token:
            raise RuntimeError(f"trigger_file returned no token: {trigger}")
        pages = self._fetch_pages_dict(client, result_token)
        json_p.parent.mkdir(parents=True, exist_ok=True)
        json_p.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
        return "ok"

    def run(self, storage: DataFlowStorage) -> str:
        self.logger.info("Running PdfParseOp (Step 01) ...")
        ensure_uniparser_on_path()
        df: pd.DataFrame = storage.read("dataframe")
        client = None
        out_rows: List[Dict[str, Any]] = []
        for idx, row in df.iterrows():
            row_d = row.to_dict()
            pdf_path, json_path, domain = self._resolve_paths(row_d)
            if not pdf_path or not json_path:
                self.logger.warning(f"row {idx}: cannot resolve PDF/JSON paths")
                continue
            token = _valid_token(row_d.get("token") or row_d.get("stem") or row_d.get("doi"))
            try:
                if self.skip_existing and _pages_dict_ok(Path(json_path)):
                    status = "skipped"
                else:
                    if client is None:
                        client = self._client()
                    status = self._parse_one(client, pdf_path, json_path, token)
            except Exception as e:  # noqa: BLE001
                self.logger.warning(f"parse failed for {pdf_path}: {e}")
                continue
            out = dict(row_d)
            out["pdf_path"] = pdf_path
            out["json_path"] = json_path
            if domain:
                out["domain"] = domain
            out["pdf_parse_status"] = status
            out_rows.append(out)

        if not out_rows:
            out_path = storage.write(pd.DataFrame([{"_empty": True}]))
            self.logger.warning(f"No parsed PDFs; placeholder at {out_path}")
            return "json_path"

        out_path = storage.write(out_rows)
        self.logger.info(f"Step 01 wrote {len(out_rows)} PDF rows to {out_path}")
        return "json_path"
