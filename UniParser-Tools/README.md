# UniParser-Tools

Vendored copy of UniParser-Tools `v1.0.0rc1`, the Python client and post-processing library used by this synthesis pipeline.

Upstream: https://github.com/dptech-corp/UniParser-Tools

The UniParser service itself is a hosted parser. PDF parsing needs a UniParser API key. Caption extraction from an existing `pages_dict` JSON file runs locally and does not call the service.

## What this copy contains

- `uniparser_tools/`: client, layout ordering, caption extraction, and helpers
- `requirements.txt`, `pyproject.toml`, `setup.py`

Playground PDFs, notebooks, tests, and the MCP server are omitted.

Caption extraction uses a small compatibility fallback for `page.get_pixmap`, so current PyMuPDF releases work as well as the upstream pin `PyMuPDF==1.25.4`.

## Install

From the synthesis `code/` directory:

```bash
pip install -r requirements.txt
```

The pipeline adds this directory to `sys.path` automatically. You can also install the package:

```bash
pip install -e ./UniParser-Tools
```

To use another checkout, set `UNIPARSER_TOOLS_HOME` to that directory.

## PDF parse (Step 01)

```python
import os
from uniparser_tools.api.clients import UniParserClient
from uniparser_tools.common.constant import ParseMode, ParseModeTextual

parser = UniParserClient(
    host=os.getenv("UNIPARSER_HOST", "https://uniparser.dp.tech/"),
    api_key=os.environ["UNIPARSER_API_KEY"],
)
trigger = parser.trigger_file(
    file_path="paper.pdf",
    textual=ParseModeTextual.DigitalExported,
    table=ParseMode.OCRFast,
    molecule=ParseMode.OCRFast,
    chart=ParseMode.DumpBase64,
    figure=ParseMode.DumpBase64,
    expression=ParseMode.DumpBase64,
    equation=ParseMode.OCRFast,
)
result = parser.get_result(trigger["token"], pages_dict=True)
```

Write `result["pages_dict"]` to `pdf_parser/<domain>/<stem>.json`. Caption extraction reads that file together with the PDF.

Register for an API key at https://uniparser.dp.tech/.

## License

The upstream repository lists the license as pending. This vendored copy is included so the synthesis pipeline can run caption extraction without a separate checkout. Check the UniParser terms of service before using the hosted parser.
