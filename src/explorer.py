"""Bundle completed comparisons in one portable, offline HTML file."""

import base64
import gzip
import json
from pathlib import Path


def bundle(destination, entries):
    """Each entry identifies the files produced by this run, never a stale plan."""
    pages = []
    for label, folder, planned in entries:
        names = ["trajectories"] + (["intervention"] if planned else [])
        sources = []
        for name in names:
            raw = (folder / (name + ".html")).read_bytes()
            sources.append(base64.b64encode(gzip.compress(raw, compresslevel=5, mtime=0)).decode())
        pages.append(dict(label=label, sources=sources))
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf8")
    data = json.dumps(pages, separators=(",", ":"), ensure_ascii=True).replace("<", "\\u003c")
    destination.write_text(template.replace("@PAGES@", data), encoding="utf8")
