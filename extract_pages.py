"""Rebuild the full text of the pages citewise retrieved, for the jurors to read.

Usage (one-off; the output is committed, so you only rerun this to change runs):
    git -C ../sop-assistant show origin/main:data/processed/fda-food-code-2026.json > /tmp/fda-food-code-2026.json
    uv run --with docling-core==2.108.0 python extract_pages.py /tmp/fda-food-code-2026.json

citewise hands its answer model whole pages, not chunks: ingest.py stores
doc.export_to_markdown(page_no=N) for every page under the key "<file>.pdf#pN",
and a run's "retrieved_keys" name those pages in rank order. This script makes
the same call on citewise's cached Docling output, keeps only the pages the run
retrieved, and writes data/citewise/pages.json ({key: page text}).

docling-core is pinned to citewise's version so the text matches what the answer
model saw. citewise's own page index can't be used: it is rebuilt whenever the
library changes, and no longer holds the Food Code.
"""

import argparse
import json
import sys
from pathlib import Path

from docling_core.types.doc import DoclingDocument

ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = ROOT / "data" / "citewise" / "run_qwen3_8b.json"
DEFAULT_OUT = ROOT / "data" / "citewise" / "pages.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("docling_json", type=Path, help="citewise's data/processed/<document>.json")
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN, help="saved citewise eval run (JSON)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where to write the page texts")
    args = parser.parse_args()

    run = json.loads(args.run.read_text(encoding="utf-8"))
    wanted = {key for r in run["results"] for key in r.get("retrieved_keys") or []}
    doc = DoclingDocument.load_from_json(args.docling_json)
    source = doc.origin.filename  # e.g. fda-food-code-2026.pdf, as in the keys

    pages = {}
    for key in sorted(wanted, key=lambda k: (k.rsplit("#p", 1)[0], int(k.rsplit("#p", 1)[1]))):
        file, page_no = key.rsplit("#p", 1)
        if file != source:
            sys.exit(f"{key} comes from {file}, but {args.docling_json.name} is {source}.")
        text = doc.export_to_markdown(page_no=int(page_no)).strip()
        if not text:
            sys.exit(f"{key} has no text in {args.docling_json.name}: is it the version the run used?")
        pages[key] = text

    args.out.write_text(json.dumps(pages, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    size_kb = args.out.stat().st_size // 1024
    print(f"Wrote {len(pages)} pages from {source} to {args.out} ({size_kb} KB).")


if __name__ == "__main__":
    main()
