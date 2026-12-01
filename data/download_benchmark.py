"""Download benchmark rows from the Hugging Face datasets-server.

Standard library only. Writes one JSON row per line, unchanged, for
``python -m pipeline.cli convert``. EvalPlus is Apache-2.0, CRUXEval and HumanEvalPack are MIT, DS-1000 is CC BY-SA 4.0.

    python data/download_benchmark.py --dataset humanevalplus
    python data/download_benchmark.py --dataset mbppplus
    python data/download_benchmark.py --dataset cruxeval
    python data/download_benchmark.py --dataset humanevalfix
    python data/download_benchmark.py --dataset ds1000
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://datasets-server.huggingface.co/rows"
REPOS = {  # name -> (HF repo, config)
    "humanevalplus": ("evalplus/humanevalplus", "default"),
    "mbppplus": ("evalplus/mbppplus", "default"),
    "cruxeval": ("cruxeval-org/cruxeval", "default"),
    "humanevalfix": ("bigcode/humanevalpack", "python"),
    "ds1000": ("xlangai/DS-1000", "default"),
}
PAGE = 100


def fetch(dataset: str, offset: int) -> dict:
    query = urllib.parse.urlencode(
        {
            "dataset": REPOS[dataset][0],
            "config": REPOS[dataset][1],
            "split": "test",
            "offset": offset,
            "length": PAGE,
        }
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"{API}?{query}", timeout=60) as response:
                return json.load(response)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(REPOS), required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    output = Path(args.output or Path(__file__).parent / "raw" / f"{args.dataset}.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, offset, total = [], 0, None
    while total is None or offset < total:
        page = fetch(args.dataset, offset)
        total = int(page["num_rows_total"])
        rows += [item["row"] for item in page["rows"]]
        offset += PAGE
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} rows -> {output}")


if __name__ == "__main__":
    main()
