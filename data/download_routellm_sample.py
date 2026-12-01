"""Fetch a small, evenly spaced sample from the RouteLLM HF rows API."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


DATASET = "routellm/gpt4_judge_battles"
API = "https://datasets-server.huggingface.co/rows"
PAGE_SIZE = 100
OUTPUT = Path(__file__).with_name("routellm_sample.csv")
FIELDS = [
    "query_id",
    "query",
    "model_a",
    "model_b",
    "winner_model_a",
    "winner_model_b",
    "winner_tie",
    "split",
]


def fetch_page(offset: int, length: int) -> dict:
    query = urlencode(
        {"dataset": DATASET, "config": "default", "split": "train", "offset": offset, "length": length}
    )
    request = Request(f"{API}?{query}", headers={"User-Agent": "llm-routing-mvp/0.1"})
    with urlopen(request, timeout=45) as response:
        return json.load(response)


def prompt_text(value: object) -> str:
    if not isinstance(value, str):
        return str(value)
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        return value
    if isinstance(decoded, list):
        return "\n\n".join(item if isinstance(item, str) else json.dumps(item, ensure_ascii=False) for item in decoded)
    return decoded if isinstance(decoded, str) else json.dumps(decoded, ensure_ascii=False)


def split_for_id(battle_id: object) -> str:
    digest = hashlib.sha256(str(battle_id).encode("utf-8")).digest()
    return "test" if int.from_bytes(digest[:8], "big") % 5 == 0 else "train"


def download_sample(target_battles: int) -> int:
    if target_battles < 1:
        raise ValueError("--battles must be positive")

    first = fetch_page(0, min(PAGE_SIZE, target_battles))
    total = int(first["num_rows_total"])
    page_count = (target_battles + PAGE_SIZE - 1) // PAGE_SIZE
    offsets = (
        [0]
        if page_count == 1
        else [round(index * (total - PAGE_SIZE) / (page_count - 1)) for index in range(page_count)]
    )

    source_rows: list[dict] = []
    seen: set[int] = set()
    for page_index, offset in enumerate(offsets):
        if page_index == 0:
            page = first
        else:
            length = min(PAGE_SIZE, target_battles - len(source_rows))
            page = fetch_page(offset, length)
        for item in page["rows"]:
            row = item["row"]
            battle_id = int(row["id"])
            if battle_id in seen:
                continue
            seen.add(battle_id)
            source_rows.append(row)
            if len(source_rows) == target_battles:
                break
        if len(source_rows) == target_battles:
            break

    if len(source_rows) != target_battles:
        raise ValueError(f"Requested {target_battles} battles, fetched {len(source_rows)} unique battles")

    model_pairs = {tuple(sorted((row["model_a"], row["model_b"]))) for row in source_rows}
    if len(model_pairs) != 1:
        raise ValueError(f"Sample contains multiple model pairs; refusing unfair comparison: {sorted(model_pairs)}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for row in source_rows:
            winner_a = int(row["winner_model_a"])
            winner_b = int(row["winner_model_b"])
            tie = int(row["winner_tie"])
            if sum((winner_a, winner_b, tie)) != 1:
                raise ValueError(f"Invalid winner flags for source battle id={row['id']}")
            writer.writerow(
                {
                    "query_id": row["id"],
                    "query": prompt_text(row["prompt"]),
                    "model_a": row["model_a"],
                    "model_b": row["model_b"],
                    "winner_model_a": winner_a,
                    "winner_model_b": winner_b,
                    "winner_tie": tie,
                    "split": split_for_id(row["id"]),
                }
            )
    return len(source_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battles", type=int, default=1000, help="Number of battles to sample (max 109101)")
    args = parser.parse_args()
    try:
        count = download_sample(args.battles)
    except (HTTPError, URLError, KeyError, ValueError) as exc:
        raise SystemExit(f"Could not download RouteLLM sample: {exc}") from exc
    print(f"Saved {count} battles to {OUTPUT}")
