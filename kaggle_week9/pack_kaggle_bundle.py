"""Pack a clean, credential-free Kaggle CPU dataset zip for Week 9 & Week 10."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


INCLUDE_DIRS = [
    "pipeline",
    "runs/kurnia_modal/main",
    "runs/kurnia_modal/main_api_featherless_2026-11-11",
    "runs/week8/pilot_50x3x7",
    "runs/week8/pilot_50x3x7_api_featherless_2026-11-11",
]
ALLOW_EXTS = {".py", ".yaml", ".yml", ".jsonl", ".json", ".txt", ".csv", ".md"}
SKIP_DIR_NAMES = {"__pycache__", ".pytest_cache", ".ruff_cache", "shards", "tests"}
SKIP_FILENAMES = {"calls.json", ".modal.toml", "kaggle.json"}


def pack_bundle(root: Path, out_zip: Path, include_200: bool = False) -> Path:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    dirs = list(INCLUDE_DIRS)
    if include_200 and (root / "runs/week9/pilot_200x3x7/runs.jsonl").is_file():
        dirs.append("runs/week9/pilot_200x3x7")
        api200 = "runs/week9/pilot_200x3x7_api_featherless_2026-11-11"
        if (root / api200).is_dir():
            dirs.append(api200)

    count = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel_dir in dirs:
            base = root / rel_dir
            if not base.is_dir():
                continue
            for f in base.rglob("*"):
                if not f.is_file():
                    continue
                if any(part in SKIP_DIR_NAMES for part in f.parts):
                    continue
                if f.name in SKIP_FILENAMES or f.name.startswith(".env"):
                    continue
                if f.suffix.lower() not in ALLOW_EXTS:
                    continue
                arc = f.relative_to(root).as_posix()
                zf.write(f, arcname=arc)
                count += 1
    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"Packed {count} files -> {out_zip} ({size_mb:.2f} MB)")
    return out_zip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("kaggle_week9/llm_routing_week9_data.zip"))
    parser.add_argument("--include-200", action="store_true")
    args = parser.parse_args()
    pack_bundle(args.root, args.out, include_200=args.include_200)


if __name__ == "__main__":
    main()
