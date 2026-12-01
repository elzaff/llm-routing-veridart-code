"""Build turbo Kaggle CPU notebooks (no rglob, cached fold/draft features, OMP=4) for 200x3x7 and 2,433 pools."""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path


PATCH_FILES = [
    "pipeline/week9_pre_routers.py",
    "pipeline/week9_veridart.py",
    "pipeline/week10_eval_thinking.py",
]


def encode_patches() -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in PATCH_FILES:
        raw = Path(rel).read_bytes()
        out[rel] = base64.b64encode(gzip.compress(raw, compresslevel=9)).decode("ascii")
    return out


def encode_caches_200() -> dict[str, str]:
    base = Path("runs/week9/kaggle_200only_out/out_turbo/week10_200x3x7/veridart_cache")
    out: dict[str, str] = {}
    for fname in ("ds1000_dryrun_cache.json", "cruxeval_i_inv_cache.json"):
        p = base / fname
        if p.is_file():
            out[fname] = base64.b64encode(gzip.compress(p.read_bytes(), compresslevel=9)).decode("ascii")
    return out


def make_notebook(run_2433: bool, out_zip_name: str) -> dict:
    patches = encode_patches()
    caches_200 = encode_caches_200()
    setup_src = [
        "import base64, gzip, os, shutil, sys, time, zipfile\n",
        "from pathlib import Path\n",
        "\n",
        "for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):\n",
        "    os.environ[k] = '4'\n",
        "os.environ['USE_TF'] = '0'\n",
        "\n",
        "t_start = time.perf_counter()\n",
        "# Fast BFS discovery up to depth 4 (skipping 'raw' dirs - NO rglob over 40k files!)\n",
        "DATA_ROOT = None\n",
        "queue = [(Path('/kaggle/input'), 0)]\n",
        "while queue:\n",
        "    cur, depth = queue.pop(0)\n",
        "    if (cur / 'pipeline').is_dir() and (cur / 'runs').is_dir():\n",
        "        DATA_ROOT = cur\n",
        "        break\n",
        "    if depth >= 4:\n",
        "        continue\n",
        "    for child in sorted(cur.iterdir()):\n",
        "        if child.is_file() and child.name == 'llm_routing_week9_data.zip':\n",
        "            WORK = Path('/kaggle/working/llm_routing')\n",
        "            WORK.mkdir(parents=True, exist_ok=True)\n",
        "            with zipfile.ZipFile(child, 'r') as zf:\n",
        "                zf.extractall(WORK)\n",
        "            DATA_ROOT = WORK\n",
        "            break\n",
        "        if child.is_dir() and child.name not in {'raw', '__pycache__'}: \n",
        "            queue.append((child, depth + 1))\n",
        "    if DATA_ROOT is not None:\n",
        "        break\n",
        "assert DATA_ROOT is not None, 'Dataset root not found under /kaggle/input'\n",
        "\n",
        "CODE_ROOT = Path('/kaggle/working/code')\n",
        "if (CODE_ROOT / 'pipeline').exists():\n",
        "    shutil.rmtree(CODE_ROOT / 'pipeline')\n",
        "CODE_ROOT.mkdir(parents=True, exist_ok=True)\n",
        "shutil.copytree(DATA_ROOT / 'pipeline', CODE_ROOT / 'pipeline')\n",
        "\n",
        f"PATCHES = {json.dumps(patches)}\n",
        "for rel, b64 in PATCHES.items():\n",
        "    (CODE_ROOT / rel).write_bytes(gzip.decompress(base64.b64decode(b64)))\n",
        "\n",
        "os.chdir(DATA_ROOT)\n",
        "sys.path.insert(0, str(CODE_ROOT))\n",
        "import torch\n",
        "torch.set_num_threads(4)\n",
        "import pipeline.week10_eval_thinking as w10\n",
        "print('Loaded w10 from:', w10.__file__)\n",
        "print(f'DATA_ROOT={DATA_ROOT} | setup+patch done in {time.perf_counter() - t_start:.2f}s')\n",
    ]

    cells = [
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": setup_src},
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "t0 = time.perf_counter()\n",
                f"CACHES_200 = {json.dumps(caches_200)}\n",
                "cdir_200 = Path('/kaggle/working/out_turbo/week10_200x3x7/veridart_cache')\n",
                "cdir_200.mkdir(parents=True, exist_ok=True)\n",
                "for fn, b64 in CACHES_200.items():\n",
                "    (cdir_200 / fn).write_bytes(gzip.decompress(base64.b64decode(b64)))\n",
                "b200 = w10.run_week10_eval(\n",
                "    gpu_dir=DATA_ROOT / 'runs/week9/pilot_200x3x7',\n",
                "    out_dir=Path('/kaggle/working/out_turbo/week10_200x3x7'),\n",
                "    api_dir=DATA_ROOT / 'runs/week9/pilot_200x3x7_api_featherless_2026-11-11',\n",
                "    use_minilm=False,\n",
                "    run_dryrun=True,\n",
                "    run_cruxi_ablation=True,\n",
                "    include_proportional_api=True,\n",
                ")\n",
                "print(f'200x3x7 done in {time.perf_counter() - t0:.1f}s')\n",
                "cols = [c for c in ['family', 'method', 'pass_rate', 'cost_1k', 'saving_vs_strongest', 'dq_vs_strongest', 'dq_ci_low', 'gate_pass', 'oracle_gap_closure_pct'] if c in b200.columns]\n",
                "print(b200[b200['scenario'] == 'gpu'][cols].round(4).to_string(index=False))\n",
            ],
        },
    ]

    if run_2433:
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "t0 = time.perf_counter()\n",
                    "b2433 = w10.run_week10_eval(\n",
                    "    gpu_dir=DATA_ROOT / 'runs/kurnia_modal/main',\n",
                    "    out_dir=Path('/kaggle/working/out_turbo/week10_2433'),\n",
                    "    api_dir=DATA_ROOT / 'runs/kurnia_modal/main_api_featherless_2026-11-11',\n",
                    "    use_minilm=False,\n",
                    "    run_dryrun=False,\n",
                    "    run_cruxi_ablation=True,\n",
                    "    include_proportional_api=True,\n",
                    ")\n",
                    "print(f'2433 done in {time.perf_counter() - t0:.1f}s')\n",
                    "cols = [c for c in ['family', 'method', 'pass_rate', 'cost_1k', 'saving_vs_strongest', 'dq_vs_strongest', 'dq_ci_low', 'gate_pass', 'oracle_gap_closure_pct'] if c in b2433.columns]\n",
                    "print(b2433[b2433['scenario'] == 'gpu'][cols].round(4).to_string(index=False))\n",
                ],
            }
        )

    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                f"out_zip = Path('/kaggle/working/{out_zip_name}')\n",
                "with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:\n",
                "    for f in Path('/kaggle/working/out_turbo').rglob('*'):\n",
                "        if f.is_file() and f.suffix.lower() in {'.csv', '.png', '.json'}:\n",
                "            zf.write(f, arcname=f.relative_to('/kaggle/working/out_turbo'))\n",
                "print('Saved:', out_zip, round(out_zip.stat().st_size / 1e6, 2), 'MB', f'total={time.perf_counter()-t_start:.1f}s')\n",
            ],
        }
    )

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def write_pkg(folder: Path, slug: str, nb_name: str, run_2433: bool, out_zip: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    nb = make_notebook(run_2433=run_2433, out_zip_name=out_zip)
    (folder / nb_name).write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = {
        "id": f"elzaff/{slug}",
        "title": slug,
        "code_file": nb_name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "false",
        "enable_tpu": "false",
        "enable_internet": "false",
        "dataset_sources": ["elzaff/llm-routing-week9-data"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {folder / nb_name}")


def main() -> None:
    write_pkg(
        Path("kaggle_week9/kernel_200only"),
        "llm-routing-week9-200only-cpu",
        "week9_200only.ipynb",
        run_2433=False,
        out_zip="week9_200only_outputs.zip",
    )
    write_pkg(
        Path("kaggle_week9/kernel_turbo"),
        "llm-routing-week9-turbo-cpu",
        "week9_turbo.ipynb",
        run_2433=True,
        out_zip="week9_turbo_outputs.zip",
    )


if __name__ == "__main__":
    main()
