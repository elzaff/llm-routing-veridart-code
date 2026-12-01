"""Week 9 Track A2: VeriDART-Code (Verified Draft-Agreement & Thinking-Budget Router)."""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from .config import load_experiment, load_models
from .datasets import load_tasks
from .evaluate import aggregate_runs, assign_folds, leave_one_dataset_out, task_groups
from .extra_experiments import REAL_SAMPLE_TYPES
from .prompts import extract_code, render_prompt
from .router import compute_rci
from .run import load_runs
from .schema import Task
from .week8_stage1 import cluster_paired_bootstrap
from .week9_pre_routers import extract_ast_code_features


_CRUX_ASSIGN_RE = re.compile(r"^\s*(?:ARGS|ANSWER)\s*=\s*(.+)$", re.MULTILINE)
_CRUX_RET_RE = re.compile(r"returns\s+(.+?)\.\s+f takes (\d+) argument", re.DOTALL)


def _normalize_path(raw_path: str, run_dir: Path) -> Path:
    p = Path(str(raw_path).replace("\\", "/"))
    if p.is_file():
        return p
    # Rebase relative to run_dir/raw when moved to Kaggle or another root
    parts = p.parts
    if "raw" in parts:
        rel = Path(*parts[parts.index("raw") :])
        cand = run_dir / rel
        if cand.is_file():
            return cand
    return p


def _read_raw_text(raw_path: str, run_dir: Path) -> str:
    p = _normalize_path(raw_path, run_dir)
    if p.is_file():
        return p.read_text(encoding="utf-8", errors="replace")
    return ""


def _parse_crux_literal(text: str) -> tuple[bool, str]:
    m = _CRUX_ASSIGN_RE.search(text)
    if not m:
        s = text.strip()
        return False, s
    val_str = m.group(1).strip()
    try:
        obj = ast.literal_eval(val_str)
        return True, repr(obj)
    except Exception:
        return False, re.sub(r"\s+", " ", val_str)


def _code_ast_sig(code: str) -> tuple[bool, str, float, float]:
    """Return (ast_valid, normalized_ast_dump_or_tokens, log_nodes, rep_4gram_ratio)."""
    toks = re.findall(r"[A-Za-z_]\w*|\d+|[^\s\w]", code)
    if len(toks) >= 4:
        grams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
        rep = 1.0 - (len(set(grams)) / len(grams))
    else:
        rep = 0.0
    if not code.strip():
        return False, "", 0.0, rep
    try:
        tree = ast.parse(code)
        dump = ast.dump(tree, include_attributes=False)
        n_nodes = float(np.log1p(sum(1 for _ in ast.walk(tree))))
        return True, dump, n_nodes, float(rep)
    except SyntaxError:
        norm = " ".join(toks)
        return False, norm, 0.0, float(rep)


def _token_jaccard(a: str, b: str) -> float:
    sa = set(re.findall(r"[A-Za-z_]\w*|\d+", a))
    sb = set(re.findall(r"[A-Za-z_]\w*|\d+", b))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return float(len(sa & sb) / len(sa | sb))


def run_ds1000_dryrun_check(task: Task, raw_text: str, timeout: float = 3.0) -> float:
    """Leak-free dry-run of DS-1000 setup code + candidate (no hidden test assertions)."""
    code = extract_code(raw_text)
    if not code.strip():
        return 0.0
    desc = task.description or task.prompt or ""
    setup = desc.split("# SOLUTION START")[0] if "# SOLUTION START" in desc else ""
    script = f"{setup}\n{code}\n"
    try:
        compile(script, "<ds1000_dryrun>", "exec")
    except SyntaxError:
        return 0.0
    with tempfile.TemporaryDirectory(prefix="ds_dry_") as tmp:
        p = Path(tmp) / "dry.py"
        p.write_text(script, encoding="utf-8")
        try:
            res = subprocess.run(
                [sys.executable, "-E", "-P", str(p)],
                cwd=tmp,
                capture_output=True,
                timeout=timeout,
            )
            return 1.0 if res.returncode == 0 else 0.0
        except subprocess.TimeoutExpired:
            return 0.0


def run_cruxeval_i_inverse_check(task: Task, raw_text: str, timeout: float = 2.0) -> float:
    """Ablation-only NP-verifier for CRUXEval-I: execute f(*ARGS) == target_return."""
    desc = task.description or task.prompt or ""
    m_ret = _CRUX_RET_RE.search(desc)
    blocks = re.findall(r"```python\s*(.*?)```", desc, re.DOTALL)
    if not m_ret or not blocks:
        return 0.5  # neutral unknown if prompt pattern differs
    target_src = m_ret.group(1).strip()
    n_args = int(m_ret.group(2))
    func_src = blocks[0]
    m_arg = _CRUX_ASSIGN_RE.search(raw_text)
    if not m_arg:
        return 0.0
    arg_src = m_arg.group(1).strip()
    call_expr = f"f(*_args)" if n_args > 1 else "f(_args[0]) if isinstance(_args, tuple) and len(_args) == 1 else f(_args)"
    script = (
        f"import ast\n{func_src}\n"
        f"_args = ast.literal_eval({arg_src!r})\n"
        f"_target = ast.literal_eval({target_src!r})\n"
        f"assert ({call_expr}) == _target\n"
    )
    with tempfile.TemporaryDirectory(prefix="crux_inv_") as tmp:
        p = Path(tmp) / "inv.py"
        p.write_text(script, encoding="utf-8")
        try:
            res = subprocess.run(
                [sys.executable, "-E", "-P", str(p)],
                cwd=tmp,
                capture_output=True,
                timeout=timeout,
            )
            return 1.0 if res.returncode == 0 else 0.0
        except subprocess.TimeoutExpired:
            return 0.0


def build_draft_feature_table(
    runs: pd.DataFrame,
    task_map: dict[str, Task],
    run_dir: Path,
    run_dryrun: bool = False,
    run_cruxi_ablation: bool = False,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """Extract post-draft features and cyclic 2-draft DART agreement for every run row."""
    cdir = cache_dir if cache_dir is not None else run_dir
    cdir.mkdir(parents=True, exist_ok=True)
    dry_cache_path = cdir / "ds1000_dryrun_cache.json"
    dry_cache = json.loads(dry_cache_path.read_text(encoding="utf-8")) if dry_cache_path.is_file() else {}
    inv_cache_path = cdir / "cruxeval_i_inv_cache.json"
    inv_cache = json.loads(inv_cache_path.read_text(encoding="utf-8")) if inv_cache_path.is_file() else {}

    # Pre-read raw texts and batch unique (task_id, code_hash) dry-run / inverse-exec in parallel
    rec_list = list(runs.itertuples(index=False))
    raw_texts = [_read_raw_text(str(getattr(r, "raw_output_path", "")), run_dir) for r in rec_list]

    if run_dryrun:
        todo_dry: dict[str, tuple[Task, str]] = {}
        for r, txt in zip(rec_list, raw_texts):
            t = task_map[str(r.task_id)]
            if t.dataset == "ds1000":
                h = hashlib.md5(extract_code(txt).encode("utf-8", errors="ignore")).hexdigest()[:12]
                ckey = f"{t.task_id}::{h}"
                if ckey not in dry_cache and ckey not in todo_dry:
                    todo_dry[ckey] = (t, txt)
        if todo_dry:
            with ThreadPoolExecutor(max_workers=4) as pool:
                keys = list(todo_dry.keys())
                res = list(pool.map(lambda k: run_ds1000_dryrun_check(*todo_dry[k]), keys))
                for k, v in zip(keys, res):
                    dry_cache[k] = float(v)

    if run_cruxi_ablation:
        todo_inv: dict[str, tuple[Task, str]] = {}
        for r, txt in zip(rec_list, raw_texts):
            t = task_map[str(r.task_id)]
            if t.dataset == "cruxeval_i":
                h = hashlib.md5(txt.encode("utf-8", errors="ignore")).hexdigest()[:12]
                ckey = f"{t.task_id}::{h}"
                if ckey not in inv_cache and ckey not in todo_inv:
                    todo_inv[ckey] = (t, txt)
        if todo_inv:
            with ThreadPoolExecutor(max_workers=4) as pool:
                keys = list(todo_inv.keys())
                res = list(pool.map(lambda k: run_cruxeval_i_inverse_check(*todo_inv[k]), keys))
                for k, v in zip(keys, res):
                    inv_cache[k] = float(v)

    rows = []
    # Cache parsed draft representations for cyclic DART comparison
    parsed_rep: dict[tuple[str, str, int], tuple[str, str, float, bool]] = {}

    for rec, raw_text in zip(rec_list, raw_texts):
        tid = str(rec.task_id)
        mid = str(rec.model_id)
        rid = int(rec.run_id)
        t = task_map[tid]
        code = extract_code(raw_text)

        out_tok = float(getattr(rec, "output_tokens", 0) or 0)
        prm_tok = max(float(getattr(rec, "prompt_tokens", 1) or 1), 1.0)
        reas_tok = float(getattr(rec, "reasoning_tokens", 0) or 0)
        max_tok = max(float(getattr(rec, "max_tokens", 8192) or 8192), 1.0)
        fr = str(getattr(rec, "finish_reason", "") or "")
        err = str(getattr(rec, "error", "") or "")
        is_trunc = float(err.startswith("truncated") or fr == "length" or out_tok >= max_tok)

        if t.task_type == "code_reasoning":
            ok_lit, sig_str = _parse_crux_literal(raw_text)
            ast_ok, ast_nodes, rep_4 = float(ok_lit), 0.0, 0.0
            parsed_rep[(tid, mid, rid)] = (sig_str, raw_text, 1.0 if ok_lit else 0.0, bool(rec.compile_ok and rec.sample_tests_ok))
        else:
            ok_ast, sig_str, ast_nodes, rep_4 = _code_ast_sig(code)
            ast_ok = float(ok_ast)
            parsed_rep[(tid, mid, rid)] = (sig_str, code, 1.0 if ok_ast else 0.0, bool(rec.compile_ok and rec.sample_tests_ok))

        dry_sig = -1.0
        if run_dryrun and t.dataset == "ds1000":
            h = hashlib.md5(code.encode("utf-8", errors="ignore")).hexdigest()[:12]
            dry_sig = float(dry_cache.get(f"{tid}::{h}", 0.0))

        inv_sig = -1.0
        if run_cruxi_ablation and t.dataset == "cruxeval_i":
            h = hashlib.md5(raw_text.encode("utf-8", errors="ignore")).hexdigest()[:12]
            inv_sig = float(inv_cache.get(f"{tid}::{h}", 0.5))

        is_real_sample = float(t.task_type in REAL_SAMPLE_TYPES)
        sample_sig = float(bool(rec.compile_ok) and bool(rec.sample_tests_ok)) if is_real_sample else (
            dry_sig if dry_sig >= 0 else float(bool(rec.compile_ok))
        )

        rows.append({
            "task_id": tid,
            "model_id": mid,
            "run_id": rid,
            "task_type": t.task_type,
            "dataset": t.dataset,
            "full_tests_ok": float(bool(rec.full_tests_ok)),
            "compile_ok": float(bool(rec.compile_ok)),
            "sample_tests_ok": float(bool(rec.sample_tests_ok)),
            "cost_usd": float(rec.cost_usd),
            "log_out_tok": float(np.log1p(out_tok)),
            "log_reas_tok": float(np.log1p(reas_tok)),
            "out_prm_ratio": float(out_tok / prm_tok),
            "ans_chars_log": float(np.log1p(len(code))),
            "ast_ok": ast_ok,
            "ast_nodes": ast_nodes,
            "rep_4gram": rep_4,
            "is_trunc": is_trunc,
            "is_real_sample": is_real_sample,
            "sample_sig": sample_sig,
            "dryrun_sig": dry_sig,
            "cruxi_inv_sig": inv_sig,
        })

    if run_dryrun and dry_cache:
        dry_cache_path.write_text(json.dumps(dry_cache), encoding="utf-8")
    if run_cruxi_ablation and inv_cache:
        inv_cache_path.write_text(json.dumps(inv_cache), encoding="utf-8")

    df = pd.DataFrame(rows)
    # Attach cyclic DART 2-draft agreement features with partner run (r + 1) % R
    max_runs_map = df.groupby(["task_id", "model_id"])["run_id"].max().to_dict()
    agree_list = []
    jacc_list = []
    partner_ok_list = []
    partner_cost_list = []
    cost_lookup = df.set_index(["task_id", "model_id", "run_id"])["cost_usd"].to_dict()

    for rec in df.itertuples(index=False):
        n_r = int(max_runs_map[(rec.task_id, rec.model_id)]) + 1
        rid2 = (int(rec.run_id) + 1) % max(n_r, 1)
        s1, c1, _, ok1 = parsed_rep.get((rec.task_id, rec.model_id, int(rec.run_id)), ("", "", 0.0, False))
        s2, c2, _, ok2 = parsed_rep.get((rec.task_id, rec.model_id, rid2), ("", "", 0.0, False))
        agree = float(bool(s1) and (s1 == s2))
        jacc = _token_jaccard(c1, c2)
        agree_list.append(agree)
        jacc_list.append(jacc)
        partner_ok_list.append(float(ok1 and ok2))
        partner_cost_list.append(float(cost_lookup.get((rec.task_id, rec.model_id, rid2), rec.cost_usd)))

    df["dart_agree"] = agree_list
    df["dart_jaccard"] = jacc_list
    df["dart_both_sample_ok"] = partner_ok_list
    df["partner_cost_usd"] = partner_cost_list
    return df


def _candidate_actions(model_ids: list[str], avg_cost: dict[str, float], avg_q: dict[str, float]) -> list[tuple[str, tuple[str, ...]]]:
    """Build unified action space: direct, 1-draft cascade, 2-draft DART, No-Think->Think, 3-stage."""
    ordered = sorted(model_ids, key=lambda m: avg_cost[m])
    strongest = max(model_ids, key=lambda m: avg_q[m])
    actions: list[tuple[str, tuple[str, ...]]] = [("direct", (m,)) for m in model_ids]
    seen: set[tuple[str, tuple[str, ...]]] = set(actions)

    def _add(kind: str, chain: tuple[str, ...]) -> None:
        item = (kind, chain)
        if item not in seen:
            seen.add(item)
            actions.append(item)

    cheaper = [m for m in ordered if m != strongest]
    for m in cheaper:
        _add("cas1", (m, strongest))
        _add("dart2", (m, strongest))
    # Explicit same-family No-Think -> Think pairs when pool has thinking variants
    model_set = set(model_ids)
    for m in model_ids:
        if not m.endswith("-think") and f"{m}-think" in model_set:
            _add("cas1", (m, f"{m}-think"))
            _add("dart2", (m, f"{m}-think"))
    if len(cheaper) >= 2:
        _add("cas3", (cheaper[0], cheaper[-1], strongest))
    return actions


def _simulate_fold_actions(
    draft_df: pd.DataFrame,
    train_ids: set[str],
    test_ids: set[str],
    model_ids: list[str],
    task_feats: dict[str, np.ndarray],
    task_types: dict[str, str],
    use_cruxi_inv: bool = False,
    seed: int = 42,
    cp_alpha: float = 0.15,
) -> tuple[dict[str, dict[str, tuple[float, float, float, float]]], list[tuple[str, tuple[str, ...]]]]:
    """Train leak-free post-draft verifiers on train_ids, then evaluate all actions on ALL tasks."""
    feat_cols = [
        "log_out_tok", "log_reas_tok", "out_prm_ratio", "ans_chars_log",
        "ast_ok", "ast_nodes", "rep_4gram", "is_trunc", "is_real_sample",
        "sample_sig", "dryrun_sig", "dart_agree", "dart_jaccard", "dart_both_sample_ok",
    ]
    if use_cruxi_inv:
        feat_cols = feat_cols + ["cruxi_inv_sig"]

    tr_df = draft_df[draft_df["task_id"].isin(train_ids)].copy()
    avg_cost = tr_df.groupby("model_id")["cost_usd"].mean().to_dict()
    avg_q = tr_df.groupby("model_id")["full_tests_ok"].mean().to_dict()
    actions = _candidate_actions(model_ids, avg_cost, avg_q)

    # Fit per-model Post-Draft Verifier + conformal calibration threshold strictly inside train_ids
    verifiers: dict[str, tuple[object, StandardScaler, float]] = {}
    for mid in model_ids:
        sub = tr_df[tr_df["model_id"] == mid]
        x_m = np.hstack([
            sub[feat_cols].to_numpy(dtype=float),
            np.vstack([task_feats[tid] for tid in sub["task_id"]]),
        ])
        y_m = sub["full_tests_ok"].to_numpy(dtype=int)
        sc = StandardScaler()
        xs = sc.fit_transform(x_m)
        if len(np.unique(y_m)) < 2 or len(sub) < 15:
            verifiers[mid] = (None, sc, 0.5)
            continue
        # Split train into proper-train and calibration for conformal false-accept control
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        try:
            p_idx, c_idx = next(sss.split(xs, y_m))
        except ValueError:
            p_idx, c_idx = np.arange(len(y_m)), np.arange(len(y_m))
        clf = LogisticRegression(C=0.5, max_iter=500).fit(xs[p_idx], y_m[p_idx])
        cal_probs = clf.predict_proba(xs[c_idx])[:, 1]
        # Conformal threshold among true negatives so false-accept <= cp_alpha (bounded in [0.40, 0.72])
        neg_probs = cal_probs[y_m[c_idx] == 0]
        if len(neg_probs) >= 5:
            thresh = float(np.clip(np.quantile(neg_probs, 1.0 - cp_alpha), 0.42, 0.72))
        else:
            thresh = 0.50
        clf_full = LogisticRegression(C=0.5, max_iter=500).fit(xs, y_m)
        verifiers[mid] = (clf_full, sc, thresh)

    # Score every draft row using fold's verifiers
    scored = draft_df.copy()
    p_ver = np.zeros(len(scored), dtype=float)
    thr_arr = np.zeros(len(scored), dtype=float)
    for mid, idx in scored.groupby("model_id").groups.items():
        clf, sc, thresh = verifiers[mid]
        sub = scored.loc[idx]
        x_m = np.hstack([
            sub[feat_cols].to_numpy(dtype=float),
            np.vstack([task_feats[tid] for tid in sub["task_id"]]),
        ])
        if clf is None:
            p_ver[idx] = sub["full_tests_ok"].mean() if len(sub) else 0.5
        else:
            p_ver[idx] = clf.predict_proba(sc.transform(x_m))[:, 1]
        thr_arr[idx] = thresh
    scored["p_ver"] = p_ver
    scored["ver_thresh"] = thr_arr

    # Index by (task_id, model_id, run_id)
    rec_map = {}
    run_ids_by_task: dict[str, list[int]] = {}
    for row in scored.itertuples(index=False):
        rec_map[(row.task_id, row.model_id, int(row.run_id))] = row
        run_ids_by_task.setdefault(row.task_id, []).append(int(row.run_id))
    run_ids_by_task = {k: sorted(set(v)) for k, v in run_ids_by_task.items()}

    # Evaluate each action per task -> (mean_pass, mean_cost, esc_rate, false_accept_num, accept_den)
    outcomes: dict[str, dict[str, tuple[float, float, float, float]]] = {}
    all_tids = list(train_ids | test_ids)

    for tid in all_tids:
        tt = task_types[tid]
        rids = run_ids_by_task[tid]
        outcomes[tid] = {}
        for kind, chain in actions:
            act_name = f"{kind}:{'>'.join(chain)}"
            passes, costs, escs = [], [], []
            fa_cnt, acc_cnt = 0, 0
            for rid in rids:
                if kind == "direct":
                    r0 = rec_map[(tid, chain[0], rid)]
                    passes.append(r0.full_tests_ok)
                    costs.append(r0.cost_usd)
                    escs.append(0.0)
                elif kind == "cas1":
                    r0 = rec_map[(tid, chain[0], rid)]
                    r1 = rec_map[(tid, chain[1], rid)]
                    # Accept if compile & sample pass (when real sample) AND verifier clears threshold
                    if r0.is_real_sample > 0.5:
                        accept = (r0.compile_ok > 0.5) and (r0.sample_tests_ok > 0.5) and (r0.p_ver >= r0.ver_thresh)
                    elif r0.dryrun_sig >= 0.0:
                        accept = (r0.dryrun_sig > 0.5) and (r0.p_ver >= r0.ver_thresh)
                    elif use_cruxi_inv and r0.cruxi_inv_sig >= 0.0:
                        accept = r0.cruxi_inv_sig > 0.5
                    else:
                        accept = r0.p_ver >= max(r0.ver_thresh, 0.58)
                    if accept:
                        passes.append(r0.full_tests_ok)
                        costs.append(r0.cost_usd)
                        escs.append(0.0)
                        acc_cnt += 1
                        fa_cnt += int(r0.full_tests_ok < 0.5)
                    else:
                        passes.append(r1.full_tests_ok)
                        costs.append(r0.cost_usd + r1.cost_usd)
                        escs.append(1.0)
                elif kind == "dart2":
                    r0 = rec_map[(tid, chain[0], rid)]
                    r1 = rec_map[(tid, chain[1], rid)]
                    two_cost = r0.cost_usd + r0.partner_cost_usd
                    if use_cruxi_inv and r0.cruxi_inv_sig >= 0.0:
                        accept = r0.cruxi_inv_sig > 0.5
                        two_cost = r0.cost_usd  # inverse check only needs 1 draft
                    elif r0.is_real_sample > 0.5:
                        accept = (r0.dart_both_sample_ok > 0.5) and (r0.dart_agree > 0.5 or r0.p_ver >= r0.ver_thresh)
                    elif r0.dryrun_sig >= 0.0:
                        accept = (r0.dryrun_sig > 0.5) and (r0.dart_agree > 0.5 or r0.dart_jaccard >= 0.85)
                    else:
                        # Pure-LLM DART for CRUXEval: accept iff 2 cheap drafts agree
                        accept = (r0.dart_agree > 0.5) and (r0.ast_ok > 0.5)
                    if accept:
                        passes.append(r0.full_tests_ok)
                        costs.append(two_cost)
                        escs.append(0.0)
                        acc_cnt += 1
                        fa_cnt += int(r0.full_tests_ok < 0.5)
                    else:
                        passes.append(r1.full_tests_ok)
                        costs.append(two_cost + r1.cost_usd)
                        escs.append(1.0)
                elif kind == "cas3":
                    r0 = rec_map[(tid, chain[0], rid)]
                    r1 = rec_map[(tid, chain[1], rid)]
                    r2 = rec_map[(tid, chain[2], rid)]
                    acc0 = (r0.compile_ok > 0.5) and (r0.sample_tests_ok > 0.5) and (r0.p_ver >= r0.ver_thresh) if r0.is_real_sample > 0.5 else (r0.p_ver >= 0.65)
                    if acc0:
                        passes.append(r0.full_tests_ok)
                        costs.append(r0.cost_usd)
                        escs.append(0.0)
                        acc_cnt += 1
                        fa_cnt += int(r0.full_tests_ok < 0.5)
                    else:
                        acc1 = (r1.compile_ok > 0.5) and (r1.sample_tests_ok > 0.5) and (r1.p_ver >= r1.ver_thresh) if r1.is_real_sample > 0.5 else (r1.p_ver >= 0.65)
                        if acc1:
                            passes.append(r1.full_tests_ok)
                            costs.append(r0.cost_usd + r1.cost_usd)
                            escs.append(1.0)
                            acc_cnt += 1
                            fa_cnt += int(r1.full_tests_ok < 0.5)
                        else:
                            passes.append(r2.full_tests_ok)
                            costs.append(r0.cost_usd + r1.cost_usd + r2.cost_usd)
                            escs.append(1.0)

            fa_rate = (fa_cnt / acc_cnt) if acc_cnt > 0 else np.nan
            outcomes[tid][act_name] = (
                float(np.mean(passes)),
                float(np.mean(costs)),
                float(np.mean(escs)),
                float(fa_rate) if np.isfinite(fa_rate) else -1.0,
            )
    return outcomes, actions


def _fit_unified_predictions(
    train_tasks: list[Task],
    test_tasks: list[Task],
    outcomes: dict[str, dict[str, tuple[float, float, float, float]]],
    actions: list[tuple[str, tuple[str, ...]]],
    feat_map: dict[str, np.ndarray],
    strongest: str,
    type_cache: dict | None = None,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, float]:
    """Fit task-type prior + residual RidgeCV predictors strictly on train_tasks (gain-independent)."""
    act_names = [f"{k}:{'>'.join(c)}" for k, c in actions]
    tr_ids = [t.task_id for t in train_tasks]
    te_ids = [t.task_id for t in test_tasks]
    tr_types = [t.task_type for t in train_tasks]

    ckey = (tuple(tr_ids), tuple(te_ids))
    if type_cache is not None and ckey in type_cache:
        p_type_tr, p_type_te, classes = type_cache[ckey]
    else:
        tr_prompts = [render_prompt(t) for t in train_tasks]
        te_prompts = [render_prompt(t) for t in test_tasks]
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True, strip_accents="unicode")
        x_tr_txt = vec.fit_transform(tr_prompts)
        x_te_txt = vec.transform(te_prompts)
        if len(set(tr_types)) >= 2:
            tclf = LogisticRegression(max_iter=1000).fit(x_tr_txt, tr_types)
            p_type_tr = tclf.predict_proba(x_tr_txt)
            p_type_te = tclf.predict_proba(x_te_txt)
            classes = list(tclf.classes_)
        else:
            classes = [tr_types[0]]
            p_type_tr = np.ones((len(tr_ids), 1), dtype=float)
            p_type_te = np.ones((len(te_ids), 1), dtype=float)
        if type_cache is not None:
            type_cache[ckey] = (p_type_tr, p_type_te, classes)

    prior_q_act = np.zeros((len(classes), len(act_names)), dtype=float)
    prior_c_act = np.zeros((len(classes), len(act_names)), dtype=float)
    tr_type_arr = np.array(tr_types)
    for ci, tt in enumerate(classes):
        mask_ids = [tid for tid, t_lbl in zip(tr_ids, tr_type_arr) if t_lbl == tt]
        if not mask_ids:
            mask_ids = tr_ids
        for ai, aname in enumerate(act_names):
            prior_q_act[ci, ai] = float(np.mean([outcomes[tid][aname][0] for tid in mask_ids]))
            prior_c_act[ci, ai] = float(np.mean([outcomes[tid][aname][1] for tid in mask_ids]))

    q_prior_tr = p_type_tr @ prior_q_act
    c_prior_tr = p_type_tr @ prior_c_act
    q_prior_te = p_type_te @ prior_q_act
    c_prior_te = p_type_te @ prior_c_act

    x_tr = np.hstack([p_type_tr, np.vstack([feat_map[tid] for tid in tr_ids])])
    x_te = np.hstack([p_type_te, np.vstack([feat_map[tid] for tid in te_ids])])
    sc = StandardScaler()
    x_tr_s = sc.fit_transform(x_tr)
    x_te_s = sc.transform(x_te)

    strong_act = f"direct:{strongest}"
    ref_cost = float(np.mean([outcomes[tid][strong_act][1] for tid in tr_ids]))

    pred_q = np.zeros((len(te_ids), len(act_names)), dtype=float)
    pred_c = np.zeros((len(te_ids), len(act_names)), dtype=float)

    for ai, aname in enumerate(act_names):
        yq = np.array([outcomes[tid][aname][0] for tid in tr_ids], dtype=float)
        yc = np.array([outcomes[tid][aname][1] for tid in tr_ids], dtype=float)
        res_q = yq - q_prior_tr[:, ai]
        res_c = yc - c_prior_tr[:, ai]
        rq = RidgeCV(alphas=(25.0, 100.0, 500.0, 2000.0)).fit(x_tr_s, res_q)
        rc = RidgeCV(alphas=(10.0, 50.0, 250.0)).fit(x_tr_s, res_c)
        pred_q[:, ai] = np.clip(q_prior_te[:, ai] + 0.6 * rq.predict(x_te_s), 0.0, 1.0)
        pred_c[:, ai] = np.maximum(c_prior_te[:, ai] + 0.6 * rc.predict(x_te_s), 0.0)

    return te_ids, act_names, pred_q, pred_c, ref_cost


def _select_unified_policy(
    train_tasks: list[Task],
    test_tasks: list[Task],
    outcomes: dict[str, dict[str, tuple[float, float, float, float]]],
    actions: list[tuple[str, tuple[str, ...]]],
    feat_map: dict[str, np.ndarray],
    strongest: str,
    gain: float,
    type_cache: dict | None = None,
) -> dict[str, str]:
    te_ids, act_names, pred_q, pred_c, ref_cost = _fit_unified_predictions(
        train_tasks, test_tasks, outcomes, actions, feat_map, strongest, type_cache=type_cache
    )
    lam = gain / ref_cost if ref_cost > 0 else 0.0
    util = pred_q - lam * pred_c
    return {tid: act_names[int(np.argmax(util[i]))] for i, tid in enumerate(te_ids)}


def evaluate_veridart(
    run_dir: Path,
    scenario: str,
    out_dir: Path,
    run_dryrun: bool = False,
    run_cruxi_ablation: bool = False,
    cache_dir: Path | None = None,
    type_cache: dict | None = None,
    draft_cache: dict | None = None,
) -> pd.DataFrame:
    if type_cache is None:
        type_cache = {}
    config = load_experiment(run_dir / "experiment.yaml")
    models = load_models(run_dir / "models.yaml")
    model_ids = [m.model_id for m in models]
    tasks_list = load_tasks(run_dir / "tasks.jsonl")
    task_map = {t.task_id: t for t in tasks_list}
    task_types = {t.task_id: t.task_type for t in tasks_list}
    runs = load_runs(run_dir / "runs.jsonl")

    feats = extract_ast_code_features(tasks_list)
    feat_map = {t.task_id: feats[i] for i, t in enumerate(tasks_list)}

    if draft_cache is not None and "df" in draft_cache:
        draft_df = draft_cache["df"].copy()
        cost_lookup = {
            (str(r.task_id), str(r.model_id), int(r.run_id)): float(r.cost_usd)
            for r in runs.itertuples(index=False)
        }
        max_runs_map = draft_df.groupby(["task_id", "model_id"])["run_id"].max().to_dict()
        new_costs = []
        new_pcosts = []
        for rec in draft_df.itertuples(index=False):
            c0 = cost_lookup[(rec.task_id, rec.model_id, int(rec.run_id))]
            n_r = int(max_runs_map[(rec.task_id, rec.model_id)]) + 1
            rid2 = (int(rec.run_id) + 1) % max(n_r, 1)
            c1 = cost_lookup.get((rec.task_id, rec.model_id, rid2), c0)
            new_costs.append(c0)
            new_pcosts.append(c1)
        draft_df["cost_usd"] = new_costs
        draft_df["partner_cost_usd"] = new_pcosts
    else:
        draft_df = build_draft_feature_table(
            runs, task_map, run_dir,
            run_dryrun=run_dryrun,
            run_cruxi_ablation=run_cruxi_ablation,
            cache_dir=cache_dir if cache_dir is not None else out_dir,
        )
        if draft_cache is not None:
            draft_cache["df"] = draft_df.copy()

    aggregate = aggregate_runs(runs, tasks_list)
    q_piv = aggregate.pivot_table(index="task_id", columns="model_id", values="pass_rate", aggfunc="mean")
    c_piv = aggregate.pivot_table(index="task_id", columns="model_id", values="mean_cost", aggfunc="mean")
    strongest = str(runs.groupby("model_id")["full_tests_ok"].mean().idxmax())
    oracle_q = q_piv[model_ids].max(axis=1)

    tasks_df = pd.DataFrame([t.to_dict() for t in tasks_list])
    tasks_df["group"] = task_groups(tasks_df)
    folded = assign_folds(tasks_df, n_splits=config.folds, seed=config.seed)

    modes = [("veridart_pure", False)]
    if run_cruxi_ablation:
        modes.append(("veridart_with_cruxi_inv", True))

    gains = (0.0, 0.02, 0.05, 0.10, 0.20)
    all_rows = []

    for mode_name, use_inv in modes:
        for fold in sorted(folded["fold"].unique()):
            tr_df = folded[folded["fold"] != fold]
            te_df = folded[folded["fold"] == fold]
            tr_ids = set(tr_df["task_id"].astype(str))
            te_ids = set(te_df["task_id"].astype(str))
            tr_tasks = [task_map[tid] for tid in tr_df["task_id"].astype(str)]
            te_tasks = [task_map[tid] for tid in te_df["task_id"].astype(str)]

            outcomes, actions = _simulate_fold_actions(
                draft_df, tr_ids, te_ids, model_ids, feat_map, task_types,
                use_cruxi_inv=use_inv, seed=config.seed,
            )

            te_ids_ord, act_names, pred_q, pred_c, ref_cost = _fit_unified_predictions(
                tr_tasks, te_tasks, outcomes, actions, feat_map, strongest, type_cache=type_cache
            )
            for g in gains:
                lam = g / ref_cost if ref_cost > 0 else 0.0
                util = pred_q - lam * pred_c
                sel = {tid: act_names[int(np.argmax(util[i]))] for i, tid in enumerate(te_ids_ord)}
                for row in te_df.itertuples(index=False):
                    tid = str(row.task_id)
                    act = sel[tid]
                    q_val, c_val, esc_val, fa_val = outcomes[tid][act]
                    all_rows.append({
                        "scenario": scenario,
                        "split": "cv",
                        "fold": int(fold),
                        "policy": f"{mode_name}_g{g:g}",
                        "task_id": tid,
                        "task_type": str(row.task_type),
                        "dataset": str(row.dataset),
                        "group": str(row.group),
                        "action": act,
                        "pass_rate": q_val,
                        "mean_cost": c_val,
                        "escalation_rate": esc_val,
                        "false_accept_rate": fa_val if fa_val >= 0 else np.nan,
                    })

        # LODO splits at g=0.05
        for tr_df, te_df, ds in leave_one_dataset_out(folded) or []:
            tr_ids = set(tr_df["task_id"].astype(str))
            te_ids = set(te_df["task_id"].astype(str))
            tr_tasks = [task_map[tid] for tid in tr_df["task_id"].astype(str)]
            te_tasks = [task_map[tid] for tid in te_df["task_id"].astype(str)]
            outcomes, actions = _simulate_fold_actions(
                draft_df, tr_ids, te_ids, model_ids, feat_map, task_types,
                use_cruxi_inv=use_inv, seed=config.seed,
            )
            sel = _select_unified_policy(
                tr_tasks, te_tasks, outcomes, actions, feat_map, strongest, 0.05, type_cache=type_cache
            )
            for row in te_df.itertuples(index=False):
                tid = str(row.task_id)
                act = sel[tid]
                q_val, c_val, esc_val, fa_val = outcomes[tid][act]
                all_rows.append({
                    "scenario": scenario,
                    "split": f"lodo:{ds}",
                    "fold": -1,
                    "policy": f"{mode_name}_g0.05",
                    "task_id": tid,
                    "task_type": str(row.task_type),
                    "dataset": str(row.dataset),
                    "group": str(row.group),
                    "action": act,
                    "pass_rate": q_val,
                    "mean_cost": c_val,
                    "escalation_rate": esc_val,
                    "false_accept_rate": fa_val if fa_val >= 0 else np.nan,
                })

    pt = pd.DataFrame(all_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    pt.to_csv(out_dir / f"week9_veridart_per_task_{scenario}.csv", index=False)

    sum_rows = []
    for (split_name, pol), grp in pt.groupby(["split", "policy"]):
        tids = grp["task_id"].tolist()
        ref_q = q_piv.loc[tids, strongest].to_numpy(dtype=float)
        ref_c = c_piv.loc[tids, strongest].to_numpy(dtype=float)
        or_q = oracle_q.loc[tids].to_numpy(dtype=float)
        dq, dq_lo, dq_hi = cluster_paired_bootstrap(
            grp["pass_rate"].to_numpy(dtype=float), ref_q, grp["group"].to_numpy(dtype=str)
        )
        ref_cost_1k = float(ref_c.mean() * 1000.0)
        cost_1k = float(grp["mean_cost"].mean() * 1000.0)
        saving = 1.0 - (cost_1k / ref_cost_1k) if ref_cost_1k > 0 else 0.0
        oracle_gap = float(or_q.mean() - ref_q.mean())
        gap_closure = float((grp["pass_rate"].mean() - ref_q.mean()) / oracle_gap) if oracle_gap > 1e-6 else 0.0
        sum_rows.append({
            "scenario": scenario,
            "split": split_name,
            "policy": pol,
            "tasks": int(len(grp)),
            "pass_rate": float(grp["pass_rate"].mean()),
            "strongest_pass_rate": float(ref_q.mean()),
            "oracle_pass_rate": float(or_q.mean()),
            "oracle_gap_closure_pct": gap_closure * 100.0,
            "cost_1k": cost_1k,
            "strongest_cost_1k": ref_cost_1k,
            "saving_vs_strongest": saving,
            "dq_vs_strongest": dq,
            "dq_ci_low": dq_lo,
            "dq_ci_high": dq_hi,
            "escalation_rate": float(grp["escalation_rate"].mean()),
            "false_accept_rate": float(grp["false_accept_rate"].mean()) if grp["false_accept_rate"].notna().any() else np.nan,
            "dart2_fraction": float(grp["action"].str.startswith("dart2:").mean()),
            "cas1_fraction": float(grp["action"].str.startswith("cas1:").mean()),
        })
    return pd.DataFrame(sum_rows).sort_values(["scenario", "split", "pass_rate"], ascending=[True, True, False])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-dir", type=Path, default=Path("runs/kurnia_modal/main"))
    parser.add_argument("--api-dir", type=Path, default=Path("runs/kurnia_modal/main_api_featherless_2026-11-11"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/week9/veridart"))
    parser.add_argument("--run-dryrun", action="store_true")
    parser.add_argument("--run-cruxi-ablation", action="store_true")
    args = parser.parse_args()

    frames = []
    for scen, d in [("gpu", args.gpu_dir), ("api", args.api_dir)]:
        if d.is_dir():
            print(f"Evaluating VeriDART-Code [{scen}] from {d}...")
            frames.append(
                evaluate_veridart(
                    d, scen, args.out_dir,
                    run_dryrun=args.run_dryrun,
                    run_cruxi_ablation=args.run_cruxi_ablation,
                )
            )
    all_sum = pd.concat(frames, ignore_index=True)
    all_sum.to_csv(args.out_dir / "week9_veridart_summary.csv", index=False)
    print(all_sum[all_sum["split"] == "cv"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
