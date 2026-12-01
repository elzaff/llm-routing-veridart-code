"""Stage 3: Coding-specific pre-inference router (closing within-type gap) + stepwise ablations + LODO & temporal LCB split."""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")

import argparse
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics.pairwise import cosine_similarity

from .config import load_experiment, load_models
from .datasets import load_tasks
from .evaluate import aggregate_runs, assign_folds, build_policies, leave_one_dataset_out, task_groups
from .prompts import render_prompt
from .router import KNNRouter, RoutingTable, build_embedder
from .run import load_runs
from .schema import TASK_TYPES, Task
from .week8_stage1 import cluster_paired_bootstrap


LIBS = ("numpy", "pandas", "scipy", "torch", "sklearn", "matplotlib", "seaborn", "tensorflow", "pil", "cv2", "re", "collections", "heapq", "bisect", "itertools", "math")
DP_GRAPH_KW = ("dynamic programming", "dp", "graph", "tree", "bfs", "dfs", "dijkstra", "shortest path", "segment tree", "fenwick", "bitmask", "topo", "scc", "knapsack", "subsequence", "modulo", "10^9", "10**9", "998244353", "1000000007")


def extract_coding_features(tasks: list[Task]) -> np.ndarray:
    """Pre-inference coding features per task (leak-free: prompt/task properties only)."""
    rows = []
    for t in tasks:
        desc = (t.description or t.prompt or "")
        sig = (t.signature or "")
        ex = (t.examples or "")
        full_text = f"{desc}\n{sig}\n{ex}".lower()

        desc_len = float(len(desc))
        desc_lines = float(desc.count("\n") + 1)
        sig_len = float(len(sig))
        ex_len = float(len(ex))
        n_asserts = float(full_text.count("assert "))
        n_io_examples = float(len(re.findall(r"\b(input|output|example)\b|>>>", full_text)))

        # Numeric constraints (10^5..10^9, 10**5..9, 1e5..9, 100000+)
        has_big_constraint = float(bool(re.search(r"10\s*\^?\*?\*?\s*[5-9]|1e[5-9]|100000|1000000", full_text)))
        has_mod = float(("mod" in full_text) or ("998244353" in full_text) or ("1000000007" in full_text))
        kw_hits = float(sum(1 for kw in DP_GRAPH_KW if kw in full_text))

        # Library mentions
        lib_hits = [float(bool(re.search(rf"\b{lib}\b", full_text))) for lib in LIBS]
        n_libs = float(sum(lib_hits))

        # Bug-fixing & traceback signals
        has_traceback = float(any(w in full_text for w in ("traceback", "error", "exception", "bug", "fix", "incorrect", "fails")))
        code_lines = float(len(re.findall(r"^\s*(def |class |for |while |if |return )", desc + "\n" + sig, re.M)))

        # Reasoning-type (CRUXEval I/O) signals
        is_crux_i = float("predict the input" in full_text or "find an input" in full_text or "????" in full_text)
        is_crux_o = float("predict the output" in full_text or "what does" in full_text)

        rows.append([
            np.log1p(desc_len),
            np.log1p(desc_lines),
            np.log1p(sig_len),
            np.log1p(ex_len),
            n_asserts,
            n_io_examples,
            has_big_constraint,
            has_mod,
            kw_hits,
            n_libs,
            has_traceback,
            code_lines,
            is_crux_i,
            is_crux_o,
            *lib_hits,
        ])
    return np.asarray(rows, dtype=np.float32)


def _fit_predict_variant(
    variant: str,
    train_tasks: list[Task],
    test_tasks: list[Task],
    train_agg: pd.DataFrame,
    q_piv: pd.DataFrame,
    c_piv: pd.DataFrame,
    model_ids: list[str],
    coding_feats_map: dict[str, np.ndarray],
    gain: float,
    seed: int = 42,
) -> dict[str, str]:
    tr_ids = [t.task_id for t in train_tasks]
    te_ids = [t.task_id for t in test_tasks]
    tr_prompts = [render_prompt(t) for t in train_tasks]
    te_prompts = [render_prompt(t) for t in test_tasks]

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True, strip_accents="unicode")
    x_tr_txt = vec.fit_transform(tr_prompts)
    x_te_txt = vec.transform(te_prompts)

    # Task type classifier (pre-inference)
    tr_types = [t.task_type for t in train_tasks]
    clf = LogisticRegression(max_iter=1000)
    clf.fit(x_tr_txt, tr_types)
    p_type_tr = clf.predict_proba(x_tr_txt)
    p_type_te = clf.predict_proba(x_te_txt)
    classes = list(clf.classes_)

    # Task type priors (expected Q and C per task_type x model)
    policies = build_policies(train_agg)
    prior_q = np.zeros((len(classes), len(model_ids)), dtype=float)
    prior_c = np.zeros((len(classes), len(model_ids)), dtype=float)
    for ci, tt in enumerate(classes):
        sub = train_agg[train_agg["task_type"] == tt].groupby("model_id")[["pass_rate", "mean_cost"]].mean()
        for mi, m in enumerate(model_ids):
            prior_q[ci, mi] = float(sub.loc[m, "pass_rate"]) if m in sub.index else float(train_agg[train_agg["model_id"] == m]["pass_rate"].mean())
            prior_c[ci, mi] = float(sub.loc[m, "mean_cost"]) if m in sub.index else float(train_agg[train_agg["model_id"] == m]["mean_cost"].mean())

    q_prior_tr = p_type_tr @ prior_q
    c_prior_tr = p_type_tr @ prior_c
    q_prior_te = p_type_te @ prior_q
    c_prior_te = p_type_te @ prior_c

    ref_cost = float(c_piv.loc[tr_ids, policies.strongest].mean())
    lam = gain / ref_cost if ref_cost > 0 else 0.0

    # Variant 1: predicted_type_prior (picks argmax_m (q_prior - lam * c_prior))
    if variant == "predicted_type_prior":
        scores = q_prior_te - lam * c_prior_te
        return {tid: model_ids[int(np.argmax(scores[i]))] for i, tid in enumerate(te_ids)}

    # kNN retrieval predictions on train (LOO-like via excluding self) and test
    sims_tr = cosine_similarity(x_tr_txt, x_tr_txt)
    np.fill_diagonal(sims_tr, -1.0)
    sims_te = cosine_similarity(x_te_txt, x_tr_txt)

    y_q_tr = q_piv.loc[tr_ids, model_ids].to_numpy(dtype=float)
    y_c_tr = c_piv.loc[tr_ids, model_ids].to_numpy(dtype=float)

    def knn_est(sims: np.ndarray, q_p: np.ndarray, c_p: np.ndarray, k: int = 5, kappa: float = 4.0):
        q_hat = np.empty((sims.shape[0], len(model_ids)), dtype=float)
        c_hat = np.empty((sims.shape[0], len(model_ids)), dtype=float)
        max_sim = np.empty(sims.shape[0], dtype=float)
        for i in range(sims.shape[0]):
            order = np.argsort(-sims[i])
            nbrs = [int(j) for j in order if sims[i, j] > 0][:k]
            if not nbrs:
                q_hat[i] = q_p[i]
                c_hat[i] = c_p[i]
                max_sim[i] = 0.0
            else:
                w = sims[i, nbrs]
                mass = float(w.sum())
                alpha = mass / (mass + kappa)
                wn = w / mass
                q_knn = wn @ y_q_tr[nbrs]
                c_knn = wn @ y_c_tr[nbrs]
                q_hat[i] = alpha * q_knn + (1.0 - alpha) * q_p[i]
                c_hat[i] = alpha * c_knn + (1.0 - alpha) * c_p[i]
                max_sim[i] = float(w[0])
        return q_hat, c_hat, max_sim

    q_knn_tr, c_knn_tr, sim_tr = knn_est(sims_tr, q_prior_tr, c_prior_tr)
    q_knn_te, c_knn_te, sim_te = knn_est(sims_te, q_prior_te, c_prior_te)

    cf_tr = np.vstack([coding_feats_map[tid] for tid in tr_ids])
    cf_te = np.vstack([coding_feats_map[tid] for tid in te_ids])

    if variant == "prior_plus_coding_lgbm":
        x_tr = np.hstack([p_type_tr, cf_tr])
        x_te = np.hstack([p_type_te, cf_te])
    elif variant == "prior_plus_coding_plus_knn_lgbm":
        x_tr = np.hstack([p_type_tr, cf_tr, q_knn_tr, c_knn_tr * 1000.0, sim_tr[:, None]])
        x_te = np.hstack([p_type_te, cf_te, q_knn_te, c_knn_te * 1000.0, sim_te[:, None]])
    elif variant == "prior_plus_coding_ridge":
        x_tr = np.hstack([p_type_tr, cf_tr])
        x_te = np.hstack([p_type_te, cf_te])
    else:
        raise ValueError(f"unknown variant {variant}")

    # Predict residual ΔQ_m = Q_m - Q_prior_m and cost C_m with strong regularization + shrinkage
    # so within-type signal helps without overfitting noisy 0/1 pass-rate labels.
    pred_q = np.zeros((len(te_ids), len(model_ids)), dtype=float)
    pred_c = np.zeros((len(te_ids), len(model_ids)), dtype=float)
    res_q_tr = y_q_tr - q_prior_tr

    for mi in range(len(model_ids)):
        if variant.endswith("_ridge"):
            rq = RidgeCV(alphas=(10.0, 50.0, 200.0, 1000.0)).fit(x_tr, res_q_tr[:, mi])
            rc = RidgeCV(alphas=(1.0, 10.0, 100.0)).fit(x_tr, y_c_tr[:, mi])
            pred_q[:, mi] = np.clip(q_prior_te[:, mi] + rq.predict(x_te), 0.0, 1.0)
            pred_c[:, mi] = np.maximum(rc.predict(x_te), 0.0)
        else:
            gq = lgb.LGBMRegressor(
                n_estimators=60, max_depth=3, learning_rate=0.04, num_leaves=7,
                min_child_samples=40, reg_alpha=1.0, reg_lambda=10.0,
                subsample=0.8, colsample_bytree=0.8,
                random_state=seed + mi, verbose=-1, n_jobs=4,
            )
            gq.fit(x_tr, res_q_tr[:, mi])
            gc = lgb.LGBMRegressor(
                n_estimators=50, max_depth=3, learning_rate=0.05, num_leaves=7,
                min_child_samples=30, reg_lambda=5.0, random_state=seed + mi, verbose=-1, n_jobs=4,
            )
            gc.fit(x_tr, y_c_tr[:, mi])
            # Shrink residual delta by 0.5 toward calibrated task-type prior
            pred_q[:, mi] = np.clip(q_prior_te[:, mi] + 0.5 * gq.predict(x_te), 0.0, 1.0)
            pred_c[:, mi] = np.maximum(gc.predict(x_te), 0.0)

    # Confidence / OOD fallback: if task_type confidence < 0.45 and max_sim < 0.05,
    # or utility gain over predicted_task_type_best is < threshold, fall back cleanly to prior.
    max_type_conf = p_type_te.max(axis=1)
    choices = {}
    for i, tid in enumerate(te_ids):
        u_prior = q_prior_te[i] - lam * c_prior_te[i]
        u_pred = pred_q[i] - lam * pred_c[i]
        prior_idx = int(np.argmax(u_prior))
        best_idx = int(np.argmax(u_pred))
        advantage = float(u_pred[best_idx] - u_pred[prior_idx])
        if max_type_conf[i] < 0.45 and sim_te[i] < 0.05:
            best_idx = prior_idx
        elif advantage < 0.015:
            best_idx = prior_idx
        choices[tid] = model_ids[best_idx]
    return choices


def evaluate_stage3(run_dir: Path, scenario: str, out_dir: Path) -> pd.DataFrame:
    config = load_experiment(run_dir / "experiment.yaml")
    models = load_models(run_dir / "models.yaml")
    model_ids = [m.model_id for m in models]
    tasks_list = load_tasks(run_dir / "tasks.jsonl")
    task_map = {t.task_id: t for t in tasks_list}
    runs = load_runs(run_dir / "runs.jsonl")
    aggregate = aggregate_runs(runs, tasks_list)
    q_piv = aggregate.pivot_table(index="task_id", columns="model_id", values="pass_rate", aggfunc="mean")
    c_piv = aggregate.pivot_table(index="task_id", columns="model_id", values="mean_cost", aggfunc="mean")

    cf_arr = extract_coding_features(tasks_list)
    cf_map = {t.task_id: cf_arr[i] for i, t in enumerate(tasks_list)}

    tasks_df = pd.DataFrame([t.to_dict() for t in tasks_list])
    tasks_df["group"] = task_groups(tasks_df)
    folded = assign_folds(tasks_df, n_splits=config.folds, seed=config.seed)

    variants = [
        ("predicted_type_prior", 0.0),
        ("predicted_type_prior", 0.1),
        ("prior_plus_coding_ridge", 0.0),
        ("prior_plus_coding_ridge", 0.1),
        ("prior_plus_coding_lgbm", 0.0),
        ("prior_plus_coding_lgbm", 0.1),
        ("prior_plus_coding_plus_knn_lgbm", 0.0),
        ("prior_plus_coding_plus_knn_lgbm", 0.1),
        ("prior_plus_coding_plus_knn_lgbm", 0.2),
    ]

    all_rows = []
    # 1. 5-fold grouped CV
    for fold in sorted(folded["fold"].unique()):
        tr_df = folded[folded["fold"] != fold]
        te_df = folded[folded["fold"] == fold]
        tr_tasks = [task_map[str(tid)] for tid in tr_df["task_id"]]
        te_tasks = [task_map[str(tid)] for tid in te_df["task_id"]]
        tr_agg = aggregate[aggregate["task_id"].isin(tr_df["task_id"])]
        for var, gain in variants:
            sel = _fit_predict_variant(var, tr_tasks, te_tasks, tr_agg, q_piv, c_piv, model_ids, cf_map, gain, config.seed)
            for row in te_df.itertuples(index=False):
                m = sel[str(row.task_id)]
                all_rows.append({
                    "scenario": scenario, "split": "cv", "fold": int(fold),
                    "variant": f"{var}_g{gain:g}", "task_id": str(row.task_id),
                    "task_type": str(row.task_type), "dataset": str(row.dataset),
                    "group": str(row.group), "model_id": m,
                    "pass_rate": float(q_piv.loc[str(row.task_id), m]),
                    "mean_cost": float(c_piv.loc[str(row.task_id), m]),
                })

    # 2. LODO 7 datasets
    for tr_df, te_df, ds in leave_one_dataset_out(folded) or []:
        tr_tasks = [task_map[str(tid)] for tid in tr_df["task_id"]]
        te_tasks = [task_map[str(tid)] for tid in te_df["task_id"]]
        tr_agg = aggregate[aggregate["task_id"].isin(tr_df["task_id"])]
        for var, gain in [("predicted_type_prior", 0.1), ("prior_plus_coding_lgbm", 0.1), ("prior_plus_coding_plus_knn_lgbm", 0.1)]:
            sel = _fit_predict_variant(var, tr_tasks, te_tasks, tr_agg, q_piv, c_piv, model_ids, cf_map, gain, config.seed)
            for row in te_df.itertuples(index=False):
                m = sel[str(row.task_id)]
                all_rows.append({
                    "scenario": scenario, "split": f"lodo:{ds}", "fold": -1,
                    "variant": f"{var}_g{gain:g}", "task_id": str(row.task_id),
                    "task_type": str(row.task_type), "dataset": str(row.dataset),
                    "group": str(row.group), "model_id": m,
                    "pass_rate": float(q_piv.loc[str(row.task_id), m]),
                    "mean_cost": float(c_piv.loc[str(row.task_id), m]),
                })

    # 3. Temporal split on LiveCodeBench (chronological contest_date)
    lcb = [t for t in tasks_list if t.dataset == "livecodebench"]
    if len(lcb) >= 20:
        lcb_sorted = sorted(lcb, key=lambda t: str(t.metadata.get("contest_date", "")))
        cut = len(lcb_sorted) // 2
        early_ids = {t.task_id for t in lcb_sorted[:cut]}
        late_tasks = lcb_sorted[cut:]
        non_lcb = [t for t in tasks_list if t.dataset != "livecodebench"]
        tr_tasks = non_lcb + lcb_sorted[:cut]
        tr_agg = aggregate[aggregate["task_id"].isin({t.task_id for t in tr_tasks})]
        for var, gain in [("predicted_type_prior", 0.1), ("prior_plus_coding_lgbm", 0.1), ("prior_plus_coding_plus_knn_lgbm", 0.1), ("prior_plus_coding_plus_knn_lgbm", 0.0)]:
            sel = _fit_predict_variant(var, tr_tasks, late_tasks, tr_agg, q_piv, c_piv, model_ids, cf_map, gain, config.seed)
            for t in late_tasks:
                m = sel[t.task_id]
                all_rows.append({
                    "scenario": scenario, "split": "temporal_lcb", "fold": -1,
                    "variant": f"{var}_g{gain:g}", "task_id": t.task_id,
                    "task_type": t.task_type, "dataset": t.dataset,
                    "group": str(t.metadata.get("group", t.task_id)), "model_id": m,
                    "pass_rate": float(q_piv.loc[t.task_id, m]),
                    "mean_cost": float(c_piv.loc[t.task_id, m]),
                })
        # Also fixed models on temporal_lcb
        for mid in model_ids:
            for t in late_tasks:
                all_rows.append({
                    "scenario": scenario, "split": "temporal_lcb", "fold": -1,
                    "variant": f"fixed:{mid}", "task_id": t.task_id,
                    "task_type": t.task_type, "dataset": t.dataset,
                    "group": str(t.metadata.get("group", t.task_id)), "model_id": mid,
                    "pass_rate": float(q_piv.loc[t.task_id, mid]),
                    "mean_cost": float(c_piv.loc[t.task_id, mid]),
                })

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / f"stage3_per_task_{scenario}.csv", index=False)

    # Summarize
    sum_rows = []
    for (split, var), grp in df.groupby(["split", "variant"]):
        sum_rows.append({
            "scenario": scenario,
            "split": split,
            "variant": var,
            "tasks": int(len(grp)),
            "pass_rate": float(grp["pass_rate"].mean()),
            "cost_1k": float(grp["mean_cost"].mean() * 1000.0),
        })
    return pd.DataFrame(sum_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-dir", type=Path, default=Path("runs/kurnia_modal/main"))
    parser.add_argument("--api-dir", type=Path, default=Path("runs/kurnia_modal/main_api_featherless_2026-11-11"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/week8/stage3"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for scen, d in [("gpu", args.gpu_dir), ("api", args.api_dir)]:
        print(f"Running Stage 3 coding router ablation for [{scen}]...")
        frames.append(evaluate_stage3(d, scen, args.out_dir))
    summary = pd.concat(frames, ignore_index=True)
    summary.to_csv(args.out_dir / "stage3_summary.csv", index=False)
    print(summary[summary["split"].isin(["cv", "temporal_lcb"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
