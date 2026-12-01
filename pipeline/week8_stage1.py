"""Stage 1: Comprehensive baseline, diagnostics, gap decomposition, and competing router benchmarks."""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer
from torch.utils.data import DataLoader, TensorDataset

from .config import load_experiment, load_models
from .datasets import load_tasks
from .evaluate import (
    aggregate_runs,
    apgr_curve,
    assign_folds,
    bootstrap_ci,
    build_policies,
    leave_one_dataset_out,
    paired_bootstrap,
    task_groups,
)
from .extra_experiments import api_price
from .llmrouterbench_baseline import run as run_local_avengers_adapter
from .prompts import render_prompt
from .router import KNNRouter, RoutingTable, build_embedder
from .run import load_runs
from .schema import Task


def cluster_paired_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    groups: np.ndarray,
    samples: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired bootstrap resampling source-problem clusters."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    uniq, inv = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    if len(uniq) == len(diff):
        return paired_bootstrap(a, b, samples=samples, seed=seed)
    cluster_sums = np.bincount(inv, weights=diff)
    cluster_counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    n_c = len(uniq)
    boots = np.empty(samples, dtype=float)
    for s in range(samples):
        idx = rng.integers(0, n_c, size=n_c)
        boots[s] = cluster_sums[idx].sum() / cluster_counts[idx].sum()
    return float(diff.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def model_by_type_table(gpu_dir: Path, api_dir: Path) -> pd.DataFrame:
    runs_gpu = load_runs(gpu_dir / "runs.jsonl")
    runs_api = load_runs(api_dir / "runs.jsonl")
    # Align on exact (task_id, model_id, run_id)
    key_cols = ["task_id", "model_id", "run_id"]
    merged = runs_gpu.merge(
        runs_api[key_cols + ["cost_usd"]],
        on=key_cols,
        suffixes=("_gpu", "_api"),
    )
    merged["cap_hit"] = (merged["output_tokens"] >= merged["max_tokens"]).astype(float)
    rows = []
    for (model_id, task_type), grp in [
        *merged.groupby(["model_id", "task_type"]),
        *(( (m, "ALL"), g ) for m, g in merged.groupby("model_id")),
    ]:
        rows.append(
            {
                "model_id": model_id,
                "task_type": task_type,
                "n_tasks": int(grp["task_id"].nunique()),
                "n_samples": int(len(grp)),
                "pass_rate": float(grp["full_tests_ok"].mean()),
                "gpu_usd_per_1k": float(grp["cost_usd_gpu"].mean() * 1000.0),
                "api_usd_per_1k": float(grp["cost_usd_api"].mean() * 1000.0),
                "mean_prompt_tokens": float(grp["prompt_tokens"].mean()),
                "mean_output_tokens": float(grp["output_tokens"].mean()),
                "cap_hit_pct": float(grp["cap_hit"].mean() * 100.0),
            }
        )
    return pd.DataFrame(rows).sort_values(["model_id", "task_type"]).reset_index(drop=True)


def _eval_choices(
    aggregate: pd.DataFrame,
    tasks_df: pd.DataFrame,
    selections: dict[str, str],
    split: str,
    fold: int,
    policy: str,
) -> pd.DataFrame:
    lookup = aggregate.set_index(["task_id", "model_id"])
    out = []
    for row in tasks_df.itertuples(index=False):
        tid = str(row.task_id)
        mid = selections[tid]
        rec = lookup.loc[(tid, mid)]
        if isinstance(rec, pd.DataFrame):
            rec = rec.iloc[0]
        out.append(
            {
                "split": split,
                "fold": int(fold),
                "policy": policy,
                "task_id": tid,
                "task_type": str(row.task_type),
                "dataset": str(row.dataset),
                "group": str(row.group),
                "model_id": mid,
                "pass_rate": float(rec["pass_rate"]),
                "mean_cost": float(rec["mean_cost"]),
            }
        )
    return pd.DataFrame(out)


def _predict_task_types(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, str]:
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True, strip_accents="unicode")
    x_tr = vec.fit_transform(train_df["rendered_prompt"])
    x_te = vec.transform(test_df["rendered_prompt"])
    clf = LogisticRegression(max_iter=1000)
    clf.fit(x_tr, train_df["task_type"])
    preds = clf.predict(x_te)
    return {str(tid): str(pred) for tid, pred in zip(test_df["task_id"], preds)}


def _oracle_choices(aggregate: pd.DataFrame, test_df: pd.DataFrame, model_ids: list[str]) -> dict[str, str]:
    q_piv = aggregate.pivot_table(index="task_id", columns="model_id", values="pass_rate", aggfunc="mean")
    c_piv = aggregate.pivot_table(index="task_id", columns="model_id", values="mean_cost", aggfunc="mean")
    out = {}
    for tid in test_df["task_id"].astype(str):
        q_row = q_piv.loc[tid, model_ids].to_numpy(dtype=float)
        c_row = c_piv.loc[tid, model_ids].to_numpy(dtype=float)
        best_q = np.nanmax(q_row)
        tied = np.where(np.isclose(q_row, best_q))[0]
        best_c = np.nanmin(c_row[tied])
        cheapest = [int(i) for i in tied if np.isclose(c_row[i], best_c)]
        out[tid] = model_ids[cheapest[0]]
    return out


def compute_all_policies_and_ablation(
    run_dir: Path,
    scenario: str,
    dense_embeddings: np.ndarray,
    task_id_to_emb_idx: dict[str, int],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute full policy table (including predicted_task_type_best & ablation), LODO, macro-avg, and paired CIs."""
    config = load_experiment(run_dir / "experiment.yaml")
    models = load_models(run_dir / "models.yaml")
    model_ids = [m.model_id for m in models]
    tasks_list = load_tasks(run_dir / "tasks.jsonl")
    runs = load_runs(run_dir / "runs.jsonl")
    aggregate = aggregate_runs(runs, tasks_list)

    tasks_df = pd.DataFrame([t.to_dict() for t in tasks_list])
    tasks_df["rendered_prompt"] = [render_prompt(t) for t in tasks_list]
    tasks_df["group"] = task_groups(tasks_df)
    folded = assign_folds(tasks_df, n_splits=config.folds, seed=config.seed)

    # Load existing per_task.csv for router_tuned, router_lambda, random, random_cost_matched, task_type_best, oracle
    existing_pt = pd.read_csv(run_dir / "per_task.csv")

    records_frames = []

    def add_fold_policies(split_name: str, fold_id: int, train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
        train_agg = aggregate[aggregate["task_id"].isin(train_df["task_id"])]
        policies = build_policies(train_agg)

        # Fixed models
        for mid in model_ids:
            sel = {str(tid): mid for tid in test_df["task_id"]}
            records_frames.append(_eval_choices(aggregate, test_df, sel, split_name, fold_id, f"fixed:{mid}"))

        # predicted_task_type_best
        pred_types = _predict_task_types(train_df, test_df)
        pred_sel = {
            str(tid): policies.task_type_best.get(pred_types[str(tid)], policies.best_single)
            for tid in test_df["task_id"]
        }
        records_frames.append(_eval_choices(aggregate, test_df, pred_sel, split_name, fold_id, "predicted_task_type_best"))

        # pred_type + kNN (argmax Q only, lambda=0) for fair ablation vs predicted_task_type_best & router_tuned
        # Fast vectorized TF-IDF cosine similarity (avoid 20k dense allocation per task)
        vec_knn = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True, strip_accents="unicode")
        x_tr_sp = vec_knn.fit_transform(train_df["rendered_prompt"])
        x_te_sp = vec_knn.transform(test_df["rendered_prompt"])
        sims_mat = (x_te_sp @ x_tr_sp.T).toarray()
        tr_ids_list = train_df["task_id"].astype(str).tolist()
        te_ids_list = test_df["task_id"].astype(str).tolist()
        q_mat = (
            train_agg.pivot_table(index="task_id", columns="model_id", values="pass_rate", aggfunc="mean")
            .reindex(index=tr_ids_list, columns=model_ids)
            .to_numpy(dtype=float)
        )
        clf_knn = LogisticRegression(max_iter=1000).fit(x_tr_sp, train_df["task_type"])
        probs_te = clf_knn.predict_proba(x_te_sp)
        prior_mat = np.array([
            [float(train_agg[(train_agg["task_type"] == tt) & (train_agg["model_id"] == m)]["pass_rate"].mean()) for m in model_ids]
            for tt in clf_knn.classes_
        ])
        prior_te = probs_te @ prior_mat
        qonly_sel = {}
        for row_idx, tid in enumerate(te_ids_list):
            s_row = sims_mat[row_idx]
            order = np.argsort(-s_row)
            nbrs = [int(j) for j in order if s_row[j] > 0][: config.k]
            if not nbrs:
                p_hat = prior_te[row_idx]
            else:
                w = s_row[nbrs]
                mass = float(w.sum())
                alpha = mass / (mass + config.kappa)
                p_knn = (w[:, None] * q_mat[nbrs]).sum(axis=0) / mass
                p_hat = alpha * p_knn + (1.0 - alpha) * prior_te[row_idx]
            qonly_sel[tid] = model_ids[int(np.argmax(p_hat))]
        records_frames.append(_eval_choices(aggregate, test_df, qonly_sel, split_name, fold_id, "pred_type_plus_knn_q"))

        # Oracle (for both CV and LODO gap decomposition)
        oracle_sel = _oracle_choices(aggregate, test_df, model_ids)
        records_frames.append(_eval_choices(aggregate, test_df, oracle_sel, split_name, fold_id, "oracle_all"))

    for fold in sorted(folded["fold"].unique()):
        tr = folded[folded["fold"] != fold].copy()
        te = folded[folded["fold"] == fold].copy()
        add_fold_policies("cv", int(fold), tr, te)

    for tr, te, ds in leave_one_dataset_out(folded) or []:
        add_fold_policies(f"lodo:{ds}", -1, tr, te)

    new_pt = pd.concat(records_frames, ignore_index=True)

    # Merge existing policies (random, random_cost_matched, task_type_best, router_tuned, router_lambda, router_knn_lambda, router_knn_tuned)
    keep_existing = ["random", "random_cost_matched", "task_type_best", "router_tuned", "router_lambda", "router_knn_tuned", "router_knn_lambda"]
    ex = existing_pt[existing_pt["policy"].isin(keep_existing)].copy()
    ex = ex.merge(tasks_df[["task_id", "group"]], on="task_id", how="left")
    all_pt = pd.concat([new_pt, ex[new_pt.columns]], ignore_index=True)

    # Compute summary (CV micro, CV macro-by-task_type, LODO per dataset, LODO mean)
    ref_cv = all_pt[(all_pt["split"] == "cv") & (all_pt["policy"] == "fixed:qwen3-8b")].set_index("task_id")
    ref_pred_cv = all_pt[(all_pt["split"] == "cv") & (all_pt["policy"] == "predicted_task_type_best")].set_index("task_id")

    summary_rows = []
    for (split, policy), grp in all_pt.groupby(["split", "policy"]):
        # Micro
        q_mean = float(grp["pass_rate"].mean())
        c_mean_1k = float(grp["mean_cost"].mean() * 1000.0)
        # Macro across task_type (equal weight per task_type)
        by_tt = grp.groupby("task_type")[["pass_rate", "mean_cost"]].mean()
        q_macro = float(by_tt["pass_rate"].mean())
        c_macro_1k = float(by_tt["mean_cost"].mean() * 1000.0)

        row = {
            "scenario": scenario,
            "split": split,
            "policy": policy,
            "tasks": int(len(grp)),
            "pass_rate_micro": q_mean,
            "pass_rate_macro": q_macro,
            "cost_1k_micro": c_mean_1k,
            "cost_1k_macro": c_macro_1k,
        }
        if split == "cv":
            g_idx = grp.set_index("task_id")
            r = ref_cv.loc[g_idx.index]
            dq, dq_lo, dq_hi = cluster_paired_bootstrap(
                g_idx["pass_rate"].to_numpy(), r["pass_rate"].to_numpy(), g_idx["group"].to_numpy()
            )
            dc, dc_lo, dc_hi = cluster_paired_bootstrap(
                g_idx["mean_cost"].to_numpy() * 1000.0, r["mean_cost"].to_numpy() * 1000.0, g_idx["group"].to_numpy()
            )
            rp = ref_pred_cv.loc[g_idx.index]
            dqp, dqp_lo, dqp_hi = cluster_paired_bootstrap(
                g_idx["pass_rate"].to_numpy(), rp["pass_rate"].to_numpy(), g_idx["group"].to_numpy()
            )
            row.update({
                "dq_vs_8b": dq, "dq_vs_8b_ci_low": dq_lo, "dq_vs_8b_ci_high": dq_hi,
                "dc_vs_8b_1k": dc, "dc_vs_8b_ci_low": dc_lo, "dc_vs_8b_ci_high": dc_hi,
                "cost_vs_8b_ratio": c_mean_1k / float(r["mean_cost"].mean() * 1000.0),
                "dq_vs_pred_type": dqp, "dq_vs_pred_type_ci_low": dqp_lo, "dq_vs_pred_type_ci_high": dqp_hi,
            })
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    # Oracle gap decomposition (overall + per task_type, equal task weights)
    cv_pt = all_pt[all_pt["split"] == "cv"]
    piv = cv_pt.pivot_table(index=["task_id", "task_type"], columns="policy", values="pass_rate", aggfunc="first").reset_index()
    gap_rows = []
    for tt, grp in [*piv.groupby("task_type"), ("ALL (micro)", piv)]:
        strong = float(grp["fixed:qwen3-8b"].mean())
        tt_best = float(grp["task_type_best"].mean())
        pred_tt = float(grp["predicted_task_type_best"].mean())
        oracle = float(grp["oracle_all"].mean())
        rt = float(grp["router_tuned"].mean())
        rl = float(grp["router_lambda"].mean())
        gap_rows.append({
            "scenario": scenario,
            "task_type": tt,
            "n_tasks": int(len(grp)),
            "fixed_8b": strong,
            "task_type_best": tt_best,
            "predicted_task_type_best": pred_tt,
            "router_tuned": rt,
            "router_lambda": rl,
            "oracle": oracle,
            "between_type_gap": tt_best - strong,
            "within_type_gap": oracle - tt_best,
            "total_oracle_gap": oracle - strong,
            "pred_between_capture": pred_tt - strong,
        })
    # Also add macro average across 5 task_types
    per_tt = pd.DataFrame([r for r in gap_rows if r["task_type"] != "ALL (micro)"])
    macro_row = {"scenario": scenario, "task_type": "ALL (macro)", "n_tasks": int(per_tt["n_tasks"].sum())}
    for col in ["fixed_8b", "task_type_best", "predicted_task_type_best", "router_tuned", "router_lambda", "oracle", "between_type_gap", "within_type_gap", "total_oracle_gap", "pred_between_capture"]:
        macro_row[col] = float(per_tt[col].mean())
    gap_rows.append(macro_row)
    gap_df = pd.DataFrame(gap_rows)

    return all_pt, summary_df, gap_df


def run_upstream_avengers_pro(
    run_dir: Path,
    folded: pd.DataFrame,
    aggregate: pd.DataFrame,
    embeddings: np.ndarray,
    idx_map: dict[str, int],
    scenario: str,
) -> pd.DataFrame:
    """Official LLMRouterBench Avengers-Pro (BalanceClusterRouter) using L2 dense embeddings + KMeans."""
    q_piv = aggregate.pivot_table(index="task_id", columns="model_id", values="pass_rate", aggfunc="mean")
    c_piv = aggregate.pivot_table(index="task_id", columns="model_id", values="mean_cost", aggfunc="mean")
    model_ids = sorted(q_piv.columns.tolist())

    configs = [
        ("avengerspro_upstream_quality", 32, 1, 9.0, 1.0, 0.0),
        ("avengerspro_upstream_bal_0.7_k1", 32, 1, 9.0, 0.7, 0.3),
        ("avengerspro_upstream_bal_0.7_top4", 32, 4, 9.0, 0.7, 0.3),
        ("avengerspro_upstream_bal_0.5_top4", 32, 4, 9.0, 0.5, 0.5),
        ("avengerspro_upstream_bal_0.9_top4", 32, 4, 9.0, 0.9, 0.1),
    ]
    rows = []
    for fold in sorted(folded["fold"].unique()):
        tr_df = folded[folded["fold"] != fold]
        te_df = folded[folded["fold"] == fold]
        tr_ids = tr_df["task_id"].astype(str).tolist()
        te_ids = te_df["task_id"].astype(str).tolist()

        norm = Normalizer(norm="l2")
        x_tr = norm.fit_transform(embeddings[[idx_map[i] for i in tr_ids]])
        x_te = norm.transform(embeddings[[idx_map[i] for i in te_ids]])

        for name, n_clusters, top_k, beta, w_perf, w_cost in configs:
            km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            tr_labels = km.fit_predict(x_tr)
            centers = km.cluster_centers_

            # Compute cluster rankings following BalanceClusterRouter._compute_cluster_rankings
            cluster_rankings: dict[int, list[str]] = {}
            for cid in range(n_clusters):
                members = [tr_ids[i] for i, lbl in enumerate(tr_labels) if lbl == cid]
                if not members:
                    continue
                accs = {m: float(q_piv.loc[members, m].mean()) for m in model_ids}
                costs = {m: float(c_piv.loc[members, m].mean()) for m in model_ids}
                max_acc, min_acc = max(accs.values()), min(accs.values())
                max_cost = max(costs.values())
                acc_range = max_acc - min_acc
                scores = {}
                for m in model_ids:
                    n_acc = (accs[m] - min_acc) / acc_range if acc_range > 0 else 1.0
                    n_cost = 1.0 - (costs[m] / max_cost) if max_cost > 0 else 1.0
                    scores[m] = w_perf * n_acc + w_cost * n_cost
                cluster_rankings[cid] = sorted(model_ids, key=lambda m: (-scores[m], costs[m], m))

            # Route test queries following SimpleClusterRouter.route_queries_batch
            distances = 1.0 - (x_te @ centers.T)
            for idx_te, tid in enumerate(te_ids):
                d = distances[idx_te]
                closest = np.argsort(d)[:top_k]
                logits = -beta * d[closest]
                probs = np.exp(logits - logits.max())
                probs /= probs.sum()
                expert_scores = {m: 0.0 for m in model_ids}
                for cid, prob in zip(closest, probs):
                    ranking = cluster_rankings.get(int(cid), model_ids)
                    for m in model_ids:
                        rank = ranking.index(m)
                        expert_scores[m] += float(prob) * (1.0 / (rank + 1))
                chosen = max(model_ids, key=lambda m: (expert_scores[m], -float(c_piv.loc[tid, m])))
                rows.append({
                    "scenario": scenario,
                    "policy": name,
                    "fold": int(fold),
                    "task_id": tid,
                    "task_type": str(te_df.iloc[idx_te]["task_type"]),
                    "group": str(te_df.iloc[idx_te]["group"]),
                    "model_id": chosen,
                    "pass_rate": float(q_piv.loc[tid, chosen]),
                    "mean_cost": float(c_piv.loc[tid, chosen]),
                })
    return pd.DataFrame(rows)


class RouterDCNet(nn.Module):
    """Dual-Contrastive router over dense prompt embeddings (following RouterDC train_router_mdeberta_7b.py)."""

    def __init__(self, in_dim: int, hid_dim: int, num_models: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.GELU(),
            nn.LayerNorm(hid_dim),
            nn.Linear(hid_dim, hid_dim),
        )
        self.model_emb = nn.Embedding(num_models, hid_dim)
        nn.init.normal_(self.model_emb.weight, mean=0.0, std=0.78)

    def forward(self, x: torch.Tensor, temp: float = 0.2) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.proj(x)
        h_n = F.normalize(h, p=2, dim=-1)
        m_n = F.normalize(self.model_emb.weight, p=2, dim=-1)
        logits = (h_n @ m_n.T) / temp
        return logits, h_n


def run_routerdc(
    folded: pd.DataFrame,
    aggregate: pd.DataFrame,
    embeddings: np.ndarray,
    idx_map: dict[str, int],
    scenario: str,
) -> pd.DataFrame:
    """Train & evaluate RouterDC (sample-LLM contrastive + cluster-contrastive) per CV fold."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q_piv = aggregate.pivot_table(index="task_id", columns="model_id", values="pass_rate", aggfunc="mean")
    c_piv = aggregate.pivot_table(index="task_id", columns="model_id", values="mean_cost", aggfunc="mean")
    model_ids = sorted(q_piv.columns.tolist())
    num_models = len(model_ids)

    rows = []
    for fold in sorted(folded["fold"].unique()):
        torch.manual_seed(42 + int(fold))
        tr_df = folded[folded["fold"] != fold]
        te_df = folded[folded["fold"] == fold]
        tr_ids = tr_df["task_id"].astype(str).tolist()
        te_ids = te_df["task_id"].astype(str).tolist()

        x_tr_np = embeddings[[idx_map[i] for i in tr_ids]]
        x_te_np = embeddings[[idx_map[i] for i in te_ids]]
        y_tr_np = q_piv.loc[tr_ids, model_ids].to_numpy(dtype=np.float32)

        # KMeans clusters on training embeddings for sample-sample contrastive loss (as in RouterDC)
        km = KMeans(n_clusters=25, random_state=42, n_init=10)
        c_tr_np = km.fit_predict(x_tr_np)

        x_tr = torch.tensor(x_tr_np, dtype=torch.float32)
        y_tr = torch.tensor(y_tr_np, dtype=torch.float32)
        c_tr = torch.tensor(c_tr_np, dtype=torch.long)
        loader = DataLoader(TensorDataset(x_tr, y_tr, c_tr), batch_size=128, shuffle=True)

        net = RouterDCNet(x_tr.shape[1], 128, num_models).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)

        net.train()
        for _ in range(35):
            for bx, by, bc in loader:
                bx, by, bc = bx.to(device), by.to(device), bc.to(device)
                logits, h_n = net(bx, temp=0.2)
                # Sample-LLM contrastive loss (RouterDC top_k=1 positive vs failing negatives)
                top_val, top_idx = by.max(dim=-1, keepdim=True)
                mask = (top_val > 0).float().squeeze(-1)
                pos_logit = torch.gather(logits, 1, top_idx)
                # Negatives: models with score < top_val - 1e-6 (or <= 0.5)
                neg_mask = (by < top_val - 1e-6)
                # If all tied, skip sample-LLM term for that item
                has_neg = neg_mask.any(dim=-1)
                valid = (mask > 0) & has_neg
                if valid.any():
                    neg_logits = logits.masked_fill(~neg_mask, float("-inf"))
                    comb = torch.cat([pos_logit, neg_logits], dim=-1)[valid]
                    l_sl = -F.log_softmax(comb, dim=-1)[:, 0].mean()
                else:
                    l_sl = torch.tensor(0.0, device=device)

                # Sample-sample cluster contrastive loss
                sim = (h_n @ h_n.T) / 0.2
                same = (bc[:, None] == bc[None, :]).float()
                same.fill_diagonal_(0.0)
                diff = (bc[:, None] != bc[None, :]).float()
                if same.sum() > 0 and diff.sum() > 0:
                    exp_sim = torch.exp(sim - sim.max(dim=-1, keepdim=True)[0].detach())
                    pos_s = (exp_sim * same).sum(dim=-1)
                    neg_s = (exp_sim * diff).sum(dim=-1)
                    has_both = (same.sum(dim=-1) > 0) & (diff.sum(dim=-1) > 0)
                    l_ss = -torch.log((pos_s[has_both] + 1e-8) / (pos_s[has_both] + neg_s[has_both] + 1e-8)).mean()
                else:
                    l_ss = torch.tensor(0.0, device=device)

                loss = l_sl + 0.1 * l_ss
                opt.zero_grad()
                loss.backward()
                opt.step()

        net.eval()
        with torch.no_grad():
            logits_te, _ = net(torch.tensor(x_te_np, dtype=torch.float32, device=device), temp=0.2)
            probs_te = F.softmax(logits_te, dim=-1).cpu().numpy()

        # Also compute train mean cost per model for cost-aware RouterDC
        tr_mean_cost = np.array([float(c_piv.loc[tr_ids, m].mean()) for m in model_ids])
        ref_cost = float(tr_mean_cost.max())

        for mode, cost_w in [("routerdc_quality", 0.0), ("routerdc_cost_0.2", 0.2), ("routerdc_cost_0.5", 0.5)]:
            lam = cost_w / ref_cost if ref_cost > 0 else 0.0
            for idx_te, tid in enumerate(te_ids):
                scores = probs_te[idx_te] - lam * tr_mean_cost
                chosen = model_ids[int(np.argmax(scores))]
                rows.append({
                    "scenario": scenario,
                    "policy": mode,
                    "fold": int(fold),
                    "task_id": tid,
                    "task_type": str(te_df.iloc[idx_te]["task_type"]),
                    "group": str(te_df.iloc[idx_te]["group"]),
                    "model_id": chosen,
                    "pass_rate": float(q_piv.loc[tid, chosen]),
                    "mean_cost": float(c_piv.loc[tid, chosen]),
                })
    return pd.DataFrame(rows)


class RouteLLMMF(nn.Module):
    """Official RouteLLM Matrix Factorization model (from routellm/routers/matrix_factorization/model.py)."""

    def __init__(self, text_dim: int, dim: int = 128, num_models: int = 2) -> None:
        super().__init__()
        self.P = nn.Embedding(num_models, dim)
        self.text_proj = nn.Linear(text_dim, dim, bias=False)
        self.classifier = nn.Linear(dim, 1, bias=False)

    def forward_pair(self, m_win: torch.Tensor, m_loss: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        pw = F.normalize(self.P(m_win), p=2, dim=-1)
        pl = F.normalize(self.P(m_loss), p=2, dim=-1)
        pe = self.text_proj(emb)
        return self.classifier((pw - pl) * pe).squeeze(-1)

    @torch.no_grad()
    def pred_strong_win_rate(self, emb: torch.Tensor, strong_idx: int = 1, weak_idx: int = 0) -> np.ndarray:
        ps = F.normalize(self.P.weight[strong_idx], p=2, dim=-1)
        pw = F.normalize(self.P.weight[weak_idx], p=2, dim=-1)
        pe = self.text_proj(emb)
        s_logit = self.classifier(ps * pe).squeeze(-1)
        w_logit = self.classifier(pw * pe).squeeze(-1)
        return torch.sigmoid(s_logit - w_logit).cpu().numpy()


def run_routellm_2model(
    run_dir: Path,
    folded: pd.DataFrame,
    aggregate: pd.DataFrame,
    embeddings: np.ndarray,
    idx_map: dict[str, int],
    scenario: str,
    pairs: tuple[tuple[str, str], ...] = (("qwen3-1.7b", "qwen3-8b"), ("qwen3-4b", "qwen3-8b")),
) -> pd.DataFrame:
    """Compare RouteLLM MF on 2-model paths vs our KNNRouter restricted to the exact same pair."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = load_experiment(run_dir / "experiment.yaml")
    models = load_models(run_dir / "models.yaml")
    q_piv = aggregate.pivot_table(index="task_id", columns="model_id", values="pass_rate", aggfunc="mean")
    c_piv = aggregate.pivot_table(index="task_id", columns="model_id", values="mean_cost", aggfunc="mean")

    all_rows = []
    for weak_m, strong_m in pairs:
        pair_name = f"{weak_m}_vs_{strong_m}"
        pair_models = [m for m in models if m.model_id in {weak_m, strong_m}]

        mf_probs_by_task: dict[str, float] = {}
        knn_rows: list[dict] = []

        for fold in sorted(folded["fold"].unique()):
            torch.manual_seed(42 + int(fold))
            tr_df = folded[folded["fold"] != fold]
            te_df = folded[folded["fold"] == fold]
            tr_ids = tr_df["task_id"].astype(str).tolist()
            te_ids = te_df["task_id"].astype(str).tolist()

            # Build pairwise training samples (non-tied, as in RouteLLM PairwiseDataset)
            x_list, w_list, l_list = [], [], []
            for tid in tr_ids:
                qs = float(q_piv.loc[tid, strong_m])
                qw = float(q_piv.loc[tid, weak_m])
                if qs > qw + 1e-6:
                    x_list.append(embeddings[idx_map[tid]])
                    w_list.append(1)
                    l_list.append(0)
                elif qw > qs + 1e-6:
                    x_list.append(embeddings[idx_map[tid]])
                    w_list.append(0)
                    l_list.append(1)

            mf = RouteLLMMF(embeddings.shape[1], dim=128, num_models=2).to(device)
            opt = torch.optim.Adam(mf.parameters(), lr=3e-4, weight_decay=1e-5)
            ds = TensorDataset(
                torch.tensor(np.array(x_list), dtype=torch.float32),
                torch.tensor(w_list, dtype=torch.long),
                torch.tensor(l_list, dtype=torch.long),
            )
            loader = DataLoader(ds, batch_size=64, shuffle=True)
            mf.train()
            for _ in range(60):
                for bx, bw, bl in loader:
                    bx, bw, bl = bx.to(device), bw.to(device), bl.to(device)
                    logits = mf.forward_pair(bw, bl, bx)
                    loss = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            mf.eval()
            win_rates = mf.pred_strong_win_rate(
                torch.tensor(embeddings[[idx_map[i] for i in te_ids]], dtype=torch.float32, device=device)
            )
            for tid, wr in zip(te_ids, win_rates):
                mf_probs_by_task[tid] = float(wr)

            # Our KNNRouter restricted to the exact same pair (fast vectorized TF-IDF matching KNNRouter math)
            tr_agg = aggregate[aggregate["task_id"].isin(tr_ids) & aggregate["model_id"].isin([weak_m, strong_m])]
            ref_cost = float(tr_agg[tr_agg["model_id"] == strong_m]["mean_cost"].mean())
            tr_prompts = [render_prompt(Task.from_dict(r._asdict())) for r in tr_df.itertuples(index=False)]
            te_prompts = [render_prompt(Task.from_dict(r._asdict())) for r in te_df.itertuples(index=False)]
            vec_p = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True, strip_accents="unicode")
            x_tr_p = vec_p.fit_transform(tr_prompts)
            x_te_p = vec_p.transform(te_prompts)
            sims_p = (x_te_p @ x_tr_p.T).toarray()
            clf_p = LogisticRegression(max_iter=1000).fit(x_tr_p, tr_df["task_type"])
            type_w = clf_p.predict_proba(x_te_p)
            classes_p = list(clf_p.classes_)
            q_tr_p = q_piv.loc[tr_ids, [weak_m, strong_m]].to_numpy(dtype=float)
            c_tr_p = c_piv.loc[tr_ids, [weak_m, strong_m]].to_numpy(dtype=float)
            prior_qp = np.array([[float(tr_agg[(tr_agg["task_type"] == tt) & (tr_agg["model_id"] == m)]["pass_rate"].mean()) for m in (weak_m, strong_m)] for tt in classes_p])
            prior_cp = np.array([[float(tr_agg[(tr_agg["task_type"] == tt) & (tr_agg["model_id"] == m)]["mean_cost"].mean()) for m in (weak_m, strong_m)] for tt in classes_p])
            qp_te = type_w @ prior_qp
            cp_te = type_w @ prior_cp
            p_hat_mat = np.empty((len(te_ids), 2), dtype=float)
            c_hat_mat = np.empty((len(te_ids), 2), dtype=float)
            for idx_te in range(len(te_ids)):
                s_row = sims_p[idx_te]
                order = np.argsort(-s_row)
                nbrs = [int(j) for j in order if s_row[j] > 0][: config.k]
                if not nbrs:
                    p_hat_mat[idx_te] = qp_te[idx_te]
                    c_hat_mat[idx_te] = cp_te[idx_te]
                else:
                    w = s_row[nbrs]
                    mass = float(w.sum())
                    alpha = mass / (mass + config.kappa)
                    p_hat_mat[idx_te] = alpha * ((w[:, None] * q_tr_p[nbrs]).sum(axis=0) / mass) + (1.0 - alpha) * qp_te[idx_te]
                    c_hat_mat[idx_te] = alpha * ((w[:, None] * c_tr_p[nbrs]).sum(axis=0) / mass) + (1.0 - alpha) * cp_te[idx_te]

            for policy_tag, tau_v, gain_v in [
                ("ours_tau_0.75", 0.75, None),
                ("ours_lambda_0.1", config.tau, 0.1),
                ("ours_lambda_0.2", config.tau, 0.2),
                ("ours_lambda_0.5", config.tau, 0.5),
            ]:
                lam_v = (gain_v / ref_cost) if (gain_v is not None and ref_cost > 0) else None
                for idx_te, tid in enumerate(te_ids):
                    pw, ps = p_hat_mat[idx_te]
                    cw, cs = c_hat_mat[idx_te]
                    if lam_v is not None:
                        chosen = strong_m if (ps - lam_v * cs) > (pw - lam_v * cw) else weak_m
                    else:
                        if pw >= tau_v and ps >= tau_v:
                            chosen = weak_m if cw <= cs else strong_m
                        elif pw >= tau_v:
                            chosen = weak_m
                        elif ps >= tau_v:
                            chosen = strong_m
                        else:
                            chosen = strong_m if ps >= pw else weak_m
                    knn_rows.append({
                        "scenario": scenario,
                        "pair": pair_name,
                        "method": policy_tag,
                        "threshold": np.nan,
                        "task_id": tid,
                        "model_id": chosen,
                        "pass_rate": float(q_piv.loc[tid, chosen]),
                        "mean_cost": float(c_piv.loc[tid, chosen]),
                        "strong_called": float(chosen == strong_m),
                    })

        # Evaluate RouteLLM MF across thresholds (including matched strong-call-rate / cost)
        q_weak = float(q_piv[weak_m].mean())
        q_strong = float(q_piv[strong_m].mean())
        c_weak = float(c_piv[weak_m].mean())
        c_strong = float(c_piv[strong_m].mean())
        all_tids = folded["task_id"].astype(str).tolist()

        # Also add fixed endpoints and threshold sweep for RouteLLM MF
        thresholds = sorted(set([0.0, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1.01] +
                                list(np.quantile(list(mf_probs_by_task.values()), [0.1, 0.25, 0.5, 0.75, 0.9]))))
        mf_curve = []
        for thr in thresholds:
            qs, cs, sc = [], [], []
            for tid in all_tids:
                chosen = strong_m if mf_probs_by_task[tid] >= thr else weak_m
                qs.append(float(q_piv.loc[tid, chosen]))
                cs.append(float(c_piv.loc[tid, chosen]))
                sc.append(float(chosen == strong_m))
            qm, cm, scr = float(np.mean(qs)), float(np.mean(cs)), float(np.mean(sc))
            pgr = (qm - q_weak) / (q_strong - q_weak) if q_strong > q_weak else 0.0
            mf_curve.append({"strong_call_rate": scr, "pgr": pgr, "quality": qm, "cost_1k": cm * 1000.0, "threshold": float(thr)})
            all_rows.append({
                "scenario": scenario,
                "pair": pair_name,
                "method": "routellm_mf",
                "threshold": float(thr),
                "pass_rate": qm,
                "cost_1k": cm * 1000.0,
                "strong_call_rate": scr,
                "pgr": pgr,
            })
        mf_apgr, mf_cpt90 = apgr_curve(pd.DataFrame(mf_curve), target_pgr=0.9)
        all_rows.append({
            "scenario": scenario,
            "pair": pair_name,
            "method": "routellm_mf_summary",
            "threshold": np.nan,
            "pass_rate": np.nan,
            "cost_1k": np.nan,
            "strong_call_rate": mf_cpt90,
            "pgr": mf_apgr,
        })

        knn_df = pd.DataFrame(knn_rows)
        for mname, grp in knn_df.groupby("method"):
            qm = float(grp["pass_rate"].mean())
            cm = float(grp["mean_cost"].mean())
            scr = float(grp["strong_called"].mean())
            pgr = (qm - q_weak) / (q_strong - q_weak) if q_strong > q_weak else 0.0
            all_rows.append({
                "scenario": scenario,
                "pair": pair_name,
                "method": mname,
                "threshold": np.nan,
                "pass_rate": qm,
                "cost_1k": cm * 1000.0,
                "strong_call_rate": scr,
                "pgr": pgr,
            })
        for fixed_m, qm, cm, scr in [(weak_m, q_weak, c_weak, 0.0), (strong_m, q_strong, c_strong, 1.0)]:
            all_rows.append({
                "scenario": scenario,
                "pair": pair_name,
                "method": f"fixed:{fixed_m}",
                "threshold": np.nan,
                "pass_rate": qm,
                "cost_1k": cm * 1000.0,
                "strong_call_rate": scr,
                "pgr": 0.0 if scr == 0.0 else 1.0,
            })
    return pd.DataFrame(all_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-dir", type=Path, default=Path("runs/kurnia_modal/main"))
    parser.add_argument("--api-dir", type=Path, default=Path("runs/kurnia_modal/main_api_featherless_2026-11-11"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/week8/stage1"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Computing model x task_type table...")
    mbt = model_by_type_table(args.gpu_dir, args.api_dir)
    mbt.to_csv(args.out_dir / "stage1_model_by_type.csv", index=False)

    print("2. Computing dense embeddings for 2,433 prompts (all-MiniLM-L6-v2)...")
    tasks_list = load_tasks(args.gpu_dir / "tasks.jsonl")
    prompts = [render_prompt(t) for t in tasks_list]
    idx_map = {t.task_id: i for i, t in enumerate(tasks_list)}
    embedder = build_embedder("st:sentence-transformers/all-MiniLM-L6-v2")
    dense_emb = embedder.fit_transform(prompts)

    # Ensure local adapter CSV exists for comparison
    if not (args.gpu_dir / "llmrouterbench_baseline_summary.csv").exists():
        run_local_avengers_adapter(args.gpu_dir)

    all_summaries, all_gaps, all_comp, all_2m = [], [], [], []
    for scenario, rdir in [("gpu", args.gpu_dir), ("api", args.api_dir)]:
        print(f"3. Evaluating policies, LODO, macro-avg, gap decomposition for [{scenario}]...")
        pt_df, sum_df, gap_df = compute_all_policies_and_ablation(rdir, scenario, dense_emb, idx_map)
        pt_df.to_csv(args.out_dir / f"stage1_per_task_{scenario}.csv", index=False)
        all_summaries.append(sum_df)
        all_gaps.append(gap_df)

        # Competing routers on identical folds
        config = load_experiment(rdir / "experiment.yaml")
        tasks_df = pd.DataFrame([t.to_dict() for t in tasks_list])
        tasks_df["group"] = task_groups(tasks_df)
        folded = assign_folds(tasks_df, n_splits=config.folds, seed=config.seed)
        aggregate = aggregate_runs(load_runs(rdir / "runs.jsonl"), tasks_list)

        print(f"4. Running upstream Avengers-Pro & RouterDC & RouteLLM for [{scenario}]...")
        avg_pt = run_upstream_avengers_pro(rdir, folded, aggregate, dense_emb, idx_map, scenario)
        rdc_pt = run_routerdc(folded, aggregate, dense_emb, idx_map, scenario)
        comp_pt = pd.concat([avg_pt, rdc_pt], ignore_index=True)

        # Reference: fixed 8b & predicted_task_type_best on identical CV tasks
        ref8 = pt_df[(pt_df["split"] == "cv") & (pt_df["policy"] == "fixed:qwen3-8b")].set_index("task_id")
        refp = pt_df[(pt_df["split"] == "cv") & (pt_df["policy"] == "predicted_task_type_best")].set_index("task_id")
        for pol, grp in comp_pt.groupby("policy"):
            g_idx = grp.set_index("task_id")
            r = ref8.loc[g_idx.index]
            rp = refp.loc[g_idx.index]
            dq, dq_lo, dq_hi = cluster_paired_bootstrap(
                g_idx["pass_rate"].to_numpy(), r["pass_rate"].to_numpy(), g_idx["group"].to_numpy()
            )
            dc, dc_lo, dc_hi = cluster_paired_bootstrap(
                g_idx["mean_cost"].to_numpy() * 1000.0, r["mean_cost"].to_numpy() * 1000.0, g_idx["group"].to_numpy()
            )
            dqp, dqp_lo, dqp_hi = cluster_paired_bootstrap(
                g_idx["pass_rate"].to_numpy(), rp["pass_rate"].to_numpy(), g_idx["group"].to_numpy()
            )
            by_tt = grp.groupby("task_type")[["pass_rate", "mean_cost"]].mean()
            all_comp.append({
                "scenario": scenario,
                "policy": pol,
                "tasks": int(len(grp)),
                "pass_rate_micro": float(grp["pass_rate"].mean()),
                "pass_rate_macro": float(by_tt["pass_rate"].mean()),
                "cost_1k_micro": float(grp["mean_cost"].mean() * 1000.0),
                "cost_1k_macro": float(by_tt["mean_cost"].mean() * 1000.0),
                "dq_vs_8b": dq, "dq_vs_8b_ci_low": dq_lo, "dq_vs_8b_ci_high": dq_hi,
                "dc_vs_8b_1k": dc, "dc_vs_8b_ci_low": dc_lo, "dc_vs_8b_ci_high": dc_hi,
                "cost_vs_8b_ratio": float(grp["mean_cost"].mean() / r["mean_cost"].mean()),
                "dq_vs_pred_type": dqp, "dq_vs_pred_type_ci_low": dqp_lo, "dq_vs_pred_type_ci_high": dqp_hi,
            })

        # Add local adapter for comparison (API cost native; recompute GPU cost if GPU)
        local_pt = pd.read_csv(args.gpu_dir / "llmrouterbench_baseline_per_task.csv")
        agg_lookup = aggregate.set_index(["task_id", "model_id"])
        for pol, grp in local_pt.groupby("policy"):
            g = grp.copy()
            g["pass_rate_scen"] = [float(agg_lookup.loc[(t, m), "pass_rate"]) for t, m in zip(g["task_id"], g["model_id"])]
            g["mean_cost_scen"] = [float(agg_lookup.loc[(t, m), "mean_cost"]) for t, m in zip(g["task_id"], g["model_id"])]
            g_idx = g.set_index("task_id")
            r = ref8.loc[g_idx.index]
            dq, dq_lo, dq_hi = cluster_paired_bootstrap(
                g_idx["pass_rate_scen"].to_numpy(), r["pass_rate"].to_numpy(), r["group"].to_numpy()
            )
            dc, dc_lo, dc_hi = cluster_paired_bootstrap(
                g_idx["mean_cost_scen"].to_numpy() * 1000.0, r["mean_cost"].to_numpy() * 1000.0, r["group"].to_numpy()
            )
            all_comp.append({
                "scenario": scenario,
                "policy": f"local_adapter:{pol}",
                "tasks": int(len(g)),
                "pass_rate_micro": float(g["pass_rate_scen"].mean()),
                "pass_rate_macro": np.nan,
                "cost_1k_micro": float(g["mean_cost_scen"].mean() * 1000.0),
                "cost_1k_macro": np.nan,
                "dq_vs_8b": dq, "dq_vs_8b_ci_low": dq_lo, "dq_vs_8b_ci_high": dq_hi,
                "dc_vs_8b_1k": dc, "dc_vs_8b_ci_low": dc_lo, "dc_vs_8b_ci_high": dc_hi,
                "cost_vs_8b_ratio": float(g["mean_cost_scen"].mean() / r["mean_cost"].mean()),
                "dq_vs_pred_type": np.nan, "dq_vs_pred_type_ci_low": np.nan, "dq_vs_pred_type_ci_high": np.nan,
            })

        rt_2m = run_routellm_2model(rdir, folded, aggregate, dense_emb, idx_map, scenario)
        all_2m.append(rt_2m)

    pd.concat(all_summaries, ignore_index=True).to_csv(args.out_dir / "stage1_policies_summary.csv", index=False)
    pd.concat(all_gaps, ignore_index=True).to_csv(args.out_dir / "stage1_oracle_gap.csv", index=False)
    pd.DataFrame(all_comp).to_csv(args.out_dir / "stage1_competitors.csv", index=False)
    pd.concat(all_2m, ignore_index=True).to_csv(args.out_dir / "stage1_routellm_2model.csv", index=False)
    print("Stage 1 complete ->", args.out_dir)


if __name__ == "__main__":
    main()
