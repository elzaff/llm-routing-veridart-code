"""Week 9 Track A1: SOTA Pre-Inference Routers (AST features, IRT, FLARE, EquiRouter, CP-Router) + RCI."""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")

import argparse
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from .config import load_experiment, load_models
from .datasets import load_tasks
from .evaluate import aggregate_runs, assign_folds, build_policies, leave_one_dataset_out, task_groups
from .prompts import render_prompt
from .router import compute_rci
from .run import load_runs
from .schema import Task
from .week8_stage1 import cluster_paired_bootstrap
from .week8_stage3 import extract_coding_features


_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _extract_python_snippet(text: str) -> str:
    blocks = _CODE_BLOCK_RE.findall(text)
    if blocks:
        return "\n".join(blocks)
    # Fallback: keep lines that look like Python statements/signatures
    lines = []
    for line in text.splitlines():
        s = line.lstrip()
        if s.startswith(("def ", "class ", "import ", "from ", "for ", "while ", "if ", "return ", "try:", "@")) or (
            len(line) - len(s) >= 4 and s
        ):
            lines.append(line)
    return "\n".join(lines)


def _ast_depth(node: ast.AST) -> int:
    children = list(ast.iter_child_nodes(node))
    if not children:
        return 1
    return 1 + max(_ast_depth(c) for c in children)


def extract_ast_code_features(tasks: list[Task]) -> np.ndarray:
    """Pre-inference AST & structural code complexity features combined with Week 8 coding features."""
    base = extract_coding_features(tasks)
    ast_rows = []
    for t in tasks:
        raw = "\n".join(part for part in (t.description or t.prompt or "", t.signature or "", t.examples or "") if part)
        snippet = _extract_python_snippet(raw)
        total_lines = max(len(raw.splitlines()), 1)
        code_lines = len([ln for ln in snippet.splitlines() if ln.strip()])

        parsed = 0.0
        n_nodes = 0.0
        depth = 0.0
        n_loops = 0.0
        n_branches = 0.0
        n_calls = 0.0
        n_comps = 0.0
        n_try = 0.0
        n_funcs = 0.0

        if snippet.strip():
            tree = None
            try:
                tree = ast.parse(snippet)
            except SyntaxError:
                # Try trimming trailing incomplete line (common in DS-1000 / prompts)
                lines = snippet.splitlines()
                for cut in range(len(lines) - 1, 0, -1):
                    try:
                        tree = ast.parse("\n".join(lines[:cut]))
                        break
                    except SyntaxError:
                        continue
            if tree is not None:
                parsed = 1.0
                nodes = list(ast.walk(tree))
                n_nodes = float(np.log1p(len(nodes)))
                depth = float(_ast_depth(tree))
                for nd in nodes:
                    if isinstance(nd, (ast.For, ast.AsyncFor, ast.While)):
                        n_loops += 1.0
                    elif isinstance(nd, ast.If):
                        n_branches += 1.0
                    elif isinstance(nd, ast.Call):
                        n_calls += 1.0
                    elif isinstance(nd, (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
                        n_comps += 1.0
                    elif isinstance(nd, ast.Try):
                        n_try += 1.0
                    elif isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        n_funcs += 1.0

        cyc_proxy = 1.0 + n_branches + n_loops + n_try
        code_ratio = float(code_lines / total_lines)
        ast_rows.append(
            [
                parsed,
                n_nodes,
                depth,
                n_loops,
                n_branches,
                float(np.log1p(n_calls)),
                n_comps,
                n_try,
                n_funcs,
                float(np.log1p(cyc_proxy)),
                code_ratio,
            ]
        )
    return np.hstack([base, np.asarray(ast_rows, dtype=np.float32)])


def _safe_dense_features(
    tr_prompts: list[str],
    te_prompts: list[str],
    use_minilm: bool = False,
    svd_dim: int = 48,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (x_tr_tfidf_sp, x_te_tfidf_sp, x_tr_dense, x_te_dense) strictly fit on train."""
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True, strip_accents="unicode")
    x_tr_sp = vec.fit_transform(tr_prompts)
    x_te_sp = vec.transform(te_prompts)

    if use_minilm:
        try:
            from .router import SentenceTransformerEmbedder

            emb = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
            return x_tr_sp, x_te_sp, emb.fit_transform(tr_prompts), emb.transform(te_prompts)
        except Exception:
            pass

    k_svd = min(svd_dim, max(1, min(x_tr_sp.shape[0] - 1, x_tr_sp.shape[1] - 1)))
    svd = TruncatedSVD(n_components=k_svd, random_state=seed)
    return x_tr_sp, x_te_sp, svd.fit_transform(x_tr_sp), svd.transform(x_te_sp)


def _train_equirouter_weights(
    x_tr: np.ndarray,
    u_tr: np.ndarray,
    seed: int = 42,
    temp: float = 0.05,
    epochs: int = 120,
    lr: float = 0.03,
    weight_decay: float = 1e-2,
) -> tuple[nn.Module, StandardScaler]:
    """Train a compact linear-MLP utility ranker minimizing listwise KL regret (EquiRouter-style)."""
    torch.manual_seed(seed)
    scaler = StandardScaler()
    xs = scaler.fit_transform(x_tr).astype(np.float32)
    n_models = u_tr.shape[1]
    u_centered = u_tr - u_tr.max(axis=1, keepdims=True)
    target_probs = np.exp(u_centered / max(temp, 1e-4))
    target_probs /= np.maximum(target_probs.sum(axis=1, keepdims=True), 1e-12)

    x_t = torch.from_numpy(xs)
    p_t = torch.from_numpy(target_probs.astype(np.float32))
    u_t = torch.from_numpy(u_tr.astype(np.float32))

    hidden = min(32, max(8, x_tr.shape[1] // 2))
    model = nn.Sequential(
        nn.Linear(x_tr.shape[1], hidden),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(hidden, n_models),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(x_t)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        kl_loss = -(p_t * log_probs).sum(dim=-1).mean()
        # Regret surrogate directly penalizes choosing dominated/suboptimal models (anti-RCI collapse)
        regret_loss = (u_t.max(dim=-1).values - (probs * u_t).sum(dim=-1)).mean()
        loss = kl_loss + 2.0 * regret_loss
        loss.backward()
        opt.step()
    model.eval()
    return model, scaler


def fit_predict_pre_router(
    method: str,
    train_tasks: list[Task],
    test_tasks: list[Task],
    train_agg: pd.DataFrame,
    q_piv: pd.DataFrame,
    c_piv: pd.DataFrame,
    tok_piv: pd.DataFrame,
    trunc_piv: pd.DataFrame,
    model_ids: list[str],
    feat_map: dict[str, np.ndarray],
    gain: float = 0.0,
    seed: int = 42,
    use_minilm: bool = False,
    cp_alpha: float = 0.15,
    split_cache: dict | None = None,
) -> dict[str, str]:
    """Fit pre-inference SOTA router strictly on train_tasks and predict model_id for test_tasks."""
    tr_ids = [t.task_id for t in train_tasks]
    te_ids = [t.task_id for t in test_tasks]

    cache_key = (tuple(tr_ids), tuple(te_ids), bool(use_minilm), int(seed))
    if split_cache is not None and cache_key in split_cache:
        emb_tr, emb_te, p_type_tr, p_type_te, classes = split_cache[cache_key]
    else:
        tr_prompts = [render_prompt(t) for t in train_tasks]
        te_prompts = [render_prompt(t) for t in test_tasks]
        x_tr_sp, x_te_sp, emb_tr, emb_te = _safe_dense_features(
            tr_prompts, te_prompts, use_minilm=use_minilm, seed=seed
        )
        tr_types = [t.task_type for t in train_tasks]
        type_clf = LogisticRegression(max_iter=1000)
        type_clf.fit(x_tr_sp, tr_types)
        p_type_tr = type_clf.predict_proba(x_tr_sp)
        p_type_te = type_clf.predict_proba(x_te_sp)
        classes = list(type_clf.classes_)
        if split_cache is not None:
            split_cache[cache_key] = (emb_tr, emb_te, p_type_tr, p_type_te, classes)

    tr_types = [t.task_type for t in train_tasks]

    policies = build_policies(train_agg)
    prior_q = np.zeros((len(classes), len(model_ids)), dtype=float)
    prior_c = np.zeros((len(classes), len(model_ids)), dtype=float)
    for ci, tt in enumerate(classes):
        sub = train_agg[train_agg["task_type"] == tt].groupby("model_id")[["pass_rate", "mean_cost"]].mean()
        for mi, m in enumerate(model_ids):
            prior_q[ci, mi] = (
                float(sub.loc[m, "pass_rate"])
                if m in sub.index
                else float(train_agg[train_agg["model_id"] == m]["pass_rate"].mean())
            )
            prior_c[ci, mi] = (
                float(sub.loc[m, "mean_cost"])
                if m in sub.index
                else float(train_agg[train_agg["model_id"] == m]["mean_cost"].mean())
            )

    q_prior_tr = p_type_tr @ prior_q
    c_prior_tr = p_type_tr @ prior_c
    q_prior_te = p_type_te @ prior_q
    c_prior_te = p_type_te @ prior_c

    y_q_tr = q_piv.loc[tr_ids, model_ids].to_numpy(dtype=float)
    y_c_tr = c_piv.loc[tr_ids, model_ids].to_numpy(dtype=float)
    y_tok_tr = tok_piv.loc[tr_ids, model_ids].to_numpy(dtype=float)
    y_trunc_tr = trunc_piv.loc[tr_ids, model_ids].to_numpy(dtype=float)

    cf_tr = np.vstack([feat_map[tid] for tid in tr_ids])
    cf_te = np.vstack([feat_map[tid] for tid in te_ids])

    x_tr = np.hstack([p_type_tr, cf_tr, emb_tr])
    x_te = np.hstack([p_type_te, cf_te, emb_te])
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_te_s = scaler.transform(x_te)

    ref_cost = float(c_piv.loc[tr_ids, policies.strongest].mean())
    lam = gain / ref_cost if ref_cost > 0 else 0.0

    if method == "irt_router":
        # Item Response Theory: infer latent item easiness theta_i, then model-specific logistic response
        mean_item_q = np.clip(np.nanmean(y_q_tr, axis=1), 0.05, 0.95)
        item_logit = np.log(mean_item_q / (1.0 - mean_item_q))
        theta_reg = RidgeCV(alphas=(5.0, 25.0, 100.0, 500.0)).fit(x_tr_s, item_logit)
        theta_tr = theta_reg.predict(x_tr_s)[:, None]
        theta_te = theta_reg.predict(x_te_s)[:, None]

        x_irt_tr = np.hstack([theta_tr, p_type_tr, cf_tr[:, :12]])
        x_irt_te = np.hstack([theta_te, p_type_te, cf_te[:, :12]])
        irt_sc = StandardScaler()
        x_irt_tr_s = irt_sc.fit_transform(x_irt_tr)
        x_irt_te_s = irt_sc.transform(x_irt_te)

        pred_q = np.zeros((len(te_ids), len(model_ids)), dtype=float)
        pred_c = np.zeros((len(te_ids), len(model_ids)), dtype=float)
        for mi in range(len(model_ids)):
            y_bin = (y_q_tr[:, mi] >= 0.5).astype(int)
            if len(np.unique(y_bin)) >= 2:
                clf_m = LogisticRegression(C=0.5, max_iter=500).fit(x_irt_tr_s, y_bin)
                p_irt = clf_m.predict_proba(x_irt_te_s)[:, 1]
                pred_q[:, mi] = np.clip(0.6 * p_irt + 0.4 * q_prior_te[:, mi], 0.0, 1.0)
            else:
                pred_q[:, mi] = q_prior_te[:, mi]
            rc = RidgeCV(alphas=(5.0, 50.0, 200.0)).fit(x_tr_s, y_c_tr[:, mi])
            pred_c[:, mi] = np.maximum(rc.predict(x_te_s), 0.0)
        util = pred_q - lam * pred_c
        return {tid: model_ids[int(np.argmax(util[i]))] for i, tid in enumerate(te_ids)}

    if method == "flare_router":
        # FLARE: predict quality residual + log output length & truncation risk -> effective cost & quality
        pred_q = np.zeros((len(te_ids), len(model_ids)), dtype=float)
        pred_c = np.zeros((len(te_ids), len(model_ids)), dtype=float)
        pred_trunc = np.zeros((len(te_ids), len(model_ids)), dtype=float)
        res_q = y_q_tr - q_prior_tr

        for mi in range(len(model_ids)):
            rq = RidgeCV(alphas=(10.0, 50.0, 250.0, 1000.0)).fit(x_tr_s, res_q[:, mi])
            pred_q[:, mi] = np.clip(q_prior_te[:, mi] + 0.7 * rq.predict(x_te_s), 0.0, 1.0)

            rtok = RidgeCV(alphas=(5.0, 25.0, 100.0, 500.0)).fit(x_tr_s, np.log1p(np.maximum(y_tok_tr[:, mi], 0.0)))
            tok_hat_tr = np.expm1(np.clip(rtok.predict(x_tr_s), 0.0, 11.0))
            tok_hat_te = np.expm1(np.clip(rtok.predict(x_te_s), 0.0, 11.0))
            # Calibrate cost as linear function of predicted output tokens + base prompt cost on train fold
            cal_c = RidgeCV(alphas=(0.1, 1.0, 10.0)).fit(tok_hat_tr[:, None], y_c_tr[:, mi])
            pred_c[:, mi] = np.maximum(0.7 * cal_c.predict(tok_hat_te[:, None]) + 0.3 * c_prior_te[:, mi], 0.0)

            rtr = RidgeCV(alphas=(10.0, 50.0, 250.0)).fit(x_tr_s, y_trunc_tr[:, mi])
            pred_trunc[:, mi] = np.clip(rtr.predict(x_te_s), 0.0, 0.9)

        q_eff = pred_q * (1.0 - 0.35 * pred_trunc)
        util = q_eff - lam * pred_c
        return {tid: model_ids[int(np.argmax(util[i]))] for i, tid in enumerate(te_ids)}

    if method == "equirouter":
        u_tr = y_q_tr - lam * y_c_tr
        net, eq_scaler = _train_equirouter_weights(x_tr, u_tr, seed=seed)
        with torch.no_grad():
            xt = torch.from_numpy(eq_scaler.transform(x_te).astype(np.float32))
            logits = net(xt).numpy()
        return {tid: model_ids[int(np.argmax(logits[i]))] for i, tid in enumerate(te_ids)}

    if method == "cp_router":
        # Split-conformal risk control inside training fold
        n_tr = len(tr_ids)
        if n_tr >= 20 and len(set(tr_types)) >= 1:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
            try:
                prop_idx, cal_idx = next(sss.split(x_tr_s, tr_types))
            except ValueError:
                cut = max(5, int(0.75 * n_tr))
                prop_idx, cal_idx = np.arange(cut), np.arange(cut, n_tr)
        else:
            prop_idx = np.arange(n_tr)
            cal_idx = np.arange(n_tr)

        q_hat_cal = np.zeros((len(cal_idx), len(model_ids)), dtype=float)
        q_hat_te = np.zeros((len(te_ids), len(model_ids)), dtype=float)
        c_hat_te = np.zeros((len(te_ids), len(model_ids)), dtype=float)
        res_q_prop = y_q_tr[prop_idx] - q_prior_tr[prop_idx]
        for mi in range(len(model_ids)):
            rq = RidgeCV(alphas=(10.0, 50.0, 250.0, 1000.0)).fit(x_tr_s[prop_idx], res_q_prop[:, mi])
            rc = RidgeCV(alphas=(5.0, 50.0, 250.0)).fit(x_tr_s[prop_idx], y_c_tr[prop_idx, mi])
            q_hat_cal[:, mi] = np.clip(q_prior_tr[cal_idx, mi] + 0.7 * rq.predict(x_tr_s[cal_idx]), 0.0, 1.0)
            q_hat_te[:, mi] = np.clip(q_prior_te[:, mi] + 0.7 * rq.predict(x_te_s), 0.0, 1.0)
            c_hat_te[:, mi] = np.maximum(rc.predict(x_te_s), 0.0)

        # One-sided conformal over-optimism quantile per model
        n_cal = max(len(cal_idx), 1)
        level = min(1.0, np.ceil((n_cal + 1) * (1.0 - cp_alpha)) / n_cal)
        q_quant = np.zeros(len(model_ids), dtype=float)
        for mi in range(len(model_ids)):
            nonconf = np.maximum(0.0, q_hat_cal[:, mi] - y_q_tr[cal_idx, mi])
            # Shrink quantile so small samples stay informative rather than collapsing to strongest
            q_quant[mi] = 0.5 * float(np.quantile(nonconf, level))

        q_lcb = np.clip(q_hat_te - q_quant[None, :], 0.0, 1.0)
        util = q_lcb - lam * c_hat_te
        return {tid: model_ids[int(np.argmax(util[i]))] for i, tid in enumerate(te_ids)}

    raise ValueError(f"unknown pre-router method: {method}")


def evaluate_week9_pre_routers(
    run_dir: Path,
    scenario: str,
    out_dir: Path,
    use_minilm: bool = False,
    split_cache: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if split_cache is None:
        split_cache = {}
    config = load_experiment(run_dir / "experiment.yaml")
    models = load_models(run_dir / "models.yaml")
    model_ids = [m.model_id for m in models]
    tasks_list = load_tasks(run_dir / "tasks.jsonl")
    task_map = {t.task_id: t for t in tasks_list}
    runs = load_runs(run_dir / "runs.jsonl")
    if "finish_reason" not in runs.columns:
        runs["finish_reason"] = ""
    runs["truncated"] = (
        runs["error"].fillna("").str.startswith("truncated")
        | (runs["finish_reason"].fillna("") == "length")
        | (runs["output_tokens"] >= runs["max_tokens"])
    ).astype(float)

    aggregate = aggregate_runs(runs, tasks_list)
    q_piv = aggregate.pivot_table(index="task_id", columns="model_id", values="pass_rate", aggfunc="mean")
    c_piv = aggregate.pivot_table(index="task_id", columns="model_id", values="mean_cost", aggfunc="mean")
    tok_piv = aggregate.pivot_table(index="task_id", columns="model_id", values="mean_output_tokens", aggfunc="mean")
    trunc_piv = (
        runs.groupby(["task_id", "model_id"])["truncated"]
        .mean()
        .unstack("model_id")
        .reindex(index=q_piv.index, columns=model_ids)
        .fillna(0.0)
    )

    feats = extract_ast_code_features(tasks_list)
    feat_map = {t.task_id: feats[i] for i, t in enumerate(tasks_list)}

    tasks_df = pd.DataFrame([t.to_dict() for t in tasks_list])
    tasks_df["group"] = task_groups(tasks_df)
    folded = assign_folds(tasks_df, n_splits=config.folds, seed=config.seed)

    strongest = str(runs.groupby("model_id")["full_tests_ok"].mean().idxmax())
    methods = [
        ("irt_router", 0.0),
        ("irt_router", 0.1),
        ("flare_router", 0.0),
        ("flare_router", 0.1),
        ("equirouter", 0.0),
        ("equirouter", 0.1),
        ("cp_router", 0.0),
        ("cp_router", 0.1),
    ]

    all_rows = []

    def run_split(split_name: str, fold_id: int, tr_df: pd.DataFrame, te_df: pd.DataFrame, split_methods: list[tuple[str, float]]) -> None:
        tr_tasks = [task_map[str(tid)] for tid in tr_df["task_id"]]
        te_tasks = [task_map[str(tid)] for tid in te_df["task_id"]]
        tr_agg = aggregate[aggregate["task_id"].isin(tr_df["task_id"])]
        for method, gain in split_methods:
            sel = fit_predict_pre_router(
                method, tr_tasks, te_tasks, tr_agg, q_piv, c_piv, tok_piv, trunc_piv,
                model_ids, feat_map, gain=gain, seed=config.seed, use_minilm=use_minilm,
                split_cache=split_cache,
            )
            for row in te_df.itertuples(index=False):
                tid = str(row.task_id)
                m = sel[tid]
                all_rows.append({
                    "scenario": scenario,
                    "split": split_name,
                    "fold": int(fold_id),
                    "method": f"{method}_g{gain:g}",
                    "task_id": tid,
                    "task_type": str(row.task_type),
                    "dataset": str(row.dataset),
                    "group": str(row.group),
                    "model_id": m,
                    "pass_rate": float(q_piv.loc[tid, m]),
                    "mean_cost": float(c_piv.loc[tid, m]),
                })

    for fold in sorted(folded["fold"].unique()):
        run_split("cv", int(fold), folded[folded["fold"] != fold], folded[folded["fold"] == fold], methods)

    for tr_df, te_df, ds in leave_one_dataset_out(folded) or []:
        run_split(f"lodo:{ds}", -1, tr_df, te_df, [("irt_router", 0.1), ("flare_router", 0.1), ("equirouter", 0.1), ("cp_router", 0.1)])

    lcb = [t for t in tasks_list if t.dataset == "livecodebench"]
    if len(lcb) >= 20:
        lcb_sorted = sorted(lcb, key=lambda t: str(t.metadata.get("contest_date", "")))
        cut = len(lcb_sorted) // 2
        early = lcb_sorted[:cut]
        late = lcb_sorted[cut:]
        non_lcb = [t for t in tasks_list if t.dataset != "livecodebench"]
        tr_ids_lcb = {t.task_id for t in non_lcb + early}
        tr_df_lcb = folded[folded["task_id"].isin(tr_ids_lcb)]
        te_df_lcb = folded[folded["task_id"].isin({t.task_id for t in late})]
        run_split("temporal_lcb", -1, tr_df_lcb, te_df_lcb, [("irt_router", 0.1), ("flare_router", 0.1), ("equirouter", 0.1), ("cp_router", 0.1)])

    per_task = pd.DataFrame(all_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_task.to_csv(out_dir / f"week9_pre_per_task_{scenario}.csv", index=False)

    # Summarize with RCI and clustered paired bootstrap vs strongest
    m2idx = {m: i for i, m in enumerate(model_ids)}
    sum_rows = []
    for (split_name, meth), grp in per_task.groupby(["split", "method"]):
        tids = grp["task_id"].tolist()
        q_mat = q_piv.loc[tids, model_ids].to_numpy(dtype=float)
        c_mat = c_piv.loc[tids, model_ids].to_numpy(dtype=float)
        sel_idx = [m2idx[m] for m in grp["model_id"]]
        rci = compute_rci(q_mat, c_mat, sel_idx)

        ref_q = q_piv.loc[tids, strongest].to_numpy(dtype=float)
        ref_c = c_piv.loc[tids, strongest].to_numpy(dtype=float)
        dq, dq_lo, dq_hi = cluster_paired_bootstrap(
            grp["pass_rate"].to_numpy(dtype=float), ref_q, grp["group"].to_numpy(dtype=str)
        )
        ref_cost_1k = float(ref_c.mean() * 1000.0)
        cost_1k = float(grp["mean_cost"].mean() * 1000.0)
        saving = 1.0 - (cost_1k / ref_cost_1k) if ref_cost_1k > 0 else 0.0
        sum_rows.append({
            "scenario": scenario,
            "split": split_name,
            "method": meth,
            "tasks": int(len(grp)),
            "pass_rate": float(grp["pass_rate"].mean()),
            "cost_1k": cost_1k,
            "saving_vs_strongest": saving,
            "dq_vs_strongest": dq,
            "dq_ci_low": dq_lo,
            "dq_ci_high": dq_hi,
            **rci,
        })

    summary = pd.DataFrame(sum_rows).sort_values(["scenario", "split", "pass_rate"], ascending=[True, True, False])
    return summary, per_task


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-dir", type=Path, default=Path("runs/kurnia_modal/main"))
    parser.add_argument("--api-dir", type=Path, default=Path("runs/kurnia_modal/main_api_featherless_2026-11-11"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/week9/pre_routers"))
    parser.add_argument("--use-minilm", action="store_true")
    args = parser.parse_args()

    frames = []
    for scen, d in [("gpu", args.gpu_dir), ("api", args.api_dir)]:
        if d.is_dir():
            print(f"Evaluating Week 9 pre-inference SOTA routers [{scen}] from {d}...")
            s_df, _ = evaluate_week9_pre_routers(d, scen, args.out_dir, use_minilm=args.use_minilm)
            frames.append(s_df)
    all_sum = pd.concat(frames, ignore_index=True)
    all_sum.to_csv(args.out_dir / "week9_pre_summary.csv", index=False)
    rci_cv = all_sum[all_sum["split"] == "cv"]
    rci_cv.to_csv(args.out_dir / "week9_pre_rci.csv", index=False)
    print(rci_cv.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
