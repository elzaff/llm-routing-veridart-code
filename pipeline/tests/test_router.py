import pytest
import numpy as np
import pandas as pd

from pipeline.router import KNNRouter, RoutingTable, compute_rci
from pipeline.schema import Task


def make_aggregate() -> pd.DataFrame:
    rows = [
        (
            "t1",
            "unit",
            "function_writing",
            "Write a function add two numbers",
            "m1",
            0.9,
            0.010,
            500.0,
        ),
        (
            "t1",
            "unit",
            "function_writing",
            "Write a function add two numbers",
            "m2",
            0.4,
            0.005,
            300.0,
        ),
        (
            "t2",
            "unit",
            "function_writing",
            "Write a function sum a list",
            "m1",
            0.8,
            0.010,
            500.0,
        ),
        (
            "t2",
            "unit",
            "function_writing",
            "Write a function sum a list",
            "m2",
            0.3,
            0.005,
            300.0,
        ),
        ("t3", "unit", "algorithm", "Sort a list of integers", "m1", 0.2, 0.010, 500.0),
        ("t3", "unit", "algorithm", "Sort a list of integers", "m2", 0.8, 0.005, 300.0),
        (
            "t4",
            "unit",
            "algorithm",
            "Binary search a sorted list",
            "m1",
            0.3,
            0.010,
            500.0,
        ),
        (
            "t4",
            "unit",
            "algorithm",
            "Binary search a sorted list",
            "m2",
            0.7,
            0.005,
            300.0,
        ),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "task_id",
            "dataset",
            "task_type",
            "prompt",
            "model_id",
            "pass_rate",
            "mean_cost",
            "mean_latency_ms",
        ],
    )


def make_router() -> KNNRouter:
    table = RoutingTable.from_dataframe(make_aggregate())
    return KNNRouter(table, k=1, kappa=0.0, tau=0.7)


def query(task_id: str, task_type: str, prompt: str) -> Task:
    return Task(
        task_id=task_id,
        dataset="unit",
        task_type=task_type,
        prompt=prompt,
        description=prompt,
    )


def test_router_picks_high_quality_model_for_functions():
    decision = make_router().predict(
        query("q1", "function_writing", "Write a function to add two integers")
    )
    assert decision.selected is not None
    assert decision.selected.model_id == "m1"
    assert decision.selected.predicted_quality >= 0.7


def test_router_picks_cheap_model_when_it_is_also_good():
    decision = make_router().predict(query("q2", "algorithm", "Sort an integer list"))
    assert decision.selected is not None
    assert decision.selected.model_id == "m2"
    assert decision.selected.predicted_quality >= 0.7


def test_cost_constraint_rejects_expensive_model():
    decision = make_router().predict(
        query("q3", "function_writing", "Write a function to add two integers"),
        max_cost=0.006,
    )
    assert decision.selected is not None
    assert decision.selected.model_id == "m2"
    assert decision.selected.constraints_ok


def test_infeasible_constraint_is_flagged():
    decision = make_router().predict(
        query("q4", "function_writing", "Write a function to add two integers"),
        max_cost=0.001,
    )
    assert decision.selected is not None
    assert not decision.selected.constraints_ok


def test_rci_detects_dominated_choice():
    quality = np.array([[0.9, 0.4], [0.2, 0.8]])
    cost = np.array([[0.010, 0.005], [0.010, 0.005]])
    good = compute_rci(quality, cost, [0, 1])
    bad = compute_rci(quality, cost, [1, 0])
    assert good["rci_dominated_fraction"] == 0.0
    assert bad["rci_dominated_fraction"] == 0.5


def test_distant_neighbours_shrink_towards_prior():
    columns = [
        "task_id",
        "dataset",
        "task_type",
        "prompt",
        "model_id",
        "pass_rate",
        "mean_cost",
        "mean_latency_ms",
    ]
    frame = pd.DataFrame(
        [
            ("n1", "u", "function_writing", "alpha beta gamma delta", "m1", 1.0, 0.01, 1.0),
            ("n2", "u", "function_writing", "epsilon zeta eta theta", "m1", 0.0, 0.01, 1.0),
        ],
        columns=columns,
    )
    router = KNNRouter(RoutingTable.from_dataframe(frame), k=1, kappa=1.0, tau=0.5)
    close = router.predict(query("q", "function_writing", "alpha beta gamma delta"))
    far = router.predict(query("q", "function_writing", "alpha omega psi chi"))
    p_close = close.predictions[0].predicted_quality
    p_far = far.predictions[0].predicted_quality
    # prior for m1 in function_writing is 0.5; identical neighbour has w = 1/(1+1)
    assert abs(p_close - 0.75) < 1e-6
    assert 0.5 < p_far < p_close


def test_router_ignores_raw_prompt_format():
    router = make_router()

    def predictions(prompt: str, dataset: str):
        task = Task(
            task_id="q",
            dataset=dataset,
            task_type="algorithm",
            prompt=prompt,
            description="Sort an integer list",
        )
        return [
            (p.model_id, p.predicted_quality) for p in router.predict(task).predictions
        ]

    assert predictions("### Problem 17 ###", "x") == predictions("HumanEval/3: raw", "y")


def test_aggregate_embeds_standardised_prompt():
    from pipeline.evaluate import aggregate_runs
    from pipeline.prompts import render_prompt

    task = Task(
        task_id="t",
        dataset="d",
        task_type="algorithm",
        prompt="HumanEval/0 raw header",
        description="Sort a list.",
    )
    runs = pd.DataFrame(
        [
            {
                "task_id": "t",
                "dataset": "d",
                "task_type": "algorithm",
                "model_id": "m1",
                "run_id": 0,
                "full_tests_ok": True,
                "compile_ok": True,
                "sample_tests_ok": True,
                "cost_usd": 0.01,
                "total_latency_ms": 100.0,
                "ttft_ms": 10.0,
                "output_tokens": 20,
            }
        ]
    )
    prompt = aggregate_runs(runs, [task])["prompt"].iloc[0]
    assert prompt == render_prompt(task)
    assert "HumanEval/0" not in prompt


def test_lambda_rule_trades_quality_against_cost():
    # Neighbour t1: m1 0.9 @ 0.010, m2 0.4 @ 0.005. Gain 0.5 for +0.005 USD.
    task = query("q-lam", "function_writing", "Write a function add two numbers")
    router = make_router()
    router.lam = 50.0  # 0.9 - 0.5 = 0.40  >  0.4 - 0.25 = 0.15
    assert router.predict(task).selected.model_id == "m1"
    router.lam = 200.0  # 0.9 - 2.0 = -1.10  <  0.4 - 1.0 = -0.60
    decision = router.predict(task)
    assert decision.selected.model_id == "m2"
    assert "lambda=200" in decision.selected.reason


def test_cost_estimate_uses_prices_prompt_tokens_and_neighbour_output():
    from pipeline.prompts import estimate_tokens, render_prompt
    from pipeline.schema import ModelSpec

    frame = make_aggregate()
    frame["mean_output_tokens"] = frame["model_id"].map({"m1": 100.0, "m2": 10.0})
    frame["mean_prompt_tokens"] = frame["prompt"].map(lambda p: 2.0 * estimate_tokens(p))
    frame["mean_reasoning_tokens"] = 0.0
    specs = [
        ModelSpec("m1", "t", "api", price_input_per_mtok=1.0, price_output_per_mtok=4.0),
        ModelSpec("m2", "t", "api", price_input_per_mtok=0.5, price_output_per_mtok=1.0),
    ]
    router = KNNRouter(
        RoutingTable.from_dataframe(frame), k=1, kappa=0.0, tau=0.7, models=specs
    )
    task = query("q-cost", "function_writing", "Write a function add two numbers")
    by_model = {p.model_id: p for p in router.predict(task).predictions}
    prompt_tokens = 2.0 * estimate_tokens(render_prompt(task))  # tokenizer ratio 2
    assert by_model["m1"].predicted_output_tokens == 100.0
    assert by_model["m1"].predicted_cost == pytest.approx(
        (prompt_tokens * 1.0 + 100.0 * 4.0) / 1e6
    )
    assert by_model["m2"].predicted_cost == pytest.approx(
        (prompt_tokens * 0.5 + 10.0 * 1.0) / 1e6
    )


def test_untrusted_task_type_is_guessed_by_classifier():
    table = RoutingTable.from_dataframe(make_aggregate())
    # Mislabelled request: says algorithm, text is clearly the function_writing cluster.
    task = query("q-type", "algorithm", "Write a function add two numbers")
    trusted = KNNRouter(table, k=1, kappa=4.0, tau=0.7, trust_task_type=True)
    guessed = KNNRouter(table, k=1, kappa=4.0, tau=0.7, trust_task_type=False)
    assert trusted.predict(task).predictions[0].task_type == "algorithm"
    assert guessed.predict(task).predictions[0].task_type == "function_writing"
    weights = guessed.task_type_weights(task, table.embedder.transform([task.prompt]))
    assert abs(sum(weights.values()) - 1.0) < 1e-9


def test_sentence_embedder_encodes_each_text_once(monkeypatch):
    import sys
    import types

    from pipeline.router import SentenceTransformerEmbedder, build_embedder

    encoded: list[str] = []

    class FakeModel:
        def __init__(self, name: str) -> None:
            self.name = name

        def encode(self, texts, **kwargs):
            encoded.extend(texts)
            return np.ones((len(texts), 3))

    fake_module = types.SimpleNamespace(SentenceTransformer=FakeModel)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    monkeypatch.setattr(SentenceTransformerEmbedder, "_models", {})
    monkeypatch.setattr(SentenceTransformerEmbedder, "_vectors", {})
    first = build_embedder("st:fake/e5-small")
    assert first.fit_transform(["a", "b", "a"]).shape == (3, 3)
    assert build_embedder("st:fake/e5-small").transform(["b", "c"]).shape == (2, 3)
    assert encoded == ["query: a", "query: b", "query: c"]


def test_ridge_quality_model_learns_per_model_pass_rate():
    table = RoutingTable.from_dataframe(make_aggregate())
    router = KNNRouter(table, k=1, kappa=0.0, tau=0.5, quality_model="ridge")
    task = query("q-ridge", "algorithm", "Sort a list of integers")
    by_model = {p.model_id: p.predicted_quality for p in router.predict(task).predictions}
    assert by_model["m2"] > by_model["m1"]
