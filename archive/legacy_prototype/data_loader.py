"""Load the compact RouteLLM pairwise benchmark sample."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


_SAMPLE_PATH = Path(__file__).resolve().parent / "data" / "routellm_sample.csv"
_BATTLE_COLUMNS = {
    "query_id",
    "query",
    "model_a",
    "model_b",
    "winner_model_a",
    "winner_model_b",
    "winner_tie",
    "split",
}


def load_benchmark() -> pd.DataFrame:
    """Return one row per query/model with pairwise win score in [0, 1]."""
    if not _SAMPLE_PATH.exists():
        raise FileNotFoundError(
            f"Benchmark sample missing at {_SAMPLE_PATH}. "
            "Run `python data/download_routellm_sample.py --battles 100`."
        )

    battles = pd.read_csv(_SAMPLE_PATH)
    missing = _BATTLE_COLUMNS - set(battles.columns)
    if missing:
        raise ValueError(f"Benchmark sample missing columns: {', '.join(sorted(missing))}")

    rows: list[dict[str, object]] = []
    for battle in battles.itertuples(index=False):
        if battle.winner_tie == 1:
            score_a = score_b = 0.5
        elif battle.winner_model_a == 1 and battle.winner_model_b == 0:
            score_a, score_b = 1.0, 0.0
        elif battle.winner_model_b == 1 and battle.winner_model_a == 0:
            score_a, score_b = 0.0, 1.0
        else:
            raise ValueError(f"Invalid pairwise winner flags for query_id={battle.query_id!r}")

        for model, score in ((battle.model_a, score_a), (battle.model_b, score_b)):
            rows.append(
                {
                    "query_id": str(battle.query_id),
                    "query": str(battle.query),
                    "model": str(model),
                    "score": score,
                    "split": str(battle.split),
                }
            )

    return pd.DataFrame(rows, columns=["query_id", "query", "model", "score", "split"])
