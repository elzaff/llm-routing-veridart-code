from pipeline.week13_swe import Decision, build_panel, logged_usage, replay, score


def test_whole_repo_holdout_and_non_oracle_submission():
    families = {"a": "first", "a2": "first", "b": "second", "c": "third"}
    panel = {}
    for repo in ("training-1", "training-2", "held-out"):
        for language, complementary in (("go", "b"), ("rust", "c")):
            for index in range(3):
                issue = repo, f"{language}-{index}", language
                panel[issue] = {
                    (agent, attempt): {
                        "resolved": int((agent == "a" and attempt == 0 and index < 2)
                                        or (attempt == 1 and (agent in {"a2", complementary}
                                                              or (agent in {"b", "c"} and index == 0)))),
                        "exit_status": "submit",
                        "location": (*issue, agent, attempt),
                    }
                    for agent in families for attempt in (0, 1)
                }
    go = "held-out", "go-0", "go"
    rust = "held-out", "rust-0", "rust"
    original = replay(panel, families)
    assert original[go] == Decision("a", "b")
    assert original[rust] == Decision("a", "c")
    row, = score(panel, {go: original[go]}, {})
    assert (row["single"], row["retry"], row["adaptive"]) == (1, 0, 1)
    for issue, runs in panel.items():
        if issue[0] == "held-out":
            for run in runs.values():
                run["resolved"] = 1 - run["resolved"]
    changed = replay(panel, families)
    assert {issue: decision for issue, decision in changed.items() if issue[0] == "held-out"} == {
        issue: decision for issue, decision in original.items() if issue[0] == "held-out"
    }


def test_incomplete_issue_not_scored_and_missing_cost_not_zero():
    record = {"scaffold": "swelike", "repo": "r", "programming_language": "go", "resolved": 1}
    rows = [dict(record, instance_id=issue, agent_config_id=agent, company=agent, run_index=run)
            for issue in ("complete", "incomplete") for agent in ("a", "b") for run in (0, 1)]
    panel, _, counts = build_panel(rows[:-1])
    assert set(panel) == {("r", "complete", "go")}
    assert counts["incomplete_issues"] == 1
    assert counts["rows_in_incomplete_issues"] == 3
    assert logged_usage(None) == {}
    assert logged_usage('{"usage":{"cost_usd":null,"tokens":{"total":123}},"evaluation":{"cost_usd":7}}') == {
        "tokens": 123,
    }
    assert logged_usage('{"usage":{"cost_usd":0}}') == {"usd": 0}
