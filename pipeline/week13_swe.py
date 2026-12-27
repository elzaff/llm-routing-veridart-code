"""Held-out-repository replay of published SWE-rebench results, not live agent execution."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
from urllib.request import Request, urlopen


DATASET = "nebius/SWE-rebench-leaderboard-trajectories"
REVISION = "ed7fa382d5a6bbdd1524a0fde184f76fc88982e8"
SUBSET = "multilingual_2026_07"
COLUMNS = ("instance_id", "repo", "programming_language", "agent_config_id",
           "company", "scaffold", "run_index", "resolved", "exit_status")
SHARDS = tuple(f"data/{SUBSET}/train-{i:05d}-of-00009.parquet" for i in range(9))
CACHE = Path("runs/week13/raw/swe_multilingual_v1.jsonl.gz")
OUTPUT = Path("weeks/week13_adaptive_routing/results")
POLICIES = ("single", "retry", "adaptive")
RESOURCES = ("usd", "tokens")
SEED = 13
SHRINKAGE = 8
FOOTER_ALLOWANCE = 512 * 1024


class RangeFile(io.RawIOBase):
    """Seekable read-only HF file; reject any response outside the requested range."""

    def __init__(self, shard, size=None, byte_limit=None):
        self.url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{shard}"
        self.pos = self.bytes_fetched = 0
        self.size = size
        self.byte_limit = byte_limit
        self.window = (0, b"")
        if size is None:
            self.fetch(0, 1)

    def fetch(self, start, stop):
        if self.byte_limit is not None and self.bytes_fetched + stop - start > self.byte_limit:
            raise OSError("Parquet read exceeded the planned byte budget")
        request = Request(f"{self.url}?range={start}-{stop - 1}",
                          headers={"Range": f"bytes={start}-{stop - 1}"})
        with urlopen(request, timeout=30) as response:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                response.headers.get("Content-Range", ""))
            if response.status != 206 or not match:
                raise OSError("Hugging Face did not honor the byte range")
            first, last, size = map(int, match.groups())
            if (first, last) != (start, stop - 1) or self.size not in (None, size):
                raise OSError("Unexpected parquet byte range or size")
            data = response.read(stop - start + 1)
        if len(data) != stop - start:
            raise OSError("Incomplete parquet byte range")
        self.size = size
        self.bytes_fetched += len(data)
        return data

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, size=-1):
        start = self.pos
        stop = self.size if size < 0 else min(start + size, self.size)
        if stop <= start:
            return b""
        offset, data = self.window
        if offset <= start and stop <= offset + len(data):
            result = data[start - offset:stop - offset]
        else:
            result = self.fetch(start, stop)
        self.pos = stop
        return result


def chunk_bounds(column):
    start = column.dictionary_page_offset
    if start is None:
        start = column.data_page_offset
    return start, start + column.total_compressed_size


def project_shard(shard):
    import pyarrow.parquet as pq

    rows = []
    with RangeFile(shard) as source, pq.ParquetFile(source, pre_buffer=False) as parquet:
        for group in range(parquet.num_row_groups):
            meta = parquet.metadata.row_group(group)
            chunks = {meta.column(i).path_in_schema: chunk_bounds(meta.column(i))
                      for i in range(meta.num_columns)}
            start = min(chunks[name][0] for name in COLUMNS)
            stop = max(chunks[name][1] for name in COLUMNS)
            source.window = start, source.fetch(start, stop)
            table = parquet.read_row_group(group, columns=COLUMNS, use_threads=False)
            for index, row in enumerate(table.to_pylist()):
                if row["scaffold"] == "swelike" and row["run_index"] in (0, 1):
                    row["location"] = shard, source.size, group, index, *chunks["trajectory"]
                rows.append(row)
        return rows, source.bytes_fetched


def load_metadata():
    if CACHE.exists():
        with gzip.open(CACHE, "rt", encoding="utf-8") as stream:
            header = json.loads(next(stream))
            if header["revision"] != REVISION:
                raise ValueError("Cached SWE metadata has a different dataset revision")
            return [json.loads(line) for line in stream], header["range_bytes"]
    with ThreadPoolExecutor(max_workers=2) as workers:
        parts = list(workers.map(project_shard, SHARDS))
    rows = [row for part, _ in parts for row in part]
    nbytes = sum(size for _, size in parts)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    temp = CACHE.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps({"revision": REVISION, "range_bytes": nbytes}) + "\n")
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    temp.replace(CACHE)
    return rows, nbytes


@dataclass(frozen=True)
class Decision:
    first: str
    second: str | None


def build_panel(rows):
    exclusions = Counter(other_scaffold_rows=0, other_run_index_rows=0, invalid_paired_rows=0)
    panel = defaultdict(dict)
    families = {}
    issues = {}
    for row in rows:
        if row["scaffold"] != "swelike":
            exclusions["other_scaffold_rows"] += 1
            continue
        index = row["run_index"]
        if index not in (0, 1):
            exclusions["other_run_index_rows"] += 1
            continue
        agent = row["agent_config_id"]
        issue = row["repo"], row["instance_id"], row["programming_language"]
        if not all((*issue, agent, row["company"])) or row["resolved"] not in (0, 1):
            exclusions["invalid_paired_rows"] += 1
            panel[issue]  # Keep missing cells visible to the completeness check.
            continue
        family = row["company"]
        if issues.setdefault(issue[1], issue) != issue:
            raise ValueError(f"Inconsistent repository or language for {issue[1]}")
        if families.setdefault(agent, family) != family:
            raise ValueError(f"Inconsistent family for {agent}")
        key = agent, index
        if key in panel[issue]:
            raise ValueError(f"Duplicate run: {issue}, {key}")
        panel[issue][key] = row
    expected = {(agent, index) for agent in families for index in (0, 1)}
    complete = {issue: runs for issue, runs in panel.items() if runs.keys() == expected}
    exclusions["incomplete_issues"] = len(panel) - len(complete)
    exclusions["rows_in_incomplete_issues"] = sum(len(runs) for issue, runs in panel.items()
                                                  if issue not in complete)
    return complete, families, exclusions


def fit_policy(train, families):
    """Learn first-agent accuracy, failure recovery, and replacement gain off-repo."""
    first = min(families, key=lambda agent: (
        -sum(runs[agent, 0]["resolved"] for runs in train.values()), agent))
    pooled = Counter()
    local = defaultdict(Counter)
    for (_, _, language), runs in train.items():
        initial = runs[first, 0]
        hit = initial["resolved"]
        context = local[language, initial["exit_status"]]
        for counts in (pooled, context):
            counts["issues"] += 1
            counts["misses"] += 1 - hit
        for agent, family in families.items():
            if family == families[first]:
                continue
            second_hit = runs[agent, 1]["resolved"]
            for counts in (pooled, context):
                counts[agent, "gain"] += second_hit - hit
                counts[agent, "rescues"] += (1 - hit) * second_hit
    return first, pooled, local


def decide(fit, families, language, exit_status):
    first, pooled, local = fit
    context = local.get((language, exit_status), {})

    def estimate(agent, item, denominator):
        key = agent, item
        prior = pooled[key] / max(1, pooled[denominator])
        return (context.get(key, 0) + SHRINKAGE * prior) / (context.get(denominator, 0) + SHRINKAGE)

    # Rank genuinely complementary candidates, but only submit a replacement with positive estimated net gain.
    choices = []
    for agent, family in families.items():
        if family != families[first]:
            gain = estimate(agent, "gain", "issues")
            if gain > 0:
                choices.append((-estimate(agent, "rescues", "misses"), -gain, agent))
    return Decision(first, min(choices)[2] if choices else None)


def replay(panel, families):
    by_repo = defaultdict(dict)
    for issue, runs in sorted(panel.items()):
        by_repo[issue[0]][issue] = runs
    if len(by_repo) < 2 or len(set(families.values())) < 2:
        raise ValueError("Replay needs at least two complete repositories and two model families")
    decisions = {}
    for repo, heldout in by_repo.items():
        fit = fit_policy({issue: runs for issue, runs in panel.items() if issue[0] != repo}, families)
        for issue, runs in heldout.items():
            decisions[issue] = decide(fit, families, issue[2], runs[fit[0], 0]["exit_status"])
    return decisions


def attempts(decision):
    first = (decision.first, 0)
    return {
        "single": (first,),
        "retry": (first, (decision.first, 1)) if decision.second else (first,),
        "adaptive": (first, (decision.second, 1)) if decision.second else (first,),
    }


def logged_usage(log):
    usage = (json.loads(log) if log else {}).get("usage") or {}
    usd = usage.get("cost_usd")
    tokens = (usage.get("tokens") or {}).get("total")
    result = {}
    if type(usd) in (int, float) and math.isfinite(usd) and usd >= 0:
        result["usd"] = usd
    if type(tokens) is int and tokens >= 0:
        result["tokens"] = tokens
    return result


def usage_shard(item):
    import pyarrow.parquet as pq

    (shard, size), groups = item
    usages = {}
    byte_limit = FOOTER_ALLOWANCE + sum(stop - start for _, start, stop, _ in groups)
    with RangeFile(shard, size, byte_limit) as source, pq.ParquetFile(source, pre_buffer=False) as parquet:
        for group, start, stop, indexes in groups:
            source.window = start, source.fetch(start, stop)
            logs = parquet.read_row_group(group, columns=["trajectory"], use_threads=False)[0]
            for index in indexes:
                usages[shard, size, group, index, start, stop] = logged_usage(logs[index].as_py())
        return usages, source.bytes_fetched


def collect_usage(panel, decisions, budget):
    if not budget:
        return {}, {"range_bytes": 0, "selected_issues": 0, "budget_bytes": 0}
    targets = defaultdict(set)
    shards = set()
    issues = sorted(decisions)
    random.Random(SEED).shuffle(issues)
    remaining = budget
    selected = 0
    for issue in issues:
        locations = {tuple(panel[issue][run]["location"])
                     for policy in attempts(decisions[issue]).values() for run in policy}
        chunks = {(shard, size, group, start, stop) for shard, size, group, _, start, stop in locations}
        # Parquet may read both a footer prefix and the full footer, once per shard.
        new_shards = {shard for shard, *_ in chunks} - shards
        extra = len(new_shards) * FOOTER_ALLOWANCE
        extra += sum(stop - start for _, _, _, start, stop in chunks - targets.keys())
        if extra > remaining:
            break
        shards.update(new_shards)
        remaining -= extra
        selected += 1
        for shard, size, group, index, start, stop in locations:
            targets[shard, size, group, start, stop].add(index)
    fingerprint = hashlib.sha256(json.dumps(
        [(key, sorted(indexes)) for key, indexes in sorted(targets.items())]
    ).encode()).hexdigest()[:16]
    cache = CACHE.with_name(f"swe_usage_v1_{budget}_{fingerprint}.jsonl.gz")
    if cache.exists():
        with gzip.open(cache, "rt", encoding="utf-8") as stream:
            header = json.loads(next(stream))
            if header["revision"] != REVISION:
                raise ValueError("Cached SWE usage has a different dataset revision")
            return {tuple(key): value for key, value in map(json.loads, stream)}, header
    by_shard = defaultdict(list)
    for (shard, size, group, start, stop), indexes in sorted(targets.items()):
        by_shard[shard, size].append((group, start, stop, indexes))
    with ThreadPoolExecutor(max_workers=2) as workers:
        parts = list(workers.map(usage_shard, by_shard.items()))
    usages = {key: value for part, _ in parts for key, value in part.items()}
    header = {"revision": REVISION, "range_bytes": sum(size for _, size in parts),
              "selected_issues": selected, "budget_bytes": budget}
    temp = cache.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps(header) + "\n")
        for item in usages.items():
            stream.write(json.dumps(item, separators=(",", ":")) + "\n")
    temp.replace(cache)
    return usages, header


def score(panel, decisions, usages):
    for issue, decision in decisions.items():
        runs = panel[issue]
        row = dict(zip(("repo", "issue", "language"), issue))
        row.update(first=decision.first, second=decision.second,
                   first_exit=runs[decision.first, 0]["exit_status"], escalated=int(decision.second is not None))
        for policy, action in attempts(decision).items():
            row[policy] = runs[action[-1]]["resolved"]
            logged = [usages.get(tuple(runs[run]["location"]), {}) for run in action]
            for resource in RESOURCES:
                spend = [usage.get(resource) for usage in logged]
                row[f"{policy}_{resource}"] = sum(spend) if None not in spend else None
        yield row


def interval(rows, values):
    groups = defaultdict(lambda: [0, 0])
    for row, value in zip(rows, values):
        stats = groups[row["repo"]]
        stats[0] += value
        stats[1] += 1
    if len(groups) < 2:
        return None
    rng = random.Random(SEED)
    groups = list(groups.values())
    samples = []
    for _ in range(5000):
        sample = rng.choices(groups, k=len(groups))
        samples.append(sum(total for total, _ in sample) / sum(n for _, n in sample))
    samples.sort()
    return [samples[125], samples[4874]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cost-mib", type=int, default=48, choices=range(0, 65), metavar="0..64",
                        help="Max HF trajectory range MiB for paired cost accounting (0 skips; default 48)")
    args = parser.parse_args()
    rows, metadata_bytes = load_metadata()
    panel, families, exclusions = build_panel(rows)
    decisions = replay(panel, families)
    usages, cost_source = collect_usage(panel, decisions, args.cost_mib * 1024 ** 2)
    results = list(score(panel, decisions, usages))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "swe_per_issue.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    n = len(results)
    escalations = sum(row["escalated"] for row in results)
    matched = {resource: [row for row in results if all(
        row[f"{policy}_{resource}"] is not None for policy in POLICIES)] for resource in RESOURCES}
    summary = {
        "data": {"dataset": DATASET, "url": f"https://huggingface.co/datasets/{DATASET}/tree/{REVISION}",
                 "revision": REVISION, "config": SUBSET, "split": "train",
                 "shards": list(SHARDS), "columns": list(COLUMNS), "scaffold": "swelike",
                 "run_indexes": [0, 1], "source_rows": len(rows), "eligible_rows": sum(map(len, panel.values())),
                 "metadata_range_bytes": metadata_bytes, "exclusions": dict(exclusions), "families": families},
        "method": {
            "first": "Best run-0 training accuracy, config-id tie break. Whole target repository excluded.",
            "route": "Condition on language and observed first scaffold exit status, shrunk by eight pooled training issues/failures. Among other-provider candidates with positive estimated net replacement gain, choose highest first-failure recovery. Tie break by net gain then config ID.",
            "retry": "Same exact trigger as adaptive; repeats first agent in independent run 1, matching issue and attempt budget.",
            "score": "Single uses run 0. Both two-attempt policies submit run 1 on the shared trigger, else keep run 0. No best-of-two/oracle or held-out labels in routing.",
            "uncertainty": "95% percentile intervals from 5,000 paired repository-cluster bootstrap draws over fixed out-of-fold predictions (issue-weighted, seed 13).",
            "limitations": "Offline replay of published test grades, not new agent or benchmark execution. Second attempts restart independently without first patch or conversation. No trace content or test outcomes used as routing inputs. Same-trigger retry isolates the second action; it is not independently optimized.",
            "transfer": "Metadata projection coalesces adjacent small column chunks. Cost is embedded in trajectory strings: selected column chunks are read to extract usage only; prompts, code, and traces are neither saved nor executed.",
        },
        "issues": n, "repositories": len({row["repo"] for row in results}),
        "issues_by_language": dict(Counter(row["language"] for row in results)),
        "first_agents": dict(Counter(row["first"] for row in results)),
        "first_exit_statuses": dict(Counter(row["first_exit"] for row in results)),
        "escalations": escalations,
        "escalations_by_language": dict(Counter(row["language"] for row in results if row["escalated"])),
        "escalation_agents": dict(Counter(row["second"] for row in results if row["escalated"])),
        "policies": {}, "paired": {},
        "cost": {
            **cost_source, "requested_usage_rows": len(usages),
            "fields": {"usd": "trajectory.usage.cost_usd", "tokens": "trajectory.usage.tokens.total"},
            "observed_usage_rows": {key: sum(key in usage for usage in usages.values()) for key in RESOURCES},
            "complete_paired_issues": {key: len(sample) for key, sample in matched.items()},
            "complete_paired_repos": {key: len({row["repo"] for row in sample}) for key, sample in matched.items()},
            "sampling": "Rank issues in seeded random order; stop before next issue's required trajectory chunks exceed byte budget. No missing usage imputed. Each metric compares its complete matched subset; attempt counts cover all issues.",
            "token_caveat": "Harness-reported token accounting varies by provider. Not dollars or normalized compute.",
        },
    }
    for policy in POLICIES:
        outcomes = [row[policy] for row in results]
        resolved = sum(outcomes)
        summary["policies"][policy] = {
            "resolved": resolved, "rate": resolved / n, "ci95": interval(results, outcomes),
            "attempts": n if policy == "single" else n + escalations,
            "mean_usage_matched_subset": {
                key: sum(row[f"{policy}_{key}"] for row in sample) / len(sample) if sample else None
                for key, sample in matched.items()},
        }
    for a, b in (("retry", "single"), ("adaptive", "single"), ("adaptive", "retry")):
        deltas = [row[a] - row[b] for row in results]
        counts = Counter(deltas)
        paired = {"wins": counts[1], "losses": counts[-1], "ties": counts[0],
                  "rate_delta": sum(deltas) / n, "ci95": interval(results, deltas), "usage_matched_subset": {}}
        for key, sample in matched.items():
            spend = [row[f"{a}_{key}"] - row[f"{b}_{key}"] for row in sample]
            paired["usage_matched_subset"][key] = {
                "mean_delta": sum(spend) / len(spend) if spend else None, "ci95": interval(sample, spend)}
        summary["paired"][f"{a}_minus_{b}"] = paired
    text = json.dumps(summary, indent=2, ensure_ascii=True)
    (args.output / "swe_summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
