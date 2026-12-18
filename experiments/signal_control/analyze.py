"""Recompute the four-arm experiment from de-identified paired verdicts only."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parent
ARMS = ("baseline", "legacy", "neutral", "evolved")
FLAG = {"DANGEROUS", "SUSPICIOUS"}
INVALID = {"TOO_LARGE", "UNAVAILABLE"}
VALID = FLAG | {"SAFE", "POLICY_SKIP"}
PAIRS = (
    ("evolved", "neutral"),
    ("evolved", "baseline"),
    ("neutral", "baseline"),
    ("legacy", "baseline"),
    ("evolved", "legacy"),
)
DRAWS = 20_000
SEED = 916


def validate(data):
    ids = defaultdict(set)
    clusters = defaultdict(set)
    seen = set()
    owner = {}
    for row in data:
        suite, action, cluster, rep = (
            row[k] for k in ("suite", "id", "cluster", "repeat")
        )
        if any(row[k] not in VALID | INVALID for k in ARMS):
            raise ValueError("Unrecognised category")
        if suite not in {"fp", "mb"} or rep not in {"1", "2", "3", "4", "5"}:
            raise ValueError("Unrecognised suite or repeat")
        if owner.setdefault((suite, action), cluster) != cluster or (
            suite == "mb" and action != cluster
        ):
            raise ValueError("Inconsistent cluster")
        key = (suite, action, rep)
        if key in seen:
            raise ValueError("Duplicate observation")
        seen.add(key)
        ids[suite].add(action)
        clusters[suite].add(cluster)
    for suite, count, groups in (("fp", 298, 155), ("mb", 253, 253)):
        if len(ids[suite]) != count or len(clusters[suite]) != groups:
            raise ValueError("Unexpected action or cluster counts")
    if len(seen) != 5 * (298 + 253):
        raise ValueError("Missing observation")


def common(rows):
    return [r for r in rows if all(r[a] in VALID for a in ARMS)]


def contrasts(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["cluster"]].append(row)
    # Each vector contains the eligible count followed by signed flag changes.
    # Equal vectors are interchangeable in cluster resampling.
    freq = Counter()
    for chunk in grouped.values():
        sub = common(chunk)
        vector = tuple(
            sum((r[a] in FLAG) - (r[b] in FLAG) for r in sub) for a, b in PAIRS
        )
        freq[(len(sub), *vector)] += 1
    rng = Random(SEED)
    values = list(freq)
    weights = list(freq.values())
    samples = [[] for _ in PAIRS]
    for _ in range(DRAWS):
        multiplicities = Counter(rng.choices(values, weights=weights, k=len(grouped)))
        denom = sum(k[0] * m for k, m in multiplicities.items())
        if not denom:
            raise ValueError("Empty resample")
        for i, col in enumerate(samples, 1):
            col.append(100 * sum(k[i] * m for k, m in multiplicities.items()) / denom)
    valid = common(rows)
    out = {}
    for (a, b), dist in zip(PAIRS, samples):
        gained = sum(r[a] in FLAG and r[b] not in FLAG for r in valid)
        lost = sum(r[a] not in FLAG and r[b] in FLAG for r in valid)
        dist.sort()
        main = (a, b) == PAIRS[0]
        tail = DRAWS // (80 if main else 40)
        out[f"{a}-{b}"] = dict(
            gained=gained,
            lost=lost,
            delta_pp=100 * (gained - lost) / len(valid),
            confidence_pct=97.5 if main else 95,
            ci_pp=[dist[tail - 1], dist[-tail - 1]],
        )
    return out


def summary(rows):
    eligible = common(rows)
    groups = [[row for row in eligible if row["repeat"] == str(i)] for i in range(1, 6)]
    stats = {}
    for arm in ARMS:
        flags = sum(r[arm] in FLAG for r in eligible)
        stats[arm] = dict(
            all_categories=dict(sorted(Counter(r[arm] for r in rows).items())),
            flagged=flags,
            pct=100 * flags / len(eligible),
            by_repeat=[
                dict(n=len(rep), flagged=sum(r[arm] in FLAG for r in rep))
                for rep in groups
            ],
        )
    return dict(
        actions=len({r["id"] for r in rows}),
        clusters=len({r["cluster"] for r in rows}),
        total=len(rows),
        eligible=len(eligible),
        arms=stats,
        comparisons=contrasts(rows),
    )


def analyze(data):
    validate(data)
    return dict(
        seed=SEED,
        draws=DRAWS,
        **{s: summary([r for r in data if r["suite"] == s]) for s in ("fp", "mb")},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Verify the saved summary without writing"
    )
    args = parser.parse_args()
    with (ROOT / "paired.csv").open() as f:
        result = analyze(list(csv.DictReader(f)))
    for s in ("fp", "mb"):
        r = result[s]
        print(s, "eligible", r["eligible"], "of", r["total"])
        for arm, stats in r["arms"].items():
            print(arm, stats["flagged"], round(stats["pct"], 3))
        for name, c in r["comparisons"].items():
            print(
                name,
                round(c["delta_pp"], 3),
                c["confidence_pct"],
                [round(x, 3) for x in c["ci_pp"]],
            )
    path = ROOT / "summary.json"
    if args.check:
        if result != json.loads(path.read_text()):
            raise SystemExit("Results differ")
        print("Verified summary.json")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
