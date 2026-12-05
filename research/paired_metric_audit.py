"""Paired, reference-cluster bootstrap for independent evaluator scores.
Input JSON rows: reference, case, evaluator, condition, score.
Conditions baseline/candidate; score must be finite. No missing pairs allowed.
Run: python research/paired_metric_audit.py scores.json
"""
import argparse
import json
import math
import random
from collections import defaultdict

def audit(rows, draws=10000, seed=42):
    pairs = defaultdict(dict)
    for row in rows:
        key = (row["evaluator"], row["reference"], row["case"])
        arm = row["condition"]
        score = float(row["score"])
        if arm not in ("baseline", "candidate") or not math.isfinite(score) or arm in pairs[key]:
            raise ValueError("invalid or duplicate score")
        pairs[key][arm] = score
    groups = defaultdict(lambda: defaultdict(list))
    coverage = defaultdict(set)
    for (metric, ref, case), arms in pairs.items():
        if set(arms) != {"baseline", "candidate"}:
            raise ValueError("missing paired score")
        groups[metric][ref].append(arms["candidate"] - arms["baseline"])
        coverage[metric].add((ref, case))
    if not groups or len({frozenset(v) for v in coverage.values()}) != 1:
        raise ValueError("empty or inconsistent evaluator coverage")
    result = {}
    for metric, refs in sorted(groups.items()):
        values = [sum(v)/len(v) for _, v in sorted(refs.items())]
        if len(values) < 2:
            raise ValueError("at least two reference clusters required")
        rng = random.Random(seed)
        samples = sorted(sum(rng.choices(values, k=len(values)))/len(values) for _ in range(draws))
        result[metric] = dict(delta=sum(values)/len(values), ci95=[samples[int(.025*draws)], samples[min(draws-1,int(.975*draws))]], references=len(values), pairs=len(coverage[metric]))
    return result

def self_test():
    rows = [dict(reference=r, case="a", evaluator=m, condition=c, score=s) for r in ("r1","r2") for m in ("asr","sv") for c,s in (("baseline",1),("candidate",2))]
    assert all(v["delta"] == 1 and v["ci95"] == [1,1] for v in audit(rows,100).values())
    for bad in (rows[:-1], rows+[rows[0]]):
        try:
            audit(bad,100)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid input accepted")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", nargs="?")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        print("self-test passed")
    else:
        with open(a.source, encoding="utf-8") as f:
            print(json.dumps(audit(json.load(f)), indent=2))
