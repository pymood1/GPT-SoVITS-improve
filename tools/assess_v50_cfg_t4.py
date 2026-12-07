"""Interpret the pinned two-text T4 CFG lab receipt without overclaiming.

This is a sizing/replication gate, not a significance test or release check.
"""
import argparse
import json
import re
from pathlib import Path

if __package__:
    from .kaggle_s1_stock_v5dev_exact_v50 import CFG_PROFILE, validate_cfg_receipt
else:
    from kaggle_s1_stock_v5dev_exact_v50 import CFG_PROFILE, validate_cfg_receipt

PILOT_RUNTIME = "7074c439a2964c01abe8605eff19d818238015ad"
MIN_PAIRED_MS = 200.0
MIN_PAIRED_FRACTION = 0.05
CASE_LABELS = ("short", "medium")


def assess(receipt, *, pinned_worker):
    if (re.fullmatch(r"[0-9a-f]{40}", pinned_worker) is None
            or not isinstance(receipt,dict) or receipt.get("status") != "completed"
            or receipt.get("stage") != "finished" or receipt.get("training_performed") is not False
            or receipt.get("profile") != CFG_PROFILE or receipt.get("code_sha") != pinned_worker
            or receipt.get("speed_code_sha") != PILOT_RUNTIME
            or type(receipt.get("probe_exit_code")) is not int or receipt["probe_exit_code"] != 0
            or type(receipt.get("logical_gpu_count")) is not int or receipt["logical_gpu_count"] != 1
            or type(receipt.get("host_t4_count")) is not int or not 1 <= receipt["host_t4_count"] <= 2
            or type(receipt.get("host_gpu_count")) is not int
            or receipt["host_gpu_count"] != receipt["host_t4_count"]):
        raise ValueError("Unverified T4 CFG worker, runtime or outcome")
    result = validate_cfg_receipt(receipt["cfg_comparison"])
    if result["status"] != "completed":
        raise ValueError("No valid native PCM comparison")
    outputs = {}
    for key in CASE_LABELS:
        r = result["results"][key]
        # There are exactly three seed-pair scalars, so min/median/max
        # reconstruct their sorted multiset, not seed order or identity.
        difference = [r[n] for n in ("min_savings_ms", "paired_savings_ms", "max_savings_ms")]
        if sum(x > 0 for x in difference) != r["faster_pairs"]:
            raise ValueError("Timing signs disagree with seed-pair receipt")
        baseline_ms = 1000 * r["stock_median_seconds"]
        threshold_ms = max(MIN_PAIRED_MS, MIN_PAIRED_FRACTION * baseline_ms)
        clearly_positive = difference[0] > 0 and difference[1] >= threshold_ms
        outputs[key] = dict(stock_median_seconds=r["stock_median_seconds"],
                            candidate_median_seconds=r["reuse_median_seconds"],
                            sorted_paired_differences_ms=difference,
                            paired_median_relative_to_stock_median_pct=100*difference[1]/baseline_ms,
                            speed_signal_threshold_ms=threshold_ms,
                            merits_replication=clearly_positive)
    all_pass = all(row["merits_replication"] for row in outputs.values())
    any_pass = any(row["merits_replication"] for row in outputs.values())
    label = ("replicate_both_not_a_release_decision" if all_pass
             else "workload_specific_signal_only" if any_pass
             else "no_clear_speed_signal")
    return dict(decision=label, verified_pcm_pairs=6, expected_target_count=2,
                primary_scope="one T4, one reference, three shared seeds, two texts",
                does_not_authorize_default=True, by_target=outputs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    p.add_argument("--worker",required=True)
    a = p.parse_args()
    print(json.dumps(assess(json.loads(a.receipt.read_text()),pinned_worker=a.worker),
                     indent=2,allow_nan=False))
