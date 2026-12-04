"""Compute both paired main-effect paths, not a new release gate."""
from math import isclose

from tools.s1_v38_boundary import CELLS

ARMS = ("raw", *CELLS)
COUNTERFACTUALS = {
    "s1_at_s2_base": ("s1_base_s2_base", "s1_high_s2_base"),
    "s1_at_s2_high": ("s1_base_s2_high", "s1_high_s2_high"),
    "s2_at_s1_base": ("s1_base_s2_base", "s1_base_s2_high"),
    "s2_at_s1_high": ("s1_high_s2_base", "s1_high_s2_high"),
}
CASE_IDS = tuple(f"v37-{k:02d}" for k in range(1, 9))
NAMES = ("whisper", "xlsr")
V37_PANEL_SHA = "7f1f47cf98ce92bd523a94e6f7cd8341d6e55875de100d4eaaeb413cbc02d2cc"


def analyze(summary, *, case_ids=CASE_IDS):
    if tuple(case_ids) not in (CASE_IDS,tuple(f"v39-{i:02d}" for i in range(1,9))):
        raise ValueError("Unexpected frozen eight-case factorial panel")
    if summary["cross_asr_denominator_mismatches"] or set(summary["recognizers"]) != set(NAMES):
        raise ValueError("V38 requires both complete pinned recognizers")
    output = {}
    n0 = None
    for name in NAMES:
        data = summary["recognizers"][name]
        n = data["reference_counts"]
        if (set(n) != set(case_ids) or any(type(k) is not int or k < 1 for k in n.values())
                or data["coverage"] != dict.fromkeys(ARMS, len(case_ids)) or set(data["arms"]) != set(ARMS)):
            raise ValueError("Unexpected V38 paired score coverage")
        if n0 is None:
            n0 = n
        elif n0 != n:
            raise ValueError("V38 recognizer character count mismatch")
        denom = sum(n.values())
        micro = {a: data["arms"][a]["micro_cer"] for a in ARMS}
        totals = {a: round(v*denom) for a,v in micro.items()}
        if any(not isclose(v*denom, totals[a], rel_tol=0, abs_tol=1e-6) for a,v in micro.items()):
            raise ValueError("Invalid V38 edit total")
        # Existing scorer publishes adjacent case deltas. Reconstruct each
        # arm's exact edit difference versus raw, then use arbitrary contrasts.
        rel = {"raw": dict.fromkeys(case_ids,0)}
        for before, after in zip(ARMS,ARMS[1:]):
            raw = data["pairs"][f"{before}_to_{after}"]["case_delta_cer"]
            if set(raw) != set(case_ids):
                raise ValueError("Incomplete V38 edit deltas")
            ds = {k: round(raw[k]*n[k]) for k in case_ids}
            if (any(not isclose(raw[k]*n[k], ds[k], rel_tol=0, abs_tol=1e-6) for k in case_ids)
                    or sum(ds.values()) != totals[after]-totals[before]):
                raise ValueError("Inconsistent V38 edit deltas")
            rel[after] = {k: rel[before][k]+ds[k] for k in case_ids}

        paths = {name: {k: rel[b][k]-rel[a][k] for k in case_ids}
                 for name,(a,b) in COUNTERFACTUALS.items()}
        paths["interaction"] = {k: paths["s1_at_s2_high"][k]-paths["s1_at_s2_base"][k]
                                for k in case_ids}
        def aggregate(d):
            total = sum(d.values())
            omitted = [total-h for h in d.values()]
            return dict(delta_edits=total, micro_cer_delta=total/denom, case_delta_edits=d,
                        leave_one_speaker_out_edits=[min(omitted),max(omitted)])
        output[name] = dict(characters=denom, total_edits=totals,
                            contrasts={key: aggregate(d) for key,d in paths.items()})

    directions = {}
    for axis in COUNTERFACTUALS:
        a,b = (output[k]["contrasts"][axis]["case_delta_edits"] for k in NAMES)
        pairs = [(a[k],b[k]) for k in case_ids]
        directions[axis] = dict(both_improved=sum(i<0 and j<0 for i,j in pairs),
                                both_worsened=sum(i>0 and j>0 for i,j in pairs),
                                opposite=sum(i*j<0 for i,j in pairs),
                                both_tied=sum(i==j==0 for i,j in pairs))
    return dict(by_recognizer=output, cross_recognizer_directions=directions, production_approved=False)
