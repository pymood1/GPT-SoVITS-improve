"""Build a V36 scorer panel only from the exact, independently CPU-locked pairs."""
from collections import Counter
from hashlib import sha256

from tools.s1_real_token_fence import band
from tools.s1_v33_panel import _encode
from tools.s1_v36_reciprocal import LIMIT, SEED, _digest

V36_PAIR_MANIFEST = "cd080ed8024b458a89b644c103856cb1371b43d97d89425b5b132b7c90a54025"


def materialized_panel(observed, lock, *, expected_pair=V36_PAIR_MANIFEST):
    pairs = lock["pairs"]
    if (lock["pair_manifest_sha256"] != expected_pair or not lock["eligible"]
            or len(pairs) != LIMIT or _digest(SEED, pairs) != expected_pair):
        raise ValueError("V36 pair manifest did not match CPU preflight")
    by_id = {r["id"]: r for r in observed}
    if len(by_id) != len(observed):
        raise ValueError("Duplicate observed clip identity")

    def meta(i):
        row = by_id[i]
        return {k: row[k] for k in ("id", "text", "speaker_id", "phone_count")}

    cases = []
    for pair in pairs:
        for z in pair["cases"]:
            target = meta(z["target_id"])
            case = dict(case_id=f"v36-{len(cases)+1:02d}", pair_id=pair["pair_id"],
                        target=target, same_prompt=meta(z["same_prompt_id"]),
                        cross_prompt=meta(z["cross_prompt_id"]), render_seed=z["render_seed"],
                        phone_band=band(target["phone_count"]))
            cases.append(case)
    out = dict(seed=SEED, limit=2*LIMIT, cases=cases, pair_manifest_sha256=expected_pair,
               phone_bands=dict(Counter(c["phone_band"] for c in cases)), exclusions={})
    unit_map(out)
    out["manifest_sha256"] = sha256(_encode(out)).hexdigest()
    return out


def unit_map(panel):
    cases = panel["cases"]
    units = {}
    if len(cases) != 2*LIMIT:
        raise ValueError("Incorrect reciprocal case count")
    for i in range(LIMIT):
        a, b = cases[2*i:2*i+2]
        pair_id = f"v36-{i+1:02d}"
        case_ids = [f"v36-{2*i+1:02d}", f"v36-{2*i+2:02d}"]
        if ([a["case_id"], b["case_id"]] != case_ids
                or a["pair_id"] != pair_id or b["pair_id"] != pair_id
                or a["same_prompt"] != b["cross_prompt"] or b["same_prompt"] != a["cross_prompt"]
                or any(z["target"]["speaker_id"] != z["same_prompt"]["speaker_id"]
                       or z["target"]["speaker_id"] == z["cross_prompt"]["speaker_id"] for z in (a, b))):
            raise ValueError("Invalid reciprocal unit assignment")
        units[pair_id] = case_ids
    return units
