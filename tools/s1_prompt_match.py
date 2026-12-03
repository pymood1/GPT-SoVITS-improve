"""Pre-outcome metadata feasibility for a speaker-matched prompt study."""
import hashlib
import json
import math
from collections import Counter

from tools.s1_cv22_short_real_inventory import norm

SEED = 20261203
MIN_PAIRED = 8
MIN_SEC, MAX_SEC = 3.05, 4.85
MAX_DURATION_DIFFERENCE = .35
MAX_PHONE_RATIO = 1.25


def _key(*items):
    return hashlib.sha256(json.dumps(items, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def plan_pairs(targets, audit, calibration):
    """No ASR or synthesis scores. IDs and manifest stay private."""
    if not 1 <= len(targets) <= 16:
        raise ValueError("Expected one locked small panel")
    for pool in (targets, audit, calibration):
        if len({r["id"] for r in pool}) != len(pool):
            raise ValueError("Duplicate clip identity")
        for r in pool:
            if not norm(r["text"]) or not r["speaker_id"] or not r["id"]:
                raise ValueError("Malformed row identity")
    if len({r["speaker_id"] for r in targets}) != len(targets):
        raise ValueError("Expected one target per audit speaker")
    if {r["speaker_id"] for r in targets + audit} & {r["speaker_id"] for r in calibration}:
        raise ValueError("Calibration speaker overlaps audit")
    if {r["id"] for r in targets + audit} & {r["id"] for r in calibration}:
        raise ValueError("Calibration identity overlaps audit")
    target_ids = {r["id"] for r in targets}
    target_texts = {norm(r["text"]) for r in targets}

    def available(r):
        return (r["id"] not in target_ids and norm(r["text"]) not in target_texts
                and math.isfinite(r["decoded_seconds"]) and MIN_SEC <= r["decoded_seconds"] <= MAX_SEC
                and type(r["phone_count"]) is int and r["phone_count"] > 0)

    audit, calibration = ([r for r in pool if available(r)] for pool in (audit, calibration))
    prompt_texts = [norm(r["text"]) for r in audit + calibration]
    if len(set(prompt_texts)) != len(prompt_texts):
        raise ValueError("Expected unique normalized eligible prompt texts")
    options = {}
    misses = Counter()
    for target in targets:
        same = [r for r in audit if r["speaker_id"] == target["speaker_id"]]
        if not same:
            misses["no_same_speaker_prompt"] += 1
            continue
        matches = []
        for a in same:
            for b in calibration:
                if norm(a["text"]) == norm(b["text"]):
                    continue
                duration = abs(a["decoded_seconds"] - b["decoded_seconds"])
                phones = max(a["phone_count"], b["phone_count"]) / min(a["phone_count"], b["phone_count"])
                if duration <= MAX_DURATION_DIFFERENCE and phones <= MAX_PHONE_RATIO:
                    matches.append((duration, phones, _key(SEED,target["id"],a["id"],b["id"]),a,b))
        options[target["id"]] = sorted(matches, key=lambda x: x[:3])
    # With unique prompt texts and unique target speakers, the only shared
    # resource is the cross speaker. Keep each edge's best deterministic clip pair.
    edges = {}
    for target, matches in options.items():
        edges[target] = {}
        for item in matches:
            edges[target].setdefault(item[-1]["speaker_id"], item)

    owners = {}

    def augment(target, seen):
        # Prefer a free speaker to reshuffling previously successful cases.
        for speaker in edges[target]:
            if speaker not in seen and speaker not in owners:
                owners[speaker] = target
                return True
        for speaker in edges[target]:
            if speaker in seen:
                continue
            seen.add(speaker)
            if augment(owners[speaker], seen):
                owners[speaker] = target
                return True
        return False

    for target in sorted(edges, key=lambda k: (len(edges[k]), k)):
        if not augment(target, set()):
            misses["no_matched_cross"] += 1

    pairs = []
    for speaker, target in owners.items():
        dur, phones, _, a, b = edges[target][speaker]
        pairs.append(dict(target_id=target, same_id=a["id"], cross_id=b["id"],
                          duration_difference=dur, phone_ratio=phones))
    pairs.sort(key=lambda r:r["target_id"])
    return dict(pairs=pairs, omissions=dict(misses), enough_for_pilot=len(pairs)>=MIN_PAIRED,
                tested_targets=len(targets), pair_manifest_sha256=_key(SEED,pairs))
