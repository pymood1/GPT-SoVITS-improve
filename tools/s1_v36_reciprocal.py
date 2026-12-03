"""Pre-outcome balanced-reference replication; one analysis unit is two speakers."""
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from itertools import combinations

from tools.s1_cv22_short_real_inventory import norm
from tools.s1_prompt_match import MAX_DURATION_DIFFERENCE, MAX_PHONE_RATIO, MIN_SEC, MAX_SEC

SEED = 20261204
MIN_UNITS = 8
LIMIT = 8
SHA256 = re.compile(r"[a-f0-9]{64}")


def _digest(*args):
    return hashlib.sha256(json.dumps(args, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def freeze_pairs(rows, *, blocked_speakers, blocked_texts):
    """Each chosen reference occurs once as same-speaker and once as cross-speaker."""
    forbidden = {norm(t) for t in blocked_texts}
    speakers = defaultdict(list)
    ids = set()
    for item in rows:
        i, s, t = (item[k] for k in ("id", "speaker_id", "text"))
        if any(not isinstance(x, str) or not x.strip() for x in (i, s, t)) or i in ids:
            raise ValueError("Invalid or repeated clip identity")
        ids.add(i)
        if s in blocked_speakers or norm(t) in forbidden:
            continue
        sec, decoded, n = (item[k] for k in ("seconds", "decoded_seconds", "phone_count"))
        if (not all(type(x) in (int, float) and math.isfinite(x) and x > 0
                    for x in (sec, decoded)) or type(n) is not int or n < 1
                    or not isinstance(item["pcm_sha256"], str)
                    or not SHA256.fullmatch(item["pcm_sha256"])):
            raise ValueError("Invalid observed clip measurement")
        if not .8 <= sec <= 4.5 or not .75 <= decoded <= 4.75 or abs(sec - decoded) > .35:
            continue
        if norm(t):
            speakers[s].append(dict(item, normalized=norm(t)))
    groups = {k: sorted(v, key=lambda z: _digest(SEED, z["id"]))
              for k, v in speakers.items() if len({x["normalized"] for x in v}) >= 2}

    def ref_ok(x):
        return 3.2 <= x["seconds"] <= 4.5 and MIN_SEC <= x["decoded_seconds"] <= MAX_SEC

    def unique(items):
        return all(len({x[k] for x in items}) == len(items)
                   for k in ("id", "normalized", "pcm_sha256"))

    refs = {}
    for a, b in combinations(sorted(groups), 2):
        options = []
        for ra in filter(ref_ok, groups[a]):
            for rb in filter(ref_ok, groups[b]):
                d = abs(ra["decoded_seconds"] - rb["decoded_seconds"])
                ratio = max(ra["phone_count"], rb["phone_count"]) / min(ra["phone_count"], rb["phone_count"])
                if d <= MAX_DURATION_DIFFERENCE and ratio <= MAX_PHONE_RATIO and unique((ra, rb)):
                    options.append((d, ratio, _digest(SEED, ra["id"], rb["id"]), ra, rb))
        if options:
            refs[a, b] = sorted(options, key=lambda item: item[:3])

    degree = Counter(s for edge in refs for s in edge)
    best = []
    # A bounded deterministic search is a feasible lower bound, never a proof
    # that additional units are impossible. No scores are consumed.
    for sweep in range(8):
        selected, used_s, used_t, used_pcm = [], set(), set(), set()
        for a,b in sorted(refs, key=lambda e: (sum(degree[s] for s in e), _digest(SEED, sweep, *e))):
            if a in used_s or b in used_s:
                continue
            def unused(row):
                return row["normalized"] not in used_t and row["pcm_sha256"] not in used_pcm
            left = [r for r in groups[a] if unused(r)]
            right = [r for r in groups[b] if unused(r)]
            choice = next(((ra, rb, ta, tb)
                           for _, _, _, ra, rb in refs[a, b] if unused(ra) and unused(rb)
                           for ta in left for tb in right if unique((ra, rb, ta, tb))), None)
            if choice is None:
                continue
            ra, rb, ta, tb = choice
            used_s.update((a, b))
            used_t.update(r["normalized"] for r in choice)
            used_pcm.update(r["pcm_sha256"] for r in choice)
            selected.append((ta["id"], tb["id"], ra["id"], rb["id"]))
            if len(selected) == LIMIT:
                break
        if len(selected) > len(best):
            best = selected
        if len(best) == LIMIT:
            break
    pairs = []
    for i, (ta, tb, ra, rb) in enumerate(sorted(best), 1):
        pair = f"v36-{i:02d}"
        pairs.append(dict(pair_id=pair, cases=[
            dict(target_id=ta, same_prompt_id=ra, cross_prompt_id=rb, render_seed=SEED + 2*i),
            dict(target_id=tb, same_prompt_id=rb, cross_prompt_id=ra, render_seed=SEED + 2*i+1),
        ]))
    return dict(pairs=pairs, eligible=len(pairs) >= MIN_UNITS, min_units=MIN_UNITS,
                pair_manifest_sha256=_digest(SEED, pairs))
