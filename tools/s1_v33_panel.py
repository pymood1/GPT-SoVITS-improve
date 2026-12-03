"""Lock the V33 diagnostic panel before any rendering or recognition."""
import hashlib
import json
from collections import Counter, defaultdict

from tools.s1_cv22_short_real_inventory import norm
from tools.s1_real_token_fence import BANDS, band, q

SEED = 20261203
BAND_ORDER = {name: i for i, (name, _, _) in enumerate(BANDS)}
FIELDS = ("id", "speaker_id", "text", "phone_count")


def _encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def _digest(*parts):
    return hashlib.sha256(_encode(parts)).hexdigest()


def freeze_panel(calibration, audit, *, limit=16):
    """Use frontend phone counts, not outcomes. Result contains private utterance metadata."""
    if type(limit) is not int or not 1 <= limit <= 16:
        raise ValueError("Panel limit must be 1..16")
    cal, aud = ([{k: row.get(k) for k in FIELDS} for row in rows]
                for rows in (calibration, audit))
    if not cal or not aud:
        raise ValueError("Missing calibration or audit rows")
    ids = set()
    for row in cal + aud:
        if any(not isinstance(row[k], str) or not row[k].strip() for k in FIELDS[:3]):
            raise ValueError("Missing clip ID, speaker ID, or text")
        if row["id"] in ids or not norm(row["text"]):
            raise ValueError("Duplicate clip ID or empty normalized text")
        ids.add(row["id"])
        if type(row["phone_count"]) is not int or not 1 <= row["phone_count"] <= BANDS[-1][2]:
            raise ValueError("Invalid frontend phone count")
    cal_speakers = {r["speaker_id"] for r in cal}
    cal_texts = {norm(r["text"]) for r in cal}
    aud_texts = Counter(norm(r["text"]) for r in aud)
    counts, exclusions = Counter(), Counter()
    pool = defaultdict(list)
    for row in aud:
        txt = norm(row["text"])
        if row["speaker_id"] in cal_speakers:
            exclusions["cal_speaker"] += 1
        elif txt in cal_texts:
            exclusions["cal_text"] += 1
        elif aud_texts[txt] > 1:
            exclusions["audit_text_duplicate"] += 1
        else:
            pool[band(row["phone_count"])].append(row)
    if not pool:
        raise ValueError("No isolated audit candidates")
    for b, rows in pool.items():
        rows.sort(key=lambda r: _digest(SEED, "target", b, r["id"]))
    cases, used_speakers = [], set()
    while len(cases) < limit:
        remaining = {b: [r for r in rows if r["speaker_id"] not in used_speakers]
                     for b, rows in pool.items()}
        possible = [b for b, rows in remaining.items() if rows]
        if not possible:
            break
        b = min(possible, key=lambda v: (counts[v],
                len({r["speaker_id"] for r in remaining[v]}), BAND_ORDER[v]))
        target = remaining[b][0]
        prompt = min(cal, key=lambda r: _digest(SEED, "prompt", target["id"], r["id"]))
        ix = len(cases)
        cases.append(dict(case_id=f"v33-{ix + 1:02}", target=target, prompt=prompt, phone_band=b,
                          s1_seed=SEED + 2 * ix, render_seed=SEED + 2 * ix + 1))
        counts[b] += 1
        used_speakers.add(target["speaker_id"])
    manifest = dict(seed=SEED, limit=limit, cases=cases, phone_bands=dict(counts),
                    exclusions=dict(exclusions))
    manifest["manifest_sha256"] = hashlib.sha256(_encode(manifest)).hexdigest()
    return manifest


ARMS = ("raw", "oracle", "native")


def summarize_asr(panel, scores, *, arms=ARMS):
    """Summarize one pinned recognizer; never compute deltas on unmatched arms."""
    locked = {k: v for k, v in panel.items() if k != "manifest_sha256"}
    if hashlib.sha256(_encode(locked)).hexdigest() != panel.get("manifest_sha256"):
        raise ValueError("Panel digest mismatch")
    ids = [c["case_id"] for c in panel["cases"]]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Invalid locked case IDs")
    expected = {(i, arm) for i in ids for arm in arms}
    index = {}
    for row in scores:
        key = (row.get("case_id"), row.get("arm"))
        e, n = row.get("char_errors"), row.get("char_count")
        if key not in expected or key in index:
            raise ValueError("Unexpected or repeated case/arm")
        if type(e) is not int or type(n) is not int or e < 0 or n < 1:
            raise ValueError("Invalid CER counts")
        index[key] = e, n
    coverage = {arm: sum((i, arm) in index for i in ids) for arm in arms}
    if set(index) != expected:
        raise ValueError(f"Incomplete paired ASR coverage: {coverage}")
    counts = {}
    for i in ids:
        ns = {index[i, arm][1] for arm in arms}
        if len(ns) != 1:
            raise ValueError(f"Reference denominator mismatch: {i}")
        counts[i] = ns.pop()
    metrics, pairs = {}, {}
    for arm in arms:
        errors = [index[i, arm][0] for i in ids]
        ratios = [e / counts[i] for i, e in zip(ids, errors)]
        metrics[arm] = dict(micro_cer=sum(errors) / sum(counts.values()), p90_cer=q(ratios, .9),
                         catastrophic=sum(r >= .5 for r in ratios))
    for left, right in zip(arms, arms[1:]):
        ds = [(index[i, right][0] - index[i, left][0]) / counts[i] for i in ids]
        pairs[f"{left}_to_{right}"] = dict(mean_delta_cer=sum(ds) / len(ds),
            improved=sum(d < 0 for d in ds), tied=sum(d == 0 for d in ds),
            worsened=sum(d > 0 for d in ds), case_delta_cer=dict(zip(ids, ds)))
    return dict(coverage=coverage, arms=metrics, pairs=pairs, reference_counts=counts,
                manifest_sha256=panel["manifest_sha256"])
