"""Lock an independent same-speaker phone-overlap challenge without synthesis."""
import argparse
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
import json
import math
import os
from pathlib import Path

from tools.s1_cv22_short_real_inventory import REVISION, norm
from tools.s1_prompt_match import MAX_SEC, MIN_SEC
from tools.s1_v36_feasibility import fresh_pool, measure, observed_lock
from tools.s1_v36_reciprocal import SHA256, _digest

SEED, LIMIT = 20261205, 8
MIN_COVERAGE_GAP = Fraction(1, 10)
MAX_DURATION_GAP = 1.0


def bigrams(ids):
    return {(a, b) for a, b in zip(ids, ids[1:]) if a is not None and b is not None}


def coverage(target, reference):
    t = bigrams(target)
    return Fraction(len(t & bigrams(reference)), len(t)) if t else Fraction(0)


def choose(rows, *, blocked_speakers, blocked_texts, blocked_pcm):
    blocked_t = {norm(t) for t in blocked_texts}
    groups = defaultdict(list)
    seen = set()
    for r in rows:
        i, sp, t = [r[k] for k in ("id", "speaker_id", "text")]
        p, a, b = [r[k] for k in ("pcm_sha256", "seconds", "decoded_seconds")]
        if any(not isinstance(x, str) or not x.strip() for x in (i, sp, t)) or i in seen:
            raise ValueError("Invalid or repeated observed row")
        seen.add(i)
        if not isinstance(p, str) or not SHA256.fullmatch(p) or not all(
            type(x) in (int, float) and math.isfinite(x) and x > 0 for x in (a, b)
        ):
            raise ValueError("Invalid decoded observation")
        n = norm(t)
        if (sp in blocked_speakers or n in blocked_t or p in blocked_pcm or not n
                or not .8 <= a <= 4.5 or not .75 <= b <= 4.75 or abs(a - b) > .35
                or not bigrams(r["phone_ids"])):
            continue
        groups[sp].append(dict(r, normalized=n))

    def unique(clips):
        return all(len({r[k] for r in clips}) == len(clips) for k in ("id", "normalized", "pcm_sha256"))

    def candidates(group):
        refs = [r for r in group if 3.2 <= r["seconds"] <= 4.5
                and MIN_SEC <= r["decoded_seconds"] <= MAX_SEC]
        for target in sorted(group, key=lambda r: _digest(SEED, "target", r["id"])):
            opts = [r for r in refs if unique((target, r))]
            if len(opts) < 2:
                continue
            base = min(opts, key=lambda r: _digest(SEED, "reference", target["id"], r["id"]))
            same_length = [r for r in opts if unique((target, base, r)) and
                           abs(base["decoded_seconds"] - r["decoded_seconds"]) <= MAX_DURATION_GAP]
            if not same_length:
                continue
            high = min(same_length, key=lambda r: (-coverage(target["phone_ids"], r["phone_ids"]),
                                                  _digest(SEED, "tie", r["id"])))
            if coverage(target["phone_ids"], high["phone_ids"]) - coverage(
                    target["phone_ids"], base["phone_ids"]) >= MIN_COVERAGE_GAP:
                yield target, base, high

    possible = {sp: options for sp, group in groups.items() if (options := list(candidates(group)))}
    best = []
    for sweep in range(8):
        selected, used_t, used_pcm = [], set(), set()
        for sp in sorted(possible, key=lambda x: (len(possible[x]), _digest(SEED, sweep, x))):
            for triple in possible[sp]:
                if any(x["normalized"] in used_t or x["pcm_sha256"] in used_pcm for x in triple):
                    continue
                selected.append(tuple(x["id"] for x in triple))
                used_t.update(x["normalized"] for x in triple)
                used_pcm.update(x["pcm_sha256"] for x in triple)
                break
            if len(selected) == LIMIT:
                break
        if len(selected) > len(best):
            best = selected
        if len(best) == LIMIT:
            break
    units = [dict(case_id=f"v37-{i:02d}", target_id=t, baseline_id=b, higher_overlap_id=h,
                  render_seed=SEED+i) for i, (t, b, h) in enumerate(sorted(best), 1)]
    return dict(units=units, local_candidate_speakers=len(possible), eligible=len(units) == LIMIT,
                manifest_sha256=_digest(SEED, units))


def public_report(plan, *, measured_rows, old_v36_speakers):
    return dict(status="completed", corpus_revision=REVISION, measured_rows=measured_rows,
                excluded_v36_speakers=old_v36_speakers, units=len(plan["units"]), minimum_units=LIMIT,
                local_candidate_speakers=plan["local_candidate_speakers"],
                manifest_sha256=plan["manifest_sha256"], enough_for_pilot=plan["eligible"],
                synthesis_performed=False, training_performed=False)


def select_frontend(loaded_frontend, isolated_loader):
    """The isolation loader is only valid before the TTS package is imported."""
    return loaded_frontend if loaded_frontend is not None else isolated_loader()


def prepare(meta, *, loaded_frontend=None):
    import torch
    from text.symbols2 import pu_symbols, symbols
    from tools.s1_cv22_audio_preflight import download
    from tools.s1_v35_feasibility import frontend_class
    from tools.s1_v36_panel import V36_PAIR_MANIFEST
    from tools.s1_waveform_frontend import ensure_worker_nltk

    cls = select_frontend(loaded_frontend,
                          lambda: frontend_class(Path(__file__).resolve().parents[1] / "GPT_SoVITS"))
    ensure_worker_nltk()
    front = cls(None, None, torch.device("cpu"), use_multilingual_bert=False, is_half=False)
    ignore = {symbols.index(x) for x in (*pu_symbols, "_") if x in symbols}
    cache = {}

    def count(text):
        if text not in cache:
            ids, bert, _ = front.segment_and_extract_feature_for_text(text, "all_ko", "v5dev")
            if not ids or tuple(bert.shape) != (1024, len(ids)) or torch.count_nonzero(bert).item():
                raise ValueError("Unexpected Korean frontend behavior")
            cache[text] = tuple(map(int, ids))
        return len(cache[text])

    rows, earlier, private = fresh_pool(meta)
    audio = download(rows)
    with torch.inference_mode():
        observed = measure(rows, audio, count)
    old_lock = observed_lock(observed, earlier, private)
    if not old_lock["eligible"] or old_lock["pair_manifest_sha256"] != V36_PAIR_MANIFEST:
        raise ValueError("V36 exclusion manifest did not reproduce")
    exclusive_ids = {case[k] for p in old_lock["pairs"] for case in p["cases"]
                     for k in ("target_id", "same_prompt_id", "cross_prompt_id")}
    old = [r for r in observed if r["id"] in exclusive_ids]
    old_speakers = {r["speaker_id"] for r in old}
    if len(old_speakers) != 16 or len(old) != 32:
        raise ValueError("Incomplete V36 exclusions")

    for r in observed:
        t = r["text"]
        if t[-1] not in ".!?。！？":
            t += "."
        r["phone_ids"] = tuple(None if x in ignore else x for x in cache[t])
    plan = choose(observed, blocked_speakers=old_speakers | {r["speaker_id"] for r in earlier},
                  blocked_texts=set(private) | {r["text"] for r in old + list(earlier)},
                  blocked_pcm={r["pcm_sha256"] for r in old})
    return observed, audio, plan, len(old_speakers)


def run(meta):
    observed, _, plan, old_count = prepare(meta)
    return public_report(plan, measured_rows=len(observed), old_v36_speakers=old_count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_manifest_root", type=Path)
    args = parser.parse_args()
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            result = run(args.private_manifest_root)
        print(json.dumps(result, allow_nan=False, sort_keys=True))
    except Exception as exc:
        raise SystemExit(f"V37 feasibility failed ({type(exc).__name__}); no report") from None
