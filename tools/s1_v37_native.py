"""Native GPT-SoVITS paired-reference rendering and predeclared screening rule."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from tools.s1_real_token_fence import band
from tools.s1_v33_panel import _encode
from tools.s1_v36_reciprocal import _digest
from tools.s1_v37_feasibility import SEED, LIMIT

ARMS = ("raw", "native_baseline", "native_higher_overlap")
LOCK_SHA = "5bfd037b973755654da540192ebcf0f52ae6cec0b1f06ab20e7763bd27fbb481"


def panel_from_lock(observed, plan):
    if (not plan["eligible"] or len(plan["units"]) != LIMIT
            or plan["manifest_sha256"] != LOCK_SHA or _digest(SEED, plan["units"]) != LOCK_SHA):
        raise ValueError("V37 CPU manifest lock did not reproduce")
    lookup = {r["id"]: r for r in observed}
    if len(lookup) != len(observed):
        raise ValueError("Duplicate V37 row IDs")
    def clip(i):
        return {k: lookup[i][k] for k in ("id", "speaker_id", "text", "phone_count")}
    cases = []
    used = set()
    for u in plan["units"]:
        t, b, h = [clip(u[k]) for k in ("target_id", "baseline_id", "higher_overlap_id")]
        if len({t["speaker_id"], b["speaker_id"], h["speaker_id"]}) != 1 or t["speaker_id"] in used:
            raise ValueError("Incorrect speaker assignment")
        used.add(t["speaker_id"])
        cases.append(dict(case_id=u["case_id"], render_seed=u["render_seed"], target=t,
                          baseline=b, higher_overlap=h, phone_band=band(t["phone_count"])))
    out = dict(seed=SEED, cases=cases, limit=LIMIT, selection_manifest_sha256=LOCK_SHA,
               phone_bands=dict(Counter(c["phone_band"] for c in cases)), exclusions={})
    out["manifest_sha256"] = sha256(_encode(out)).hexdigest()
    return out


def native_pcm(engine, case, reference, path):
    """Single unmodified native request. Return raw PCM for the fidelity guard."""
    request = dict(text=case["target"]["text"], text_lang="all_ko", prompt_lang="all_ko",
                   seed=case["render_seed"], batch_size=1, split_bucket=False, parallel_infer=False,
                   use_cuda_graph=False, use_flash_attention=False, text_split_method="cut0",
                   sample_steps=32, cfg_rate=1.30, streaming_mode=False, return_fragment=False,
                   ref_audio_path=str(path), prompt_text=reference["text"])
    renders = list(engine.run(request))
    if len(renders) != 1:
        raise ValueError("Native inference returned an unexpected number of chunks")
    sr, wave = renders[0]
    x = np.asarray(wave)
    if (int(sr) != 48000 or x.dtype != np.int16 or x.ndim != 1
            or not 4800 <= x.size <= 30*48000 or not np.any(x)):
        raise ValueError("Native inference did not return one valid 48kHz waveform")
    return int(sr), x


def native_pair(engine, case, paths):
    """Use built-in S1/S2 inference; the reference audio and transcript alone vary."""
    refs = [case["baseline"], case["higher_overlap"]]
    if Path(paths[refs[0]["id"]]).resolve() == Path(paths[refs[1]["id"]]).resolve():
        raise ValueError("Duplicate native reference path")
    result = {}
    for arm, ref in zip(ARMS[1:], refs):
        sr, x = native_pcm(engine, case, ref, paths[ref["id"]])
        result[arm] = (x.astype(np.float32) / 32768.0, sr)
    return result


def decision(scoring):
    if scoring["cross_asr_denominator_mismatches"] or set(scoring["recognizers"]) != {"whisper", "xlsr"}:
        raise ValueError("Mismatched V37 ASR reference denominators")
    left, right = ARMS[1:]
    details = {}
    for name, r in scoring["recognizers"].items():
        counts = r["reference_counts"]
        ds = r["pairs"][f"{left}_to_{right}"]["case_delta_cer"]
        if not set(counts) == set(ds) or len(counts) != LIMIT or r["coverage"] != dict.fromkeys(ARMS, LIMIT):
            raise ValueError("Incomplete V37 screening data")
        errs = {i: round(ds[i]*n) for i,n in counts.items()}
        if any(abs(ds[i]*counts[i]-d) > 1e-6 for i,d in errs.items()):
            raise ValueError("Invalid V37 edit delta")
        total = sum(errs.values())
        loo = [total-d for d in errs.values()]
        a, b = r["arms"][left], r["arms"][right]
        details[name] = dict(delta_edits=total, leave_one_speaker_out_edit_range=[min(loo), max(loo)],
                             better_micro=b["micro_cer"] < a["micro_cer"] and total < 0,
                             no_p90_regression=b["p90_cer"] <= a["p90_cer"],
                             no_catastrophic_regression=b["catastrophic"] <= a["catastrophic"],
                             all_omissions_improve=max(loo) < 0)
    sv_delta = scoring["speaker"][f"paired_{right}_minus_{left}_mean"]
    ok = sv_delta >= -.01 and all(d["better_micro"] and d["no_p90_regression"]
         and d["no_catastrophic_regression"] and d["all_omissions_improve"] for d in details.values())
    return dict(eligible_for_larger_holdout=ok, speaker_cosine_delta=sv_delta,
                by_recognizer=details, production_approved=False)
