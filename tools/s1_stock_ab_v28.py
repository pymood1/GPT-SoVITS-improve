"""Matched stock S1v3 vs eos4 on the complete V24 Korean case grid.

Same frozen public S2, same reference, sampling, seed and CFM. Gain is an
experimental S2 conditioning change, not a new S2 checkpoint. Research only.
"""
import argparse
import hashlib
import json
import statistics

ARMS = ("stock_raw", "stock_gain", "eos4_raw", "eos4_gain")


def source_rows(report, seed):
    from tools.s1_ko_replay_diagnostic import SOURCE_SHA, WORKERS
    if (report["code_sha"] != SOURCE_SHA or report["status"] != "completed"
            or report["actual_cases"] != 320 or not report["ko_fixed_token_parity"]
            or report["workers"] != WORKERS):
        raise ValueError("Wrong source report")
    reps = [r for r in report["replications"] if r["seed"] == seed]
    if len(reps) != 1:
        raise ValueError("Wrong source seed")
    rows = [r for r in reps[0]["rows"] if r["arm"] == "cfg13" and r["language"] == "ko"]
    grid = {(r["reference_index"], r["target_index"]): r for r in rows}
    if len(rows) != 16 or set(grid) != {(i, j) for i in range(1, 9) for j in (1, 2)}:
        raise ValueError("Incomplete source grid")
    return grid


def validate_grid(rows, report, seed):
    old = source_rows(report, seed)
    grid = {}
    for r in rows:
        key = (r["reference_index"], r["target_index"], r["arm"])
        if key in grid or r["arm"] not in ARMS:
            raise ValueError("Duplicate or unknown arm")
        grid[key] = r
    if set(grid) != {(i, j, arm) for i, j in old for arm in ARMS}:
        raise ValueError("Incomplete paired grid")
    for (i, j), previous in old.items():
        for model in ("stock", "eos4"):
            raw, gain = (grid[i, j, model + "_" + a] for a in ("raw", "gain"))
            if raw["token_sha256"] != gain["token_sha256"]:
                raise ValueError("S2 arms changed S1 tokens")
        raw = grid[i, j, "eos4_raw"]
        if (raw["token_sha256"] != previous["token_sha256"]
                or abs(raw["duration_ratio"] - previous["duration_ratio"]) > 1e-6):
            raise ValueError("EOS4 native replay mismatch")


def compare(e, model, manifest, frontend, report, seed, output, state):
    import numpy as np
    import soundfile as sf
    import torch
    from tools.s1_native_stop_trace import generate
    from tools.s1_s2_acoustic_isolation import level_match
    from tools.s1_s2_cfm_midpoint import research_v5
    from tools.s1_ko_replay_diagnostic import digest
    from tools.s1_s2_ko_factorial_v24 import rms_db

    old = source_rows(report, seed)
    rows = []
    device = e.configs.device
    named = dict(model.named_parameters())
    for variant in ("stock", "eos4"):
        if variant == "eos4":
            for name, value in state.items():
                named[name].copy_(value)
        for ri, pair in enumerate(manifest["pairs"], 1):
            ref, rx, rb = frontend(pair["reference"])
            raw, sr = sf.read(ref, dtype="float32")
            # Gain-only candidate: preserve normal references; attenuated controls
            # are not mixed into this native-replay experiment.
            boost = 1.
            if rms_db(raw) < -36.:
                corrected, boost = level_match(raw, target_db=-23., max_gain=8.)
                if boost > 1.:
                    gain_path = output / f"conditioning-{ri:02}.wav"
                    sf.write(gain_path, corrected, sr, subtype="FLOAT")
                else:
                    gain_path, boost = ref, 1.
            else:
                gain_path = ref
            e.set_ref_audio(str(ref))
            prompt = e.prompt_cache["prompt_semantic"].reshape(1, -1).long().clone()
            for ti, target in enumerate(pair["targets"], 1):
                real_path, tx, tb = frontend(target)
                real, rs = sf.read(real_path, dtype="float32")
                x, b = torch.cat((rx, tx), 1), torch.cat((rb, tb), 2)
                case_seed = seed + ri * 1009 + ti
                torch.manual_seed(case_seed)
                y, _, trace = generate(model, x, torch.tensor([x.size(1)], device=device), prompt, b)
                ids = y[:, prompt.size(1):].reshape(1, 1, -1).long()
                assert 0 < ids.numel() <= 512 and ids.min() >= 0 and ids.max() < 1024
                for suffix, path in (("raw", ref), ("gain", gain_path)):
                    arm = variant + "_" + suffix
                    e.set_ref_audio(str(path))
                    e.prompt_cache["prompt_semantic"] = prompt.flatten().clone()
                    e.prompt_cache["phones"] = rx[0].tolist()
                    cfm = e.vits_model.cfm
                    original = cfm.inference
                    def inference(*args, **kwargs):
                        return research_v5(cfm, *args, **kwargs, method="euler",
                            guidance_interval=(0., 1.), noise_override=.875, diagnostics={})
                    try:
                        cfm.inference = inference
                        torch.manual_seed(case_seed + 100000)
                        wave = e.using_vocoder_synthesis(ids, tx, sample_steps=32, cfg_rate=1.3)
                    finally:
                        cfm.inference = original
                    wav = wave.detach().float().cpu().numpy().reshape(-1)
                    rate = int(e.vocoder_configs["sr"])
                    assert rate == 48000 and len(wav) >= rate * .1 and np.isfinite(wav).all()
                    stem = f"ko-ref{ri:02}-target{ti:02}-{arm}"
                    sf.write(output / (stem + "-raw.wav"), wav, rate, subtype="FLOAT")
                    level, _ = level_match(wav, max_gain=32.)
                    sf.write(output / (stem + "-level.wav"), level, rate, subtype="PCM_16")
                    row = dict(arm=arm, language="ko", reference_index=ri, target_index=ti,
                        token_sha256=digest(ids), duration_ratio=(len(wav)/rate)/(len(real)/rs),
                        char_count=old[ri, ti]["char_count"], stop_trace=trace,
                        ref_gain=float(boost if suffix=="gain" else 1.),
                        reference_rms_db=rms_db(raw))
                    rows.append(row)
                    print(json.dumps(dict(event="worker_progress", arm=arm, status="synthesized",
                        language="ko", reference_index=ri, text_index=ti,
                        completed=len(rows), total=64)), flush=True)
    validate_grid(rows, report, seed)
    return dict(status="completed", seed=seed, rows=rows)


def summarize(reps):
    rows = [r for rep in reps for r in rep["rows"]]
    out = {}
    for arm in ARMS:
        rr = [r for r in rows if r["arm"] == arm]
        if not rr:
            raise ValueError("Missing arm")
        out[arm] = dict(cases=len(rr), cer=sum(r["char_errors"] for r in rr)/sum(r["char_count"] for r in rr),
            speaker_cosine=statistics.mean(r["speaker_cosine"] for r in rr),
            short=sum(r["duration_ratio"] < .5 for r in rr),
            long=sum(r["duration_ratio"] > 2 for r in rr),
            cap_hits=sum(r["stop_trace"]["stop_reason"] in ("configured_cap","loop_cap") for r in rr),
            gain_applied=sum(abs(r["ref_gain"]-1)>1e-6 for r in rr),
            median_duration_ratio=statistics.median(r["duration_ratio"] for r in rr))
    return out


def selftest():
    from tools.s1_ko_replay_diagnostic import SOURCE_SHA, WORKERS
    old = [dict(arm="cfg13", language="ko", reference_index=i, target_index=j,
                token_sha256="e", duration_ratio=.8) for i in range(1,9) for j in (1,2)]
    source = dict(code_sha=SOURCE_SHA,status="completed",actual_cases=320,
                  ko_fixed_token_parity=True,workers=WORKERS,replications=[dict(seed=1,rows=old)])
    rows = [dict(r, arm=arm, token_sha256="s" if arm.startswith("stock") else "e",
                 char_count=10,char_errors=1,speaker_cosine=.8,ref_gain=1.,
                 stop_trace={"stop_reason":"eos_sample_only"}) for r in old for arm in ARMS]
    validate_grid(rows, source, 1)
    assert summarize([{"rows":rows}])["stock_raw"]["cer"] == .1
    for bad in (rows[:-1], rows + [rows[0]], [dict(rows[0],token_sha256="bad")]+rows[1:]):
        try:
            validate_grid(bad,source,1)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid comparison accepted")
    print("V28 complete paired grid, S1 parity and replay tests passed")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true")
    a=p.parse_args()
    if a.selftest:
        selftest()
    else:
        p.error("Use factorial worker")
