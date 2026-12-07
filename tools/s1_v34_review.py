"""Audit the locked V34 gain comparison without waveform or transcript access."""
import argparse
import json
import math
from pathlib import Path

CODE = "861c9a2c72394aac8eb3e52bf6e53e9f4a9e9f31"
MANIFEST = "c7751e2cec9105633c6429a1ba08af205d2f2adc8819402c8f51be4b8f8451e7"
CONTROLS = {"whisper": (13,72), "xlsr": (66,106)}
ARMS = ("raw", "oracle", "oracle_gain")
IDS = {f"v33-{i:02}" for i in range(1,17)}


def compare(r):
    if r.get("profile") != "public-ko-oracle-gain-v34" or r.get("code_sha") != CODE:
        raise ValueError("Unexpected result provenance")
    if r.get("status") != "completed" or r.get("actual_cases") != 16 or r.get("training_performed") is not False:
        raise ValueError("V34 did not complete as a diagnostic")
    if r.get("panel", {}).get("manifest_sha256") != MANIFEST:
        raise ValueError("Unexpected V34 manifest digest")
    s = r["scoring"]
    if s["cross_asr_denominator_mismatches"] != 0 or set(s["recognizers"]) != set(CONTROLS):
        raise ValueError("Invalid ASR coverage or mismatched reference denominators")
    metrics, directions = {}, {}
    for name, baseline in CONTROLS.items():
        a = s["recognizers"][name]
        if a["coverage"] != dict.fromkeys(ARMS,16):
            raise ValueError("Incomplete ASR arms")
        n = a["reference_counts"]
        if set(n) != IDS or any(type(v) is not int or v<1 for v in n.values()) or sum(n.values()) != 192:
            raise ValueError("Unexpected CER reference counts")
        error_counts = {}
        for arm in ARMS:
            errors = a["arms"][arm]["micro_cer"] * 192
            if not math.isfinite(errors) or errors < 0 or abs(errors - round(errors)) > 1e-8:
                raise ValueError("CER does not match integral count")
            error_counts[arm] = round(errors)
        change = error_counts["oracle_gain"] - error_counts["oracle"]
        d = a["pairs"]["oracle_to_oracle_gain"]["case_delta_cer"]
        if set(d) != IDS or any(not math.isfinite(v) for v in d.values()):
            raise ValueError("Invalid paired deltas")
        if abs(sum(d[i]*n[i] for i in IDS) - change) > 1e-8:
            raise ValueError("Paired deltas do not reconcile to micro CER")
        directions[name] = d
        metrics[name] = dict(error_counts=error_counts, gain_error_change=change,
                             controls_reproduced=(error_counts["raw"],error_counts["oracle"]) == baseline,
                             p90_change=a["arms"]["oracle_gain"]["p90_cer"]-a["arms"]["oracle"]["p90_cer"],
                             severe_count_change=a["arms"]["oracle_gain"]["catastrophic"]-a["arms"]["oracle"]["catastrophic"])
    audit = {x["case_id"]:x for x in r["gain_audit"]}
    if len(r["gain_audit"]) != 16 or set(audit) != IDS:
        raise ValueError("Incomplete token agreement")
    if any(type(x["token_frames"]) is not int or x["token_frames"] < 1 or not 0 <= x["agreement"] <= 1
           for x in audit.values()):
        raise ValueError("Invalid token counts or agreement")
    w,x = directions["whisper"],directions["xlsr"]
    return dict(recognizers=metrics,
                v33_control_aggregates_reproduced=all(m["controls_reproduced"] for m in metrics.values()),
                joint_direction=dict(both_improved=sum(w[i]<0 and x[i]<0 for i in IDS),
                                     both_worsened=sum(w[i]>0 and x[i]>0 for i in IDS),
                                     opposite=sum(w[i]*x[i]<0 for i in IDS)),
                token_frame_agreement=sum(x["agreement"]*x["token_frames"] for x in audit.values())
                    /sum(x["token_frames"] for x in audit.values()),
                exact_token_cases=sum(x["agreement"]==1 for x in audit.values()),
                target_speaker_cosine_change=s["speaker"]["paired_oracle_gain_minus_oracle_mean"])


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("result",type=Path)
    print(json.dumps(compare(json.loads(p.parse_args().result.read_text())),indent=2,allow_nan=False))
