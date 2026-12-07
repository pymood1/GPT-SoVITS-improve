"""Fixed-revision scorers and transcript-free paired results for V33."""
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean

from tools.s1_v33_panel import ARMS, summarize_asr
from tools.s1_v33_waveforms import _locked_cases, scoring_rows

PINS = {
    "whisper": "edaa852ec7e145841d8ffdb056a99866b5f0a478",
    "xlsr": "eee56866fdf44037553ec973fd859f7f5f8ec483",
}
BACKENDS = {"whisper": "ct2_cuda_float32", "xlsr": "xlsr_cuda_fp32"}


def combine(panel, whisper, xlsr, speaker, *, arms=ARMS):
    """Join on locked case identity, not subprocess output ordering."""
    cases = _locked_cases(panel)
    recognizers = {}
    for name, result in (("whisper", whisper), ("xlsr", xlsr)):
        if result.get("backend") != BACKENDS[name] or result.get("revision") != PINS[name]:
            raise ValueError("Unexpected ASR backend or revision pin")
        summary = summarize_asr(panel, scoring_rows(panel, result["scores"], arms=arms), arms=arms)
        recognizers[name] = dict(summary, revision=PINS[name], backend=BACKENDS[name])
    counts_w = recognizers["whisper"]["reference_counts"]
    counts_x = recognizers["xlsr"]["reference_counts"]
    mismatches = sum(counts_w[i] != counts_x[i] for i in counts_w)
    if speaker.get("backend") != "cuda_fp32":
        raise ValueError("Unexpected speaker scoring backend")
    expected = {(i, a) for i in range(1, len(cases) + 1) for a in arms}
    scores = {}
    for row in speaker["scores"]:
        i, ref = row.get("text_index"), row.get("reference_index")
        key = (i, row.get("label"))
        score = row.get("speaker_cosine")
        if (type(i) is not int or type(ref) is not int or ref != i or key not in expected
            or key in scores or type(score) not in (float, int) or not math.isfinite(score)
            or abs(score) > 1.00001):
            raise ValueError("Invalid speaker score identity or value")
        scores[key] = score
    if set(scores) != expected:
        raise ValueError("Incomplete speaker coverage")
    base, variant = arms[1], arms[-1]
    speaker_summary = dict(reference="actual held-out target waveform, not conditioning prompt",
        **{f"{base}_to_target_mean": mean(scores[i, base] for i in range(1, len(cases) + 1))})
    speaker_summary[f"{variant}_to_target_mean"] = mean(
        scores[i, variant] for i in range(1, len(cases) + 1))
    speaker_summary[f"paired_{variant}_minus_{base}_mean"] = mean(
        scores[i, variant] - scores[i, base] for i in range(1, len(cases) + 1))
    if len(arms) > 3:
        speaker_summary["means_by_arm"] = {
            a: mean(scores[i,a] for i in range(1,len(cases)+1)) for a in arms if a != "raw"
        }
    return dict(recognizers=recognizers, cross_asr_denominator_mismatches=mismatches,
                speaker=speaker_summary)



def run(panel, request, root, private_dir, env, *, arms=ARMS):
    """Run sequentially on one scoring GPU after render workers release VRAM."""
    root = Path(root).resolve()
    private_dir = Path(private_dir).resolve()
    private_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    source = private_dir / "request.json"
    source.write_text(json.dumps(dict(request, cpu_threads=2, score_identities=True), ensure_ascii=False))
    targets = {k: private_dir / f"{k}.json" for k in ("whisper", "xlsr", "speaker")}
    commands = {
        "whisper": ["-m","tools.score_s1_fp32_asr","--source",str(source),
            "--output",str(targets["whisper"]),"--backend","ct2","--ct2-revision",PINS["whisper"],
            "--expected-count",str(len(request["samples"]))],
        "xlsr": ["-m","tools.score_s1_xlsr_asr","--source",str(source),
            "--output",str(targets["xlsr"]),"--revision",PINS["xlsr"],"--all-labels","--batch-size","1"],
        "speaker": ["-m","tools.score_s1_stack_waveforms",str(source),"speaker",str(targets["speaker"])],
    }
    results = {}
    for name, args in commands.items():
        with (private_dir / f"{name}.log").open("w") as log:
            proc = subprocess.run([sys.executable,"-u",*args],cwd=root,env=env,
                                  stdout=log,stderr=subprocess.STDOUT,timeout=900)
        if proc.returncode:
            raise RuntimeError(f"V33 {name} scorer exit={proc.returncode}")
        results[name] = json.loads(targets[name].read_text())
    return combine(panel, results["whisper"], results["xlsr"], results["speaker"], arms=arms)
