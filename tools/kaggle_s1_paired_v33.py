"""Bounded Kaggle experiment; only the numeric diagnostic report is exported."""
import hashlib
import json
import os
import shutil
import site
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path("/kaggle/tmp/GPT-SoVITS")
PRIVATE = Path("/kaggle/tmp/v33-private")
RESULT = Path("/kaggle/working/s1-next-result.json")
PROFILE = "public-ko-paired-v33"
GAIN_PROFILE = "public-ko-oracle-gain-v34"
PROMPT_PROFILE = "public-ko-reference-speaker-v35"
RECIPROCAL_PROFILE = "public-ko-reference-reciprocal-v36"
NATIVE_REF_PROFILE = "public-ko-native-reference-overlap-v37"
NATIVE_BOUNDARY_PROFILE = "public-ko-native-boundary-factorial-v38"
SEOUL_PROFILE = "public-ko-seoul-native-factorial-v39"
STAGE_PROFILE = "public-ko-seoul-native-export-v41"
TAG_PROFILE = "public-ko-seoul-reference-tag-v43"
POLARITY_PROFILE = "public-ko-seoul-reference-polarity-v46"
BENCH_PROFILE = "public-ko-seoul-release-v1-benchmark-v44"
SOURCES = {
    "v30": (46582762591, "0bf6dce581ab6d688eecdfa22b3a837a779ac279", 1000),
    "v31": (46639424243, "d77f2f4971c3e72f98707b14cb4aa35416c8382c", 3000),
    "v17": (45952006429, "8edca921ad16e76c9786bcc1c43ad140a06534a2", 432),
    "v24": (46107716436, "27fc4a289f8a437665c9657e8d1743a0a4cf5979", 320),
}


def mount_meta():
    found = {}
    for key, (number, sha, cases) in SOURCES.items():
        kernel = f"gpt-sovits-s1-next-{number}"
        paths = [p for p in Path("/kaggle/input").rglob("s1-next-result.json") if kernel in p.parts]
        if len(paths) != 1:
            raise ValueError("Missing or ambiguous mounted source")
        previous = json.loads(paths[0].read_text())
        if (previous.get("code_sha") != sha or previous.get("status") != "completed"
            or previous.get("actual_cases") != cases or any(previous.get("workers", {}).values())):
            raise ValueError("Mounted source identity mismatch")
        found[key] = paths[0].parent
    meta = PRIVATE / "meta"
    meta.mkdir()
    items = [
        ("v30", "s1-synthetic-v30/train/manifest.json", "v30-train.json"),
        ("v30", "s1-synthetic-v30/validation/manifest.json", "v30-validation.json"),
        ("v17", "expanded-alignment/ko_train/manifest.json", "v17-train.json"),
        ("v17", "expanded-alignment/ko_guard/manifest.json", "v17-guard.json"),
        ("v24", "ko-factorial-v24/ko/manifest.json", "v24-ko.json"),
        ("v31", "s1-synthetic-v31/new-text-plan.json", "v31-plan.json"),
    ]
    for key, src, dst in items:
        shutil.copyfile(found[key] / src, meta / dst)
    return meta, json.loads((found["v24"] / "s1-next-result.json").read_text())["checkpoint_sha256"]


def study_switches(profile):
    modes = {PROFILE: [], GAIN_PROFILE: ["--gain-study"], PROMPT_PROFILE: ["--prompt-study"],
             RECIPROCAL_PROFILE: [], NATIVE_REF_PROFILE: [], NATIVE_BOUNDARY_PROFILE: ["--factorial"], SEOUL_PROFILE: [], STAGE_PROFILE: [], TAG_PROFILE: [], POLARITY_PROFILE: [], BENCH_PROFILE: []}
    if profile not in modes:
        raise ValueError("Wrong launch profile")
    return modes[profile]


def worker_command(profile, meta, export, code):
    opts = study_switches(profile)
    if profile == BENCH_PROFILE:
        return [sys.executable,"-u","-m","tools.s1_v44_release_worker",str(ROOT),str(meta),
                str(export),str(PRIVATE/"seoul")]
    if profile in (SEOUL_PROFILE, STAGE_PROFILE, TAG_PROFILE, POLARITY_PROFILE):
        command=[sys.executable,"-u","-m","tools.s1_v39_worker",str(meta),str(export),code,str(PRIVATE/"seoul")]
        return command + {STAGE_PROFILE:["--stage-probe"],TAG_PROFILE:["--tag-probe"],POLARITY_PROFILE:["--polarity-probe"]}.get(profile,[])

    name = {RECIPROCAL_PROFILE: "tools.s1_v36_worker", NATIVE_REF_PROFILE: "tools.s1_v37_worker",
            NATIVE_BOUNDARY_PROFILE: "tools.s1_v37_worker"}.get(
        profile, "tools.s1_v33_worker")
    return [sys.executable, "-u", "-m", name, str(meta), str(export), code] + opts


def safe_v37_diagnostic(path):
    from tools.s1_v37_worker import KINDS, PHASES
    if not path.is_file() or path.stat().st_size > 256:
        return None
    try:
        data = json.loads(path.read_text())
    except (ValueError, OSError):
        return None
    if (type(data) is not dict or set(data) != {"phase", "kind"}
            or any(type(v) is not str for v in data.values())
            or data["phase"] not in PHASES or data["kind"] not in KINDS):
        return None
    return data


def run(request, report):
    switches = study_switches(request["profile"])
    if request["source_kernel"] != "pymood1/gpt-sovits-s1-next-46582762591":
        raise ValueError("Wrong launch source")
    meta, expected = mount_meta()
    report["stage"] = "checkout"
    sha = request["code_sha"]
    ROOT.mkdir(parents=True, exist_ok=False)

    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True,
                                       stderr=subprocess.STDOUT, timeout=300).strip()

    git("init")
    git("fetch", "--depth", "1", "https://github.com/pymood1/GPT-SoVITS-improve.git", sha)
    git("checkout", "--detach", "FETCH_HEAD")
    if git("rev-parse", "HEAD") != sha:
        raise ValueError("Code pin mismatch")
    env = dict(os.environ, HF_HOME="/kaggle/tmp/huggingface", TMPDIR="/kaggle/tmp",
               PYTHONUNBUFFERED="1", PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "GPT_SoVITS")]),
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="0")
    os.environ["HF_HOME"] = env["HF_HOME"]
    report["stage"] = "runtime_setup"
    setup = ROOT / "tools/colab_fast_setup.py"
    original = setup.read_bytes()

    def quiet(label, argv, timeout):
        with (PRIVATE / (label + ".log")).open("w") as log:
            p = subprocess.run(argv, cwd=ROOT, env=env, check=False,
                               stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        if p.returncode:
            report["worker_exit"] = p.returncode
            raise RuntimeError("Private worker failed")

    try:
        setup.write_bytes(original.replace(b"/content/", b"/kaggle/tmp/"))
        quiet("setup", [sys.executable, "-u", str(setup)], 2000)
    finally:
        setup.write_bytes(original)
    shutil.rmtree("/kaggle/tmp/gpt_sovits_downloads", ignore_errors=True)
    gpus = subprocess.check_output(["nvidia-smi","--query-gpu=name","--format=csv,noheader"], text=True).splitlines()
    if not gpus or "T4" not in gpus[0]:
        raise ValueError("Expected T4")
    report["stage"] = "checkpoint_preflight"
    sys.path[:0] = [str(ROOT), str(ROOT / "GPT_SoVITS")]
    os.chdir(ROOT)
    from huggingface_hub import hf_hub_download
    from tools.kaggle_s1_s2_acoustic_cfg import ensure_frontend_resources
    remote_revision = "8f8857563c040d542de108a2c18b0425abd6c9c5"
    pretrained = ROOT / "GPT_SoVITS/pretrained_models"
    for relative in ("v2Pro/s2Gv2ProPlus.pth","sv/pretrained_eres2netv2w24s4ep4.ckpt"):
        cached = hf_hub_download("lj1995/GPT-SoVITS", relative, revision=remote_revision)
        dest = pretrained / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, dest)

    wanted = {"s1v3.ckpt", "v2Pro/s2Gv2ProPlus.pth", "gsv-v5-pretrained/s2Gv5dev.pth",
              "gsv-v5-pretrained/vocoder.pth"}
    if set(expected) != wanted:
        raise ValueError("Unexpected control checkpoint keys")
    checks = {}
    for name in sorted(wanted):
        with (pretrained / name).open("rb") as f:
            checks[name] = hashlib.file_digest(f, "sha256").hexdigest()
    if checks != expected:
        raise ValueError("Control checkpoint drift")
    report["checkpoint_sha256"] = checks
    libs = [str(p) for d in site.getsitepackages() for p in sorted(Path(d).glob("nvidia/*/lib"))]
    libs += [str(p) for p in (Path("/usr/local/cuda/lib64"), Path("/usr/lib/x86_64-linux-gnu")) if p.is_dir()]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(libs + [p for p in env.get("LD_LIBRARY_PATH","").split(":") if p]))
    ensure_frontend_resources(env)

    if not shutil.which("ffmpeg"):
        quiet("ffmpeg", [sys.executable,"-m","pip","install","--disable-pip-version-check","imageio-ffmpeg"], 180)
    staged = request["profile"] == STAGE_PROFILE
    tagged = request["profile"] == TAG_PROFILE
    polarity = request["profile"] == POLARITY_PROFILE
    bench = request["profile"] == BENCH_PROFILE
    seoul = request["profile"] in (SEOUL_PROFILE, STAGE_PROFILE, TAG_PROFILE, POLARITY_PROFILE, BENCH_PROFILE)
    if seoul:
        report["stage"] = "seoul_source"
        quiet("seoul-deps", [sys.executable,"-m","pip","install","--disable-pip-version-check","soundfile"],180)
        quiet("seoul-source", [sys.executable,"-u","-m","tools.s1_v39_source",str(PRIVATE/"seoul")],1440)
    report["stage"] = "render"
    export = PRIVATE / "render"
    gain_study = switches == ["--gain-study"]
    prompt_study = switches == ["--prompt-study"]
    reciprocal = request["profile"] == RECIPROCAL_PROFILE
    native_ref = request["profile"] == NATIVE_REF_PROFILE
    native_boundary = request["profile"] == NATIVE_BOUNDARY_PROFILE
    try:
        quiet("render", worker_command(request["profile"], meta, export, sha), 1200 if staged or tagged else 3600)
    except Exception:
        if native_ref or native_boundary or seoul:
            from tools.s1_v37_worker import DIAGNOSTIC
            safe = safe_v37_diagnostic(PRIVATE / DIAGNOSTIC)
            if safe is not None:
                report["worker_diagnostic"] = safe
        raise
    if bench:
        from tools.s1_v39_panel import LABEL_SHA, SOUND_SHA, LOCK_SHA
        from tools.s1_v44_release_bench import ARMS, CASE_COUNT, SEEDS, summarize
        from tools.s1_v33_scores import run as score
        plan=json.loads((export/"v44-private.json").read_text())
        report["stage"]="score"
        scored=score(plan["panel"],plan["request"],ROOT,PRIVATE/"score",env,arms=ARMS)
        result=summarize(scored,plan["diagnostics"])
        report.update(status="completed",stage="finished",actual_cases=CASE_COUNT,
                      actual_seed_pairs=CASE_COUNT*len(SEEDS),cfm_synthesis_performed=True,
                      native_s1_inference_performed=True,release_pins=plan["pins"],
                      source=dict(label_sha256=LABEL_SHA,sound_sha256=SOUND_SHA,panel_lock_sha256=LOCK_SHA),
                      paired_release_benchmark=result)
        return
    if staged or tagged or polarity:
        from tools.s1_v39_panel import LABEL_SHA, SOUND_SHA, LOCK_SHA
        from tools.s1_v41_observer import LIMIT
        result_name, report_key = (("v46-polarity-summary.json", "polarity_localization") if polarity
                                   else ("v43-tag-summary.json", "tag_localization") if tagged
                                   else ("v41-stage-summary.json", "stage_localization"))
        result = json.loads((export / result_name).read_text())
        if polarity and (result["exact_sham_cases"]!=4 or result["input_control_passed"]!=4
                or result["total_native_renders"]!=24 or result["selected_db"]!=-18.):
            raise ValueError("Unexpected bounded polarity controls")
        if result["actual_cases"] != LIMIT or result["production_approved"] is not False:
            raise ValueError("Unexpected bounded stage result")
        report.update(status="completed",stage="finished",actual_cases=LIMIT,
                      cfm_synthesis_performed=True, native_s1_inference_performed=True,
                      source=dict(sound_sha256=SOUND_SHA,label_sha256=LABEL_SHA,panel_lock_sha256=LOCK_SHA),
                      **{report_key:result})
        return
    sealed = json.loads((export / "private-result.json").read_text())
    panel = sealed["panel"]
    report["cfm_synthesis_performed"] = True
    report["stage"] = "score"
    from tools.s1_v33_scores import run as score
    if gain_study:
        from tools.s1_v34_gain import GAIN_ARMS, confirm_panel
        confirm_panel(panel)
        audit = sealed["gain_audit"]
        if [r["case_id"] for r in audit] != [c["case_id"] for c in panel["cases"]]:
            raise ValueError("Incomplete gain audit")
        report["gain_audit"] = audit
        report["scoring"] = score(panel, sealed["request"], ROOT, PRIVATE / "score", env, arms=GAIN_ARMS)
    elif prompt_study:
        from tools.s1_v34_gain import V33_MANIFEST
        from tools.s1_v35_panel import ARMS, V35_CASES, V35_PAIR_MANIFEST
        if (len(panel["cases"]) != V35_CASES
                or panel["parent_manifest_sha256"] != V33_MANIFEST
                or panel["pair_manifest_sha256"] != V35_PAIR_MANIFEST):
            raise ValueError("Unexpected V35 panel")
        report["scoring"] = score(panel, sealed["request"], ROOT, PRIVATE / "score", env, arms=ARMS)
    elif reciprocal:
        from tools.s1_v35_panel import ARMS
        from tools.s1_v36_panel import V36_PAIR_MANIFEST, unit_map
        if panel["pair_manifest_sha256"] != V36_PAIR_MANIFEST:
            raise ValueError("Unexpected V36 lock")
        report["reciprocal_units"] = unit_map(panel)
        report["scoring"] = score(panel, sealed["request"], ROOT, PRIVATE / "score", env, arms=ARMS)
    elif native_ref:
        from tools.s1_v37_native import ARMS, LOCK_SHA, decision
        if panel["selection_manifest_sha256"] != LOCK_SHA or len(panel["cases"]) != 8:
            raise ValueError("Unexpected V37 lock")
        report["scoring"] = score(panel, sealed["request"], ROOT, PRIVATE / "score", env, arms=ARMS)
        report["screening"] = decision(report["scoring"])
        report["native_s1_inference_performed"] = True
    elif native_boundary or seoul:
        from tools.s1_v37_native import LOCK_SHA
        from tools.s1_v38_scores import ARMS, CASE_IDS, V37_PANEL_SHA, analyze
        if seoul:
            from tools.s1_v39_panel import CASE_IDS,LOCK_SHA,SOUND_SHA,LABEL_SHA
            if panel["selection_manifest_sha256"]!=LOCK_SHA or panel["sound_archive_sha256"]!=SOUND_SHA:
                raise ValueError("V39 requires the exact fresh Seoul CPU lock")
            report["source"] = dict(name="OpenSLR 113 Seoul Corpus",license="CC-BY-NC-2.0",
                sound_sha256=SOUND_SHA,label_sha256=LABEL_SHA,research_only=True)
        elif panel["selection_manifest_sha256"]!=LOCK_SHA or panel["manifest_sha256"]!=V37_PANEL_SHA:
            raise ValueError("V38 requires the exact previously scored V37 panel")
        if tuple(c["case_id"] for c in panel["cases"])!=CASE_IDS:
            raise ValueError("Unexpected fixed factorial case identities")
        audit = sealed["boundary_audit"]
        if (tuple(r["case_id"] for r in audit) != CASE_IDS or any(
                set(r) != {"case_id","uncrossed_pcm_exact","cfm_seed","token_frames"}
                or r["uncrossed_pcm_exact"] is not True or type(r["cfm_seed"]) is not int
                or set(r["token_frames"]) != {"base","high"}
                or any(type(k) is not int or not 1 <= k <= 1500 for k in r["token_frames"].values())
                for r in audit)):
            raise ValueError("Missing exact V38 uncrossed replay controls")
        report["scoring"] = score(panel, sealed["request"], ROOT, PRIVATE / "score", env, arms=ARMS)
        report["factorial"] = analyze(report["scoring"],case_ids=CASE_IDS)
        report["boundary_audit"] = audit
        report["native_s1_inference_performed"] = True
    else:
        report["scoring"] = score(panel, sealed["request"], ROOT, PRIVATE / "score", env)
    report["panel"] = {k: panel[k] for k in ("manifest_sha256", "seed", "phone_bands", "exclusions")}
    if prompt_study:
        for k in ("parent_manifest_sha256", "pair_manifest_sha256"):
            report["panel"][k] = panel[k]
    if reciprocal:
        report["panel"]["pair_manifest_sha256"] = panel["pair_manifest_sha256"]
    if native_ref or native_boundary or seoul:
        report["panel"]["selection_manifest_sha256"] = panel["selection_manifest_sha256"]
    report["waveform_metrics"] = sealed["waveforms"]
    report["actual_cases"] = len(panel["cases"])
    report["stage"] = "finished"
    report["status"] = "completed"


if __name__ == "__main__":
    PRIVATE.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = dict(code_sha=REQUEST["code_sha"], profile=REQUEST["profile"], status="failed",
                  stage="mount", actual_cases=0, training_performed=False,
                  cfm_synthesis_performed=False)
    try:
        run(REQUEST, report)
    except Exception as exc:
        report["error_type"] = type(exc).__name__
        (PRIVATE / "error.log").write_text(traceback.format_exc())
    finally:
        RESULT.write_text(json.dumps(report, allow_nan=False, indent=2))
        print(report["profile"], report["status"], report["stage"], report["actual_cases"], flush=True)
