"""Single-T4 v5dev reference-cache parity pilot; aggregate JSON only."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import site
import subprocess
import sys
import tempfile
import time
import wave

PROFILE = "public-ko-stock-v5dev-exact-v50"
PROBE_PROFILE = "public-ko-stock-v5dev-one-render-probe"
STAGE_PROFILE = "public-ko-stock-v5dev-stage-probe"
CFG_PROFILE = "public-ko-stock-v5dev-cfg-exact-probe"
MASK_PROFILE = "public-ko-stock-v5dev-sdpa-mask-native"
MEDIUM_TEXT = "내일 아침에는 작은 노트를 챙겨 도서관에 들르고 점심을 먹은 뒤에는 강가를 천천히 걸으면서 저녁에 읽을 책을 고르고 싶어요."
SOURCE_SLUG = "gpt-sovits-s1-next-45952006429"
SOURCE_KERNEL = "pymood1/" + SOURCE_SLUG
SOURCE_SHA = "8edca921ad16e76c9786bcc1c43ad140a06534a2"
SPEED_SHA = "7074c439a2964c01abe8605eff19d818238015ad"
REPO_URL = "https://github.com/pymood1/GPT-SoVITS-improve.git"
TARGET_TEXT = "오늘은 창문을 열고 잠깐 바람을 쐬고 싶어요."
RESULT = Path("/kaggle/working/s1-next-result.json")
WORK_ROOT = Path("/kaggle/tmp")
SHA = re.compile("[0-9a-f]{40}")
DIGEST = re.compile("[0-9a-f]{64}")
T4_NAMES = {"Tesla T4", "NVIDIA Tesla T4", "NVIDIA T4"}
GPU_UUID = re.compile(r"GPU-(?:[0-9a-fA-F]{8}-)(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}")


def validate_request(req):
    if (set(req) != {"profile", "source_kernel", "code_sha"}
            or req["profile"] not in (PROFILE, PROBE_PROFILE, STAGE_PROFILE, CFG_PROFILE, MASK_PROFILE) or req["source_kernel"] != SOURCE_KERNEL
            or not SHA.fullmatch(req["code_sha"])):
        raise ValueError("Unexpected benchmark request")


def source_reference(mount):
    matches = [p for p in mount.rglob("s1-next-result.json") if SOURCE_SLUG in p.parts]
    if len(matches) != 1:
        raise ValueError("Expected one pinned source mount")
    source = json.loads(matches[0].read_text())
    if (source.get("code_sha") != SOURCE_SHA or source.get("status") != "completed"
            or source.get("actual_cases") != 432 or not source.get("workers")
            or any(source["workers"].values())):
        raise ValueError("Source manifest identity mismatch")
    root = (matches[0].parent / "expanded-alignment/ko_guard").resolve()
    manifest_path = root / "manifest.json"
    if manifest_path.stat().st_size > 1_000_000:
        raise ValueError("Unexpectedly large reference manifest")
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("dataset") != "kresnik/zeroth_korean"
            or manifest.get("license") != "CC-BY-4.0" or manifest.get("split") != "test"
            or manifest.get("sample_rate") != 16000
            or manifest.get("verified_same_speaker") is not True
            or len(manifest["pairs"]) != 2
            or not SHA.fullmatch(manifest["revision"])):
        raise ValueError("Wrong licensed source identity")
    item = manifest["pairs"][0]["reference"]
    path = (root / item["path"]).resolve(strict=True)
    prompt = item["text"]
    if (not path.is_relative_to(root) or Path(item["path"]).name != item["path"]
            or not path.is_file() or not 96_000 < path.stat().st_size < 322_000
            or not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 400
            or not DIGEST.fullmatch(item["pcm_sha256"])):
        raise ValueError("Invalid reference metadata")
    with path.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    if digest != item["pcm_sha256"]:
        raise ValueError("Reference PCM file checksum mismatch")
    with wave.open(str(path)) as wav:
        if (wav.getframerate() != 16000 or wav.getsampwidth() != 2
                or wav.getnchannels() != 1 or not 48_000 <= wav.getnframes() <= 160_000):
            raise ValueError("Wrong reference WAV format")
    return path, prompt.strip(), manifest["revision"]


def validate_metrics(data):
    count_fields = {"identical_pcm_pairs": 6, "warmed_requests_with_hits": 6}
    other_fields = {"minimum_optimized_hits", "baseline_repeat_control",
                    "baseline_median_seconds", "optimized_median_seconds",
                    "paired_median_savings_ms", "pairs_faster", "cuda_device", "torch_version"}
    if (set(data) != set(count_fields) | other_fields
            or any(type(data[k]) is not int or data[k] != v for k, v in count_fields.items())
            or data["baseline_repeat_control"] is not True
            or type(data["minimum_optimized_hits"]) is not int or data["minimum_optimized_hits"] < 1
            or type(data["pairs_faster"]) is not int or not 0 <= data["pairs_faster"] <= 6
            or any(type(data[k]) not in (int, float) or not math.isfinite(data[k]) for k in
                   ("baseline_median_seconds", "optimized_median_seconds", "paired_median_savings_ms"))
            or min(data["baseline_median_seconds"], data["optimized_median_seconds"]) <= 0
            or data["cuda_device"] not in T4_NAMES
            or not re.fullmatch(r"[0-9][0-9A-Za-z.+_-]{2,60}", data["torch_version"])):
        raise ValueError("Invalid or unbounded benchmark report")
    return data


def select_one_t4(inventory, report):
    rows = [line.split(",") for line in inventory.splitlines() if line.strip()]
    names = [fields[0].strip() for fields in rows]
    report.update(host_gpu_count=len(rows), host_t4_count=sum(n in T4_NAMES for n in names))
    if not 1 <= len(rows) <= 2 or any(n not in T4_NAMES for n in names):
        raise ValueError("Expected a homogeneous one- or two-T4 Kaggle host")
    uuids = [fields[1].strip() for fields in rows if len(fields) == 2]
    if len(uuids) != len(rows) or len(set(uuids)) != len(rows) or any(
            not GPU_UUID.fullmatch(uuid) for uuid in uuids):
        raise ValueError("Invalid host GPU inventory")
    return uuids[0]


def classify_benchmark_failure(log_path):
    # Inspect only bounded tail bytes, never export exception messages, paths,
    # lines, prompts, environment variables, device IDs or full tracebacks.
    if not log_path.is_file():
        return "benchmark_log_missing"
    with log_path.open("rb") as src:
        src.seek(max(0, src.seek(0, os.SEEK_END) - 32768))
        rows = src.read().decode("utf-8", "replace").splitlines()
    messages = (
        ("Stock repeated PCM differs before timing;", "stock_repeat_unstable"),
        ("Stock repeated PCM differs at a failed seed:", "stock_repeat_unstable"),
        ("Stock PCM changed by the end of timing;", "stock_repeat_unstable"),
        ("Native PCM changed at fixed seed;", "pcm_mismatch"),
        ("An optimized measured request did not hit the cache.", "cache_miss"),
        ("Reference cache was reset during a warm run.", "cache_reset"),
        ("Baseline took a cache hit.", "baseline_hit"),
        ("Not the pinned stock checkpoint:", "checkpoint_mismatch"),
        ("Expected single native 48 kHz output", "output_format"),
        ("Invalid native PCM", "invalid_pcm"),
        ("CUDA device required for the full benchmark", "cuda_unavailable"),
        ("The engine must actually use CUDA", "cuda_unavailable"),
    )
    for line in reversed(rows[-180:]):
        row = line.strip()
        tagged = re.fullmatch(r"(?:[A-Za-z_][A-Za-z_.0-9]*[.])?([A-Za-z_]+(?:Error|Exception)): (.*)", row)
        msg = tagged[2] if tagged else (
            row.partition(": error: ")[2] if ": error: " in row else row)
        for prefix, label in messages:
            if msg.startswith(prefix):
                return label
        if tagged:
            error = tagged[1]
            if error == "OutOfMemoryError" or (
                    error == "RuntimeError" and msg.startswith("CUDA out of memory")):
                return "cuda_out_of_memory"
            if error in ("ModuleNotFoundError", "ImportError"):
                return "import_error"
            if error == "FileNotFoundError":
                return "file_not_found"
            if error == "RuntimeError" and msg.startswith("CUDA error:"):
                return "cuda_runtime_error"
            if error == "LookupError":
                return "lookup_error"
    return "runtime_error"


def validate_probe_receipt(receipt):
    stage_names = {"startup", "checkpoint_integrity", "runtime_import", "single_visible_t4",
                   "config", "model_load", "reference_audio", "single_stock_render",
                   "native_pcm_validation", "finished"}
    failure_names = {"cuda_out_of_memory", "checkpoint_mismatch", "import_error",
                     "file_not_found", "lookup_error", "validation_error",
                     "cuda_runtime_error", "runtime_error"}
    common = {"status", "stage", "stock_only", "benchmark", "renders_requested"}
    optional = {"last_passed_stage", "failure_kind", "native_sample_count"}
    if (not isinstance(receipt, dict) or not common <= receipt.keys()
            or receipt.keys() - (common | optional)
            or receipt["stage"] not in stage_names or receipt["stock_only"] is not True
            or receipt["benchmark"] is not False or type(receipt["renders_requested"]) is not int
            or receipt["renders_requested"] != 1
            or ("last_passed_stage" in receipt and receipt["last_passed_stage"] not in stage_names)):
        raise ValueError("Invalid stock-only diagnostic receipt")
    if receipt["status"] == "completed":
        n = receipt.get("native_sample_count")
        if (receipt["stage"] != "finished" or receipt.get("last_passed_stage") != "native_pcm_validation"
                or type(n) is not int or not 1 <= n <= 8_640_000 or "failure_kind" in receipt):
            raise ValueError("Invalid successful stock-only receipt")
    elif (receipt["status"] != "failed" or receipt["stage"] == "finished"
          or receipt.get("failure_kind") not in failure_names or "native_sample_count" in receipt):
        raise ValueError("Invalid failed stock-only receipt")
    return receipt


def validate_stage_receipt(r):
    common = {"status", "stage", "stock_only", "profile_only"}
    allowed_stages = {"startup", "checkpoint_integrity", "runtime_import", "single_visible_t4",
                      "config", "model_load", "reference_audio", "stage_profile", "finished"}
    if (not isinstance(r, dict) or not common <= set(r)
            or r["stock_only"] is not True or r["profile_only"] is not True
            or r["stage"] not in allowed_stages
            or r.get("last_passed_stage", "startup") not in allowed_stages):
        raise ValueError("Invalid stage profile receipt")
    if r["status"] == "failed":
        known = {"cuda_out_of_memory", "checkpoint_mismatch", "import_error", "file_not_found",
                 "lookup_error", "validation_error", "cuda_runtime_error", "runtime_error",
                 "stock_repeat_unstable", "profile_pcm_mismatch", "stage_count_mismatch"}
        if (r["stage"] == "finished" or r.get("failure_kind") not in known
                or set(r) - (common | {"last_passed_stage", "failure_kind"})):
            raise ValueError("Invalid failed stage profile receipt")
        return r
    if (r["status"] != "completed" or r["stage"] != "finished"
            or r.get("last_passed_stage") != "stage_profile"
            or set(r) != common | {"last_passed_stage", "stage_profiles"}
            or set(r["stage_profiles"]) != {"short", "medium"}):
        raise ValueError("Invalid completed stage profile receipt")
    valid = lambda x: type(x) in (float, int) and math.isfinite(x) and 0 <= x <= 300000
    expected = {"text_frontend": 1, "s1_semantic": 1, "s2_conditioning": 2,
                "reference_mel": 1, "s2_diffusion": 1, "vocoder": 1, "pcm_postprocess": 1}
    for case in r["stage_profiles"].values():
        required = {"stock_repeat_exact", "profile_pcm_exact", "stock_wall_ms",
                    "profile_delta_ms", "max_abs_delta_ms", "stage_timing_usable"}
        usable = case.get("stage_timing_usable")
        if (type(usable) is not bool or set(case) != required | ({"profile"} if usable else set())
                or any(type(case[k]) is not int or case[k] != 2 for k in ("stock_repeat_exact", "profile_pcm_exact"))
                or not valid(case["stock_wall_ms"]) or not case["stock_wall_ms"]
                or not valid(case["max_abs_delta_ms"])
                or type(case["profile_delta_ms"]) not in (int, float)
                or not valid(abs(case["profile_delta_ms"]))
                or abs(case["profile_delta_ms"]) > case["max_abs_delta_ms"]):
            raise ValueError("Unbounded profiling case")
        if usable:
            row = case["profile"]
            if (set(row) != {"wall_ms", "cuda_interval_ms", "stages"}
                    or not valid(row["wall_ms"]) or not row["wall_ms"]
                    or not valid(row["cuda_interval_ms"]) or not row["cuda_interval_ms"]
                    or set(row["stages"]) != set(expected)):
                raise ValueError("Invalid timing summary")
            for name, obs in row["stages"].items():
                if (set(obs) != {"calls", "host_interval_ms", "cuda_interval_ms"}
                        or type(obs["calls"]) is not int or obs["calls"] != expected[name]
                        or not valid(obs["host_interval_ms"]) or not valid(obs["cuda_interval_ms"])):
                    raise ValueError("Unbounded stage")
    return r


def validate_cfg_receipt(r):
    core = {"status", "stage", "cfg_only"}
    valid_stages = {"startup", "checkpoint_integrity", "runtime_import", "single_visible_t4",
                    "config", "model_load", "reference_audio", "cfg_compare", "finished"}
    known = {"cuda_out_of_memory", "checkpoint_mismatch", "import_error", "file_not_found",
             "lookup_error", "validation_error", "cuda_runtime_error", "runtime_error",
             "stock_repeat_unstable", "cfg_projection_input_mismatch", "cfg_pcm_mismatch",
             "cfg_rng_or_chunk_mismatch", "cfg_hits_incomplete"}
    if (not isinstance(r,dict) or not core <= set(r) or r["cfg_only"] is not True
            or r["stage"] not in valid_stages or r.get("last_passed_stage","startup") not in valid_stages):
        raise ValueError("Invalid CFG comparison receipt")
    if r["status"] == "failed":
        if (r["stage"] == "finished" or r.get("failure_kind") not in known
                or set(r) - (core | {"failure_kind", "last_passed_stage"})):
            raise ValueError("Invalid failed CFG comparison receipt")
        return r
    if (r["status"] != "completed" or r["stage"] != "finished"
            or r.get("last_passed_stage") != "cfg_compare"
            or set(r) != core | {"last_passed_stage","results"}
            or set(r["results"]) != {"short","medium"}):
        raise ValueError("Invalid completed CFG comparison receipt")
    bools = {"audit_exact","stock_repeat_exact"}
    pairs = {"pcm_exact_pairs","rng_exact_pairs"}
    hits = {"audit_hits","min_hits","max_hits"}
    times = {"stock_median_seconds","reuse_median_seconds"}
    savings = {"paired_savings_ms","min_savings_ms","max_savings_ms"}
    valid = lambda x, lim: type(x) in (float,int) and math.isfinite(x) and abs(x) <= lim
    for c in r["results"].values():
        if (set(c) != bools|pairs|hits|times|savings|{"faster_pairs"}
                or any(c[k] is not True for k in bools)
                or any(type(c[k]) is not int or c[k]!=3 for k in pairs)
                or any(type(c[k]) is not int or not 736<=c[k]<=8*736 or c[k]%736 for k in hits)
                or c["min_hits"]>c["max_hits"]
                or any(not valid(c[k],300) or c[k]<=0 for k in times)
                or any(not valid(c[k],300000) for k in savings)
                or not c["min_savings_ms"] <= c["paired_savings_ms"] <= c["max_savings_ms"]
                or type(c["faster_pairs"]) is not int or not 0 <= c["faster_pairs"] <= 3):
            raise ValueError("Invalid numeric CFG result")
    return r


def prepare_benchmark_entry(root, private):
    # Keep the pinned engine checkout immutable. Adapt only the harness's
    # Path-to-str boundary, already reproduced and fixed in the stock probe.
    script = (root / "tools/check_stock_v5dev_exact.py").read_bytes()
    anchor = b"        engine = TTS(TTS_Config(cfg))\n"
    if script.count(anchor) != 1:
        raise ValueError("Unexpected pinned benchmark entry point")
    entry = private / "check_stock_v5dev_exact.py"
    entry.write_bytes(script.replace(anchor, b"        engine = TTS(TTS_Config(os.fspath(cfg)))\n"))
    return entry


def run(req, report, private):
    validate_request(req)
    report["stage"] = "source"
    ref, prompt, source_revision = source_reference(Path("/kaggle/input"))
    report.update(source_dataset="kresnik/zeroth_korean", source_revision=source_revision,
                  license="CC-BY-4.0", source_attribution="Zeroth Project, OpenSLR SLR40")
    report["stage"] = "checkout"
    root = private / "runtime"
    root.mkdir()
    env = dict(os.environ, HF_HOME=str(WORK_ROOT / "huggingface"), TMPDIR=str(WORK_ROOT),
               PYTHONUNBUFFERED="1", PYTHONPATH=os.pathsep.join((str(root), str(root / "GPT_SoVITS"))),
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="0")

    def quiet(argv, label, timeout):
        log = private / (label + ".log")
        with log.open("w") as out:
            # No runtime logs are exported; they may contain prompt/audio metadata.
            subprocess.run(argv, cwd=root, env=env, stdout=out, stderr=subprocess.STDOUT,
                           check=True, timeout=timeout)
        return log

    quiet(["git", "init"], "init", 60)
    quiet(["git", "fetch", "--depth", "1", REPO_URL, SPEED_SHA], "fetch", 240)
    quiet(["git", "checkout", "--detach", "FETCH_HEAD"], "checkout", 90)
    if quiet(["git", "rev-parse", "HEAD"], "rev", 30).read_text().strip() != SPEED_SHA:
        raise ValueError("Speed checkout SHA mismatch")
    report["stage"] = "hardware"
    inventory = quiet(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"],
                      "gpu", 30).read_text()
    env["CUDA_VISIBLE_DEVICES"] = select_one_t4(inventory, report)
    report["stage"] = "setup"
    setup = root / "tools/colab_fast_setup.py"
    original = setup.read_bytes()
    try:
        setup.write_bytes(relocate_setup(original, root))
        quiet([sys.executable, "-u", str(setup)], "setup", 1700)
    finally:
        setup.write_bytes(original)
    # Fresh interpreter after setup so installed libraries and CUDA paths are used.
    libs = [str(p) for d in site.getsitepackages() for p in sorted(Path(d).glob("nvidia/*/lib"))]
    libs += [str(p) for p in (Path("/usr/local/cuda/lib64"), Path("/usr/lib/x86_64-linux-gnu")) if p.is_dir()]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(libs + [
        p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p]))
    report["stage"] = "hardware_runtime"
    quiet([sys.executable, "-c",
           "import torch; assert torch.cuda.device_count() == 1; "
           "assert torch.cuda.get_device_name(0) in " + repr(sorted(T4_NAMES))],
          "visible-cuda", 60)
    report["logical_gpu_count"] = 1
    report["stage"] = "frontend"
    nltk_home = private / "nltk_data"
    nltk_home.mkdir()
    env["NLTK_DATA"] = str(nltk_home)
    quiet([sys.executable, "-c", """
import os
import nltk
name = "averaged_perceptron_tagger_eng"
home = os.environ["NLTK_DATA"]
try:
    nltk.data.find("taggers/" + name + "/")
except LookupError:
    if not nltk.download(name, download_dir=home, quiet=True, raise_on_error=True):
        raise RuntimeError("NLTK preflight failed")
assert len(nltk.pos_tag(["Korean", "English", "test"])) == 3
"""], "frontend", 180)
    quiet(["git", "diff", "--exit-code", "HEAD", "--"], "runtime-integrity", 45)
    if req["profile"] in (PROBE_PROFILE, STAGE_PROFILE, CFG_PROFILE, MASK_PROFILE):
        stage_mode = req["profile"] == STAGE_PROFILE
        cfg_mode = req["profile"] == CFG_PROFILE
        mask_mode = req["profile"] == MASK_PROFILE
        report["stage"] = "stock_probe_fetch"
        probe_path = private / "v50_stock_render_probe.py"
        # The worker's request pins the diagnostic code, separately from the
        # already checked-out immutable synthesis runtime. Do not check it out.
        quiet(["git", "fetch", "--depth", "1", REPO_URL, req["code_sha"]], "probe-fetch", 100)
        probe_source = quiet(["git", "show", req["code_sha"] + ":tools/v50_stock_render_probe.py"],
                             "probe-source", 25)
        probe_path.write_bytes(probe_source.read_bytes())
        argv_extra = []
        if stage_mode:
            for name in ("v50_stock_stage_probe.py", "v50_stock_stage_protocol.py"):
                source = quiet(["git", "show", req["code_sha"] + ":tools/" + name], "stage-source", 25)
                (private / name).write_bytes(source.read_bytes())
            argv_extra = ["--stage-medium", MEDIUM_TEXT]
        if cfg_mode:
            for name in ("v50_cfg_step_reuse_lab.py", "v50_cfg_parity_protocol.py"):
                source = quiet(["git", "show", req["code_sha"] + ":tools/" + name], "cfg-source", 25)
                (private / name).write_bytes(source.read_bytes())
            argv_extra = ["--cfg-medium", MEDIUM_TEXT]
        if mask_mode:
            for name in ("v50_mask_pcm.py","build_compact_mask_candidate.py"):
                source = quiet(["git", "show", req["code_sha"] + ":tools/" + name], "mask-source", 25)
                (private / name).write_bytes(source.read_bytes())
            argv_extra = ["--mask-medium", MEDIUM_TEXT]
        report["stage"] = "mask_compare" if mask_mode else ("cfg_compare" if cfg_mode else ("stock_stage_profile" if stage_mode else "stock_probe"))
        log = private / "stock-probe.log"
        early = private / "stock-first-failure.json"
        exit_code = 0
        try:
            quiet([sys.executable, "-u", str(probe_path), "--root", str(root),
                   "--ref", str(ref), "--prompt", prompt, "--text", TARGET_TEXT,
                   "--failure-receipt", str(early)] + argv_extra, "stock-probe", 1100 if (cfg_mode or mask_mode) else (720 if stage_mode else 420))
        except subprocess.CalledProcessError as exc:
            exit_code = exc.returncode
        except subprocess.TimeoutExpired:
            report["probe_failure"] = "stock_probe_timeout"
            if early.is_file() and 0 < early.stat().st_size <= 4096:
                receipt = validate_probe_receipt(json.loads(early.read_text()))
                if receipt["status"] == "failed" and receipt["stage"] == "single_stock_render":
                    report["stock_probe"] = receipt
            raise
        report["probe_exit_code"] = exit_code
        with log.open("rb") as src:
            src.seek(max(0, src.seek(0, os.SEEK_END) - 32768))
            output = src.read().decode("utf-8", "replace").splitlines()
        validator = validate_cfg_receipt if cfg_mode else (validate_stage_receipt if stage_mode else validate_probe_receipt)
        payload = json.loads(output[-1])
        receipt = validate_mask_receipt(payload,private) if mask_mode else validator(payload)
        if (exit_code, receipt["status"]) not in ((0, "completed"), (2, "failed")):
            raise ValueError("Stock probe receipt does not match exit status")
        key = "mask_comparison" if mask_mode else ("cfg_comparison" if cfg_mode else ("stock_stage_profile" if stage_mode else "stock_probe"))
        report[key] = receipt
        if exit_code == 0:
            report.update(status="completed", stage="finished")
        return

    report["stage"] = "benchmark_entry"
    entry = prepare_benchmark_entry(root, private)
    env["PYTHONPATH"] += os.pathsep + str(root / "tools")
    report["stage"] = "benchmark"
    try:
        log = quiet([sys.executable, "-u", str(entry),
                     "--ref", str(ref), "--prompt", prompt, "--text", TARGET_TEXT], "benchmark", 900)
    except subprocess.CalledProcessError as exc:
        report["benchmark_failure"] = classify_benchmark_failure(private / "benchmark.log")
        report["benchmark_exit_code"] = exc.returncode
        raise
    except subprocess.TimeoutExpired:
        report["benchmark_failure"] = "benchmark_timeout"
        raise
    metrics = json.loads(log.read_text().splitlines()[-1])
    report.update(status="completed", stage="finished", metrics=validate_metrics(metrics))


def validate_mask_receipt(r, module_root):
    core={"status","stage","mask_only"}
    if type(r) is not dict or not core<=set(r) or r["mask_only"] is not True:
        raise ValueError("Invalid compact-mask native identity")
    if r["status"]=="failed":
        stages={"startup","checkpoint_integrity","runtime_import","single_visible_t4",
                "config","model_load","reference_audio","mask_compare"}
        if r["stage"] not in stages or set(r)-core-{"last_passed_stage","failure_kind"}:
            raise ValueError("Invalid failed native compact-mask receipt")
        return r
    if (r["status"]!="completed" or r["stage"]!="finished" or r.get("last_passed_stage")!="mask_compare"
            or set(r)!=core|{"last_passed_stage","results","torch_build","cuda"}
            or r["torch_build"]!="2.11.0+cu130" or r["cuda"]!="13.0"):
        raise ValueError("Wrong completed native compact-mask envelope")
    sys.path.insert(0,str(module_root))
    try:
        from v50_mask_pcm import verify_native_results
        verify_native_results(r["results"])
    finally:
        sys.path.pop(0)
    return r


def relocate_setup(original, checkout):
    # The smoke check also embeds a checkout path, not just a scratch prefix.
    return original.replace(b'"/content/GPT-SoVITS"', b'"' + os.fsencode(checkout) + b'"').replace(
        b"/content/", os.fsencode(WORK_ROOT) + b"/")


def main(req):
    start = time.monotonic()
    report = dict(status="failed", stage="request", code_sha=req["code_sha"],
                  speed_code_sha=SPEED_SHA,
                  profile=req['profile'] if req.get('profile') in (PROFILE, PROBE_PROFILE, STAGE_PROFILE, CFG_PROFILE, MASK_PROFILE) else 'invalid',
                  training_performed=False)
    try:
        validate_request(req)
        report["stage"] = "scratch"
        WORK_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="v50-speed-", dir=WORK_ROOT) as d:
            run(req, report, Path(d))
    except Exception as exc:
        report["error_type"] = type(exc).__name__
    finally:
        report["seconds"] = round(time.monotonic() - start, 3)
        RESULT.write_text(json.dumps(report, allow_nan=False, sort_keys=True))
        print("V50", report["status"], report["stage"], flush=True)


if __name__ == "__main__":
    main(REQUEST)
