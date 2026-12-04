"""Run the native S1/S2 factorial once on the fresh Seoul Corpus case lock."""
import argparse
import json
import tempfile
from pathlib import Path

from tools.s1_v37_worker import DIAGNOSTIC, record_failure


def execute(meta, output, revision, data, phase, *, stage_probe=False, tag_probe=False, polarity_probe=False):
    import torch
    from scipy.io import wavfile
    from TTS_infer_pack.TTS import TTS,TTS_Config
    from TTS_infer_pack.TextPreprocessor import TextPreprocessor
    from tools.s1_synthetic_mixed_v30 import assets_for
    from tools.s1_v33_waveforms import materialize
    from tools.s1_v37_native import native_pcm
    from tools.s1_v38_boundary import run_factorial
    from tools.s1_v38_scores import ARMS
    from tools.s1_v39_panel import SOUND_SHA,materialize_panel
    from tools.s1_v39_seoul_feasibility import prepare
    from tools.s1_v39_seoul_segments import measure_windows
    from tools.s1_v39_seoul_sound import catalog,inner_zip

    phase["phase"]="preflight"
    observed,lock,report=prepare(meta,data/"label.tgz",data/"sound.tgz",SOUND_SHA,
                                 loaded_frontend=TextPreprocessor)
    phase["phase"]="panel_lock"
    panel=materialize_panel(observed,lock)
    if (report["locked_speakers"]!=8 or report["decoded_pcm_rows"]!=700
            or report["audited_cv22_pcm_fingerprints"]!=438):
        raise ValueError("Seoul CPU measurements did not reproduce")
    phase["phase"]="decode"
    output.mkdir(mode=0o700,parents=True,exist_ok=False)
    files={}
    raw={}
    originals={r["id"]:r for r in observed}
    active={item[role]["id"] for item in panel["cases"] for role in ("target","baseline","higher_overlap")}
    if stage_probe or tag_probe or polarity_probe:
        from tools.s1_v41_observer import LIMIT
        active={item["baseline"]["id"] for item in panel["cases"][:LIMIT]}
    def clip(r,y,sr):
        i=r["id"]
        if r["pcm_sha256"]!=originals[i]["pcm_sha256"] or i in files or i not in active:
            raise ValueError("Selected PCM digest changed")
        path=output/f"input-{len(files):02d}.wav"
        wavfile.write(path,sr,y)
        raw[i]=(y,sr)
        files[i]=path

    with inner_zip(data/"sound.tgz") as z:
        adult,_=catalog(z)
        measured,rejections=measure_windows(z,adult,[originals[i] for i in sorted(active)],on_clip=clip)
    if rejections or len(measured)!=len(active) or set(files)!=active:
        raise ValueError("Incomplete locked Seoul wave matrix")

    phase["phase"]="model_load"
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    audit=[]
    with tempfile.TemporaryDirectory() as tmp:
        cfg=TTS_Config({"custom":dict(TTS_Config.default_configs["v5dev"],device="cuda:0",is_half=False)})
        cfg.configs_path=str(Path(tmp)/"tts.yaml")
        engine=TTS(cfg)
        assets_for(engine,revision)
        engine.text_preprocessor.multilingual_bert=None
        if engine.precision!=torch.float32:
            raise ValueError("Unexpected TTS precision")

        if polarity_probe:
            from tools.s1_v45_seoul_cpu import native_callback
            from tools.s1_v46_output_probe import panel_summary, probe
            phase["phase"]="native_render"
            frontend=native_callback()
            with torch.inference_mode():
                reports=[probe(engine, lambda _: native_pcm(engine, case, case["baseline"],
                    files[case["baseline"]["id"]]),render_seed=case["render_seed"],frontend=frontend)
                    for case in panel["cases"][:LIMIT]]
            phase["phase"]="seal"
            (output/"v46-polarity-summary.json").write_text(json.dumps(panel_summary(reports),allow_nan=False))
            return

        if tag_probe:
            from tools.s1_v43_native_tag import panel_summary, probe
            phase["phase"]="native_render"
            with torch.inference_mode():
                reports=[probe(engine, lambda _: native_pcm(engine, case, case["baseline"],
                    files[case["baseline"]["id"]]),render_seed=case["render_seed"])
                    for case in panel["cases"][:LIMIT]]
            phase["phase"]="seal"
            (output/"v43-tag-summary.json").write_text(json.dumps(panel_summary(reports),allow_nan=False))
            return

        if stage_probe:
            from tools.s1_v41_observer import aggregate, observe
            phase["phase"]="native_render"
            with torch.inference_mode():
                reports=[observe(engine, lambda: native_pcm(engine, case, case["baseline"],
                    files[case["baseline"]["id"]])) for case in panel["cases"][:LIMIT]]
            phase["phase"]="seal"
            (output/"v41-stage-summary.json").write_text(json.dumps(aggregate(reports),allow_nan=False))
            return

        def render(case):
            role=dict(base=case["baseline"],high=case["higher_overlap"])
            def native(k):
                ref=role[k]
                return native_pcm(engine,case,ref,files[ref["id"]])
            waves,controls=run_factorial(engine,native,render_seed=case["render_seed"])
            audit.append(dict(case_id=case["case_id"],**controls))
            return {arm:(pcm.astype("float32")/32768.,sr) for arm,(pcm,sr) in waves.items()}

        phase["phase"]="native_render"
        with torch.inference_mode():
            request,stats=materialize(panel,lambda row:raw[row["id"]],render,output/"wav",arms=ARMS)
    phase["phase"]="seal"
    (output/"private-result.json").write_text(json.dumps(dict(
        panel=panel,request=request,waveforms=stats,boundary_audit=audit),ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo_meta",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("revision")
    p.add_argument("data",type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--stage-probe",action="store_true")
    mode.add_argument("--tag-probe",action="store_true")
    mode.add_argument("--polarity-probe",action="store_true")
    a=p.parse_args()
    phase={"phase":"imports"}
    try:
        execute(a.repo_meta,a.output,a.revision,a.data,phase,stage_probe=a.stage_probe,tag_probe=a.tag_probe,polarity_probe=a.polarity_probe)
    except Exception as e:
        record_failure(a.output.parent/DIAGNOSTIC,phase["phase"],e)
        raise
