"""Render stock vs exact V1 package weights on the shared pinned V1 runtime."""
import argparse
import gc
import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from tools.s1_v33_panel import _encode
from tools.s1_v33_waveforms import materialize
from tools.s1_v37_worker import DIAGNOSTIC, record_failure
from tools.s1_v39_panel import SOUND_SHA, materialize_panel
from tools.s1_v44_release_bench import (ARMS, CASE_COUNT, RELEASE, SEEDS,
                                        extract_release_s2, sha)


def prepare_runtime(root, runtime):
    cmd=lambda *arguments:subprocess.check_output(["git","-C",str(root),*arguments],
        stderr=subprocess.STDOUT,text=True,timeout=180).strip()
    cmd("fetch","--depth","1","https://github.com/pymood1/GPT-SoVITS-improve.git",RELEASE)
    cmd("worktree","add","--detach",str(runtime),"FETCH_HEAD")
    if subprocess.check_output(["git","-C",str(runtime),"rev-parse","HEAD"],text=True).strip()!=RELEASE:
        raise ValueError("Wrong V1 release runtime")
    for folder in (Path("GPT_SoVITS/pretrained_models"),Path("GPT_SoVITS/text/G2PWModel")):
        source=root/folder
        if not source.is_dir():
            continue
        dest=runtime/folder
        dest.mkdir(parents=True,exist_ok=True)
        for item in source.iterdir():
            target=dest/item.name
            if not target.exists() and not target.is_symlink():
                target.symlink_to(item.resolve(),target_is_directory=item.is_dir())


def edge_hf(x,sr):
    tail=x[-9600:]
    frames=np.lib.stride_tricks.sliding_window_view(tail,1440)[::720]
    freq=np.fft.rfftfreq(1440,1/sr)
    win=np.hanning(1440)
    p=np.abs(np.fft.rfft(frames*win,axis=1))**2*(2/(1440*np.sum(win*win)))
    denom=max(1.e-16,float(np.mean(x*x)))
    return float(10*np.log10(max(1e-18,np.quantile(p[:,(freq>=8000)&(freq<16000)].sum(axis=1),.9)/denom)))


def execute(root,meta,output,data,phase):
    phase["phase"]="preflight"
    from scipy.io import wavfile
    from tools.s1_v39_seoul_feasibility import prepare
    from tools.s1_v39_seoul_segments import measure_windows
    from tools.s1_v39_seoul_sound import catalog,inner_zip
    output.mkdir(mode=0o700,parents=True,exist_ok=False)
    runtime=output/"runtime"
    stock=root/"GPT_SoVITS/pretrained_models"
    s1=stock/"s1v3.ckpt"
    base=stock/"gsv-v5-pretrained/s2Gv5dev.pth"
    v1=output/"SoVITS-v5dev-r32-075.pth"
    pins=extract_release_s2("/kaggle/input",v1,sha(s1))
    prepare_runtime(root,runtime)
    os.chdir(runtime)
    sys.path.insert(0,str(runtime/"GPT_SoVITS"))
    sys.path.insert(1,str(runtime))
    import torch
    tts=importlib.import_module("TTS_infer_pack.TTS")
    if not Path(tts.__file__).resolve().is_relative_to(runtime.resolve()):
        raise ValueError("Runtime import escaped release checkout")
    frontend=importlib.import_module("TTS_infer_pack.TextPreprocessor").TextPreprocessor
    observed,lock,audit=prepare(meta,data/"label.tgz",data/"sound.tgz",SOUND_SHA,
                                loaded_frontend=frontend)
    panel=materialize_panel(observed,lock)
    if audit["decoded_pcm_rows"]!=700 or audit["audited_cv22_pcm_fingerprints"]!=438:
        raise ValueError("Seoul control corpus no longer reproduces")
    panel["cases"]=panel["cases"][:CASE_COUNT]
    panel["manifest_sha256"]=hashlib.sha256(_encode({k:v for k,v in panel.items()
                                                     if k!="manifest_sha256"})).hexdigest()
    lookup={x["id"]:x for x in observed}
    wanted={x[k]["id"] for x in panel["cases"] for k in ("target","baseline")}
    raw,files={},{}
    def on_clip(row,pcm,sr):
        key=row["id"]
        if key in raw or row["pcm_sha256"]!=lookup[key]["pcm_sha256"]:
            raise ValueError("Reference or target digest drift")
        p=output/f"corpus-{len(raw):02d}.wav"
        raw[key]=(pcm,sr)
        files[key]=p
        wavfile.write(p,sr,pcm)
    phase["phase"]="decode"
    with inner_zip(data/"sound.tgz") as z:
        adult,_=catalog(z)
        measured,rejections=measure_windows(z,adult,[lookup[k] for k in sorted(wanted)],on_clip=on_clip)
    if rejections or len(measured)!=2*CASE_COUNT or set(raw)!=wanted:
        raise ValueError("Incomplete locked references/targets")

    rendered={c["case_id"]:{} for c in panel["cases"]}
    rows=[]
    phase["phase"]="model_load"
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")

    def load(model):
        w=base if model=="stock" else v1
        opts=dict(tts.TTS_Config.default_configs["v5dev"],device="cuda:0",is_half=False,
                  t2s_weights_path=str(s1),vits_weights_path=str(w))
        cfg=tts.TTS_Config({"custom":opts})
        cfg.configs_path=str(output/f"{model}-config.yaml")
        e=tts.TTS(cfg)
        if e.precision!=torch.float32 or Path(e.configs.vits_weights_path).resolve()!=w.resolve():
            raise ValueError("Wrong release model or precision")
        return e

    def call(e,c,seed):
        ref=c["baseline"]
        path=str(files[ref["id"]])
        with torch.inference_mode():
            e.set_ref_audio(path)
            request=dict(text=c["target"]["text"],text_lang="all_ko",prompt_text=ref["text"],
                prompt_lang="all_ko",ref_audio_path=path, sample_steps=32,cfg_rate=1.30,seed=seed,
                batch_size=1,parallel_infer=False,use_cuda_graph=False,use_flash_attention=False,
                text_split_method="cut0",split_bucket=False,return_fragment=False,streaming_mode=False,
                cache_dit_mode="off",soft_semantic_mix=0.)
            chunks=list(e.run(request))
        if len(chunks)!=1:
            raise ValueError("Expected one native waveform")
        sr,pcm=chunks[0]
        x=np.asarray(pcm)
        if (sr!=48000 or x.dtype!=np.int16 or x.ndim!=1 or not sr+14400<=x.size<=30*sr
                or np.any(x[-14400:]!=0)):
            raise ValueError("Native response invalid or padding contract changed")
        y=x[:-14400].astype(np.float64)/32768.
        if np.sqrt(np.mean(y*y))<1e-4:
            raise ValueError("Silent output")
        return y,sr

    def sweep(model,indices):
        e=load(model)
        call(e,panel["cases"][indices[0]],9811)
        phase["phase"]="native_render"
        for i in indices:
            case=panel["cases"][i]
            for seed in SEEDS:
                torch.cuda.synchronize()
                start=time.perf_counter()
                x,sr=call(e,case,seed)
                torch.cuda.synchronize()
                dt=time.perf_counter()-start
                rendered[case["case_id"]][f"{model}_{seed}"]=(x,sr)
                rows.append(dict(model=model,case=i,seed=seed,seconds_render=dt,
                    real_time_factor=dt/(x.size/sr),clipped_fraction=float(np.mean(np.abs(x)>=.999)),
                    edge_hf_p90_db=edge_hf(x,sr)))
        del e
        gc.collect()
        torch.cuda.empty_cache()

    sweep("stock",(0,1))
    sweep("v1",(0,1,2,3))
    sweep("stock",(2,3))
    phase["phase"]="seal"
    request,_=materialize(panel,lambda row:raw[row["id"]],lambda c:rendered[c["case_id"]],
                          output/"wav",arms=ARMS)
    (output/"v44-private.json").write_text(json.dumps(dict(panel=panel,request=request,
        diagnostics=rows,pins=pins),ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("meta",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("data",type=Path)
    a=p.parse_args()
    phase={"phase":"imports"}
    try:
        execute(a.root,a.meta,a.output,a.data,phase)
    except Exception as error:
        record_failure(a.output.parent/DIAGNOSTIC,phase["phase"],error)
        raise
