"""V24 Korean error localization: matched native replay and oracle semantics.

Research-only. Retrospective selected cases, not a fresh generalization test.
The original generated token digest MUST match before oracle comparison.
"""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE_SHA="27fc4a289f8a437665c9657e8d1743a0a4cf5979"
WORKERS={"eval0":0,"eval1":0,"ko-asr":0,"ko-speaker":0}

def select(report,seed,count=4):
    if (report.get("code_sha")!=SOURCE_SHA or report.get("status")!="completed"
        or report.get("actual_cases")!=320 or report.get("ko_fixed_token_parity") is not True
        or report.get("workers")!=WORKERS):
        raise ValueError("Unexpected V24 source report")
    reps=[r for r in report["replications"] if r["seed"]==seed]
    if len(reps)!=1:raise ValueError("Missing or duplicated V24 seed")
    rows=[r for r in reps[0]["rows"] if r["arm"]=="cfg13" and r["language"]=="ko"]
    keys=[(r["reference_index"],r["target_index"]) for r in rows]
    if set(keys)!={(i,j) for i in range(1,9) for j in (1,2)} or len(keys)!=16:
        raise ValueError("Invalid V24 case grid")
    bad=sorted((r for r in rows if r["char_errors"]>0),
               key=lambda r:(not (r["duration_ratio"]<.5 or r["duration_ratio"]>2),
               -r["char_errors"]/r["char_count"],r["reference_index"],r["target_index"]))
    good=sorted((r for r in rows if r["char_errors"]==0 and .5<=r["duration_ratio"]<=2),
                key=lambda r:(r["reference_index"],r["target_index"]))
    # Prefer clean controls from the selected failure speakers where available.
    speakers={r["reference_index"] for r in bad[:count]}
    good.sort(key=lambda r:r["reference_index"] not in speakers)
    if min(len(bad),len(good))<count:raise ValueError("Insufficient controls")
    return [(r,"failure") for r in bad[:count]]+[(r,"control") for r in good[:count]]

def digest(z):
    return hashlib.sha256(z.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def replay(e,model,manifest,frontend,report,seed,output):
    import numpy as np
    import soundfile as sf
    import torch
    from TTS_infer_pack.TTS import load_audio_gpu
    from tools.s1_native_stop_trace import generate
    from tools.s1_s2_acoustic_isolation import level_match
    from tools.s1_s2_cfm_midpoint import research_v5
    from tools.s1_semantic_robustness import token_metrics
    device=e.configs.device
    rows=[]
    for old,group in select(report,seed):
        ri,ti=old["reference_index"],old["target_index"]
        pair=manifest["pairs"][ri-1]
        ref,rx,rb=frontend(pair["reference"])
        target,tx,tb=frontend(pair["targets"][ti-1])
        e.set_ref_audio(str(ref))
        prompt=e.prompt_cache["prompt_semantic"].reshape(1,-1).long().clone()
        x=torch.cat((rx,tx),1);b=torch.cat((rb,tb),2)
        case_seed=seed+ri*1009+ti
        torch.manual_seed(case_seed)
        y,idx,trace=generate(model,x,torch.tensor([x.size(1)],device=device),prompt,b)
        z=y[:,prompt.size(1):].reshape(1,1,-1).long()
        if digest(z)!=old["token_sha256"]:raise ValueError("V24 generated-token replay mismatch")
        w,_=load_audio_gpu(str(target),16000,device,mono=True,dtype=torch.float32,match_librosa=True)
        h=e.cnhuhbert_model.model(w.reshape(1,-1))["last_hidden_state"].transpose(1,2)
        oracle=e.vits_model.extract_latent(h)[0,0].reshape(1,1,-1).long()
        assert z.numel()>0 and oracle.numel()>0 and z.min()>=0 and oracle.min()>=0 and z.max()<1024 and oracle.max()<1024
        real,rs=sf.read(target,dtype="float32")
        for arm,ids in (("native_replay",z),("oracle_semantic",oracle)):
            e.set_ref_audio(str(ref))
            e.prompt_cache["prompt_semantic"]=prompt.flatten().clone()
            e.prompt_cache["phones"]=rx[0].tolist()
            cfm=e.vits_model.cfm;original=cfm.inference
            def inference(*args,**kw):
                return research_v5(cfm,*args,**kw,method="euler",guidance_interval=(0.,1.),noise_override=.875,diagnostics={})
            try:
                cfm.inference=inference
                torch.manual_seed(case_seed+100000)
                wave=e.using_vocoder_synthesis(ids,tx,sample_steps=32,cfg_rate=1.3)
            finally:cfm.inference=original
            wav=wave.detach().float().cpu().numpy().reshape(-1);sr=int(e.vocoder_configs["sr"])
            assert sr==48000 and len(wav)>=sr*.1 and np.isfinite(wav).all()
            ratio=(len(wav)/sr)/(len(real)/rs)
            if arm=="native_replay" and abs(ratio-old["duration_ratio"])>1e-6:
                raise ValueError("V24 duration replay mismatch")
            stem=f"ko-ref{ri:02}-target{ti:02}-{arm}"
            sf.write(output/(stem+"-raw.wav"),wav,sr,subtype="FLOAT")
            level,_=level_match(wav,max_gain=32.)
            sf.write(output/(stem+"-level.wav"),level,sr,subtype="PCM_16")
            rows.append(dict(arm=arm,language="ko",reference_index=ri,target_index=ti,group=group,
                token_sha256=digest(ids),native_token_sha256=digest(z),duration_ratio=ratio,
                original_char_errors=old["char_errors"],char_count=old["char_count"],stop_trace=trace,
                **token_metrics(oracle.flatten().cpu().numpy(),ids.flatten().cpu().numpy())))
    assert len(rows)==16
    return dict(status="completed",seed=seed,source_sha=SOURCE_SHA,rows=rows,
        caveat="Exact native token and duration replay; oracle uses true target audio and is diagnostic only. Selected retrospective cases; ASR/SV scoring required.")

def selftest():
    rows=[dict(arm="cfg13",language="ko",reference_index=i,target_index=j,char_errors=5 if j==1 else 0,
               char_count=10,duration_ratio=.2 if i==5 and j==1 else 1.) for i in range(1,9) for j in (1,2)]
    r=dict(code_sha=SOURCE_SHA,status="completed",actual_cases=320,ko_fixed_token_parity=True,
           workers=WORKERS,replications=[dict(seed=20261130,rows=rows)])
    selected=select(r,20261130)
    assert len(selected)==8 and selected[0][0]["reference_index"]==5 and selected[0][1]=="failure"
    assert {x[0]["reference_index"] for x in selected[:4]}=={x[0]["reference_index"] for x in selected[4:]}
    r["code_sha"]="wrong"
    try:select(r,20261130)
    except ValueError:pass
    else:raise AssertionError("Wrong source accepted")
    print("V24 replay selection and provenance tests passed")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");a=p.parse_args()
    if a.selftest:selftest()
    else:p.error("Use the factorial worker with --replay-result")
