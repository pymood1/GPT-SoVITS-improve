"""Local/private practical V1 vs candidate synthesis harness.

Separate processes isolate imports and mutable CUDA/TTS state. No downloads,
cloud submission, training, Git mutation, or publishing. Both bundles must
implement the existing PracticalV5 API. Run from an authorized GPU environment.
"""
import argparse
import hashlib
import hmac
import json
import os
import random
import secrets
import subprocess
import sys
import time
from pathlib import Path

V1_RUNTIME="530c5feff4ac39c30b2da30bf7298f1e77b3060b"
MODELS=("v1","candidate")
SEEDS=(2027,3141)

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def opaque(key,value):
    return hmac.new(key,value.encode("utf-8"),hashlib.sha256).hexdigest()

def safe_file(root,name):
    if not isinstance(name,str) or Path(name).name!=name or name in ("",".",".."):
        raise ValueError("Unsafe bundle filename")
    p=root/name
    if p.is_symlink() or not p.is_file():raise ValueError("Missing or linked bundle file")
    return p

def bundle_info(root):
    root=Path(root).resolve(strict=True)
    manifest=safe_file(root,"manifest.json")
    m=json.loads(manifest.read_text())
    hashes=m["sha256"]
    required={"GPT-s1v3.ckpt","SoVITS-v5dev-r32-075.pth"}
    refs=m["references"]
    if len(refs)!=3 or len({r["file"] for r in refs})!=3:raise ValueError("Expected three references")
    required.update(r["file"] for r in refs)
    if not required<=hashes.keys():raise ValueError("Missing required manifest checksums")
    for name,digest in hashes.items():
        if sha(safe_file(root,name))!=digest:raise ValueError("Bundle checksum mismatch")
    ref_contract=[(hashes[r["file"]],r["text"],r["language"]) for r in refs]
    if any(not isinstance(t,str) or not t.strip() or not isinstance(l,str) for _,t,l in ref_contract):
        raise ValueError("Invalid reference metadata")
    if len({d for d,_,_ in ref_contract})!=3:raise ValueError("Duplicate reference audio")
    return m,ref_contract,sha(manifest)

def runtime_info(root,expected):
    root=Path(root).resolve(strict=True)
    def git(*args):return subprocess.check_output(["git","-C",str(root),*args],text=True).strip()
    if git("rev-parse","HEAD")!=expected or git("status","--porcelain","--untracked-files=no"):
        raise ValueError("Runtime SHA mismatch or tracked modifications")
    if not (root/"tools/practical_v5.py").is_file():raise ValueError("Missing practical inference API")
    return root

def prepare(v1_bundle,v1_runtime,candidate_bundle,candidate_runtime,texts):
    v1,vr,vh=bundle_info(v1_bundle);c,cr,ch=bundle_info(candidate_bundle)
    if v1["git_commit"]!=V1_RUNTIME:raise ValueError("Not stable V1")
    if vr!=cr:raise ValueError("Reference audio, transcripts, or language differ")
    if (v1["git_commit"],vh)==(c["git_commit"],ch):raise ValueError("No candidate change")
    runtimes=[runtime_info(v1_runtime,V1_RUNTIME),runtime_info(candidate_runtime,c["git_commit"])]
    texts=[x.strip() for x in texts]
    if len(texts)<5 or len(set(texts))!=len(texts) or any(not x or len(x)>200 for x in texts):
        raise ValueError("Five or more unique nonempty sentences, max 200 chars")
    if any(t in {r[1].strip() for r in vr} for t in texts):raise ValueError("Target repeats reference transcript")
    key=secrets.token_bytes(32)
    cases=[]
    for ri,(digest,_,_) in enumerate(vr,1):
        for ti,text in enumerate(texts,1):
            for seed in SEEDS:
                cases.append(dict(case_id=f"case-{len(cases)+1:03}",reference_index=ri,text_index=ti,seed=seed,
                    reference_id=opaque(key,"ref:"+digest),text_id=opaque(key,"text:"+text)))
    return dict(models={"v1":{"runtime_sha":V1_RUNTIME,"bundle_sha256":vh,"release":"stable-v1"},
                        "candidate":{"runtime_sha":c["git_commit"],"bundle_sha256":ch}},
                conditions={"sample_rate":48000,"language":"ko","mean":False,
                    "reference_set_sha256":opaque(key,json.dumps(vr,ensure_ascii=False)),
                    "text_set_sha256":opaque(key,json.dumps(texts,ensure_ascii=False))},
                cases=cases,texts=texts,runtimes=[str(x) for x in runtimes],
                bundles=[str(Path(v1_bundle).resolve()),str(Path(candidate_bundle).resolve())])

def worker(plan_path,arm,out):
    plan=json.loads(plan_path.read_text())
    i=MODELS.index(arm)
    repo=Path(plan["runtimes"][i]);bundle=Path(plan["bundles"][i])
    # Revalidate immediately before loading models.
    m,_,digest=bundle_info(bundle)
    assert digest==plan["models"][arm]["bundle_sha256"]
    runtime_info(repo,plan["models"][arm]["runtime_sha"])
    import importlib.util
    spec=importlib.util.spec_from_file_location("isolated_practical_v5",repo/"tools/practical_v5.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    import numpy as np
    from scipy.io.wavfile import write
    import torch
    engine=mod.PracticalV5(repo,bundle)
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for case in plan["cases"]:
        r=dict(case,model=arm,status="failed")
        try:
            torch.cuda.synchronize()
            start=time.monotonic()
            sr,audio=engine.synthesize(plan["texts"][case["text_index"]-1],seed=case["seed"],
                reference=case["reference_index"],use_mean=False)
            torch.cuda.synchronize()
            elapsed=time.monotonic()-start
            audio=np.asarray(audio)
            if sr!=48000 or audio.ndim!=1 or not audio.size or not np.isfinite(audio).all():
                raise ValueError("Invalid audio")
            path=out/(case["case_id"]+".wav");write(path,sr,audio)
            r.update(status="ok",sample_rate=sr,seconds=audio.size/sr,rtf=elapsed/(audio.size/sr),
                     audio_file=path.name,audio_sha256=sha(path))
        except Exception as exc:
            r["error_type"]=type(exc).__name__
        rows.append(r)
        # Atomic private checkpoint for interrupted runs.
        tmp=out/"progress.tmp";tmp.write_text(json.dumps(rows,indent=2));tmp.replace(out/"rows.json")
    if not any(r["status"]=="ok" for r in rows):raise RuntimeError("All synthesis cases failed")

def run(plan,out):
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    plan_path=out/"private-plan.json"
    plan_path.write_text(json.dumps(plan,ensure_ascii=False,indent=2));os.chmod(plan_path,0o600)
    for arm in MODELS:
        # Capture logs privately; no transcripts in CI/public logs.
        with (out/(arm+"-private.log")).open("wb") as log:
            p=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--worker",arm,
                "--plan",str(plan_path),"--output",str(out/arm)],stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:raise RuntimeError(arm+" synthesis worker failed; inspect private log")
    blind=out/"blind";blind.mkdir()
    import shutil
    rng=random.Random(secrets.randbits(128));answer=[]
    by={arm:{r["case_id"]:r for r in json.loads((out/arm/"rows.json").read_text())} for arm in MODELS}
    for c in plan["cases"]:
        arms=list(MODELS);rng.shuffle(arms)
        for j,arm in enumerate(arms,1):
            r=by[arm][c["case_id"]]
            if r["status"]!="ok":continue
            name=c["case_id"]+f"-clip{j}.wav"
            shutil.copyfile(out/arm/r["audio_file"],blind/name)
            answer.append(dict(file=name,model=arm,case_id=c["case_id"]))
    (out/"private-answer-key.json").write_text(json.dumps(answer,indent=2))
    print("Private paired synthesis complete; ASR/SV and listening still required.")

def selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p=Path(td);(p/"ok").write_bytes(b"fixture")
        assert sha(safe_file(p,"ok"))==hashlib.sha256(b"fixture").hexdigest()
        for n in ("../ok","/ok","missing"):
            try:safe_file(p,n)
            except ValueError:pass
            else:raise AssertionError("Unsafe file accepted")
    assert opaque(b"a","text")!=opaque(b"b","text")
    assert opaque(b"a","text")!=opaque(b"a","ref")
    print("Private practical runner path and opaque case ID tests passed")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true")
    p.add_argument("--worker",choices=MODELS);p.add_argument("--plan",type=Path)
    for k in ("v1-bundle","v1-runtime","candidate-bundle","candidate-runtime","texts","output"):
        p.add_argument("--"+k,type=Path)
    p.add_argument("--prepare-only",action="store_true")
    a=p.parse_args()
    if a.selftest:selftest()
    elif a.worker:worker(a.plan,a.worker,a.output)
    else:
        plan=prepare(a.v1_bundle,a.v1_runtime,a.candidate_bundle,a.candidate_runtime,
                     json.loads(a.texts.read_text()))
        if a.prepare_only:print("Private preflight passed:",len(plan["cases"]),"paired cases")
        else:run(plan,a.output)
