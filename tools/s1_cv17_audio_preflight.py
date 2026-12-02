"""CPU-only Common Voice Korean audio preflight. Never approves training."""
import argparse,hashlib,json,math,shutil,subprocess,tarfile,tempfile
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

REPO="fsicoli/common_voice_17_0"
REVISION="8262c16bf297c87a9cd88c51997c4758ed7a8ba2"
DEFAULT_MINIMA={"cal_rows":200,"audit_rows":60,"cal_speakers":20,"audit_speakers":8,
                "cal_3-8":40,"cal_9-12":50,"audit_3-8":10,"audit_9-12":15}

def decode_mp3(data):
    if not shutil.which("ffmpeg"):raise RuntimeError("ffmpeg unavailable")
    p=subprocess.run(["ffmpeg","-v","error","-i","pipe:0","-f","f32le","-ar","16000","-ac","1","pipe:1"],
                     input=data,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
    if p.returncode or not p.stdout or len(p.stdout)%4:raise ValueError("MP3 decode failed")
    x=np.frombuffer(p.stdout,dtype="<f4")
    if x.size<1600 or not np.isfinite(x).all():raise ValueError("Invalid decoded PCM")
    return x

def audio_metrics(data,expected_seconds):
    x=decode_mp3(data);a=np.abs(x);dur=len(x)/16000.
    return dict(duration=dur,duration_delta=abs(dur-expected_seconds),
        rms=float(np.sqrt(np.mean(x.astype(np.float64)**2))),peak=float(a.max()),
        clip_fraction=float(np.mean(a>=.999)),silence_fraction=float(np.mean(a<1e-4)),
        pcm_sha256=hashlib.sha256(x.tobytes()).hexdigest())

def reject_reasons(m):
    out=[]
    if not .75<=m["duration"]<=4.75 or m["duration_delta"]>.35:out.append("duration")
    if m["rms"]<1e-4:out.append("low_rms")
    if m["peak"]<.005:out.append("low_peak")
    if m["clip_fraction"]>.005:out.append("clipping")
    if m["silence_fraction"]>.98:out.append("mostly_silent")
    return out

def audit(selection,audio,minima=DEFAULT_MINIMA):
    if not selection:raise ValueError("Empty selection")
    ids=[r["id"] for r in selection]
    if len(ids)!=len(set(ids)) or set(ids)!=set(audio):raise ValueError("Audio/selection identity mismatch")
    accepted=[];reasons=Counter();seen_pcm=set()
    for r in selection:
        m=audio_metrics(audio[r["id"]],r["seconds"])
        why=reject_reasons(m)
        if m["pcm_sha256"] in seen_pcm:why.append("duplicate_pcm")
        seen_pcm.add(m["pcm_sha256"])
        if why:
            reasons.update(why);continue
        accepted.append((r,m))
    counts=Counter();speakers=defaultdict(set)
    for r,_ in accepted:
        role=r["role"];b=r["bin"];counts[f"{role}_rows"]+=1;counts[f"{role}_{b}"]+=1
        speakers[role].add(r["speaker_id"])
    counts["cal_speakers"]=len(speakers["cal"]);counts["audit_speakers"]=len(speakers["audit"])
    vals={k:counts[k] for k in minima}
    passed=all(vals[k]>=v for k,v in minima.items())
    rms=[m["rms"] for _,m in accepted];delta=[m["duration_delta"] for _,m in accepted]
    return dict(total=len(selection),accepted=len(accepted),rejected=len(selection)-len(accepted),
        rejection_reasons=dict(reasons),counts=dict(counts),criteria=minima,audio_floor_met=passed,
        rms_median=float(np.median(rms)) if rms else None,
        duration_delta_p95=float(np.quantile(delta,.95)) if delta else None,
        audio_verified=passed,frontend_phones_verified=False,ssl_tokens_verified=False,training_approved=False,
        scope="CPU decode/level/integrity screen only; no ASR, speaker metric, frontend phones or semantic tokens.")

def download_selected(selection):
    from huggingface_hub import hf_hub_download
    n=json.loads(Path(hf_hub_download(REPO,"n_shards.json",repo_type="dataset",revision=REVISION)).read_text())["ko"]
    wanted=defaultdict(set)
    for r in selection:wanted[r["split"]].add(r["id"])
    found={}
    for split,ids in wanted.items():
        for i in range(n.get(split,0)):
            path=hf_hub_download(REPO,f"audio/ko/{split}/ko_{split}_{i}.tar",repo_type="dataset",revision=REVISION)
            with tarfile.open(path,"r") as tar:
                for member in tar:
                    if not member.isfile():continue
                    name=Path(member.name).name
                    if name not in ids or name in found:continue
                    f=tar.extractfile(member)
                    if f is not None:found[name]=f.read()
            if ids<=found.keys():break
    missing=set(r["id"] for r in selection)-found.keys()
    if missing:raise ValueError(f"Missing selected audio: {len(missing)}")
    return found

def selftest():
    if not shutil.which("ffmpeg"):raise RuntimeError("ffmpeg required for selftest")
    def mp3(freq,amp=.1,seconds=1.2):
        sr=16000
        t=np.arange(int(sr*seconds))/sr
        x=(amp*np.sin(2*np.pi*freq*t)).astype("<f4")
        p=subprocess.run(["ffmpeg","-v","error","-f","f32le","-ar","16000","-ac","1","-i","pipe:0",
                          "-f","mp3","-b:a","64k","pipe:1"],input=x.tobytes(),stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE,check=True,timeout=30)
        return p.stdout
    selection=[];audio={}
    minima={"cal_rows":4,"audit_rows":2,"cal_speakers":2,"audit_speakers":1,
            "cal_3-8":2,"cal_9-12":2,"audit_3-8":1,"audit_9-12":1}
    specs=[("cal","3-8","c1"),("cal","3-8","c2"),("cal","9-12","c1"),("cal","9-12","c2"),
           ("audit","3-8","a1"),("audit","9-12","a1")]
    for i,(role,b,sp) in enumerate(specs):
        ident=f"x{i}.mp3";selection.append(dict(id=ident,role=role,bin=b,speaker_id=sp,seconds=1.2,split="train"))
        audio[ident]=mp3(300+i*31)
    good=audit(selection,audio,minima)
    assert good["audio_floor_met"] and good["accepted"]==6 and not good["training_approved"]
    bad=dict(audio);bad["x0.mp3"]=mp3(300,amp=1e-5)
    failed=audit(selection,bad,minima)
    assert not failed["audio_floor_met"] and failed["rejected"]==1 and failed["rejection_reasons"]["low_rms"]==1
    dup=dict(audio);dup["x1.mp3"]=dup["x0.mp3"]
    assert audit(selection,dup,minima)["rejection_reasons"]["duplicate_pcm"]==1
    try:audit(selection,{k:v for k,v in audio.items() if k!="x0.mp3"},minima)
    except ValueError:pass
    else:raise AssertionError("Missing audio accepted")
    print("CV17 audio preflight: ffmpeg decode, level/duration, duplicate PCM, role/bin floors and fail-closed fixtures passed")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");p.add_argument("--root",type=Path);a=p.parse_args()
    if a.selftest:selftest()
    else:
        from tools.s1_cv17_short_real_inventory import REPO as META_REPO,REVISION as META_REV,parse_durations,parse_tsv,blocked_from_private,select
        from huggingface_hub import hf_hub_download
        if META_REPO!=REPO or META_REV!=REVISION:raise ValueError("Metadata/audio source mismatch")
        root=a.root;dur=parse_durations(hf_hub_download(REPO,"transcript/ko/clip_durations.tsv",repo_type="dataset",revision=REVISION))
        rows=[]
        for split in ("train","dev","test"):
            path=hf_hub_download(REPO,f"transcript/ko/{split}.tsv",repo_type="dataset",revision=REVISION)
            rows.extend(parse_tsv(path,split,dur))
        summary,cal,aud=select(rows,blocked_from_private(root))
        if not summary["metadata_floor_met"]:
            raise ValueError("Metadata floor failed; audio download blocked")
        selection=[dict(r,role="cal") for r in cal]+[dict(r,role="audit") for r in aud]
        result=audit(selection,download_selected(selection))
        (root/"cv17-audio-summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        print("CV17_AUDIO_BEGIN");print(json.dumps(result,indent=2,allow_nan=False));print("CV17_AUDIO_END")
