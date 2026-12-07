"""CPU-only pinned CV22 selected-audio preflight; never approves training."""
import argparse,hashlib,json,shutil,subprocess,tarfile
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
REPO="fsicoli/common_voice_22_0";REVISION="ae911de250fe9375d08e2daa2105b671d659d446"
MINIMA={"cal_rows":200,"audit_rows":80,"cal_speakers":20,"audit_speakers":10,"cal_3-8":60,"cal_9-12":60,"audit_3-8":20,"audit_9-12":20}
def ffmpeg_exe():
    system=shutil.which("ffmpeg")
    if system:return system
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("ffmpeg unavailable") from exc
def decode_mp3(data):
    p=subprocess.run([ffmpeg_exe(),"-v","error","-i","pipe:0","-f","f32le","-ar","16000","-ac","1","pipe:1"],input=data,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
    if p.returncode or not p.stdout or len(p.stdout)%4:raise ValueError("MP3 decode failed")
    x=np.frombuffer(p.stdout,dtype="<f4")
    if x.size<1600 or not np.isfinite(x).all():raise ValueError("Invalid decoded PCM")
    return x
def metrics(data,expected):
    x=decode_mp3(data);a=np.abs(x);dur=len(x)/16000.
    return dict(duration=dur,duration_delta=abs(dur-expected),rms=float(np.sqrt(np.mean(x.astype(np.float64)**2))),peak=float(a.max()),
      clip_fraction=float(np.mean(a>=.999)),silence_fraction=float(np.mean(a<1e-4)),pcm_sha256=hashlib.sha256(x.tobytes()).hexdigest())
def reasons(m):
    out=[]
    if not .75<=m["duration"]<=4.75 or m["duration_delta"]>.35:out.append("duration")
    if m["rms"]<1e-4:out.append("low_rms")
    if m["peak"]<.005:out.append("low_peak")
    if m["clip_fraction"]>.005:out.append("clipping")
    if m["silence_fraction"]>.98:out.append("mostly_silent")
    return out
def audit(selection,audio,minima=MINIMA):
    if not selection:raise ValueError("Empty selection")
    ids=[x["clip"] for x in selection]
    if len(ids)!=len(set(ids)) or set(ids)!=set(audio):raise ValueError("Audio/selection identity mismatch")
    accepted=[];why=Counter();seen_pcm=set()
    for x in selection:
        m=metrics(audio[x["clip"]],x["seconds"]);bad=reasons(m)
        if m["pcm_sha256"] in seen_pcm:bad.append("duplicate_pcm")
        seen_pcm.add(m["pcm_sha256"])
        if bad:why.update(bad);continue
        accepted.append((x,m))
    count=Counter();speakers=defaultdict(set)
    for x,m in accepted:
        role=x["role"];b=x["bin"];count[f"{role}_rows"]+=1;count[f"{role}_{b}"]+=1;speakers[role].add(x["speaker_id"])
    count["cal_speakers"]=len(speakers["cal"]);count["audit_speakers"]=len(speakers["audit"])
    vals={k:count[k] for k in minima};passed=all(vals[k]>=v for k,v in minima.items())
    rms=[m["rms"] for _,m in accepted];delta=[m["duration_delta"] for _,m in accepted]
    return dict(total=len(selection),accepted=len(accepted),rejected=len(selection)-len(accepted),rejection_reasons=dict(why),counts=dict(count),criteria=minima,
      audio_floor_met=passed,rms_median=float(np.median(rms)) if rms else None,duration_delta_p95=float(np.quantile(delta,.95)) if delta else None,
      audio_verified=passed,frontend_phones_verified=False,ssl_tokens_verified=False,training_approved=False,
      scope="CPU MP3 decode/integrity/level gate only; no frontend semantic tokens, ASR, SV or training approval.")
def download(selection):
    from huggingface_hub import hf_hub_download
    n=json.loads(Path(hf_hub_download(REPO,"n_shards.json",repo_type="dataset",revision=REVISION)).read_text())["ko"];wanted=defaultdict(set)
    for x in selection:wanted[x["source_split"]].add(x["clip"])
    found={}
    for split,ids in wanted.items():
        for i in range(n[split]):
            path=hf_hub_download(REPO,f"audio/ko/{split}/ko_{split}_{i}.tar",repo_type="dataset",revision=REVISION)
            with tarfile.open(path,"r") as tar:
                for member in tar:
                    if not member.isfile():continue
                    name=Path(member.name).name
                    if name not in ids or name in found:continue
                    f=tar.extractfile(member)
                    if f is not None:found[name]=f.read()
            if ids<=found.keys():break
    missing=set(x["clip"] for x in selection)-found.keys()
    if missing:raise ValueError(f"Missing selected audio: {len(missing)}")
    return found
def selftest():
    def mp3(freq,amp=.1,seconds=1.2):
        sr=16000;t=np.arange(int(sr*seconds))/sr;x=(amp*np.sin(2*np.pi*freq*t)).astype("<f4")
        p=subprocess.run([ffmpeg_exe(),"-v","error","-f","f32le","-ar","16000","-ac","1","-i","pipe:0","-f","mp3","-b:a","64k","pipe:1"],input=x.tobytes(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=30);return p.stdout
    minima={"cal_rows":4,"audit_rows":2,"cal_speakers":2,"audit_speakers":1,"cal_3-8":2,"cal_9-12":2,"audit_3-8":1,"audit_9-12":1}
    specs=[("cal","3-8","c1"),("cal","3-8","c2"),("cal","9-12","c1"),("cal","9-12","c2"),("audit","3-8","a1"),("audit","9-12","a1")]
    sel=[];audio={}
    for i,(role,b,sp) in enumerate(specs):
        clip=f"x{i}.mp3";sel.append(dict(clip=clip,role=role,bin=b,speaker_id=sp,seconds=1.2,source_split="train"));audio[clip]=mp3(300+i*37)
    good=audit(sel,audio,minima);assert good["audio_floor_met"] and good["accepted"]==6 and not good["training_approved"]
    bad=dict(audio);bad["x0.mp3"]=mp3(300,amp=1e-5);x=audit(sel,bad,minima);assert not x["audio_floor_met"] and x["rejection_reasons"]["low_rms"]==1
    dup=dict(audio);dup["x1.mp3"]=dup["x0.mp3"];assert audit(sel,dup,minima)["rejection_reasons"]["duplicate_pcm"]==1
    try:audit(sel,{k:v for k,v in audio.items() if k!="x0.mp3"},minima)
    except ValueError:pass
    else:raise AssertionError("Missing audio accepted")
    print("CV22 audio gate: ffmpeg decode, duration/level, duplicate PCM and fail-closed floors passed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");p.add_argument("--root",type=Path);a=p.parse_args()
    if a.selftest:selftest()
    else:
        from tools.s1_cv22_short_real_inventory import REPO as MREPO,REVISION as MREV,parse_durations,parse_tsv,blocked_from_private,select
        from huggingface_hub import hf_hub_download
        if (MREPO,MREV)!=(REPO,REVISION):raise ValueError("Metadata/audio source mismatch")
        root=a.root;dur=parse_durations(hf_hub_download(REPO,"transcript/ko/clip_durations.tsv",repo_type="dataset",revision=REVISION));rows=[]
        for split in ("train","dev","test"):rows+=parse_tsv(hf_hub_download(REPO,f"transcript/ko/{split}.tsv",repo_type="dataset",revision=REVISION),split,dur)
        summary,cal,aud=select(rows,blocked_from_private(root))
        if not summary["metadata_floor_met"]:raise ValueError("Metadata floor failed; audio blocked")
        selection=[dict(x,role="cal") for x in cal]+[dict(x,role="audit") for x in aud]
        out=audit(selection,download(selection));s=json.dumps(out,indent=2,allow_nan=False);(root/"cv22-audio-summary.json").write_text(s)
        print("CV22_AUDIO_BEGIN");print(s);print("CV22_AUDIO_END")
