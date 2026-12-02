"""Pinned Common Voice 22 Korean short-real inventory; metadata-only, no audio/GPU."""
import argparse,csv,hashlib,json,random,unicodedata
from collections import Counter,defaultdict
from pathlib import Path
REPO="fsicoli/common_voice_22_0";REVISION="ae911de250fe9375d08e2daa2105b671d659d446";LICENSE="CC0-1.0";SEED=20261202
BINS=("3-8","9-12","13-20","21-24")
MINIMA={"cal_rows":200,"audit_rows":80,"cal_speakers":20,"audit_speakers":10,"cal_3-8":60,"cal_9-12":60,"audit_3-8":20,"audit_9-12":20}
CAL_CAPS={"3-8":70,"9-12":70,"13-20":100,"21-24":25};AUDIT_CAPS={"3-8":25,"9-12":25,"13-20":40,"21-24":10}
def norm(text):return "".join(c for c in unicodedata.normalize("NFKC",text).casefold() if c.isalnum())
def text_bin(text):
    s=norm(text)
    if not 3<=len(s)<=24 or sum("가"<=x<="힣" for x in s)<.9*len(s):return None
    return "3-8" if len(s)<=8 else ("9-12" if len(s)<=12 else ("13-20" if len(s)<=20 else "21-24"))
def parse_durations(path):
    out={}
    with Path(path).open(encoding="utf-8",newline="") as f:
        for x in csv.DictReader(f,delimiter="\t"):
            clip=x.get("clip") or x.get("path");raw=x.get("duration[ms]") or x.get("duration_ms") or x.get("duration")
            if not clip or raw in (None,""):continue
            ms=int(float(raw))
            if ms<=0:continue
            if clip in out and out[clip]!=ms:raise ValueError("Conflicting duration")
            out[clip]=ms
    if not out:raise ValueError("Empty duration table")
    return out
def parse_tsv(path,split,durations):
    out=[]
    with Path(path).open(encoding="utf-8",newline="") as f:
        for x in csv.DictReader(f,delimiter="\t",quoting=csv.QUOTE_NONE):
            clip=x.get("path","");text=x.get("sentence","");speaker=x.get("client_id","")
            if not clip or not text or not speaker or clip not in durations:continue
            def integer(k):
                try:return int(x.get(k) or 0)
                except ValueError:return 0
            out.append(dict(id=f"{split}:{clip}",clip=clip,speaker_id=speaker,text=text,seconds=durations[clip]/1000.,
                            source_split=split,up_votes=integer("up_votes"),down_votes=integer("down_votes")))
    return out
def blocked_from_private(root):
    root=Path(root);texts=set()
    for name in ("v30-train.json","v30-validation.json","v17-train.json","v17-guard.json","v24-ko.json"):
        m=json.loads((root/name).read_text())
        if not m.get("pairs"):raise ValueError(name+": empty manifest")
        for p in m["pairs"]:
            for x in [p["reference"],*p["targets"]]:texts.add(x["text"])
    plan=json.loads((root/"v31-plan.json").read_text())
    if len(plan["targets"])!=9000:raise ValueError("Unexpected V31 plan")
    texts.update(x["text"] for x in plan["targets"]);return texts
def build_groups(rows,blocked_texts):
    blocked={norm(x) for x in blocked_texts};groups=defaultdict(dict);ids=set()
    for x in rows:
        if x["id"] in ids:raise ValueError("Duplicate split/clip identity")
        ids.add(x["id"]);b=text_bin(x["text"]);n=norm(x["text"])
        if b is None or n in blocked or not .8<=x["seconds"]<=4.5 or x["down_votes"]>x["up_votes"]+1:continue
        old=groups[x["speaker_id"]].get(n)
        if old is None or (x["down_votes"],-x["up_votes"],x["id"])<(old["down_votes"],-old["up_votes"],old["id"]):
            groups[x["speaker_id"]][n]=dict(x,bin=b)
    return groups
def choose(groups,pool,caps,used):
    selected=[];counts=Counter()
    for b,cap in caps.items():
        queues={sp:iter(sorted((x for x in groups[sp].values() if x["bin"]==b),
                  key=lambda x:(hashlib.sha256((str(SEED)+b+norm(x["text"])).encode()).hexdigest(),x["id"]))) for sp in sorted(pool)}
        while counts[b]<cap:
            progress=False
            for sp in sorted(pool):
                if counts[b]>=cap:break
                x=next((x for x in queues[sp] if norm(x["text"]) not in used),None)
                if x is not None:used.add(norm(x["text"]));selected.append(x);counts[b]+=1;progress=True
            if not progress:break
    return selected,dict(counts)
def evaluate(groups,audit_sp):
    allsp=set(groups);cal_sp=allsp-set(audit_sp);used=set();aud,ab=choose(groups,audit_sp,AUDIT_CAPS,used);cal,cb=choose(groups,cal_sp,CAL_CAPS,used)
    cs={x["speaker_id"] for x in cal};as_={x["speaker_id"] for x in aud};assert not cs&as_ and len(used)==len(cal)+len(aud)
    v={"cal_rows":len(cal),"audit_rows":len(aud),"cal_speakers":len(cs),"audit_speakers":len(as_),"cal_3-8":cb.get("3-8",0),"cal_9-12":cb.get("9-12",0),"audit_3-8":ab.get("3-8",0),"audit_9-12":ab.get("9-12",0)}
    ratios=[v[k]/m for k,m in MINIMA.items()]
    score=(-sum(v[k]<m for k,m in MINIMA.items()),-sum(max(0,1-v[k]/m) for k,m in MINIMA.items()),min(ratios),len(cal)+len(aud),len(cs)+len(as_))
    return score,cal,aud,cb,ab,v
def best_partition(groups,draws=12000):
    speakers=sorted(groups)
    if len(speakers)<MINIMA["cal_speakers"]+MINIMA["audit_speakers"]:raise ValueError("Insufficient speakers")
    rng=random.Random(SEED);rank=sorted(speakers,key=lambda sp:-sum(x["bin"] in ("3-8","9-12") for x in groups[sp].values()))
    cand=[];mx=min(25,len(speakers)-MINIMA["cal_speakers"])
    for k in range(MINIMA["audit_speakers"],mx+1):cand.extend((frozenset(rank[:k]),frozenset(rank[-k:])))
    for _ in range(draws):
        k=rng.randint(MINIMA["audit_speakers"],mx);cand.append(frozenset(rng.sample(speakers,k)))
    best=None;seen=set()
    for a in cand:
        if a in seen:continue
        seen.add(a);z=evaluate(groups,set(a))
        if best is None or z[0]>best[0]:best=z
    return (*best,len(seen))
def select(rows,blocked_texts,draws=12000):
    groups=build_groups(rows,blocked_texts);score,cal,aud,cb,ab,v,n=best_partition(groups,draws)
    available={b:len({norm(x["text"]) for g in groups.values() for x in g.values() if x["bin"]==b}) for b in BINS}
    summary=dict(dataset=REPO,revision=REVISION,license=LICENSE,raw_rows=len(rows),eligible_rows=sum(len(g) for g in groups.values()),candidate_speakers=len(groups),available_by_bin=available,
      calibration=dict(rows=len(cal),speakers=len({x["speaker_id"] for x in cal}),bins=cb),audit=dict(rows=len(aud),speakers=len({x["speaker_id"] for x in aud}),bins=ab),
      metadata_floor_met=all(v[k]>=m for k,m in MINIMA.items()),partition_search=dict(candidates=n,hard_deficits=-score[0],normalized_deficit=-score[1],weakest_coverage=score[2],criteria=MINIMA),
      audio_verified=False,frontend_phones_verified=False,ssl_tokens_verified=False,training_approved=False,
      scope="Pinned CV22 metadata only; speaker partition uses predeclared text-length/count coverage, no audio/ASR/model outcomes.")
    return summary,cal,aud
def selftest():
    rows=[]
    for s in range(48):
        for j in range(30):
            n=(6,10,16,22)[j%4];text=chr(0xac00+s)+chr(0xac00+100+j)+("가"*(n-2))
            rows.append(dict(id=f"{s}:{j}",clip=f"{s}-{j}.mp3",speaker_id=str(s),text=text,seconds=1.2+(j%4)*.3,source_split=("train" if s<4 else ("dev" if s<26 else "test")),up_votes=3,down_votes=0))
    z,cal,aud=select(rows,[],draws=1000)
    assert z["metadata_floor_met"] and z["calibration"]["bins"]["3-8"]>=60 and z["audit"]["bins"]["9-12"]>=20
    assert not {x["speaker_id"] for x in cal}&{x["speaker_id"] for x in aud};assert not {norm(x["text"]) for x in cal}&{norm(x["text"]) for x in aud}
    assert sum(len(g) for g in build_groups(rows,[x["text"] for x in rows]).values())==0
    try:build_groups(rows+[rows[0]],[])
    except ValueError:pass
    else:raise AssertionError("Duplicate identity accepted")
    assert not z["training_approved"] and not z["audio_verified"]
    print("CV22 Korean metadata: global speaker repartition, short-bin floors, text isolation and duplicate fail-close passed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");p.add_argument("--root",type=Path);a=p.parse_args()
    if a.selftest:selftest()
    else:
        from huggingface_hub import hf_hub_download
        root=a.root;dur=parse_durations(hf_hub_download(REPO,"transcript/ko/clip_durations.tsv",repo_type="dataset",revision=REVISION));rows=[]
        for split in ("train","dev","test"):rows+=parse_tsv(hf_hub_download(REPO,f"transcript/ko/{split}.tsv",repo_type="dataset",revision=REVISION),split,dur)
        summary,cal,aud=select(rows,blocked_from_private(root));(root/"cv22-short-summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
        print("CV22_SHORT_BEGIN");print(json.dumps(summary,indent=2,allow_nan=False));print("CV22_SHORT_END")
