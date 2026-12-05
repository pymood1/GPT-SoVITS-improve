"""Common Voice Korean 17 metadata inventory; no audio/GPU and never approves training."""
import argparse,csv,hashlib,json,random,unicodedata
from collections import Counter,defaultdict
from pathlib import Path

REPO="fsicoli/common_voice_17_0"
REVISION="8262c16bf297c87a9cd88c51997c4758ed7a8ba2"
LICENSE="CC0-1.0"
SEED=20261202

def norm(text):
    return "".join(c for c in unicodedata.normalize("NFKC",text).casefold() if c.isalnum())

def text_bin(text):
    s=norm(text)
    if not 3<=len(s)<=24 or sum("가"<=c<="힣" for c in s)<.9*len(s):
        return None
    return "3-8" if len(s)<=8 else ("9-12" if len(s)<=12 else ("13-20" if len(s)<=20 else "21-24"))

def parse_durations(path):
    out={}
    with Path(path).open(encoding="utf-8",newline="") as f:
        for r in csv.DictReader(f,delimiter="\t"):
            clip=r.get("clip") or r.get("path")
            raw=r.get("duration[ms]") or r.get("duration_ms") or r.get("duration")
            if not clip or raw in (None,""):continue
            ms=int(float(raw))
            if ms<=0:continue
            if clip in out and out[clip]!=ms:raise ValueError("Conflicting clip duration")
            out[clip]=ms
    if not out:raise ValueError("Empty duration table")
    return out

def parse_tsv(path,split,durations):
    out=[]
    with Path(path).open(encoding="utf-8",newline="") as f:
        for r in csv.DictReader(f,delimiter="\t",quoting=csv.QUOTE_NONE):
            clip=r.get("path","");text=r.get("sentence","");speaker=r.get("client_id","")
            if not clip or not text or not speaker:continue
            ms=durations.get(clip)
            if ms is None:continue
            def integer(key):
                try:return int(r.get(key) or 0)
                except ValueError:return 0
            out.append(dict(id=clip,speaker_id=speaker,text=text,seconds=ms/1000.,split=split,
                            up_votes=integer("up_votes"),down_votes=integer("down_votes")))
    return out

def blocked_from_private(root):
    root=Path(root);texts=set()
    for name in ("v30-train.json","v30-validation.json","v17-train.json","v17-guard.json","v24-ko.json"):
        m=json.loads((root/name).read_text())
        if not m.get("pairs"):raise ValueError(name+": empty manifest")
        for p in m["pairs"]:
            for r in [p["reference"],*p["targets"]]:texts.add(r["text"])
    plan=json.loads((root/"v31-plan.json").read_text())
    if len(plan["targets"])!=9000:raise ValueError("Unexpected V31 plan")
    texts.update(r["text"] for r in plan["targets"])
    return texts

MINIMA={"cal_rows":200,"audit_rows":60,"cal_speakers":20,"audit_speakers":8,
        "cal_3-8":40,"cal_9-12":50,"audit_3-8":10,"audit_9-12":15}
CAL_CAPS={"3-8":75,"9-12":100,"13-20":100,"21-24":25}
AUDIT_CAPS={"3-8":25,"9-12":35,"13-20":30,"21-24":10}

def build_groups(rows,blocked_texts):
    blocked={norm(t) for t in blocked_texts};groups=defaultdict(dict);seen_ids=set()
    for r in rows:
        n=norm(r["text"]);b=text_bin(r["text"])
        if b is None or n in blocked or not .8<=r["seconds"]<=4.5 or r["down_votes"]>r["up_votes"]+1:
            continue
        if r["id"] in seen_ids:raise ValueError("Duplicate clip id across splits")
        seen_ids.add(r["id"])
        old=groups[r["speaker_id"]].get(n)
        if old is None or (r["down_votes"],-r["up_votes"],r["id"])<(old["down_votes"],-old["up_votes"],old["id"]):
            groups[r["speaker_id"]][n]=dict(r,bin=b)
    return groups

def choose(groups,pool,caps,used):
    chosen=[];counts=Counter()
    for b,cap in caps.items():
        queues={sp:iter(sorted((r for r in groups[sp].values() if r["bin"]==b),
                  key=lambda r:(hashlib.sha256((str(SEED)+norm(r["text"])).encode()).hexdigest(),r["id"])))
                for sp in sorted(pool)}
        while counts[b]<cap:
            progress=False
            for sp in sorted(pool):
                if counts[b]>=cap:break
                r=next((r for r in queues[sp] if norm(r["text"]) not in used),None)
                if r is not None:
                    used.add(norm(r["text"]));chosen.append(r);counts[b]+=1;progress=True
            if not progress:break
    return chosen,dict(counts)

def evaluate_partition(groups,audit_sp):
    speakers=set(groups);cal_sp=speakers-set(audit_sp);used=set()
    audit,ab=choose(groups,audit_sp,AUDIT_CAPS,used)
    cal,cb=choose(groups,cal_sp,CAL_CAPS,used)
    cal_s={r["speaker_id"] for r in cal};aud_s={r["speaker_id"] for r in audit}
    assert not cal_s&aud_s and len(used)==len(cal)+len(audit)
    vals={"cal_rows":len(cal),"audit_rows":len(audit),"cal_speakers":len(cal_s),"audit_speakers":len(aud_s),
          "cal_3-8":cb.get("3-8",0),"cal_9-12":cb.get("9-12",0),
          "audit_3-8":ab.get("3-8",0),"audit_9-12":ab.get("9-12",0)}
    ratios=[vals[k]/v for k,v in MINIMA.items()]
    hard=sum(vals[k]<v for k,v in MINIMA.items())
    deficit=sum(max(0.,1.-vals[k]/v) for k,v in MINIMA.items())
    # Metadata-only objective fixed before audio/ASR outcomes: satisfy floors first,
    # then maximize the weakest coverage ratio and retained row count.
    score=(-hard,-deficit,min(ratios),len(cal)+len(audit),sum(cb.values())+sum(ab.values()))
    return score,cal,audit,cb,ab,vals

def best_partition(groups,draws=6000):
    speakers=sorted(groups)
    if len(speakers)<MINIMA["cal_speakers"]+MINIMA["audit_speakers"]:
        k=max(1,min(len(speakers)-1,len(speakers)//4))
        return (*evaluate_partition(groups,set(speakers[:k])),1)
    max_audit=min(15,len(speakers)-MINIMA["cal_speakers"])
    rng=random.Random(SEED);shuffled=speakers[:];rng.shuffle(shuffled);candidates=[]
    short_rank=sorted(speakers,key=lambda sp:(-sum(r["bin"] in ("3-8","9-12") for r in groups[sp].values()),sp))
    for k in range(MINIMA["audit_speakers"],max_audit+1):
        candidates += [frozenset(shuffled[:k]),frozenset(short_rank[:k]),frozenset(short_rank[-k:])]
    for _ in range(draws):
        k=rng.randint(MINIMA["audit_speakers"],max_audit)
        candidates.append(frozenset(rng.sample(speakers,k)))
    best=None;seen=set()
    for audit_sp in candidates:
        if audit_sp in seen:continue
        seen.add(audit_sp);result=evaluate_partition(groups,set(audit_sp))
        if best is None or result[0]>best[0]:best=result
    if best is None:raise ValueError("No speaker partition candidate")
    return (*best,len(seen))

def select(rows,blocked_texts,draws=6000):
    groups=build_groups(rows,blocked_texts);speakers=sorted(s for s,g in groups.items() if g)
    score,cal,audit,cb,ab,vals,partitions=best_partition(groups,draws)
    summary=dict(dataset=REPO,revision=REVISION,license=LICENSE,raw_rows=len(rows),
        eligible_rows=sum(len(g) for g in groups.values()),candidate_speakers=len(speakers),
        available_by_bin={b:sum(r["bin"]==b for g in groups.values() for r in g.values()) for b in CAL_CAPS},
        calibration=dict(rows=len(cal),speakers=len({r["speaker_id"] for r in cal}),bins=cb),
        audit=dict(rows=len(audit),speakers=len({r["speaker_id"] for r in audit}),bins=ab),
        metadata_floor_met=all(vals[k]>=v for k,v in MINIMA.items()),
        partition_search=dict(candidates=partitions,hard_deficits=-score[0],normalized_deficit=-score[1],
                              weakest_coverage=score[2],criteria=MINIMA),
        audio_verified=False,frontend_phones_verified=False,ssl_tokens_verified=False,training_approved=False,
        scope="Metadata-only Common Voice screen; speaker partition optimized only on predeclared length/count coverage. No audio/ASR/model outcomes.")
    return summary,cal,audit

def selftest():
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        root=Path(tmp);dur=root/"dur.tsv";rows=[]
        with dur.open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=["clip","duration[ms]"],delimiter="\t");w.writeheader()
            for s in range(48):
                for j in range(24):
                    clip=f"{s}-{j}.mp3";w.writerow({"clip":clip,"duration[ms]":1200+j*80})
                    n=(6,10,16,22)[j%4];text=chr(0xac00+s)+chr(0xac00+100+j)+("가"*(n-2))
                    rows.append(dict(id=clip,speaker_id=str(s),text=text,seconds=(1200+j*80)/1000.,
                                     split="train",up_votes=3,down_votes=0))
        d=parse_durations(dur);assert len(d)==48*24
        t=root/"train.tsv"
        with t.open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=["client_id","path","sentence","up_votes","down_votes"],delimiter="\t");w.writeheader()
            for r in rows:w.writerow(dict(client_id=r["speaker_id"],path=r["id"],sentence=r["text"],up_votes=3,down_votes=0))
        parsed=parse_tsv(t,"train",d);assert len(parsed)==len(rows)
        summary,cal,audit=select(parsed,[],draws=500)
        assert summary["metadata_floor_met"] and len(cal)==300 and len(audit)==100
        assert not {r["speaker_id"] for r in cal}&{r["speaker_id"] for r in audit}
        assert select(parsed,[r["text"] for r in parsed],draws=10)[0]["eligible_rows"]==0
        try:select(parsed+[parsed[0]],[],draws=10)
        except ValueError:pass
        else:raise AssertionError("Duplicate clip accepted")
        assert not summary["training_approved"] and not summary["audio_verified"]
        # A deliberately bad audit split lacks 9-12 coverage; metadata-only search must repair it.
        skew=[]
        for sp in range(35):
            kinds=(("3-8",8),("13-20",5)) if sp<10 else ((("9-12",8),("13-20",5)) if sp<20 else (("3-8",5),("9-12",5),("13-20",5)))
            j=0
            for b,cnt in kinds:
                n={"3-8":6,"9-12":10,"13-20":16}[b]
                for x in range(cnt):
                    text=chr(0xac00+sp)+chr(0xac00+100+j)+chr(0xac00+300+x)+("가"*(n-3))
                    skew.append(dict(id=f"s{sp}-{j}-{x}",speaker_id=str(sp),text=text,seconds=2.,split="train",up_votes=2,down_votes=0))
                j+=1
        g=build_groups(skew,[])
        bad=evaluate_partition(g,{str(i) for i in range(10)})
        assert bad[5]["audit_9-12"]==0 and bad[0][0]<0
        repaired=best_partition(g,draws=800)
        assert repaired[0][0]==0 and repaired[0][1]==0
    print("CV17 Korean metadata: parser, duration, blocked text, disjoint speakers and fail-closed floors passed")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");p.add_argument("--root",type=Path);a=p.parse_args()
    if a.selftest:selftest()
    else:
        from huggingface_hub import hf_hub_download
        root=a.root;dur=parse_durations(hf_hub_download(REPO,"transcript/ko/clip_durations.tsv",repo_type="dataset",revision=REVISION))
        rows=[]
        for split in ("train","dev","test"):
            path=hf_hub_download(REPO,f"transcript/ko/{split}.tsv",repo_type="dataset",revision=REVISION)
            rows.extend(parse_tsv(path,split,dur))
        summary,cal,audit=select(rows,blocked_from_private(root))
        summary["source_splits"]={s:sum(r["split"]==s for r in rows) for s in ("train","dev","test")}
        (root/"cv17-short-summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
        print("CV17_SHORT_BEGIN");print(json.dumps(summary,indent=2,allow_nan=False));print("CV17_SHORT_END")
