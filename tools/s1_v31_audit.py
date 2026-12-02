"""Read-only V31 audit: no GPU, no raw sentences/transcripts in reports."""
import argparse,json,math,re,statistics,unicodedata,hashlib
from collections import Counter,defaultdict
from pathlib import Path

def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKC",s).casefold() if c.isalnum())

def text_sha(text):
    normalized=norm(text)
    if not normalized:raise ValueError("Empty normalized transcript")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

def edits(a,b):
    # Deterministic minimum edit alignment; ties prefer substitution.
    old=[(i,0,0,i) for i in range(len(b)+1)]
    for i,x in enumerate(a,1):
        new=[(i,0,i,0)]
        for j,y in enumerate(b,1):
            n,s,d,k=old[j-1];sub=(n+(x!=y),s+(x!=y),d,k)
            n,s,d,k=old[j];dele=(n+1,s,d+1,k)
            n,s,d,k=new[-1];ins=(n+1,s,d,k+1)
            new.append(min((sub,dele,ins),key=lambda v:v[0]))
        old=new
    return old[-1]

def summarize(rows):
    if not rows:return {"cases":0}
    e=sum(r["errors"] for r in rows);n=sum(r["chars"] for r in rows)
    return dict(cases=len(rows),chars=n,errors=e,cer=e/n,macro_cer=statistics.mean(r["errors"]/r["chars"] for r in rows),
      sv=statistics.mean(r["sv"] for r in rows),catastrophic=sum(r["errors"]/r["chars"]>=.5 for r in rows),
      exact=sum(r["errors"]==0 for r in rows),substitutions=sum(r["sub"] for r in rows),
      deletions=sum(r["delete"] for r in rows),insertions=sum(r["insert"] for r in rows))

def audit(report,req,asr,sv,shards):
    assert report["profile"]=="public-ko-synthetic-scale-v31-retry" and report["status"]=="completed"
    assert report["code_sha"]=="d77f2f4971c3e72f98707b14cb4aa35416c8382c"
    assert asr["backend"]=="ct2_cuda_float32" and sv["backend"]=="cuda_fp32"
    assert len(req["samples"])==len(asr["scores"])==len(sv["scores"])==64
    assert len(shards)==2 and all(len(s)==1000 for s in shards)
    allrows=shards[0]+shards[1]
    assert len({r["target_text_sha256"] for r in allrows})==2000
    assert sum(r["status"]=="structurally_valid" for r in allrows)==1981
    reasons=Counter(x for r in allrows for x in r["reasons"])
    buckets=defaultdict(list);speakers=defaultdict(list);rows=[]
    seen=set()
    for item,a,b in zip(req["samples"],asr["scores"],sv["scores"]):
        assert all(item[k]==a[k] for k in ("label","reference_index","text_index"))
        assert all(item[k]==b[k] for k in ("label","reference_index","text_index") if k in b)
        assert 1<=item["text_index"]<=len(req["texts"])
        assert 1<=item["reference_index"]<=len(req["references"])
        t=req["texts"][item["text_index"]-1]
        m=re.search(r"/gpu([01])/stage-0-audit-(\d+)\.wav$",item["path"])
        assert m
        key=(int(m[1]),int(m[2]));assert key not in seen and key[1]<len(shards[key[0]])
        seen.add(key)
        r=shards[key[0]][key[1]]
        assert r["target_text_sha256"]==text_sha(t)
        t0=norm(t);actual=a["_normalized"];e,s,d,k=edits(t0,actual)
        assert t0 and e==a["char_errors"] and len(t0)==a["char_count"]
        assert math.isfinite(b["speaker_cosine"]) and -1<=b["speaker_cosine"]<=1
        n=len(t0);ratio=len(r["target"])/max(1,len(r["target_phones"]))
        record=dict(errors=e,chars=n,sv=b["speaker_cosine"],sub=s,delete=d,insert=k)
        rows.append(record);speakers[r["ref_speaker"]].append(record)
        tags=["length:"+("short" if n<20 else "medium" if n<40 else "long"),
              "digits:"+("yes" if any(c.isdigit() for c in t) else "no"),
              "stop:"+r["stop"]["stop_reason"],"status:"+r["status"],
              "ratio:"+("low" if ratio<1 else "high" if ratio>2.5 else "middle")]
        for tag in tags:buckets[tag].append(record)
    out=summarize(rows)
    assert abs(out["cer"]-report["stages"][0]["audit"]["cer"])<1e-12
    assert abs(out["sv"]-report["stages"][0]["audit"]["sv"])<1e-12
    grouped=[summarize(v) for v in speakers.values()]
    worst=sorted(rows,key=lambda r:r["errors"],reverse=True)
    return dict(overall=out,buckets={k:summarize(v) for k,v in sorted(buckets.items())},
        sampled_speakers=len(speakers),speaker_macro_cer=statistics.mean(v["cer"] for v in grouped),
        speaker_cer_range=[min(v["cer"] for v in grouped),max(v["cer"] for v in grouped)],
        top5_error_share=sum(r["errors"] for r in worst[:5])/max(1,out["errors"]),
        quarantined_reasons=dict(reasons),structural_accepted=1981,total_generated=2000,
        scope="descriptive, 64 nonindependent audit cases, one ASR; not causal or a quality approval")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--selftest",action="store_true");p.add_argument("--root",type=Path)
    a=p.parse_args()
    if a.selftest:
        assert edits("가나다","가다")== (1,0,1,0)
        assert edits("가나","가다가")== (2,1,0,1)
        assert edits("가","가나")== (1,0,0,1)
        print("V31 edit decomposition fixtures passed")
        return
    root=a.root
    def read(n):return json.loads((root/n).read_text())
    shards=[[json.loads(l) for l in (root/f"gpu{i}.jsonl").read_text().splitlines()] for i in range(2)]
    out=audit(read("s1-next-result.json"),read("stage-0-request.json"),read("stage-0-asr.json"),read("stage-0-sv.json"),shards)
    (root/"v31-audit.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    print("V31_AUDIT_BEGIN");print(json.dumps(out,indent=2,allow_nan=False));print("V31_AUDIT_END")

if __name__=="__main__":main()
