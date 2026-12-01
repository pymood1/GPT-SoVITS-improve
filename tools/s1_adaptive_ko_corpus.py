"""Adaptive speaker-balanced, globally distinct public Korean corpus.
Two-pass parquet scan, metadata only in memory. No training or downloads on import.
"""
from collections import defaultdict, Counter
import hashlib
import io
import json
from pathlib import Path
import random
from tools.prepare_s1_korean_replay import normalize


def allocate(rows, desired=1000, min_targets=400, min_speakers=20, max_speakers=50, seed=20261201):
    groups=defaultdict(dict)
    for r in rows:
        k=normalize(r["text"])
        if k:
            groups[str(r["speaker_id"])].setdefault(k,r)
    # Reserve references first, preferring infrequent transcripts; allocate
    # targets round-robin, without per-speaker minimum beyond one target.
    frequency=Counter(k for g in groups.values() for k in g)
    eligible=[s for s,g in groups.items() if len(g)>=2]
    rng=random.Random(seed);rng.shuffle(eligible)
    eligible.sort(key=lambda s:len(groups[s]),reverse=True)
    used_text=set();used_audio=set();used_id=set()
    def available(r):
        return normalize(r["text"]) not in used_text and r["sha256"] not in used_audio and r["id"] not in used_id
    def take(r):
        used_text.add(normalize(r["text"]));used_audio.add(r["sha256"]);used_id.add(r["id"])
    pairs=[]; queues={}
    for sid in eligible:
        g=sorted(groups[sid].values(),key=lambda r:(frequency[normalize(r["text"])],r["id"]))
        if sum(available(r) for r in g)<2:continue
        ref=next(r for r in g if available(r));take(ref)
        pairs.append(dict(speaker_id=sid,reference=ref,targets=[]))
        queues[sid]=iter(g)
        if len(pairs)==max_speakers:break
    n=0
    while n<desired:
        progress=0
        for p in pairs:
            if n==desired:break
            r=next((r for r in queues[p["speaker_id"]] if available(r)),None)
            if r is not None:
                take(r);p["targets"].append(r);n+=1;progress+=1
        if not progress:break
    pairs=[p for p in pairs if p["targets"]]
    summary=dict(eligible_speakers=len(eligible),candidate_utterances=sum(map(len,groups.values())),
        candidate_unique_texts=len(frequency),selected_speakers=len(pairs),selected_targets=n,
        requested_targets=desired,min_targets=min_targets,min_speakers=min_speakers,
        targets_per_speaker=[len(p["targets"]) for p in pairs])
    print(json.dumps({"event":"corpus_inventory",**summary}),flush=True)
    if n<min_targets or len(pairs)<min_speakers:
        raise ValueError("Adaptive corpus below minimum independent speaker/text floor")
    return pairs,summary


def prepare_adaptive(output,*,revision,excluded_speakers=(),excluded_texts=(),excluded_hashes=(),report_path=None):
    import numpy as np
    import soundfile as sf
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi,hf_hub_download
    repo="kresnik/zeroth_korean"
    blocked_speakers=set(map(str,excluded_speakers));blocked_texts={normalize(t) for t in excluded_texts}
    blocked_hashes=set(excluded_hashes)
    paths=sorted(p for p in HfApi().list_repo_files(repo,repo_type="dataset",revision=revision)
                 if p.endswith(".parquet") and "train" in p.rsplit("/",1)[-1])
    if not paths:raise ValueError("No pinned train parquet")
    rows=[];counts=Counter();seen=set();local={}
    def decode(row):
        raw=row["audio"]["bytes"]
        if not raw:return None
        x,sr=sf.read(io.BytesIO(raw),dtype="float32")
        if sr!=16000 or x.ndim!=1 or not np.isfinite(x).all() or not 3<=len(x)/sr<=10:return None
        rms=float(np.sqrt(np.mean(x.astype(np.float64)**2)))
        if rms<1e-4 or np.mean(np.abs(x)>=.999)>.001:return None
        return x
    for p in paths:
        local[p]=hf_hub_download(repo,p,repo_type="dataset",revision=revision)
        for batch in pq.ParquetFile(local[p]).iter_batches(batch_size=16,columns=["id","speaker_id","text","audio"]):
            for r in batch.to_pylist():
                counts["scanned"]+=1
                sid=str(r["speaker_id"]);text=normalize(r["text"])
                if sid in blocked_speakers or not text or text in blocked_texts or (sid,text) in seen:continue
                x=decode(r)
                if x is None:continue
                digest=hashlib.sha256(x.tobytes()).hexdigest()
                if digest in blocked_hashes:continue
                seen.add((sid,text))
                rows.append(dict(id=str(r["id"]),speaker_id=sid,text=r["text"],seconds=len(x)/16000,
                    sha256=digest,parquet=p))
        print(json.dumps(dict(event="corpus_inventory",scanned=counts["scanned"],eligible=len(rows),
                              speakers=len({r["speaker_id"] for r in rows}))),flush=True)
    if report_path:
        report_path.write_text(json.dumps(dict(scanned=counts["scanned"],eligible=len(rows),
            speakers=len({r["speaker_id"] for r in rows}),unique_texts=len({normalize(r["text"]) for r in rows}))))
    pairs,summary=allocate(rows)
    output.mkdir(parents=True,exist_ok=False)
    wanted=defaultdict(dict)
    for i,p in enumerate(pairs,1):
        for role,r in [("ref",p["reference"])]+[(f"target-{j:03}",t) for j,t in enumerate(p["targets"],1)]:
            r["path"]=f"speaker-{i:02}-{role}.wav"
            wanted[r.pop("parquet")][r["id"]]=r
    written=0
    for p,w in wanted.items():
        for batch in pq.ParquetFile(local[p]).iter_batches(batch_size=16,columns=["id","speaker_id","text","audio"]):
            for r in batch.to_pylist():
                record=w.pop(str(r["id"]),None)
                if record is None:continue
                x=decode(r)
                assert x is not None and hashlib.sha256(x.tobytes()).hexdigest()==record["sha256"]
                dest=output/record["path"];sf.write(dest,x,16000,subtype="PCM_16")
                record["pcm_sha256"]=hashlib.sha256(dest.read_bytes()).hexdigest();written+=1
            if not w:break
        assert not w
    assert written==summary["selected_targets"]+summary["selected_speakers"]
    manifest=dict(dataset=repo,revision=revision,split="train",license="CC-BY-4.0",
        attribution="Zeroth Project, Lucas Jo and Wonkyum Lee, OpenSLR SLR40",
        sample_rate=16000,verified_same_speaker=True,pairs=pairs,inventory=summary)
    (output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    return summary


def selftest():
    # Uneven speaker capacity and shared transcripts defeated fixed allocation.
    rows=[dict(id=f"{s}:{i}",speaker_id=str(s),text=f"text {i if i<5 else s*100+i}",
               sha256=f"{s}:{i}") for s,n in enumerate([16,12,9,4,2]) for i in range(n)]
    p,m=allocate(rows,desired=15,min_targets=10,min_speakers=3,max_speakers=5)
    assert m["selected_targets"]==15 and m["selected_speakers"]>=3
    flat=[r for q in p for r in [q["reference"],*q["targets"]]]
    assert len({normalize(r["text"]) for r in flat})==len(flat)
    assert len({r["sha256"] for r in flat})==len(flat)
    assert all(str(r["speaker_id"])==q["speaker_id"] for q in p for r in q["targets"])
    try:allocate(rows,desired=100,min_targets=90,min_speakers=3)
    except ValueError:pass
    else:raise AssertionError("Insufficient data must fail closed")
    print("Adaptive corpus selection tests passed")


if __name__=="__main__":
    selftest()
