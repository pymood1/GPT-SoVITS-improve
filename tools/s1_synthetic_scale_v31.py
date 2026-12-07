"""V31 staged scale-up: licensed new text, cached prompts, audited mixed controls."""
import argparse,json,random,re,time,math,statistics
from collections import Counter,defaultdict
from pathlib import Path
from tools.s1_synthetic_dataset import (STOCK_SHA,sha,text_sha,validate_plan,make_record,POLICY,prompted_loss)
from tools.s1_synthetic_preflight import inventory
from tools.s1_synthetic_mixed_v30 import (assets_for,raw_items,request,add_sample,synth,tensors,hidden,guard,validation_rows,metric)
from tools.prepare_s1_korean_replay import normalize

SOURCE="vpermilp/tatoeba-sentences"
LICENSE="CC-BY-2.0-FR"
SOURCE_URL="https://tatoeba.org/en/sentences/show/"
OLD_FRONTEND="10434380fd31b66b0e4b44711c74aea1dd2f5b02e0e27dc42315b4bc187805f0"
PINNED_TEXT_REVISION="d55076aef5d04c4fc007b87bdc37a52a0b57ee50"


def grams(s):
    return {s[i:i+3] for i in range(len(s)-2)}


def select_text(rows,blocked,limit=9000):
    """Exact dedup plus near-duplicate screening against all existing/heldout text.
    Keep length bins balanced, exclude emails, phone-like digit strings and unsupported scripts.
    """
    seen={normalize(t) for t in blocked}; idx=defaultdict(set); sets=[]
    def index(t):
        g=grams(t)
        j=len(sets);sets.append(g)
        for token in g:idx[token].add(j)
    for t in sorted(seen):
        if len(t)>=8:index(t)
    rng=random.Random(20261201);rows=list(rows);rng.shuffle(rows)
    bins=[[],[],[]]
    for sid,t in rows:
        t=t.strip();n=normalize(t)
        if not 9<=len(n)<=75 or n in seen or not re.fullmatch(r"[가-힣ㄱ-ㅎㅏ-ㅣ0-9 .,!?…:;()·-]+",t):continue
        if re.search(r"\d{5,}|\d{2,4}[- ]\d{3,4}[- ]\d{4}",t):continue
        if sum("가"<=c<="힣" for c in n)<.85*len(n):continue
        g=grams(n)
        candidates=set().union(*(idx.get(x,set()) for x in g))
        if any(len(g&sets[j])/max(1,len(g|sets[j]))>=.85 for j in candidates):continue
        b=0 if len(n)<20 else (1 if len(n)<40 else 2)
        bins[b].append((sid,t));seen.add(n);index(n)
        if sum(map(len,bins))>=limit*2:break
    chosen=[];counts=Counter()
    while len(chosen)<limit:
        progress=False
        for b,arr in enumerate(bins):
            if arr and len(chosen)<limit:
                chosen.append(arr.pop());counts[b]+=1;progress=True
        if not progress:break
    return chosen,dict(short=counts[0],medium=counts[1],long=counts[2])


def prepare_plan(old,heldout,output):
    from huggingface_hub import HfApi,hf_hub_download
    import pyarrow.parquet as pq
    api=HfApi();rev=PINNED_TEXT_REVISION
    paths=[p for p in api.list_repo_files(SOURCE,repo_type="dataset",revision=rev) if p.endswith(".parquet")]
    assert paths
    rows=[]
    for p in sorted(paths):
        path=hf_hub_download(SOURCE,p,repo_type="dataset",revision=rev)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8192,columns=["id","lang","text"]):
            rows.extend((str(r["id"]),r["text"]) for r in batch.to_pylist() if r["lang"]=="kor")
    folders=[old/"train",*heldout]
    blocked=[r["text"] for f in folders for q in json.loads((f/"manifest.json").read_text())["pairs"] for r in [q["reference"],*q["targets"]]]
    selected,bins=select_text(rows,blocked)
    refs=json.loads((old/"train/manifest.json").read_text())["pairs"]
    assert len(refs)==50
    targets=[dict(id="tatoeba:"+sid,text=t,ref_id="kresnik/zeroth_korean:item:"+str(refs[i%50]["reference"]["id"]),
        seed=20261202+i,split="train",source=SOURCE_URL+sid,license=LICENSE,revision=rev,text_sha256=text_sha(t)) for i,(sid,t) in enumerate(selected)]
    # Keep at least the first 2000 new distinct sentences; do not fabricate missing text.
    meta=dict(source=SOURCE,revision=rev,license=LICENSE,attribution="Tatoeba contributors, sentence ID URLs",raw_korean_rows=len(rows),
        selected=len(targets),length_bins=bins,near_duplicate_jaccard=.85)
    output.write_text(json.dumps(dict(meta=meta,targets=targets),ensure_ascii=False))
    return meta


def length_bin(text):
    n=len(normalize(text))
    return "short" if n<20 else ("medium" if n<40 else "long")


def repair_plan(plan,old,heldout):
    """CPU-only contract for the archived plan, before any native sampling."""
    meta=plan["meta"]
    if (meta["source"]!=SOURCE or meta["revision"]!=PINNED_TEXT_REVISION
            or meta["license"]!=LICENSE or meta["selected"]!=len(plan["targets"])):
        raise ValueError("Wrong archived text identity")
    blocked=set();allowed_refs=set();seen_ids=set()
    for folder in [old/"train",*heldout]:
        m=json.loads((folder/"manifest.json").read_text())
        for p in m["pairs"]:
            if folder==old/"train":
                allowed_refs.add(m["dataset"]+":item:"+str(p["reference"]["id"]))
            for r in [p["reference"],*p["targets"]]:
                blocked.add(text_sha(r["text"]))
    fixed=[]
    for item in plan["targets"]:
        r=dict(item);digest=text_sha(r["text"])
        if (r.get("text_sha256",digest)!=digest or digest in blocked or r["id"] in seen_ids
                or r["ref_id"] not in allowed_refs or r["revision"]!=PINNED_TEXT_REVISION
                or r["license"]!=LICENSE or r["split"]!="train"
                or not re.fullmatch(r"tatoeba:[0-9]+",r["id"])
                or r["source"]!=SOURCE_URL+r["id"].split(":")[1]
                or type(r["seed"]) is not int or not 0<=r["seed"]<2**31):
            raise ValueError("Invalid, duplicate or heldout new-text item")
        blocked.add(digest);seen_ids.add(r["id"]);r["text_sha256"]=digest;fixed.append(r)
    if dict(Counter(length_bin(t["text"]) for t in fixed))!={k:v for k,v in meta["length_bins"].items() if v}:
        raise ValueError("Archived text distribution mismatch")
    # Seeded shuffle spreads the scarce long/medium examples across stages instead
    # of exhausting them entirely in stage 0. No claim of equal length coverage.
    random.Random(20261203).shuffle(fixed)
    return dict(meta=dict(meta,stage_order="seeded_shuffle_20261203"),targets=fixed)


def old_rows(old):
    rows=[json.loads(l) for i in range(2) for l in (old/f"gpu{i}/rows.jsonl").read_text().splitlines()]
    assert len(rows)==1000 and len({r["target_text_sha256"] for r in rows})==1000
    assert all(r["status"]=="structurally_valid" and r["assets"]["teacher"]==STOCK_SHA and r["assets"]["frontend"]==OLD_FRONTEND for r in rows)
    return rows


def generate_cached(e,ref,item,assets,cache):
    import torch
    from tools.evaluate_s1_next_waveforms import features
    from tools.s1_native_stop_trace import generate
    model=e.t2s_model.model
    key=ref["id"]
    if key not in cache:
        rx,rb=features(e,ref["text"],"all_ko")
        e._set_prompt_semantic(ref["path"])
        cache[key]=(rx,rb,e.prompt_cache["prompt_semantic"].reshape(1,-1).long().clone())
    rx,rb,prompt=cache[key]
    tx,tb=features(e,item["text"],"all_ko")
    x=torch.cat((rx,tx),1);b=torch.cat((rb,tb),2)
    if not bool(torch.isfinite(b).all()) or torch.count_nonzero(b):raise ValueError("Nonzero/nonfinite Korean BERT")
    with torch.random.fork_rng(devices=[0]),torch.no_grad():
        torch.random.default_generator.manual_seed(item["seed"]);torch.cuda.manual_seed(item["seed"])
        y,_,trace=generate(model,x,torch.tensor([x.size(1)],device=x.device),prompt,b,**POLICY)
    row=make_record(ref,item,rx.flatten().tolist(),tx.flatten().tolist(),prompt.flatten().tolist(),
        y[:,prompt.size(1):].flatten().tolist(),trace,assets,model.phoneme_vocab_size)
    row["target_revision"]=item["revision"]
    return row


def generate_stage(e,a,assets):
    from tools.s1_synthetic_dataset import generate_one
    a.output.mkdir(parents=True,exist_ok=True)
    refs,_=inventory(a.old/"train",a.heldout,assets)
    plan=json.loads(a.plan.read_text());items=plan["targets"][a.start:a.end][a.shard::2]
    assert items and all(t["ref_id"] in refs and t["text_sha256"]==text_sha(t["text"]) for t in items)
    # Compare cache path with original native generator once per worker, then cache.
    cache={};first=items[0];ref=refs[first["ref_id"]]
    base=generate_one(e,ref,first,assets)
    test=generate_cached(e,ref,first,assets,cache)
    assert base["target"]==test["target"] and base["prompt"]==test["prompt"] and base["target_phones"]==test["target_phones"]
    # Ratio screen calibrated to original real target labels, not guessed duration.
    ratio=statistics.median(len(r["real_target"])/len(r["target_phones"]) for r in old_rows(a.old))
    n_audit=min(32,len(items));indices={int((i+.5)*len(items)/n_audit) for i in range(n_audit)}
    # Include a medium and long case where available; retain exactly n_audit.
    rng=random.Random(20261203+a.start+a.shard)
    for kind in ("medium","long"):
        options=[i for i,t in enumerate(items) if length_bin(t["text"])==kind]
        if options and not any(i in indices for i in options):
            replace=[i for i in sorted(indices) if length_bin(items[i]["text"])=="short"]
            if replace:indices.remove(rng.choice(replace));indices.add(rng.choice(options))
    req=request();counts=Counter();audit_counts=Counter();length_counts=Counter();tokens=0;started=time.monotonic()
    prefix=f"stage-{a.start}"
    with (a.output/(prefix+"-rows.jsonl")).open("x") as f:
        for i,item in enumerate(items):
            if time.time()>a.deadline:break
            ref=refs[item["ref_id"]]
            row=generate_cached(e,ref,item,assets,cache)
            if not .35*ratio<=len(row["target"])/max(1,len(row["target_phones"]))<=3*ratio:
                row["status"]="quarantined";row["reasons"].append("extreme_token_phone_ratio")
            counts[row["status"]]+=1;tokens+=len(row["target"]);length_counts[length_bin(item["text"])]+=1
            row.pop("sample_id",None);row["sample_id"]=sha(json.dumps(row,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
            if i in indices:
                audit_counts["sampled"]+=1;audit_counts[length_bin(item["text"])]+=1
                if row["target"]:
                    path=a.output/f"{prefix}-audit-{i:04}.wav"
                    synth(e,ref,row,row["target"],path,item["seed"])
                    add_sample(req,ref,item["text"],path,"pseudo")
                else:audit_counts["empty"]+=1
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n");f.flush()
            if (i+1)%25==0:print(json.dumps(dict(event="pseudo_pair",attempts=i+1,accepted=counts["structurally_valid"])),flush=True)
    (a.output/(prefix+"-scoring.json")).write_text(json.dumps(req,ensure_ascii=False))
    out=dict(attempts=sum(counts.values()),planned=len(items),accepted=counts["structurally_valid"],counts=dict(counts),
        target_tokens=tokens,audit_counts=dict(audit_counts),seconds=time.monotonic()-started,assets=assets,
        cache_parity=True,median_real_token_phone_ratio=ratio,length_bins=dict(length_counts))
    (a.output/(prefix+"-generation.json")).write_text(json.dumps(out))


def scale_gate(g,rows,require_complete=True):
    n=sum(x["attempts"] for x in g);accepted=sum(x["accepted"] for x in g);planned=sum(x["planned"] for x in g)
    m=metric(rows) if rows else None
    passed=bool(n>0 and (not require_complete or n==planned) and accepted/n>=.95 and m and len(rows)==64
        and m["cer"]<=.10 and m["sv"]>=.78 and all(r["char_errors"]/r["char_count"]<.5 for r in rows)
        and all(x["audit_counts"].get("empty",0)==0 for x in g))
    return dict(passed=passed,attempts=n,planned=planned,accepted=accepted,audit=m,
        seconds=max(x["seconds"] for x in g),scope="automatic pilot only; no human or independent ASR")


def schedule_scale(real,pseudo,seed,budget=48000):
    rng=random.Random(seed);pools={"real":list(real),"pseudo":list(pseudo)}
    for p in pools.values():rng.shuffle(p)
    count=Counter();index=Counter();out=[];total=0
    while total<budget:
        kind="pseudo" if count["pseudo"]<count["real"] else "real"
        if index[kind]>=len(pools[kind]):break
        row=pools[kind][index[kind]];index[kind]+=1
        n=len(row["target"] if kind=="pseudo" else row["real_target"])+1
        if total+n>budget:break
        out.append((kind,row));count[kind]+=n;total+=n
    if total<budget*.98 or not .45<=count["pseudo"]/total<=.55:raise ValueError("Unmatched source budget")
    return out,count


def train_stage(e,a,assets):
    import copy
    import torch
    from tools.s1_native_stop_trace import generate
    gates=json.loads((a.output.parent/"pilot-audit-pass.json").read_text())
    assert gates["passed"] is True
    rows=old_rows(a.old);new=[]
    for stage in gates["accepted_stages"]:
        for i in range(2):
            path=a.output.parent/f"gpu{i}"/(f"stage-{stage}-rows.jsonl")
            new.extend(json.loads(line) for line in path.read_text().splitlines())
    new=[r for r in new if r["status"]=="structurally_valid"]
    assert len(new)>=1900 and all(r["assets"]==assets for r in new)
    assert len({r["target_text_sha256"] for r in rows+new})==len(rows)+len(new)
    a.output.mkdir(parents=True,exist_ok=True)
    model=e.t2s_model.model
    device=e.configs.device
    head=copy.deepcopy(model.ar_predict_layer).requires_grad_(True)
    orig=model.ar_predict_layer
    arm="real" if a.shard==0 else "mixed"
    selected,count=schedule_scale(rows,rows if a.shard==0 else rows+new,20261201)
    valid=validation_rows(e,a,assets)
    initial=guard(model,head,valid[:4],device)
    assert abs(initial["ce_ratio"]-1.)<1e-6 and abs(initial["kl"])<1e-5 and initial["top1_agreement"]==1.
    opt=torch.optim.AdamW(head.parameters(),lr=2e-6,weight_decay=.01)
    total=updates=pending=pseudo=0
    selected_source=Counter();selected_length=Counter()
    opt.zero_grad(set_to_none=True)
    for i,(kind,row) in enumerate(selected):
        h,l,p=hidden(model,row,kind,device)
        selected_source[kind+":"+("new" if row["target_id"].startswith("tatoeba:") else "old")]+=1
        selected_length[str(len(row["target_phones"])//20*20)]+=1
        with torch.no_grad():t=orig(h)
        z=head(h)
        loss,_,_=prompted_loss(z,t,l,p,alpha=.5)
        n=l.numel();(loss*n).backward();pending+=n;total+=n;pseudo+=n if kind=="pseudo" else 0
        if pending>=1024 or i==len(selected)-1:
            for param in head.parameters():param.grad.div_(pending)
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step();opt.zero_grad(set_to_none=True);updates+=1;pending=0
            if updates%5==0:print(json.dumps(dict(event="train_step",step=updates,tokens=total)),flush=True)
    assert all(p.grad is None for p in model.parameters())
    metrics=guard(model,head,valid,device)
    passed=metrics["ce_ratio"]<=1.02 and metrics["kl"]<=.05 and metrics["top1_agreement"]>=.95
    torch.save(dict(format="s1-v31-head-pilot",arm=arm,state_dict=head.state_dict(),metrics=metrics,assets=assets),a.output/"head.pt")
    # Score both arms on exactly the same 48 fresh validation cases, stock only once.
    req=request();lengths={};head.eval()
    for j,row in enumerate(valid):
        x,b,_,_,p=tensors(row,"real",device);prompt=torch.tensor([row["prompt"]],device=device)
        for label,layer in ((("stock",orig),(arm,head)) if a.shard==0 else ((arm,head),)):
            model.ar_predict_layer=layer
            try:
                with torch.no_grad():
                    torch.manual_seed(row["seed"])
                    y,_,trace=generate(model,x,torch.tensor([x.size(1)],device=device),prompt,b,**POLICY)
                ids=y[:,p:].flatten().tolist()
                path=a.output/f"validation-{label}-{j:03}.wav"
                dur=synth(e,row["ref"],row,ids,path,row["seed"])
                lengths.setdefault(label,[]).append(dict(ratio=dur/row["duration"],cap=trace["stop_reason"] not in ("eos_argmax_and_sample","eos_argmax_only","eos_sample_only")))
                add_sample(req,row["ref"],row["target"],path,label)
            finally:model.ar_predict_layer=orig
    length_summary={k:dict(short=sum(r["ratio"]<.5 for r in v),long=sum(r["ratio"]>2 for r in v),cap=sum(r["cap"] for r in v),
        short_cases=[i for i,r in enumerate(v) if r["ratio"]<.5],
        long_cases=[i for i,r in enumerate(v) if r["ratio"]>2],cap_cases=[i for i,r in enumerate(v) if r["cap"]]) for k,v in lengths.items()}
    (a.output/"validation-scoring.json").write_text(json.dumps(req,ensure_ascii=False))
    (a.output/"training.json").write_text(json.dumps(dict(arm=arm,tokens=total,pseudo_tokens=pseudo,updates=updates,
        guard_pass=passed,guard=metrics,lengths=length_summary,selected_source=dict(selected_source),selected_phone_length_bins=dict(selected_length),scope="output head only; real label denotes 1k mixed control, mixed denotes expanded mixed"),allow_nan=False))

def main(a):
    import tempfile,torch
    from TTS_infer_pack.TTS import TTS,TTS_Config
    from tools.s1_waveform_frontend import ensure_worker_nltk
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    with tempfile.TemporaryDirectory() as tmp:
        cfg=TTS_Config({"custom":dict(TTS_Config.default_configs["v5dev"],device="cuda:0",is_half=False)})
        cfg.configs_path=str(Path(tmp)/"tts.yaml");e=TTS(cfg);ensure_worker_nltk()
        e.t2s_model.model.eval().requires_grad_(False)
        assets=assets_for(e,a.frontend_revision)
        assert e.precision==torch.float32
        (generate_stage if a.mode=="generate" else train_stage)(e,a,assets)

def selftest():
    r=[dict(target=list(range(100)),real_target=list(range(100))) for _ in range(1000)]
    _,c=schedule_scale(r,r,1);assert 47040<=sum(c.values())<=48000 and .45<=c["pseudo"]/sum(c.values())<=.55
    rows=[("1","오늘은 날씨가 정말 맑습니다."),("2","오늘은 날씨가 정말 맑습니다!"),("3","도서관에서 새로운 책을 빌렸습니다.")]
    out,_=select_text(rows,["오늘은 날씨가 정말 맑습니다."],10)
    assert len(out)==1 and out[0][0]=="3"
    g=[dict(attempts=1000,planned=1000,accepted=1000,audit_counts={},seconds=10)]*2
    scores=[dict(char_errors=0,char_count=10,speaker_cosine=.85)]*64
    assert scale_gate(g,scores)["passed"] and not scale_gate(g,scores[:-1])["passed"]
    # Exercise the real target contract that was missing in V31's first run.
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        old=Path(tmp);(old/"train").mkdir()
        ref=dict(id="r1",text="기존 레퍼런스 문장")
        (old/"train/manifest.json").write_text(json.dumps(dict(dataset="fixture",pairs=[dict(reference=ref,targets=[])])))
        item=dict(id="tatoeba:1",text="도서관에서 새로운 책을 빌렸습니다.",ref_id="fixture:item:r1",
                  revision=PINNED_TEXT_REVISION,license=LICENSE,split="train",source=SOURCE_URL+"1",seed=1)
        plan=dict(meta=dict(source=SOURCE,revision=PINNED_TEXT_REVISION,license=LICENSE,selected=1,
                            length_bins={length_bin(item["text"]):1}),targets=[item])
        fixed=repair_plan(plan,old,[])["targets"][0]
        assert fixed["text_sha256"]==text_sha(item["text"])
        r=dict(id="fixture:item:r1",speaker="fixture:s1",audio_sha256="a"*64,text_sha256=text_sha(ref["text"]),
               source="fixture",revision="fixture",license="fixture")
        made=make_record(r,fixed,[1,2],[3,4],[5,6],list(range(12)),
              dict(stop_reason="eos_sample_only",generated_tokens=12,decoder_steps=13),
              dict(teacher=STOCK_SHA,s2="b"*64,ssl="c"*64,frontend="d"*64),732)
        assert made["target_text_sha256"]==fixed["text_sha256"]
        try:repair_plan(dict(plan,targets=[dict(item,text_sha256="bad")]),old,[])
        except ValueError:pass
        else:raise AssertionError("Corrupt hash accepted")
    print("V31 archived text schema, native row contract, budget and fail-closed audit passed")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true")
    for k in ("old","train","validation","output","plan"):p.add_argument("--"+k,type=Path)
    p.add_argument("--heldout",type=Path,nargs="+");p.add_argument("--shard",type=int,choices=(0,1))
    p.add_argument("--frontend-revision");p.add_argument("--mode",choices=("generate","train"))
    p.add_argument("--start",type=int,default=0);p.add_argument("--end",type=int,default=2000);p.add_argument("--deadline",type=float,default=0.)
    a=p.parse_args()
    if a.selftest:selftest()
    else:main(a)
