"""V32 screened expansion: real-only token fence, waveform audit, matched head-only training."""
import argparse,copy,hashlib,json,math,statistics
from collections import Counter,defaultdict
from pathlib import Path
MIN_NEW_ACCEPTED=800;MIN_RETENTION=.40;MIN_ACCEPTED_REQUIRED_BAND=100
AUDIT_ACCEPTED=64;AUDIT_REJECTED=32;MIN_AUDIT_REFS=16;TOKEN_KEYS=("teacher","s2","ssl")
def _fence_classify(row,fitted):
    p=len(row["target_phones"]);s=len(row["target"])
    if p<1 or s<1:raise ValueError("Empty pseudo row")
    b="40" if p<=40 else ("80" if p<=80 else ("160" if p<=160 else "inf"));x=s/p;f=fitted["fences"].get(b)
    if f is None:return dict(band=b,ratio=x,accepted=False,reason="unsupported_real_band")
    if x<f["lower"]:return dict(band=b,ratio=x,accepted=False,reason="below_real_fence")
    if x>f["upper"]:return dict(band=b,ratio=x,accepted=False,reason="above_real_fence")
    return dict(band=b,ratio=x,accepted=True,reason="within_real_fence")
def screen_archive(rows,fitted):
    structural=[r for r in rows if r["status"]=="structurally_valid"]
    if len(rows)!=2000 or len(structural)!=1981:raise ValueError("Unexpected V31 archive")
    accepted=[];rejected=[];reasons=Counter();bands=Counter()
    for row in structural:
        z=_fence_classify(row,fitted);reasons[z["reason"]]+=1;(accepted if z["accepted"] else rejected).append((row,z))
        if z["accepted"]:bands[z["band"]]+=1
    return accepted,rejected,dict(total=len(rows),structural=len(structural),accepted=len(accepted),rejected=len(rejected),
        retention=len(accepted)/len(structural),reasons=dict(reasons),accepted_bands=dict(bands))
def screen_gate(real_audit,report):
    bands=report["accepted_bands"]
    return bool(real_audit["passed"] and report["accepted"]>=MIN_NEW_ACCEPTED and report["retention"]>=MIN_RETENTION
        and all(bands.get(b,0)>=MIN_ACCEPTED_REQUIRED_BAND for b in ("40","80")))
def _stable(row):return hashlib.sha256((str(row.get("target_id"))+"|"+str(row.get("ref_speaker"))).encode()).hexdigest()
def choose_balanced(pairs,n):
    if n<=0:return []
    by_band=defaultdict(list)
    for row,z in pairs:by_band[z["band"]].append((row,z))
    for xs in by_band.values():xs.sort(key=lambda q:_stable(q[0]))
    selected=[];used=set();bands=[b for b in ("40","80","160","inf") if by_band[b]];quota=math.ceil(n/max(1,len(bands)))
    for b in bands:
        by_ref=defaultdict(list)
        for item in by_band[b]:by_ref[item[0]["ref_speaker"]].append(item)
        refs=sorted(by_ref);progress=True
        while progress and sum(x[1]["band"]==b for x in selected)<quota and len(selected)<n:
            progress=False
            for ref in refs:
                if by_ref[ref] and sum(x[1]["band"]==b for x in selected)<quota and len(selected)<n:
                    item=by_ref[ref].pop(0);key=item[0]["target_id"]
                    if key not in used:selected.append(item);used.add(key);progress=True
    if len(selected)<n:selected+=sorted((x for x in pairs if x[0]["target_id"] not in used),key=lambda q:_stable(q[0]))[:n-len(selected)]
    return selected[:n]
def audit_plan(accepted,rejected):
    a=choose_balanced(accepted,AUDIT_ACCEPTED)
    if len(a)!=AUDIT_ACCEPTED or len({x[0]["ref_speaker"] for x in a})<MIN_AUDIT_REFS:raise ValueError("Insufficient accepted audit diversity")
    return a,choose_balanced(rejected,min(AUDIT_REJECTED,len(rejected)))
def waveform_gate(rows):
    a=[r for r in rows if r["label"]=="accepted"]
    if len(a)!=AUDIT_ACCEPTED:return dict(passed=False,reason="case_count")
    if any(r["char_count"]<=0 for r in a):raise ValueError("Invalid scored char count")
    chars=sum(r["char_count"] for r in a);errors=sum(r["char_errors"] for r in a);cer=errors/chars;sv=statistics.mean(r["speaker_cosine"] for r in a)
    per=sorted(r["char_errors"]/r["char_count"] for r in a);p90=per[math.ceil(.9*(len(per)-1))]
    catastrophic=sum(x>=.5 for x in per);refs=len({r["reference_index"] for r in a})
    return dict(passed=bool(cer<=.10 and sv>=.78 and p90<=.25 and catastrophic==0 and refs>=MIN_AUDIT_REFS),
        cases=len(a),cer=cer,sv=sv,p90_cer=p90,catastrophic=catastrophic,reference_cases=refs)
def assets_match(row,assets):return all(row["assets"].get(k)==assets.get(k) for k in TOKEN_KEYS)
def real_counts_stage(e,a,assets):
    import torch
    from tools.evaluate_s1_next_waveforms import features
    from tools.s1_synthetic_mixed_v30 import real_ids
    a.output.mkdir(parents=True,exist_ok=True);selection=json.loads(a.selection.read_text());result=[]
    for i,item in enumerate(selection[a.shard::2]):
        tx,tb=features(e,item["text"],"all_ko")
        if torch.count_nonzero(tb):raise ValueError("Unexpected Korean BERT")
        result.append(dict(case=item["case"],role=item["role"],phone_count=int(tx.numel()),semantic_count=len(real_ids(e,item["path"]))))
        if (i+1)%25==0:print(json.dumps(dict(event="real_count",done=i+1)),flush=True)
    verified=0;pseudo=[json.loads(line) for line in a.pseudo_verify.read_text().splitlines()]
    for item in pseudo[a.shard::2]:
        tx,tb=features(e,item["text"],"all_ko")
        if torch.count_nonzero(tb) or tx.flatten().tolist()!=item["target_phones"]:raise ValueError("Archived pseudo frontend drift")
        verified+=1
    (a.output/"real-counts.json").write_text(json.dumps(dict(rows=result,pseudo_frontend_verified=verified,assets=assets),allow_nan=False))
def _reference_map(train):
    from tools.s1_synthetic_dataset import file_sha
    m=json.loads((train/"manifest.json").read_text());refs={}
    for pair in m["pairs"]:
        ref=pair["reference"];rid=m["dataset"]+":item:"+str(ref["id"]);path=train/ref["path"]
        if file_sha(path)!=ref["pcm_sha256"] or rid in refs:raise ValueError("Reference corpus mismatch")
        refs[rid]=dict(path=str(path))
    return refs
def audit_stage(e,a,assets):
    from tools.s1_synthetic_mixed_v30 import synth,request,add_sample
    a.output.mkdir(parents=True,exist_ok=True);refs=_reference_map(a.train);items=[json.loads(x) for x in a.audit_plan.read_text().splitlines()][a.shard::2];req=request()
    for i,item in enumerate(items):
        row=item["row"];ref=refs[row["ref_id"]]
        if not assets_match(row,assets):raise ValueError("Archived pseudo asset mismatch")
        path=a.output/f"audit-{i:03}.wav";synth(e,ref,row,row["target"],path,row["seed"]);add_sample(req,ref,item["text"],path,item["label"])
        if (i+1)%8==0:print(json.dumps(dict(event="screen_audit",done=i+1)),flush=True)
    (a.output/"screen-audit-scoring.json").write_text(json.dumps(req,ensure_ascii=False))
def train_stage(e,a,assets):
    import torch
    from tools.s1_native_stop_trace import generate
    from tools.s1_synthetic_dataset import prompted_loss
    from tools.s1_synthetic_scale_v31 import old_rows,schedule_scale
    from tools.s1_synthetic_mixed_v30 import validation_rows,guard,hidden,tensors,synth,request,add_sample
    rows=old_rows(a.old);new=[json.loads(x) for x in a.screened.read_text().splitlines()]
    if len(new)<MIN_NEW_ACCEPTED or len({r["target_text_sha256"] for r in rows+new})!=len(rows)+len(new):raise ValueError("Screened training corpus invalid")
    if not all(assets_match(r,assets) for r in rows+new):raise ValueError("Teacher/S2/SSL identity mismatch")
    a.output.mkdir(parents=True,exist_ok=True);model=e.t2s_model.model;device=e.configs.device;head=copy.deepcopy(model.ar_predict_layer).requires_grad_(True);orig=model.ar_predict_layer
    arm="control" if a.shard==0 else "expanded";selected,count=schedule_scale(rows,rows if a.shard==0 else rows+new,20261202);valid=validation_rows(e,a,assets)
    initial=guard(model,head,valid[:4],device)
    if not (abs(initial["ce_ratio"]-1)<1e-6 and abs(initial["kl"])<1e-5 and initial["top1_agreement"]==1):raise ValueError("Head identity guard failed")
    opt=torch.optim.AdamW(head.parameters(),lr=2e-6,weight_decay=.01);total=updates=pending=pseudo=0;opt.zero_grad(set_to_none=True)
    for i,(kind,row) in enumerate(selected):
        h,l,p=hidden(model,row,kind,device)
        with torch.no_grad():teacher=orig(h)
        z=head(h);loss,_,_=prompted_loss(z,teacher,l,p,alpha=.5);n=l.numel();(loss*n).backward();pending+=n;total+=n;pseudo+=n if kind=="pseudo" else 0
        if pending>=1024 or i==len(selected)-1:
            for param in head.parameters():param.grad.div_(pending)
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True);updates+=1;pending=0
            if updates%5==0:print(json.dumps(dict(event="train_step",arm=arm,step=updates,tokens=total)),flush=True)
    if any(p.grad is not None for p in model.parameters()):raise ValueError("Frozen teacher received gradients")
    metrics=guard(model,head,valid,device);passed=metrics["ce_ratio"]<=1.02 and metrics["kl"]<=.05 and metrics["top1_agreement"]>=.95
    torch.save(dict(format="s1-v32-screened-head-pilot",arm=arm,state_dict=head.state_dict(),metrics=metrics,assets=assets),a.output/"head.pt")
    req=request();lengths={};head.eval();choices=(("stock",orig),("real",head)) if a.shard==0 else (("mixed",head),)
    for j,row in enumerate(valid):
        x,b,_,_,p=tensors(row,"real",device);prompt=torch.tensor([row["prompt"]],device=device)
        for label,layer in choices:
            model.ar_predict_layer=layer
            try:
                with torch.no_grad():
                    torch.manual_seed(row["seed"]);y,_,trace=generate(model,x,torch.tensor([x.size(1)],device=device),prompt,b,top_k=15,top_p=1.,temperature=1.,repetition_penalty=1.35,early_stop_num=511)
                ids=y[:,p:].flatten().tolist();path=a.output/f"validation-{label}-{j:03}.wav";dur=synth(e,row["ref"],row,ids,path,row["seed"])
                lengths.setdefault(label,[]).append(dict(ratio=dur/row["duration"],cap=trace["stop_reason"] not in ("eos_argmax_and_sample","eos_argmax_only","eos_sample_only")));add_sample(req,row["ref"],row["target"],path,label)
            finally:model.ar_predict_layer=orig
    length_summary={k:dict(short=sum(x["ratio"]<.5 for x in v),long=sum(x["ratio"]>2 for x in v),cap=sum(x["cap"] for x in v),
        short_cases=[i for i,x in enumerate(v) if x["ratio"]<.5],long_cases=[i for i,x in enumerate(v) if x["ratio"]>2],cap_cases=[i for i,x in enumerate(v) if x["cap"]]) for k,v in lengths.items()}
    (a.output/"validation-scoring.json").write_text(json.dumps(req,ensure_ascii=False))
    (a.output/"training.json").write_text(json.dumps(dict(arm=arm,tokens=total,pseudo_tokens=pseudo,updates=updates,guard_pass=passed,guard=metrics,lengths=length_summary,source_tokens=dict(count)),allow_nan=False))
def main(a):
    import tempfile,torch
    from TTS_infer_pack.TTS import TTS,TTS_Config
    from tools.s1_waveform_frontend import ensure_worker_nltk
    from tools.s1_synthetic_mixed_v30 import assets_for
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision("highest")
    with tempfile.TemporaryDirectory() as tmp:
        cfg=TTS_Config({"custom":dict(TTS_Config.default_configs["v5dev"],device="cuda:0",is_half=False)});cfg.configs_path=str(Path(tmp)/"tts.yaml");e=TTS(cfg);ensure_worker_nltk();e.t2s_model.model.eval().requires_grad_(False)
        assets=assets_for(e,a.frontend_revision)
        if e.precision!=torch.float32:raise ValueError("FP32 required")
        {"real-counts":real_counts_stage,"audit":audit_stage,"train":train_stage}[a.mode](e,a,assets)
def selftest():
    fitted={"fences":{"40":{"lower":1.1,"upper":2.2},"80":{"lower":1.0,"upper":2.1}}};rows=[]
    for i in range(2000):
        p=20 if i%2==0 else 60;s=round(p*1.5);status="quarantined" if i<19 else "structurally_valid";rows.append(dict(target_id=f"t{i}",target_text_sha256=f"h{i}",ref_speaker=f"s{i%40}",target_phones=[1]*p,target=[1]*s,status=status))
    accepted,rejected,rep=screen_archive(rows,fitted);assert len(accepted)==1981 and not rejected and screen_gate({"passed":True},rep)
    a,_=audit_plan(accepted,rejected);assert len(a)==64 and len({x[0]["ref_speaker"] for x in a})>=16
    scored=[dict(label="accepted",char_count=20,char_errors=1,speaker_cosine=.82,reference_index=(i%20)+1) for i in range(64)]
    assert waveform_gate(scored)["passed"];bad=list(scored);bad[0]=dict(bad[0],char_errors=15);assert not waveform_gate(bad)["passed"]
    noisy=[]
    for i,r in enumerate(rows):
        z=dict(r)
        if z["status"]=="structurally_valid" and i<1300:z["target"]=[1]*(len(z["target_phones"])*4)
        noisy.append(z)
    _,_,rep2=screen_archive(noisy,fitted);assert not screen_gate({"passed":True},rep2)
    print("V32 screen/audit gates: retention, required bands, diversity and waveform thresholds passed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true")
    for name in ("selection","pseudo-verify","audit-plan","train","old","validation","screened","output"):p.add_argument("--"+name,type=Path)
    p.add_argument("--shard",type=int,choices=(0,1));p.add_argument("--mode",choices=("real-counts","audit","train"));p.add_argument("--frontend-revision");a=p.parse_args()
    if a.selftest:selftest()
    else:main(a)
