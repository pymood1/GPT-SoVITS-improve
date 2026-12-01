"""V30: direct pseudo generation and matched head-only retention pilot.
Research only. One GPU allocation; block training if audit fails.
"""
import argparse
import json
import random
import statistics
import time
from pathlib import Path
from collections import Counter
from tools.s1_synthetic_dataset import STOCK_SHA,file_sha,sha,generate_one,target_tensors,POLICY,prompted_loss
from tools.s1_synthetic_preflight import inventory,directory_sha

BUDGET=24000
MIN_ACCEPT=.95


def exclusions(folders):
    speakers=set();texts=set();hashes=set()
    for folder in folders:
        m=json.loads((folder/"manifest.json").read_text())
        for pair in m["pairs"]:
            speakers.add(str(pair["speaker_id"]))
            for row in [pair["reference"],*pair["targets"]]:
                texts.add(row["text"]);hashes.add(row["sha256"])
    return dict(excluded_speakers=sorted(speakers),excluded_texts=sorted(texts),excluded_hashes=sorted(hashes))


def metric(rows):
    if not rows or any(r["char_count"]<=0 for r in rows):
        raise ValueError("Missing scored cases")
    return dict(cases=len(rows),cer=sum(r["char_errors"] for r in rows)/sum(r["char_count"] for r in rows),
                sv=statistics.mean(r["speaker_cosine"] for r in rows))


def quality_gate(generated,rows,expected=1000):
    attempts=sum(g["attempts"] for g in generated)
    accepted=sum(g["accepted"] for g in generated)
    m=metric(rows)
    # Provisional pilot-only sample gate; not individual quality approval.
    passed=(400<=expected<=1000 and attempts==expected and accepted/attempts>=MIN_ACCEPT and len(rows)==32
            and m["cer"]<=.10 and m["sv"]>=.78
            and all(r["char_errors"]/r["char_count"]<.5 for r in rows)
            and all(g["audit_severe_short"]==0 and g["audit_severe_long"]==0 for g in generated))
    return dict(passed=passed,attempts=attempts,accepted=accepted,audit=m,
                audit_severe_short=sum(g["audit_severe_short"] for g in generated),
                audit_severe_long=sum(g["audit_severe_long"] for g in generated),
                scope="automatic pilot only; not human quality approval")


def compare_results(trained,rows):
    out={arm:metric([r for r in rows if r["label"]==arm]) for arm in ("stock","real","mixed")}
    assert all(m["cases"]==48 for m in out.values())
    out["matched_token_budget"]=abs(trained[0]["tokens"]-trained[1]["tokens"])/max(1,trained[0]["tokens"])<=.02
    out["mixed_pseudo_fraction"]=trained[1]["pseudo_tokens"]/max(1,trained[1]["tokens"])
    base=trained[0]["lengths"]["stock"]
    length_ok=True
    for t in trained:
        candidate=t["lengths"][t["arm"]]
        for key in ("short_cases","long_cases","cap_cases"):
            length_ok=length_ok and set(candidate[key])<=set(base[key])
    out["no_new_length_failures"]=length_ok
    out["eligible_for_further_validation"]=bool(length_ok and out["matched_token_budget"] and .45<=out["mixed_pseudo_fraction"]<=.55
        and all(t["guard_pass"] for t in trained) and out["mixed"]["cer"]<=out["stock"]["cer"]+.005
        and out["mixed"]["sv"]>=out["stock"]["sv"]-.005
        and out["mixed"]["cer"]<=out["real"]["cer"] and out["mixed"]["sv"]>=out["real"]["sv"]-.005)
    return out


def assets_for(e,revision):
    teacher=file_sha(Path(e.configs.t2s_weights_path))
    s2=file_sha(Path(e.configs.vits_weights_path))
    ssl=directory_sha(Path(e.configs.cnhuhbert_base_path))
    assert teacher==STOCK_SHA and s2=="16c11fc588a9229a479316a11fc0f518087e79773f5271666a90b39d50460407"
    assert ssl=="1ed2a4bb24f5b5e185cdec4b34003dfe578d5e9a2ff3f493072faa316ce5b12c"
    return dict(teacher=teacher,s2=s2,ssl=ssl,frontend=sha(revision.encode()))


def real_ids(e,path):
    import torch
    from TTS_infer_pack.TTS import load_audio_gpu
    with torch.no_grad():
        wave,_=load_audio_gpu(str(path),16000,e.configs.device,mono=True,dtype=torch.float32,match_librosa=True)
        h=e.cnhuhbert_model.model(wave.reshape(1,-1))["last_hidden_state"].transpose(1,2)
        ids=e.vits_model.extract_latent(h)[0,0].reshape(-1).long()
        assert ids.numel()>0 and ids.min()>=0 and ids.max()<1024
        return ids.cpu().tolist()


def synth(e,ref,row,ids,path,seed):
    import torch
    import numpy as np
    import soundfile as sf
    from tools.s1_s2_cfm_midpoint import research_v5
    from tools.s1_s2_acoustic_isolation import level_match
    device=e.configs.device
    e.set_ref_audio(ref["path"])
    e.prompt_cache["prompt_semantic"]=torch.tensor(row["prompt"],device=device)
    e.prompt_cache["phones"]=row["ref_phones"]
    tx=torch.tensor([row["target_phones"]],device=device)
    cfm=e.vits_model.cfm;original=cfm.inference
    def inference(*args,**kw):
        return research_v5(cfm,*args,**kw,method="euler",guidance_interval=(0.,1.),noise_override=.875,diagnostics={})
    try:
        cfm.inference=inference
        torch.manual_seed(seed+100000)
        with torch.no_grad():
            w=e.using_vocoder_synthesis(torch.tensor(ids,device=device).reshape(1,1,-1),tx,sample_steps=32,cfg_rate=1.3)
    finally:
        cfm.inference=original
    wav=w.detach().float().cpu().numpy().reshape(-1);sr=int(e.vocoder_configs["sr"])
    assert sr==48000 and np.isfinite(wav).all() and len(wav)>=4800
    level,_=level_match(wav,max_gain=32.)
    sf.write(path,level,sr,subtype="PCM_16")
    return len(wav)/sr


def raw_items(folder):
    m=json.loads((folder/"manifest.json").read_text())
    return {m["dataset"]+":item:"+str(t["id"]):t for p in m["pairs"] for t in p["targets"]}


def request():
    return dict(language="ko",cpu_threads=2,references=[],texts=[],samples=[])


def add_sample(req,ref,text,path,label):
    req["references"].append(ref["path"]);req["texts"].append(text)
    req["samples"].append(dict(label=label,path=str(path),reference_index=len(req["references"]),text_index=len(req["texts"])))


def gen_stage(e,a,assets):
    a.output.mkdir(parents=True,exist_ok=False)
    refs,targets=inventory(a.train,a.heldout,assets)
    assert 20<=len(refs)<=50 and 400<=len(targets)<=1000
    items=raw_items(a.train)
    subset=targets[a.shard::2]
    # Stratified by reference/target ordering: one sample per interval.
    audit_idx={min(len(subset)-1,int((i+.5)*len(subset)/16)) for i in range(16)}
    req=request();counts=Counter();short=long=0;tokens=0
    with (a.output/"rows.jsonl").open("x") as f:
        for i,item in enumerate(subset):
            ref=refs[item["ref_id"]]
            row=generate_one(e,ref,item,assets)
            real=items[item["id"]]
            row["real_target"]=real_ids(e,a.train/real["path"])
            counts[row["status"]]+=1
            tokens+=len(row["target"])
            if i in audit_idx and row["target"]:
                path=a.output/f"audit-{i:04}.wav"
                dur=synth(e,ref,row,row["target"],path,item["seed"])
                ratio=dur/real["seconds"];short+=ratio<.5;long+=ratio>2
                add_sample(req,ref,item["text"],path,"pseudo")
            f.write(json.dumps(row,allow_nan=False,ensure_ascii=False)+"\n")
            if (i+1)%25==0:print(json.dumps(dict(event="pseudo_pair",attempts=i+1,accepted=counts["structurally_valid"])),flush=True)
    (a.output/"audit-scoring.json").write_text(json.dumps(req,ensure_ascii=False))
    result=dict(assets=assets,attempts=len(subset),accepted=counts["structurally_valid"],counts=dict(counts),
                target_tokens=tokens,audit_severe_short=short,audit_severe_long=long)
    (a.output/"generation.json").write_text(json.dumps(result))


def schedule(rows,mixed,seed,budget=BUDGET):
    """Whole sequences only, matched token budgets; no fabricated truncated EOS."""
    rng=random.Random(seed)
    pools={"real":list(rows),"pseudo":[r for r in rows if r["status"]=="structurally_valid"]}
    for p in pools.values():rng.shuffle(p)
    count=Counter();index=Counter();total=0;out=[]
    while True:
        kind="pseudo" if mixed and count["pseudo"]<count["real"] else "real"
        pool=pools[kind]
        if index[kind]>=len(pool):break
        row=pool[index[kind]];index[kind]+=1
        ids=row["target"] if kind=="pseudo" else row["real_target"]
        n=len(ids)+1
        if total+n>budget:break
        out.append((kind,row));count[kind]+=n;total+=n
    if total<budget*.98 or (mixed and not .45<=count["pseudo"]/total<=.55):
        raise ValueError("Insufficient matched source token budget")
    return out,count


def validation_rows(e,a,assets):
    # Fresh validation only; real labels, never synthesized teacher labels.
    from tools.evaluate_s1_next_waveforms import features
    import torch
    m=json.loads((a.validation/"manifest.json").read_text())
    result=[]
    for ri,pair in enumerate(m["pairs"]):
        ref=pair["reference"];path=a.validation/ref["path"]
        assert file_sha(path)==ref["pcm_sha256"]
        rx,rb=features(e,ref["text"],"all_ko")
        e._set_prompt_semantic(str(path))
        prompt=e.prompt_cache["prompt_semantic"].flatten().tolist()
        for ti,t in enumerate(pair["targets"]):
            target=a.validation/t["path"];assert file_sha(target)==t["pcm_sha256"]
            tx,tb=features(e,t["text"],"all_ko")
            assert not torch.count_nonzero(rb) and not torch.count_nonzero(tb)
            row=dict(ref_phones=rx.flatten().tolist(),target_phones=tx.flatten().tolist(),prompt=prompt,
                     real_target=real_ids(e,target),target=t["text"],ref={"path":str(path)},duration=t["seconds"],
                     seed=20261201+ri*1009+ti)
            result.append(row)
    assert len(result)==48
    return result


def tensors(row,kind,device):
    import torch
    ids=row["target"] if kind=="pseudo" else row["real_target"]
    x=torch.tensor([row["ref_phones"]+row["target_phones"]],device=device)
    b=torch.zeros((1,1024,x.size(1)),device=device)
    y=torch.tensor([row["prompt"]+ids],device=device)
    labels=torch.tensor([ids+[1024]],device=device)
    return x,b,y,labels,len(row["prompt"])


def hidden(model,row,kind,device):
    import torch
    x,b,y,l,p=tensors(row,kind,device)
    with torch.no_grad():
        xy,mask,tar=model.make_input_data(x,torch.tensor([x.size(1)],device=device),y,torch.tensor([y.size(1)],device=device),b)
        h,_=model.h((xy,None),mask=mask)
        h=h[:,x.size(1)-1:]
        assert torch.equal(tar[:,p:],l)
    return h,l,p


def guard(model,head,rows,device):
    import torch
    from torch.nn import functional as F
    with torch.no_grad():
        ce=tc=kl=agree=n=0.
        for row in rows:
            h,l,p=hidden(model,row,"real",device)
            t=model.ar_predict_layer(h)[:,p:];z=head(h)[:,p:]
            ce+=float(F.cross_entropy(z.flatten(0,1),l.flatten(),reduction="sum"))
            tc+=float(F.cross_entropy(t.flatten(0,1),l.flatten(),reduction="sum"))
            kl+=float(F.kl_div(F.log_softmax(z,-1),F.softmax(t,-1),reduction="sum"))
            agree+=int((t.argmax(-1)==z.argmax(-1)).sum());n+=l.numel()
    return dict(ce=ce/n,teacher_ce=tc/n,ce_ratio=ce/tc,kl=kl/n,top1_agreement=agree/n)


def train_stage(e,a,assets):
    import copy
    import torch
    from tools.s1_native_stop_trace import generate
    gate=json.loads((a.output.parent/"pilot-audit-pass.json").read_text())
    assert gate["passed"] is True
    rows=[]
    for i in range(2):
        path=a.output.parent/f"gpu{i}"/"rows.jsonl"
        rows.extend(json.loads(line) for line in path.read_text().splitlines())
    expected=sum(len(p["targets"]) for p in json.loads((a.train/"manifest.json").read_text())["pairs"])
    assert 400<=expected<=1000 and len(rows)==expected and len({r["target_text_sha256"] for r in rows})==expected
    assert all(r["assets"]==assets for r in rows)
    model=e.t2s_model.model
    device=e.configs.device
    head=copy.deepcopy(model.ar_predict_layer).requires_grad_(True)
    orig=model.ar_predict_layer
    arm="real" if a.shard==0 else "mixed"
    selected,count=schedule(rows,a.shard==1,20261201)
    valid=validation_rows(e,a,assets)
    initial=guard(model,head,valid[:4],device)
    assert abs(initial["ce_ratio"]-1.)<1e-6 and abs(initial["kl"])<1e-5 and initial["top1_agreement"]==1.
    opt=torch.optim.AdamW(head.parameters(),lr=2e-6,weight_decay=.01)
    total=updates=pending=pseudo=0
    opt.zero_grad(set_to_none=True)
    for i,(kind,row) in enumerate(selected):
        h,l,p=hidden(model,row,kind,device)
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
    torch.save(dict(format="s1-v30-head-pilot",arm=arm,state_dict=head.state_dict(),metrics=metrics,assets=assets),a.output/"head.pt")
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
        guard_pass=passed,guard=metrics,lengths=length_summary,scope="output head only"),allow_nan=False))


def main(a):
    import tempfile
    import torch
    from TTS_infer_pack.TTS import TTS,TTS_Config
    from tools.s1_waveform_frontend import ensure_worker_nltk
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    with tempfile.TemporaryDirectory() as tmp:
        cfg=TTS_Config({"custom":dict(TTS_Config.default_configs["v5dev"],device="cuda:0",is_half=False)})
        cfg.configs_path=str(Path(tmp)/"tts.yaml")
        e=TTS(cfg);ensure_worker_nltk()
        e.t2s_model.model.eval().requires_grad_(False)
        assert e.precision==torch.float32
        assets=assets_for(e,a.frontend_revision)
        (gen_stage if a.mode=="generate" else train_stage)(e,a,assets)


def selftest():
    rows=[dict(status="structurally_valid",target=list(range(100)),real_target=list(range(100))) for _ in range(1000)]
    for mix in (False,True):
        _,c=schedule(rows,mix,2)
        assert .98*BUDGET<=sum(c.values())<=BUDGET
    g=[dict(attempts=500,accepted=500,audit_severe_short=0,audit_severe_long=0)]*2
    r=[dict(char_errors=0,char_count=10,speaker_cosine=.85)]*32
    assert quality_gate(g,r)["passed"]
    assert not quality_gate(g,[dict(r[0],char_errors=9)]+r[1:])["passed"]
    base=dict(short_cases=[],long_cases=[],cap_cases=[])
    tr=[dict(arm="real",tokens=BUDGET,pseudo_tokens=0,guard_pass=True,lengths={"stock":base,"real":base}),
        dict(arm="mixed",tokens=BUDGET,pseudo_tokens=BUDGET//2,guard_pass=True,lengths={"mixed":base})]
    scores=[dict(label=a,char_errors=0,char_count=10,speaker_cosine=.85) for a in ("stock","real","mixed") for _ in range(48)]
    assert compare_results(tr,scores)["eligible_for_further_validation"]
    tr[1]["lengths"]["mixed"]=dict(base,short_cases=[0])
    assert not compare_results(tr,scores)["eligible_for_further_validation"]
    print("V30 budget, quality and paired length guard fixtures passed")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true")
    for k in ("train","validation","output"):p.add_argument("--"+k,type=Path)
    p.add_argument("--heldout",type=Path,nargs="+")
    p.add_argument("--shard",type=int,choices=(0,1));p.add_argument("--frontend-revision")
    p.add_argument("--mode",choices=("generate","train"));a=p.parse_args()
    if a.selftest:selftest()
    else:main(a)
