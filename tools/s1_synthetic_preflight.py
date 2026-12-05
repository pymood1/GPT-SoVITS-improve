"""Real-asset, train-only S1 pseudo-label preflight, no optimizer updates."""
import argparse
import json
import time
from pathlib import Path
from collections import Counter
from tools.s1_synthetic_dataset import (
    STOCK_SHA, sha, file_sha, text_sha, validate_plan, generate_one, target_tensors, prompted_loss,
)


def directory_sha(path):
    files=sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise ValueError("Empty SSL asset directory")
    return sha(json.dumps([(str(p.relative_to(path)),file_sha(p)) for p in files],separators=(",",":")).encode())


def inventory(train, heldout, assets):
    m=json.loads((train/"manifest.json").read_text())
    held={"speakers":set(),"text_sha256":set(),"audio_sha256":set(),"item_ids":set()}
    held_pcm=set()
    def ns(man,item,kind):
        return man["dataset"]+":"+kind+":"+str(item)
    for folder in heldout:
        v=json.loads((folder/"manifest.json").read_text())
        assert v["dataset"]==m["dataset"] and v["revision"]==m["revision"]
        for pair in v["pairs"]:
            held["speakers"].add(ns(v,pair["speaker_id"],"speaker"))
            for item in [pair["reference"],*pair["targets"]]:
                held["text_sha256"].add(text_sha(item["text"]))
                held["audio_sha256"].add(item["pcm_sha256"])
                held["item_ids"].add(ns(v,item["id"],"item"))
                held_pcm.add(item["sha256"])
    refs=[];targets=[]
    for pair in m["pairs"]:
        ref=pair["reference"]
        for row in [ref,*pair["targets"]]:
            if row["sha256"] in held_pcm or str(row["speaker_id"])!=str(pair["speaker_id"]):
                raise ValueError("Corpus overlap or speaker mismatch")
            if file_sha(train/row["path"])!=row["pcm_sha256"]:
                raise ValueError("Corpus file mismatch")
        rid=ns(m,ref["id"],"item")
        refs.append(dict(id=rid,speaker=ns(m,pair["speaker_id"],"speaker"),text=ref["text"],
            audio_sha256=ref["pcm_sha256"],path=ref["path"],split="train",
            source=m["dataset"],revision=m["revision"],license=m["license"]))
        for item in pair["targets"]:
            targets.append(dict(id=ns(m,item["id"],"item"),ref_id=rid,text=item["text"],
                seed=20261201+len(targets),split="train",source=m["dataset"],license=m["license"]))
    plan=dict(schema="s1-pseudo-plan-v1",language="ko",assets=assets,
              heldout={k:sorted(v) for k,v in held.items()},references=refs,targets=targets)
    return validate_plan(plan,train)


def main(a):
    import tempfile
    import torch
    from torch.nn import functional as F
    from TTS_infer_pack.TTS import TTS,TTS_Config
    from tools.s1_waveform_frontend import ensure_worker_nltk
    from tools.train_s1_next import teacher_logits
    a.output.mkdir(parents=True,exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    started=time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        cfg=TTS_Config({"custom":dict(TTS_Config.default_configs["v5dev"],device="cuda:0",is_half=False)})
        cfg.configs_path=str(Path(tmp)/"tts.yaml")
        engine=TTS(cfg);ensure_worker_nltk()
        model=engine.t2s_model.model.eval().requires_grad_(False)
        assert engine.precision==torch.float32 and model.EOS==1024
        teacher=file_sha(Path(engine.configs.t2s_weights_path))
        assert teacher==STOCK_SHA
        assets=dict(teacher=teacher,s2=file_sha(Path(engine.configs.vits_weights_path)),
            ssl=directory_sha(Path(engine.configs.cnhuhbert_base_path)),
            frontend=sha(a.frontend_revision.encode()))
        refs,targets=inventory(a.train,a.heldout,assets)
        assert len(refs)==8 and len(targets)==24
        counts=Counter();tokens=0;verified=0;max_diff=0.
        with (a.output/"pseudo-rows.jsonl").open("x",encoding="utf-8") as output:
            for item in targets[a.shard::2]:
                ref=refs[item["ref_id"]]
                row=generate_one(engine,ref,item,assets)
                counts[row["status"]]+=1
                tokens+=len(row["target"])
                if row["status"]=="structurally_valid":
                    x,b,y,labels,p=target_tensors(row,model.phoneme_vocab_size,engine.configs.device,require_approved=False)
                    with torch.no_grad():
                        lg,t=teacher_logits(model,x,b,y)
                        assert torch.equal(t[:,p:],labels)
                        # Native full-prefix prefill vs the ordinary teacher-forced last prediction.
                        xl=torch.tensor([x.size(1)],device=x.device);yl=torch.tensor([y.size(1)],device=x.device)
                        xy,_,_=model.make_input_data(x,xl,y,yl,b)
                        n,m=x.size(1),y.size(1)
                        xm=F.pad(torch.zeros(n,n,dtype=torch.bool,device=x.device),(0,m),value=True)
                        ym=F.pad(torch.triu(torch.ones(m,m,dtype=torch.bool,device=x.device),diagonal=1),(n,0),value=False)
                        mask=torch.cat((xm,ym),0)[None,None].expand(1,model.num_head,-1,-1)
                        hidden,_,_=model.t2s_transformer.process_prompt(xy,mask,None)
                        native=model.ar_predict_layer(hidden[:,-1]).float()
                        max_diff=max(max_diff,float((native-lg[:,-1].float()).abs().max()))
                        torch.testing.assert_close(native,lg[:,-1].float(),atol=1e-4,rtol=1e-4)
                    # Test actual label shape and gradient routing, without changing any weights.
                    z=lg.detach().clone().requires_grad_(True)
                    loss,_,kl=prompted_loss(z,lg,labels,p,alpha=.5)
                    loss.backward()
                    assert z.grad[:,:p].count_nonzero()==0 and z.grad[:,p:].count_nonzero()>0
                    assert abs(float(kl))<1e-5
                    assert all(q.grad is None for q in model.parameters())
                    verified+=1
                output.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
                output.flush()
                print(json.dumps(dict(event="pseudo_pair",accepted=counts["structurally_valid"],attempts=sum(counts.values()))),flush=True)
        if verified<1:
            raise ValueError("No real label alignment passed")
        result=dict(status="completed",assets=assets,attempts=sum(counts.values()),counts=dict(counts),
            target_tokens=tokens,aligned_rows=verified,max_native_logit_abs_diff=max_diff,
            quality_approved=0,optimizer_steps=0,seconds=time.monotonic()-started)
        (a.output/"aggregate.json").write_text(json.dumps(result,allow_nan=False,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--train",type=Path,required=True)
    p.add_argument("--heldout",type=Path,nargs="+",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--shard",type=int,choices=(0,1),required=True)
    p.add_argument("--frontend-revision",required=True)
    main(p.parse_args())
