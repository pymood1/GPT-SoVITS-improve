"""Secondary Korean XLS-R ASR scorer. Metrics only; transcripts are not exported."""
import argparse,json,re,unicodedata
from pathlib import Path
MODEL="w11wo/wav2vec2-xls-r-300m-korean"
def norm(text):return "".join(c for c in unicodedata.normalize("NFKC",text).casefold() if c.isalnum())
def errors(a,b):
    a,b=norm(a),norm(b);row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1):nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1],len(a)
def aggregate(scores):
    if not scores or any(x["char_count"]<=0 for x in scores):raise ValueError("Invalid scores")
    return dict(cases=len(scores),cer=sum(x["char_errors"] for x in scores)/sum(x["char_count"] for x in scores),catastrophic=sum(x["char_errors"]/x["char_count"]>=.5 for x in scores))
def selftest():
    assert errors("안녕하세요!","안녕 하세요")== (0,5)
    r=aggregate([dict(char_errors=1,char_count=10),dict(char_errors=0,char_count=10)]);assert r["cases"]==2 and abs(r["cer"]-.05)<1e-12
    print("XLS-R metric-only scorer normalization and aggregation passed")
def main(a):
    import torch,soundfile as sf,librosa
    from huggingface_hub import HfApi
    from transformers import AutoProcessor,AutoModelForCTC
    req=json.loads(a.source.read_text());items=[x for x in req["samples"] if a.all_labels or x["label"]==a.label]
    if not items:raise ValueError("No matching samples")
    revision=a.revision or HfApi().model_info(MODEL).sha;processor=AutoProcessor.from_pretrained(MODEL,revision=revision);model=AutoModelForCTC.from_pretrained(MODEL,revision=revision).to("cuda").eval();scores=[]
    for off in range(0,len(items),a.batch_size):
        batch=items[off:off+a.batch_size];waves=[]
        for item in batch:
            x,sr=sf.read(item["path"],dtype="float32")
            if x.ndim>1:x=x.mean(1)
            if sr!=16000:x=librosa.resample(x,orig_sr=sr,target_sr=16000)
            waves.append(x)
        inputs=processor(waves,sampling_rate=16000,return_tensors="pt",padding=True);kwargs={k:v.to("cuda") for k,v in inputs.items() if k in ("input_values","attention_mask")}
        with torch.no_grad():pred=model(**kwargs).logits.argmax(-1)
        texts=processor.batch_decode(pred)
        for item,actual in zip(batch,texts):
            expected=req["texts"][item["text_index"]-1];e,n=errors(expected,actual);scores.append(dict(label=item["label"],reference_index=item["reference_index"],text_index=item["text_index"],char_errors=e,char_count=n))
    out=dict(backend="xlsr_cuda_fp32",model=MODEL,revision=revision,label=("all" if a.all_labels else a.label),scores=scores,aggregate=aggregate(scores),scope="Secondary corroborative ASR only; Zeroth-trained and not used as sole gate.")
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps(out["aggregate"],allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");p.add_argument("--source",type=Path);p.add_argument("--output",type=Path);p.add_argument("--label",default="accepted");p.add_argument("--batch-size",type=int,default=4);p.add_argument("--revision");p.add_argument("--all-labels",action="store_true");a=p.parse_args()
    if a.revision and not re.fullmatch(r"[0-9a-f]{40}",a.revision):p.error("--revision requires a full snapshot SHA")
    if a.batch_size<1:p.error("--batch-size must be positive")
    if a.selftest:selftest()
    else:main(a)

