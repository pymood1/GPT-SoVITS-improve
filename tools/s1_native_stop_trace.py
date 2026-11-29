"""Research-only trace of native infer_panel_naive stop decisions.

Does not change logits, sampling, RNG, checkpoints or production inference.
Single prompted non-streaming utterance, no emotion steering. Use separately
from latency measurements because diagnostic tensor operations add overhead.
"""
import argparse
from contextlib import contextmanager
from unittest.mock import patch
import torch

def classify(eos_argmax, eos_sampled, generated_before, cap, step):
    if eos_argmax and eos_sampled:return "eos_argmax_and_sample"
    if eos_argmax:return "eos_argmax_only"
    if eos_sampled:return "eos_sample_only"
    if cap>=0 and generated_before+1>cap:return "configured_cap"
    if step==1499:return "loop_cap"
    return "unexplained"

@contextmanager
def capture(model):
    """Observe sampler calls; native decoder checks argmax AFTER sampling."""
    original=model._sample_token
    rows=[]
    def observe(*args,**kwargs):
        logits=kwargs["logits"]
        if logits.ndim!=2 or logits.shape[0]!=1:
            raise ValueError("Trace requires one utterance")
        if kwargs.get("emotion_id") is not None and kwargs.get("emotion_strength",0)!=0:
            raise ValueError("Trace excludes emotion steering")
        eos=int(model.EOS)
        available=eos<logits.shape[-1]
        pre=logits.detach().argmax(-1)[0]
        # Store GPU tensors, materialize once after decoding.
        odds=(logits.detach()[0,eos].float()-torch.logsumexp(logits.detach()[0,:eos].float(),0)
              if available else torch.full((),float("-inf"),device=logits.device))
        samples,state=original(*args,**kwargs)
        rows.append(torch.stack((pre.eq(eos).float(),logits.detach().argmax(-1)[0].eq(eos).float(),
                                 samples.detach().reshape(-1)[0].eq(eos).float(),odds.sigmoid())))
        return samples,state
    with patch.object(model,"_sample_token",observe):
        yield rows

def generate(model,x,x_lens,prompt,bert,*,early_stop_num=511,top_k=15,top_p=1.,temperature=1.,repetition_penalty=1.35):
    if prompt is None or x.shape[0]!=1 or prompt.ndim!=2 or prompt.shape[0]!=1:
        raise ValueError("Single prompted case required")
    with capture(model) as rows:
        decoder=model.infer_panel_naive(x,x_lens,prompt,bert,top_k=top_k,top_p=top_p,
            early_stop_num=early_stop_num,temperature=temperature,repetition_penalty=repetition_penalty)
        try:y,idx=next(decoder)
        finally:decoder.close()
    if not rows or not torch.equal(y[:,:prompt.shape[1]],prompt):
        raise ValueError("Invalid native trace")
    trace=torch.stack(rows).cpu().tolist()
    step=len(trace)-1
    pre,post,sampled,prob=trace[-1]
    reason=classify(bool(post),bool(sampled),step,early_stop_num,step)
    count=y.shape[1]-prompt.shape[1]
    expected=len(trace)-int(bool(post or sampled))
    if count!=expected or reason=="unexplained":
        raise ValueError("Native stop contract changed")
    return y,idx,dict(stop_reason=reason,generated_tokens=count,decoder_steps=len(trace),
        native_stop_idx=int(idx),last_pre_sampler_eos_argmax=bool(pre),last_post_sampler_eos_argmax=bool(post),
        last_sampled_eos=bool(sampled),last_raw_eos_probability=prob,
        max_raw_eos_probability=max(r[3] for r in trace))

def selftest():
    assert classify(True,False,12,511,12)=="eos_argmax_only"
    assert classify(False,True,12,511,12)=="eos_sample_only"
    assert classify(True,True,12,511,12)=="eos_argmax_and_sample"
    assert classify(False,False,511,511,511)=="configured_cap"
    assert classify(False,False,1499,-1,1499)=="loop_cap"
    class Fake:
        EOS=2
        def _sample_token(self,**kwargs):
            return torch.tensor([[1]]),None
        def infer_panel_naive(self,x,xl,prompt,b,**kwargs):
            y=prompt.clone()
            for i in range(13):
                logits=torch.tensor([[2.,1.,0.]]) if i<12 else torch.tensor([[1.,0.,2.]])
                sample,_=self._sample_token(logits=logits)
                if logits.argmax(-1)[0]==self.EOS or sample[0,0]==self.EOS:break
                y=torch.cat((y,sample),dim=1)
            yield y,i
    m=Fake();p=torch.tensor([[0,1]])
    y,idx,d=generate(m,p,None,p,None)
    assert d["stop_reason"]=="eos_argmax_only" and d["generated_tokens"]==12 and d["decoder_steps"]==13
    assert "_sample_token" not in m.__dict__ and torch.equal(y[:,:2],p)
    try:
        with capture(m):raise RuntimeError("fixture")
    except RuntimeError:pass
    assert "_sample_token" not in m.__dict__
    print("Native S1 stop trace and restoration selftests passed")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");a=p.parse_args()
    if a.selftest:selftest()
    else:p.error("Import generate() from a research runner")
