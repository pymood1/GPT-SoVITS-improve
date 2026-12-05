"""Speaker-cluster generalization audit; no model/GPU dependencies.

V30 adapter validates same-case pairing against the archived scoring request.
Only anonymous metrics are returned; text, reference paths and transcripts are
never printed or uploaded. No new synthesis and no quality optimization.
"""
import argparse
import json
import math
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

ARMS=("stock","real","mixed")


def quantile(values,q):
    v=sorted(values)
    i=q*(len(v)-1);lo=int(i);hi=min(lo+1,len(v)-1)
    return v[lo]+(v[hi]-v[lo])*(i-lo)


def evaluate(rows,draws=10000,seed=20261201):
    groups=defaultdict(dict)
    for r in rows:
        key=(r["speaker"],r["case"])
        arm=r["arm"]
        if (arm not in ARMS or arm in groups[key] or type(r["errors"]) is not int or r["errors"]<0
            or type(r["chars"]) is not int or r["chars"]<=0 or not math.isfinite(r["sv"]) or not -1<=r["sv"]<=1
            or type(r["length_failure"]) is not bool):
            raise ValueError("Invalid or duplicate paired metric")
        groups[key][arm]=r
    if not groups or any(set(v)!=set(ARMS) or len({r["chars"] for r in v.values()})!=1 for v in groups.values()):
        raise ValueError("Missing matched cases")
    speakers=sorted({k[0] for k in groups})
    if len(speakers)<2 or draws<100:
        raise ValueError("Insufficient speaker clusters or bootstrap draws")
    by=defaultdict(list)
    for (speaker,_),v in groups.items():by[speaker].append(v)
    report={"speakers":len(speakers),"cases":len(groups),"arms":{},"paired":{},
            "bootstrap_draws":draws,"bootstrap_seed":seed}
    per={}
    for arm in ARMS:
        a=[v[arm] for v in groups.values()]
        per[arm]={s:dict(cer=sum(v[arm]["errors"] for v in by[s])/sum(v[arm]["chars"] for v in by[s]),
                         sv=st.mean(v[arm]["sv"] for v in by[s])) for s in speakers}
        c=[v["cer"] for v in per[arm].values()];sv=[v["sv"] for v in per[arm].values()]
        tail=max(1,math.ceil(len(c)*.25))
        report["arms"][arm]=dict(micro_cer=sum(r["errors"] for r in a)/sum(r["chars"] for r in a),
            speaker_macro_cer=st.mean(c),worst_quartile_speaker_cer=st.mean(sorted(c)[-tail:]),
            speaker_cer_p90=quantile(c,.9),speaker_sv_p10=quantile(sv,.1),
            speaker_macro_sv=st.mean(sv),utterance_cer_p90=quantile([r["errors"]/r["chars"] for r in a],.9),
            catastrophic_cases=sum(r["errors"]/r["chars"]>=.5 or r["length_failure"] for r in a),
            length_failure_cases=sum(r["length_failure"] for r in a))
    for baseline in ("stock","real"):
        delta=[per["mixed"][s]["cer"]-per[baseline][s]["cer"] for s in speakers]
        sv_delta=[per["mixed"][s]["sv"]-per[baseline][s]["sv"] for s in speakers]
        rng=random.Random(seed)
        boot=[];svboot=[]
        for _ in range(draws):
            ix=rng.choices(range(len(speakers)),k=len(speakers))
            boot.append(st.mean(delta[i] for i in ix));svboot.append(st.mean(sv_delta[i] for i in ix))
        wins=sum(d< -1e-12 for d in delta);losses=sum(d>1e-12 for d in delta)
        new_fail=sum((v["mixed"]["errors"]/v["mixed"]["chars"]>=.5 or v["mixed"]["length_failure"])
            and not (v[baseline]["errors"]/v[baseline]["chars"]>=.5 or v[baseline]["length_failure"]) for v in groups.values())
        report["paired"][baseline]=dict(macro_cer_delta=st.mean(delta),
            cer_delta_ci95=[quantile(boot,.025),quantile(boot,.975)],
            speaker_sv_delta=st.mean(sv_delta),sv_delta_ci95=[quantile(svboot,.025),quantile(svboot,.975)],
            speaker_wins=wins,speaker_ties=len(delta)-wins-losses,speaker_losses=losses,
            max_speaker_cer_regression=max(delta),new_catastrophic_cases=new_fail)
    return report


def recover_v30(report,request,asr,sv):
    if report.get("profile")!="public-ko-synthetic-mixed-v30" or report.get("status")!="completed" or not report.get("training_performed"):
        raise ValueError("Not completed V30 training")
    if asr["backend"]!="ct2_cuda_float32" or sv["backend"]!="cuda_fp32":
        raise ValueError("Unexpected scoring backend")
    samples=request["samples"]
    if len(samples)!=144 or len(asr["scores"])!=144 or len(sv["scores"])!=144:
        raise ValueError("Incomplete scoring")
    failures={}
    for t in report["training"]:failures.update(t["lengths"])
    # Each validation arm follows identical manifest order; validate cross-arm
    # identity using reference path and target text, not offset indices.
    order=defaultdict(list);rows=[];mapping={};speaker_ids={}
    for q,x,y in zip(samples,asr["scores"],sv["scores"]):
        if any(q[k]!=x[k] for k in ("label","reference_index","text_index")):raise ValueError("ASR row mismatch")
        arm=q["label"];ref=request["references"][q["reference_index"]-1];txt=request["texts"][q["text_index"]-1]
        idx=len(order[arm]);order[arm].append((ref,txt))
        # Fail closed if index order differs or scorer unexpectedly returns other identity.
        for k in ("label","reference_index","text_index"):
            if k in y and y[k]!=q[k]:raise ValueError("SV row mismatch")
        if ref not in speaker_ids:speaker_ids[ref]=len(speaker_ids)
        fail=any(idx in failures[arm][k] for k in ("short_cases","long_cases","cap_cases"))
        rows.append(dict(arm=arm,speaker=speaker_ids[ref],case=idx,errors=x["char_errors"],
                         chars=x["char_count"],sv=y["speaker_cosine"],length_failure=bool(fail)))
    if set(order)!=set(ARMS) or any(order[a]!=order["stock"] for a in ARMS) or len(speaker_ids)!=16:
        raise ValueError("Arm pairing or speaker count mismatch")
    if len(set(order["stock"]))!=48 or set(Counter_ref for Counter_ref in __import__("collections").Counter(r for r,_ in order["stock"]).values())!={3}:
        raise ValueError("Unexpected speaker/case distribution")
    result=evaluate(rows)
    for arm in ARMS:
        if abs(result["arms"][arm]["micro_cer"]-report["validation"][arm]["cer"])>1e-10:
            raise ValueError("Archived CER mismatch")
    result["scope"]="within Zeroth-Korean unseen speakers/text, one training seed, one ASR/SV; not cross-domain or locked test"
    return result


def selftest():
    rows=[]
    for speaker in range(4):
        for case in range(3):
            for arm in ARMS:
                rows.append(dict(speaker=speaker,case=case,arm=arm,errors=1 if arm=="mixed" else 2,
                                 chars=10,sv=.85,length_failure=False))
    r=evaluate(rows,100)
    assert r["speakers"]==4 and r["cases"]==12
    assert math.isclose(r["paired"]["stock"]["macro_cer_delta"],-.1)
    assert r["paired"]["stock"]["speaker_wins"]==4
    assert all(math.isclose(x,-.1) for x in r["paired"]["stock"]["cer_delta_ci95"])
    for bad in (rows[:-1],rows+[rows[0]]):
        try:evaluate(bad,100)
        except ValueError:pass
        else:raise AssertionError("Invalid pairing accepted")
    print("Speaker generalization metric fixtures passed")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--selftest",action="store_true")
    p.add_argument("--recover-v30",action="store_true")
    for k in ("report","request","asr","sv","output"):p.add_argument("--"+k,type=Path)
    a=p.parse_args()
    if a.selftest:selftest();return
    if not a.recover_v30:p.error("Use --recover-v30 or --selftest")
    r=recover_v30(*(json.loads(getattr(a,k).read_text()) for k in ("report","request","asr","sv")))
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False))
    print("S1_GENERALIZATION_BEGIN")
    print(json.dumps(r,indent=2,allow_nan=False))
    print("S1_GENERALIZATION_END")

if __name__=="__main__":main()
