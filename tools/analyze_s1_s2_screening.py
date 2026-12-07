"""Paired, speaker-clustered exploratory analysis of completed S1/S2 screening.

Two seeds and multiple utterances per speaker are repeated measurements,
not independent speakers. No automatic deployment or significance claim.
Uses stdlib only; accepts the original aggregate JSON, no audio required.
"""
import argparse
import itertools
import json
import math
import random
import statistics as st
from pathlib import Path

BASE={"en":"ar","ko":"cfg13"}
METRICS={
    "cer":(-1,lambda r:r["char_errors"]/r["char_count"]),
    "speaker_cosine":(1,lambda r:r["speaker_cosine"]),
    "abs_log_duration":(-1,lambda r:abs(math.log(r["duration_ratio"]))),
    "periodicity":(1,lambda r:r["periodicity"]["median_periodicity"]),
    "active_hf":(-1,lambda r:r["noise"]["active_hf_ratio"]),
    "generation_seconds":(-1,lambda r:r.get("generation_seconds")),
}
def mean(v):return st.mean(v) if v else None
def usable(v):return v is not None and math.isfinite(v)
def interval(values,seed=20261127,n=10000):
    if len(values)<2:return None
    rng=random.Random(seed)
    boots=sorted(st.mean(rng.choices(values,k=len(values))) for _ in range(n))
    return [boots[int(.025*n)],boots[min(n-1,int(.975*n))]]
def exact_sign_flip(values):
    if len(values)>16 or len(values)<2:return None
    actual=abs(st.mean(values))
    return sum(abs(st.mean(s*v for s,v in zip(signs,values)))>=actual-1e-12
               for signs in itertools.product((-1,1),repeat=len(values)))/(2**len(values))

def analyze(report, baselines=None):
    baselines=BASE if baselines is None else baselines
    if report["status"]!="completed":raise ValueError("Incomplete run")
    by={};seeds=set()
    for rep in report["replications"]:
        seed=rep["seed"]
        if seed in seeds:raise ValueError("Duplicate seed")
        seeds.add(seed)
        for row in rep["rows"]:
            lang=row["language"];arm=row["arm"]
            key=(seed,row["reference_index"],row["target_index"])
            bucket=by.setdefault(lang,{}).setdefault(arm,{})
            if key in bucket:raise ValueError("Duplicate paired row")
            bucket[key]=row
    if sum(len(a) for b in by.values() for a in b.values())!=report["actual_cases"]:
        raise ValueError("Case count mismatch")
    out={}
    for lang,arms in by.items():
        base=arms[baselines[lang]];keys=sorted(base)
        speakers=sorted({k[1] for k in keys});result={}
        for arm,rows in arms.items():
            if set(rows)!=set(keys):raise ValueError("Unmatched cases: "+arm)
            rr={}
            for name,(direction,get) in METRICS.items():
                paired=[]
                for k in keys:
                    x,y=get(rows[k]),get(base[k])
                    if usable(x) and usable(y):paired.append((k,x,y,direction*(x-y)))
                clusters=[mean([d for k,x,y,d in paired if k[1]==sp]) for sp in speakers]
                clusters=[x for x in clusters if x is not None]
                sd={str(seed):mean([d for k,x,y,d in paired if k[0]==seed]) for seed in sorted(seeds)}
                rr[name]=dict(arm_mean=mean([x for k,x,y,d in paired]),baseline_mean=mean([y for k,x,y,d in paired]),
                    improvement=mean(clusters),speaker_deltas=clusters,seed_deltas=sd,
                    speakers_improved=sum(x>1e-12 for x in clusters),speakers_regressed=sum(x< -1e-12 for x in clusters),
                    n_speakers=len(clusters),n_pairs=len(paired),exploratory_bootstrap95=interval(clusters),
                    unadjusted_sign_flip_p=exact_sign_flip(clusters))
            rr["micro_cer"]=sum(x["char_errors"] for x in rows.values())/sum(x["char_count"] for x in rows.values())
            rr["short"]=sum(x["duration_ratio"]<.5 for x in rows.values())
            rr["long"]=sum(x["duration_ratio"]>2 for x in rows.values())
            rr["caps"]=sum(bool(x.get("cap_hit",False)) for x in rows.values())
            result[arm]=rr
        # Screen, not select: CER and identity only; other metrics are trade-offs.
        def dominates(a,b):
            return (a["micro_cer"]<=b["micro_cer"] and a["speaker_cosine"]["arm_mean"]>=b["speaker_cosine"]["arm_mean"]
                    and (a["micro_cer"]<b["micro_cer"] or a["speaker_cosine"]["arm_mean"]>b["speaker_cosine"]["arm_mean"]))
        frontier=[a for a in result if not any(dominates(b,result[a]) for k,b in result.items() if k!=a)]
        out[lang]=dict(baseline=baselines[lang],speaker_count=len(speakers),seed_count=len(seeds),
            arms=result,cer_identity_pareto=frontier)
    return dict(code_sha=report.get("code_sha"),actual_cases=report["actual_cases"],languages=out,
        caveat="Exploratory paired speaker-level comparisons, small clusters, reused seeds/utterances, unadjusted multiple comparisons. HF/periodicity are not proof of perceived noise. No deployment decision.")

V26_ARMS={"cfg13","quiet_raw","quiet_gain13","quiet_hard","quiet_soft"}

def analyze_v26(report):
    """Fail closed on incomplete/mismatched V26 results. No auto-promotion."""
    if report.get("profile")!="public-ko-factorial-v26" or report.get("status")!="completed":
        raise ValueError("Not a completed V26 report")
    if (report.get("actual_cases"),report.get("expected_cases"))!=(160,160):
        raise ValueError("V26 case count mismatch")
    if report.get("ko_fixed_token_parity") is not True:
        raise ValueError("Missing fixed-token parity")
    if report.get("workers")!={"eval0":0,"eval1":0,"ko-asr":0,"ko-speaker":0}:
        raise ValueError("Worker failure or missing worker")
    reps=report["replications"]
    if len(reps)!=2 or len({rep["seed"] for rep in reps})!=2:
        raise ValueError("Expected two distinct seeds")
    by={}
    for rep in reps:
        for row in rep["rows"]:
            if row["language"]!="ko" or row["arm"] not in V26_ARMS:
                raise ValueError("Unexpected language/arm")
            key=(rep["seed"],row["reference_index"],row["target_index"])
            if row["arm"] in by.setdefault(key,{}):
                raise ValueError("Duplicate arm")
            if type(row["char_count"]) is not int or row["char_count"]<=0 or type(row["char_errors"]) is not int or row["char_errors"]<0:
                raise ValueError("Invalid CER denominator/numerator")
            for field in ("speaker_cosine","duration_ratio","reference_rms_db","conditioned_reference_rms_db"):
                if not usable(row[field]):raise ValueError("Nonfinite "+field)
            if row["duration_ratio"]<=0 or not -1<=row["speaker_cosine"]<=1:
                raise ValueError("Invalid duration or speaker cosine")
            by[key][row["arm"]]=row
    expected={(rep["seed"],s,t) for rep in reps for s in range(1,9) for t in (1,2)}
    if set(by)!=expected:raise ValueError("Incomplete paired cases")
    for arms in by.values():
        if set(arms)!=V26_ARMS:raise ValueError("Missing arm")
        if len({r["token_sha256"] for r in arms.values()})!=1 or len({r["char_count"] for r in arms.values()})!=1:
            raise ValueError("Token or target mismatch")
        if len({r["reference_rms_db"] for r in arms.values()})!=1:
            raise ValueError("Reference mismatch")
        q=arms["quiet_raw"]["conditioned_reference_rms_db"]
        native=arms["cfg13"]["reference_rms_db"]
        if abs(arms["cfg13"]["conditioned_reference_rms_db"]-native)>1e-3 or abs(q-min(-38.,native))>1e-3:
            raise ValueError("Quiet/native input contract mismatch")
        for arm in ("quiet_hard","quiet_soft"):
            gain=arms[arm]["conditioned_reference_rms_db"]-q
            if not -1e-3<=gain<=6.001:raise ValueError("Gain limit mismatch")
        if arms["quiet_soft"]["conditioned_reference_rms_db"]>max(q,-36.)+1e-3:
            raise ValueError("Soft target overshoot")
    native=analyze(report,{"ko":"cfg13"})["languages"]["ko"]
    quiet=analyze(report,{"ko":"quiet_raw"})["languages"]["ko"]
    # Micro CER within each independent speaker, not average utterance CER.
    effects={}
    for arm in sorted(V26_ARMS-{"cfg13","quiet_raw"}):
        clusters=[]
        for sp in range(1,9):
            pairs=[(x[arm],x["quiet_raw"]) for k,x in by.items() if k[1]==sp]
            n=sum(y["char_count"] for x,y in pairs)
            clusters.append(dict(speaker=sp,cer_delta=sum(x["char_errors"]-y["char_errors"] for x,y in pairs)/n,
                sv_delta=mean([x["speaker_cosine"]-y["speaker_cosine"] for x,y in pairs])))
        effects[arm]=dict(speakers=clusters,
            speaker_micro_cer_delta95=interval([c["cer_delta"] for c in clusters]),
            speaker_sv_delta95=interval([c["sv_delta"] for c in clusters]),
            micro_cer_delta=quiet["arms"][arm]["micro_cer"]-quiet["arms"]["quiet_raw"]["micro_cer"],
            mean_sv_delta=quiet["arms"][arm]["speaker_cosine"]["improvement"])
    return dict(profile=report["profile"],code_sha=report.get("code_sha"),actual_cases=160,
                native_comparison=native,quiet_comparison=quiet,quiet_effects=effects,
                caveat="Artificial attenuation preserves SNR; no natural-noise generalization or listening validation. Exploratory small speaker sample; no automatic V2 promotion.")

def selftest():
    rows=[]
    for speaker in (1,2):
        for arm,errors in (("ar",4),("candidate",2)):
            rows.append(dict(language="en",arm=arm,reference_index=speaker,target_index=1,char_errors=errors,char_count=10,
                speaker_cosine=.8,duration_ratio=1.,periodicity={"median_periodicity":.9},noise={"active_hf_ratio":.01}))
    report=dict(status="completed",actual_cases=4,replications=[dict(seed=1,rows=rows)])
    out=analyze(report)["languages"]["en"]
    assert out["speaker_count"]==2 and out["cer_identity_pareto"]==["candidate"]
    c=out["arms"]["candidate"]["cer"]
    assert abs(c["improvement"]-.2)<1e-12 and c["speakers_improved"]==2
    assert c["unadjusted_sign_flip_p"]==.5
    assert out["arms"]["candidate"]["generation_seconds"]["improvement"] is None
    vrows=[]
    for seed in (1,2):
        rr=[]
        for sp in range(1,9):
            for ti in (1,2):
                for arm in sorted(V26_ARMS):
                    rr.append(dict(language="ko",arm=arm,reference_index=sp,target_index=ti,token_sha256="a"*64,
                        char_errors=2 if arm=="quiet_soft" else 3,char_count=10,speaker_cosine=.81 if arm=="quiet_soft" else .8,
                        duration_ratio=1.,periodicity={"median_periodicity":.9},noise={"active_hf_ratio":.01},
                        reference_rms_db=-25.,conditioned_reference_rms_db={"cfg13":-25.,"quiet_raw":-38.,
                        "quiet_gain13":-23.,"quiet_hard":-32.,"quiet_soft":-36.}[arm]))
        vrows.append(dict(seed=seed,rows=rr))
    v=dict(profile="public-ko-factorial-v26",status="completed",actual_cases=160,expected_cases=160,
           ko_fixed_token_parity=True,workers={"eval0":0,"eval1":0,"ko-asr":0,"ko-speaker":0},replications=vrows)
    result=analyze_v26(v)
    assert abs(result["quiet_effects"]["quiet_soft"]["micro_cer_delta"]+.1)<1e-12
    assert result["quiet_comparison"]["baseline"]=="quiet_raw"
    assert result["native_comparison"]["baseline"]=="cfg13"
    vrows[0]["rows"][0]["token_sha256"]="b"*64
    try:analyze_v26(v)
    except ValueError:pass
    else:raise AssertionError("Token mismatch accepted")
    print("Paired speaker grouping, direction, missing metrics, sign-flip, Pareto and V26 contract tests passed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");p.add_argument("--source",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    if a.selftest:selftest()
    else:
        report=json.loads(a.source.read_text())
        s=json.dumps(analyze_v26(report) if report.get("profile")=="public-ko-factorial-v26" else analyze(report),indent=2,allow_nan=False)
        if a.output:a.output.write_text(s+"\n")
        else:print(s)
