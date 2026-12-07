"""Retrospective error floor across tested S2 arms with identical S1 tokens.

Not an oracle model, not a causal S1 attribution, not a deployment score.
Uses only completed aggregate JSON; no GPU, private audio or text required.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

def audit(report, baseline="cfg13"):
    if report.get("status")!="completed" or report.get("ko_fixed_token_parity") is not True:
        raise ValueError("Completed fixed-token Korean report required")
    groups=defaultdict(dict); seeds=set(); total=0
    for rep in report["replications"]:
        seed=rep["seed"]
        if seed in seeds:raise ValueError("Duplicate seed")
        seeds.add(seed)
        for row in rep["rows"]:
            total+=1
            if row["language"]!="ko":continue
            key=(seed,row["reference_index"],row["target_index"])
            if row["arm"] in groups[key]:raise ValueError("Duplicate arm")
            groups[key][row["arm"]]=row
    if total!=report["actual_cases"] or not groups:raise ValueError("Case count mismatch")
    arms=set(next(iter(groups.values())))
    if baseline not in arms or len(arms)<2:raise ValueError("Missing baseline or comparison")
    targets=defaultdict(list); per_seed=defaultdict(lambda:{"cases":0,"baseline_errors":0,"minimum_errors":0})
    n=e=low=high=all_bad=all_good=same=base_bad=all_bad_errors=caps=extremes=0
    extreme_cases=[]
    for (seed,ref,target),rows in sorted(groups.items()):
        if set(rows)!=arms:raise ValueError("Unmatched arms")
        if len({r["token_sha256"] for r in rows.values()})!=1 or len({r["char_count"] for r in rows.values()})!=1:
            raise ValueError("Unmatched token or character count")
        for r in rows.values():
            if type(r["char_errors"]) is not int or r["char_errors"]<0 or type(r["char_count"]) is not int or r["char_count"]<=0:
                raise ValueError("Invalid character counts")
        b=rows[baseline]; errors=[r["char_errors"] for r in rows.values()]; m=min(errors)
        n+=b["char_count"];e+=b["char_errors"];low+=m;high+=max(errors)
        all_bad+=m>0;all_good+=max(errors)==0;same+=len(set(errors))==1;base_bad+=b["char_errors"]>0
        if m>0:all_bad_errors+=b["char_errors"]
        caps+=bool(b.get("cap_hit",False))
        if b["duration_ratio"]<.5 or b["duration_ratio"]>2:
            extremes+=1
            extreme_cases.append(dict(seed=seed,reference_index=ref,target_index=target,baseline_errors=b["char_errors"],
                char_count=b["char_count"],minimum_errors=m,maximum_errors=max(errors),
                minimum_duration_ratio=min(r["duration_ratio"] for r in rows.values()),
                maximum_duration_ratio=max(r["duration_ratio"] for r in rows.values())))
        targets[(ref,target)].append((seed,m,b["token_sha256"]))
        p=per_seed[seed];p["cases"]+=1;p["baseline_errors"]+=b["char_errors"];p["minimum_errors"]+=m
    if any({x[0] for x in rr}!=seeds for rr in targets.values()):raise ValueError("Incomplete repeated targets")
    return dict(profile=report.get("profile"),code_sha=report.get("code_sha"),baseline=baseline,paired_cases=len(groups),
        arms=sorted(arms),characters=n,baseline_errors=e,minimum_errors=low,maximum_errors=high,
        baseline_cer=e/n,retrospective_minimum_cer=low/n,retrospective_maximum_cer=high/n,
        all_arms_nonzero_cases=all_bad,all_arms_zero_cases=all_good,equal_error_count_cases=same,
        baseline_nonzero_cases=base_bad,baseline_errors_in_all_arms_nonzero_cases=all_bad_errors,
        cap_cases=caps,extreme_duration_cases=extremes,extreme_cases=extreme_cases,
        repeated_targets=len(targets),all_seeds_all_arms_nonzero_targets=sum(all(x[1]>0 for x in rr) for rr in targets.values()),
        per_seed=dict(per_seed),caveat="Observed minimum over tested arms only; not a universal error floor or causal S1 diagnosis. ASR/reference/shared S2 errors remain possible.")

def selftest():
    reps=[]
    for seed in (1,2):
        rows=[]
        for arm,err in (("cfg13",4),("gain13",2)):
            rows.append(dict(language="ko",reference_index=1,target_index=1,arm=arm,token_sha256=str(seed),
                char_count=10,char_errors=err,duration_ratio=.2,cap_hit=False))
        reps.append(dict(seed=seed,rows=rows))
    report=dict(status="completed",ko_fixed_token_parity=True,actual_cases=4,replications=reps)
    r=audit(report)
    assert r["baseline_errors"]==8 and r["minimum_errors"]==4 and r["retrospective_minimum_cer"]==.2
    assert r["all_seeds_all_arms_nonzero_targets"]==1 and r["extreme_duration_cases"]==2
    reps[0]["rows"][0]["token_sha256"]="bad"
    try:audit(report)
    except ValueError:pass
    else:raise AssertionError("Token mismatch accepted")
    print("Fixed-token error-floor and repeated-target tests passed")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");p.add_argument("--source",type=Path);p.add_argument("--output",type=Path);p.add_argument("--baseline",default="cfg13");a=p.parse_args()
    if a.selftest:selftest()
    else:
        out=json.dumps(audit(json.loads(a.source.read_text()),a.baseline),indent=2,allow_nan=False)
        if a.output:a.output.write_text(out+"\n")
        else:print(out)
