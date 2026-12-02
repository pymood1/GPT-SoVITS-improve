"""Real-only token/phone fence. Pseudo data never fits thresholds."""
import argparse,json,math
from collections import defaultdict
from pathlib import Path
BANDS=(("40",1,40),("80",41,80),("160",81,160),("inf",161,10**9))
REQUIRED=("40","80");MIN_CAL=50;MIN_AUDIT=15;MAX_REJECT=.05
def band(n):
    if type(n) is not int or n<1:raise ValueError("Invalid phone count")
    return next(name for name,lo,hi in BANDS if lo<=n<=hi)
def ratio(r):
    p=r.get("phone_count");s=r.get("semantic_count")
    if type(p) is not int or type(s) is not int or p<1 or s<1:raise ValueError("Invalid count row")
    return band(p),s/p
def q(xs,p):
    if not xs:raise ValueError("Empty quantile")
    xs=sorted(xs);pos=(len(xs)-1)*p;lo=math.floor(pos);hi=math.ceil(pos)
    return xs[lo] if lo==hi else xs[lo]*(hi-pos)+xs[hi]*(pos-lo)
def fit(cal):
    g=defaultdict(list)
    for r in cal:
        b,x=ratio(r);g[b].append(x)
    missing=[b for b in REQUIRED if len(g[b])<MIN_CAL]
    if missing:raise ValueError("Missing required real calibration support: "+",".join(missing))
    fences={}
    for b,xs in g.items():
        if len(xs)<MIN_CAL:continue
        q1,q3=q(xs,.25),q(xs,.75);iqr=q3-q1;lo=max(.05,q1-3*iqr);hi=q3+3*iqr
        if not (math.isfinite(lo) and math.isfinite(hi) and 0<lo<=hi):raise ValueError("Invalid fence")
        fences[b]=dict(n=len(xs),q1=q1,q3=q3,iqr=iqr,lower=lo,upper=hi)
    return dict(method="real_calibration_tukey_extreme_3iqr",quantile="linear_type7",required_bands=list(REQUIRED),
                min_calibration_per_supported_band=MIN_CAL,fences=fences,pseudo_used_for_fit=False)
def classify(row,fitted):
    b,x=ratio(row);f=fitted["fences"].get(b)
    if f is None:return dict(band=b,ratio=x,accepted=False,reason="unsupported_real_band")
    if x<f["lower"]:return dict(band=b,ratio=x,accepted=False,reason="below_real_fence")
    if x>f["upper"]:return dict(band=b,ratio=x,accepted=False,reason="above_real_fence")
    return dict(band=b,ratio=x,accepted=True,reason="within_real_fence")
def validate_real_audit(fitted,audit):
    g=defaultdict(list)
    for r in audit:
        z=classify(r,fitted);g[z["band"]].append(z)
    details={};total=reject=0;required_ok=True
    for b in fitted["fences"]:
        rows=g.get(b,[]);n=len(rows);r=sum(not x["accepted"] for x in rows)
        allowed=max(1,math.ceil(MAX_REJECT*n)) if n else 0
        passed=n>=(MIN_AUDIT if b in REQUIRED else 1) and r<=allowed
        if b in REQUIRED:required_ok=required_ok and passed
        details[b]=dict(cases=n,rejected=r,allowed_rejects=allowed,passed=passed);total+=n;reject+=r
    if total==0:raise ValueError("Empty real audit")
    rate=reject/total
    return dict(passed=bool(required_ok and rate<=MAX_REJECT),cases=total,rejected=reject,reject_rate=rate,
                max_overall_reject_rate=MAX_REJECT,min_required_band_cases=MIN_AUDIT,bands=details,
                scope="Independent real-audit false-reject gate only; not speech-quality/training approval.")
def screen_pseudo(fitted,pseudo):
    counts=defaultdict(int);rows=[]
    for r in pseudo:
        z=classify(r,fitted);counts[z["reason"]]+=1;rows.append(z)
    return dict(total=len(rows),accepted=sum(x["accepted"] for x in rows),rejected=sum(not x["accepted"] for x in rows),
                reasons=dict(counts),pseudo_used_for_fit=False,training_approved=False)
def selftest():
    cal=[]
    for name,p in (("40",20),("80",60)):
        for i in range(60):
            x=1.45+.006*(i%30)+(.08 if name=="80" else 0);cal.append(dict(phone_count=p,semantic_count=round(p*x)))
    f=fit(cal);assert set(f["fences"])=={"40","80"} and not f["pseudo_used_for_fit"]
    audit=[]
    for p in (20,60):
        for i in range(20):
            x=1.52+.004*(i%10)+(.08 if p==60 else 0);audit.append(dict(phone_count=p,semantic_count=round(p*x)))
    assert validate_real_audit(f,audit)["passed"]
    pseudo=[dict(phone_count=20,semantic_count=32),dict(phone_count=20,semantic_count=200),
            dict(phone_count=60,semantic_count=5),dict(phone_count=120,semantic_count=180)]
    z=screen_pseudo(f,pseudo);assert z["accepted"]==1 and z["reasons"]=={"within_real_fence":1,"above_real_fence":1,"below_real_fence":1,"unsupported_real_band":1}
    bad=list(audit)
    for i in range(4):bad[i]=dict(phone_count=20,semantic_count=300)
    assert not validate_real_audit(f,bad)["passed"]
    try:fit([r for r in cal if band(r["phone_count"])=="40"])
    except ValueError:pass
    else:raise AssertionError("Missing required band accepted")
    print("Real-only S1 token fence: fit isolation, support, audit and pseudo screening passed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");p.add_argument("--calibration",type=Path);p.add_argument("--audit",type=Path);p.add_argument("--pseudo",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    if a.selftest:selftest()
    else:
        if not all((a.calibration,a.audit,a.pseudo,a.output)):raise ValueError("Missing input/output")
        cal=json.loads(a.calibration.read_text());aud=json.loads(a.audit.read_text());pseudo=json.loads(a.pseudo.read_text())
        f=fit(cal);ra=validate_real_audit(f,aud)
        ps=screen_pseudo(f,pseudo) if ra["passed"] else dict(total=len(pseudo),accepted=0,rejected=len(pseudo),reasons={"real_audit_gate_failed":len(pseudo)},pseudo_used_for_fit=False,training_approved=False)
        out=dict(fence=f,real_audit=ra,pseudo=ps,training_approved=False,scope="Screening prerequisite only; waveform, ASR/SV/listening gates remain required.")
        a.output.write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps(out,indent=2,allow_nan=False))
