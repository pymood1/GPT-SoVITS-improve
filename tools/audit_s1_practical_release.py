"""Offline practical V1/V2 paired release evidence check. No audio transfer.
Input JSON contains hashes and numeric scores, not private audio/transcripts.
Never publishes or promotes a release; human listening is a separate gate.
"""
import argparse
import json
import math
import re
import statistics as st
from pathlib import Path

V1_RUNTIME="530c5feff4ac39c30b2da30bf7298f1e77b3060b"
HEX=re.compile(r"[0-9a-f]{64}")
SHA=re.compile(r"[0-9a-f]{40}")
MIN_REFS=3
MIN_TEXTS=5
MIN_SEEDS=2
# Proposed conservative screening margins; not a validated clinical/MOS threshold.
CER_MARGIN=.005
SV_MARGIN=.005

def valid_hash(v,regex=HEX):
    return isinstance(v,str) and regex.fullmatch(v) is not None

def number(v):
    return type(v) in (int,float) and math.isfinite(v)

def compare(report):
    if report.get("schema")!=1:raise ValueError("Unknown report schema")
    models=report["models"]
    if set(models)!={"v1","candidate"}:raise ValueError("Exactly V1 and candidate required")
    for m in models.values():
        if not valid_hash(m.get("runtime_sha"),SHA) or not valid_hash(m.get("bundle_sha256")):
            raise ValueError("Missing model provenance")
    if models["v1"]["runtime_sha"]!=V1_RUNTIME or models["v1"].get("release")!="stable-v1":
        raise ValueError("Not the pinned practical V1")
    if models["candidate"]==models["v1"]:raise ValueError("No candidate change")
    scoring=report["scoring"]
    if not valid_hash(scoring.get("fingerprint_sha256")):
        raise ValueError("Missing common scoring environment fingerprint")
    condition=report["conditions"]
    if condition.get("sample_rate")!=48000 or condition.get("language")!="ko" or condition.get("mean") is not False:
        raise ValueError("Expected Korean, 48 kHz, Mean OFF")
    if not valid_hash(condition.get("reference_set_sha256")) or not valid_hash(condition.get("text_set_sha256")):
        raise ValueError("Missing matched test set")
    by={}
    for row in report["rows"]:
        arm=row["model"]
        if arm not in models:raise ValueError("Unknown model")
        ref,text,seed=row["reference_id"],row["text_id"],row["seed"]
        if not valid_hash(ref) or not valid_hash(text) or type(seed) is not int:
            raise ValueError("Expected opaque case hashes and integer seed")
        pair=by.setdefault((ref,text,seed),{})
        if arm in pair:raise ValueError("Duplicate case")
        if row.get("scoring_sha256")!=scoring["fingerprint_sha256"]:
            raise ValueError("Scoring environment mismatch")
        if row.get("status") not in ("ok","failed"):raise ValueError("Unknown synthesis status")
        n=row.get("char_count")
        if type(n) is not int or n<=0:raise ValueError("Invalid target length")
        if row["status"]=="ok":
            err=row.get("char_errors")
            if type(err) is not int or err<0:raise ValueError("Invalid character errors")
            for key in ("speaker_cosine","seconds","rtf"):
                if not number(row.get(key)):raise ValueError("Missing or nonfinite score")
            if not -1<=row["speaker_cosine"]<=1 or min(row["seconds"],row["rtf"])<=0:
                raise ValueError("Out-of-range score")
            if row.get("sample_rate")!=48000 or type(row.get("severe_artifact")) is not bool:
                raise ValueError("Missing audio contract")
        pair[arm]=row
    refs={k[0] for k in by};texts={k[1] for k in by};seeds={k[2] for k in by}
    if min(len(refs),len(texts),len(seeds))<1 or len(refs)<MIN_REFS or len(texts)<MIN_TEXTS or len(seeds)<MIN_SEEDS:
        raise ValueError("Insufficient matched reference/text/seed grid")
    if len(by)!=len(refs)*len(texts)*len(seeds):raise ValueError("Incomplete case grid")
    for pair in by.values():
        if set(pair)!=set(models) or pair["v1"]["char_count"]!=pair["candidate"]["char_count"]:
            raise ValueError("Unmatched case or denominator")
    total=sum(p["v1"]["char_count"] for p in by.values())
    def summarize(arm):
        rows=[p[arm] for p in by.values()]
        ok=[r for r in rows if r["status"]=="ok"]
        # Failed synthesis counts as a full omission; retain denominator.
        errors=sum(r["char_errors"] if r["status"]=="ok" else r["char_count"] for r in rows)
        return dict(cases=len(rows),failed=len(rows)-len(ok),cer=errors/total,
                    severe=sum(r["severe_artifact"] for r in ok),
                    sv=st.mean(r["speaker_cosine"] for r in ok) if ok else None,
                    median_rtf=st.median(r["rtf"] for r in ok) if ok else None)
    v1,cand=summarize("v1"),summarize("candidate")
    paired=[p for p in by.values() if all(r["status"]=="ok" for r in p.values())]
    sv_delta=st.mean(p["candidate"]["speaker_cosine"]-p["v1"]["speaker_cosine"] for p in paired) if paired else None
    cer_delta=cand["cer"]-v1["cer"]
    regressions=[]
    if cand["failed"]>v1["failed"]:regressions.append("more_synthesis_failures")
    if cand["severe"]>v1["severe"]:regressions.append("more_severe_artifacts")
    if cer_delta>CER_MARGIN+1e-12:regressions.append("cer_regression")
    if sv_delta is None or sv_delta < -SV_MARGIN-1e-12:regressions.append("sv_regression_or_missing")
    # Explicitly identify newly failed cases even if aggregate failure count is unchanged.
    new_failures=sum(p["v1"]["status"]=="ok" and p["candidate"]["status"]=="failed" for p in by.values())
    if new_failures:regressions.append("new_case_failure")
    # References from one voice are not independent speakers.
    return dict(cases=len(by),references=len(refs),texts=len(texts),seeds=len(seeds),
        baseline=v1,candidate=cand,cer_delta=cer_delta,paired_sv_delta=sv_delta,
        paired_successes=len(paired),new_failures=new_failures,regressions=regressions,
        objective_screen="reject" if regressions else "eligible_for_blind_listening",
        release_decision="human_review_required",
        caveat="Proposed screening margins, not statistical equivalence. No automatic promotion; inspect blind paired audio, identity, artifacts, naturalness, latency, and private bundle integrity.")

def selftest():
    refs=[f"{i:064x}" for i in range(1,4)]
    texts=[f"{i:064x}" for i in range(11,16)]
    score="a"*64
    r=dict(schema=1,models={"v1":{"runtime_sha":V1_RUNTIME,"bundle_sha256":"b"*64,"release":"stable-v1"},
        "candidate":{"runtime_sha":"c"*40,"bundle_sha256":"d"*64}},
        scoring={"fingerprint_sha256":score},conditions={"sample_rate":48000,"language":"ko","mean":False,
        "reference_set_sha256":"e"*64,"text_set_sha256":"f"*64},rows=[])
    for ref in refs:
        for text in texts:
            for seed in (1,2):
                for arm in ("v1","candidate"):
                    r["rows"].append(dict(model=arm,reference_id=ref,text_id=text,seed=seed,status="ok",
                        char_count=20,char_errors=2 if arm=="v1" else 1,speaker_cosine=.8,seconds=3.,rtf=.5,
                        sample_rate=48000,severe_artifact=False,scoring_sha256=score))
    result=compare(r)
    assert result["cases"]==30 and result["objective_screen"]=="eligible_for_blind_listening"
    assert result["release_decision"]=="human_review_required"
    r["rows"][1]["status"]="failed"
    result=compare(r)
    assert result["new_failures"]==1 and result["objective_screen"]=="reject"
    r["rows"].pop()
    try:compare(r)
    except ValueError:pass
    else:raise AssertionError("Missing case accepted")
    print("Practical V1 paired release screening selftests passed")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");p.add_argument("--source",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    if a.selftest:selftest()
    else:
        result=json.dumps(compare(json.loads(a.source.read_text())),indent=2,allow_nan=False)
        if a.output:a.output.write_text(result+"\n")
        else:print(result)
