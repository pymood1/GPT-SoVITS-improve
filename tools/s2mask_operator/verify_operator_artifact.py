"""Host-side recheck of the minimal synthetic GPU output before follow-up."""
import argparse, json, math, re
from pathlib import Path
from operator_gate import decide
ALLOWED_T4 = {'Tesla T4','NVIDIA Tesla T4','NVIDIA T4'}
FIELDS = {"device","torch","cuda","tf32","cudnn_tf32","sdpa_policy","isolated_operator_only","rows","gate"}
ROW_FIELDS = {"frames","padding","seed","exact","repeat_exact","rng_unchanged","finite","max_abs",
              "incremental_peak_bytes","paired_ms","dispatch"}
POLICIES={"flash","mem_efficient","math","cudnn"}

def validate(result, expected_torch):
    if not re.fullmatch(r'[0-9][0-9A-Za-z_.+-]{2,60}',expected_torch):
        raise ValueError('Bad expected build identity')
    if (not isinstance(result,dict) or set(result)!=FIELDS or result["device"] not in ALLOWED_T4
        or result["torch"]!=expected_torch or result["tf32"] is not False or result["cudnn_tf32"] is not False
        or result["isolated_operator_only"] is not True
        or not isinstance(result["cuda"],str) or not re.fullmatch(r'\d+\.\d+',result["cuda"])):
        raise ValueError('Incorrect hardware/runtime envelope')
    policies=result["sdpa_policy"]; rows=result["rows"]
    if (not isinstance(policies,dict) or set(policies)!=POLICIES or any(type(v) is not bool for v in policies.values())
        or not isinstance(rows,list) or len(rows)!=3):
        raise ValueError('Unexpected policy or row count')
    for r in rows:
        if not isinstance(r,dict) or set(r)!=ROW_FIELDS:
            raise ValueError('Unexpected row members')
        if any(type(r[k]) is not int for k in ("frames","padding","seed")):
            raise ValueError('Non-integer fixture identity')
        if any(type(r[k]) is not bool for k in ("exact","repeat_exact","rng_unchanged","finite")):
            raise ValueError('Unverified parity flag')
        d=r["max_abs"]
        if (r["finite"] and (type(d) not in (int,float) or not math.isfinite(d) or d<0 or (r["exact"] and d!=0))) or (not r["finite"] and d is not None):
            raise ValueError('Inconsistent numeric parity')
        for traces in r["dispatch"].values():
            if set(traces)!={"sdpa_backend","cuda_kernels"} or any(
              not isinstance(t,list) or len(t)>128 or any(type(v) is not str or len(v)>2048 for v in t) for t in traces.values()):
                raise ValueError('Invalid trace payload')
    rebuilt=decide(rows)
    claimed=result["gate"]
    # Gate floats are serialized by the same primitives; JSON round trips are exact.
    if json.dumps(rebuilt,sort_keys=True,allow_nan=False)!=json.dumps(claimed,sort_keys=True,allow_nan=False):
        raise ValueError('Artifact-gate mismatch')
    return rebuilt

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifact',type=Path); parser.add_argument('--expect-torch',required=True)
    a=parser.parse_args()
    if a.artifact.stat().st_size>262144: raise SystemExit('Artifact size limit')
    print(json.dumps(validate(json.loads(a.artifact.read_bytes()),a.expect_torch),indent=2,allow_nan=False))
if __name__=='__main__':
    main()
