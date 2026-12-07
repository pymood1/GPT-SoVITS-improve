"""Prepare and recover the separately identified, data-free T4 operator probe."""
import hashlib, json, subprocess, sys
from pathlib import Path

from tools.s1_pilot_registry import MASK_OPERATOR, validate
from tools.s2mask_operator.build_operator_worker import build

INPUT_ROOT = Path(__file__).resolve().parent / 's2mask_operator'
# Prior native job does not expose an exact Torch CUDA package build.
EXPECTED_TORCH = None
MAX_BYTES = 262145   # worker's 262144-byte JSON bound plus terminal newline
FIELDS = {'profile', 'code_sha', 'status', 'training_performed',
          'run_kind', 'expected_torch', 'evidence'}

def checked_request(req):
    if req.get('profile') != MASK_OPERATOR or validate(req,req.get('code_sha')) != (False,False):
        raise ValueError('Not a compact-mask operator request')

def prepare(req):
    checked_request(req)
    return build(INPUT_ROOT,req['code_sha'],EXPECTED_TORCH)

def recover(path, req):
    checked_request(req)
    with path.open('rb') as f:
        data = f.read(MAX_BYTES + 1)
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError('Operator artifact is empty or over limit')
    r = json.loads(data)
    identity = {k:r.get(k) for k in ('profile','code_sha')} if isinstance(r,dict) else None
    if identity != {k:req[k] for k in ('profile','code_sha')} or set(r) != FIELDS:
        raise ValueError('Operator artifact identity mismatch')
    declared = 'matching_prior_build' if EXPECTED_TORCH is not None else 'exploratory_current_build'
    if (r['status'] != 'completed' or r['training_performed'] is not False
        or r['expected_torch'] != EXPECTED_TORCH or r['run_kind'] != declared
        or not isinstance(r['evidence'],dict)):
        raise ValueError('Unexpected operator envelope')
    observed = r['evidence'].get('torch')
    if not isinstance(observed,str):
        raise ValueError('Missing actual runtime build')
    gate = _host_gate(r["evidence"], EXPECTED_TORCH or observed)
    return {'sha256':hashlib.sha256(data).hexdigest(),'gate':gate}

def _host_gate(evidence, expected):
    from tools.s2mask_operator.build_operator_worker import FILES
    for name in ('operator_gate.py','verify_operator_artifact.py'):
        if hashlib.sha256((INPUT_ROOT/name).read_bytes()).hexdigest()!=FILES[name]:
            raise ValueError('Host verifier digest mismatch')
    invocation = (
        "import json, sys; "
        "sys.path.insert(0, sys.argv[1]); "
        "from verify_operator_artifact import validate; "
        "print(json.dumps(validate(json.load(sys.stdin),sys.argv[2]),allow_nan=False))"
    )
    proc = subprocess.run([sys.executable, '-I', '-B', '-c', invocation,
                           str(INPUT_ROOT), expected], input=json.dumps(evidence),
                          capture_output=True, text=True, timeout=15)
    if proc.returncode != 0:
        raise ValueError('Host rejected operator evidence')
    return json.loads(proc.stdout)
