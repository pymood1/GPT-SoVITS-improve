"""Build a no-upload, data-free standalone worker for the existing Kaggle route."""
import argparse, ast, hashlib, json, re
from pathlib import Path
from textwrap import dedent

FILES = {
 "operator_gate.py":"71f7134033d47b760540af417bbb74c4b6a551195caeee1487d6c86524de7370",
 "check_mask_cuda.py":"eb4a402a044ab4ff38ed95c3ad7788f5e34b564f0b5c1dec74258ce34c394a6a",
 "verify_operator_artifact.py":"59c9b393b569921e60890cf8db45f6ce559b1b9dafec8109914ed9d82fd58e1f",
}
TAIL = dedent(r'''
import csv, hashlib, json, os, re, subprocess, sys, tempfile
from pathlib import Path

def main():
    p=Path('/kaggle/working')
    if not p.is_dir():
        raise SystemExit('Expected a Kaggle worker filesystem')
    # CUDA is not imported in the launcher. Every child inherits one single GPU.
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid',
                                 '--format=csv,noheader'],text=True,timeout=15)
    accepted={'Tesla T4','NVIDIA T4','NVIDIA Tesla T4'}
    t4=sorted((gpu.strip(),name.strip()) for name,gpu in csv.reader(raw.splitlines())
              if name.strip() in accepted and re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',gpu.strip()))
    if not t4 or len({gpu for gpu,name in t4})!=len(t4):
        raise SystemExit('No unambiguous T4 allocation')
    env=dict(os.environ, CUDA_VISIBLE_DEVICES=t4[0][0], OMP_NUM_THREADS='2',
             MKL_NUM_THREADS='2', PYTHONUNBUFFERED='1')
    observed=subprocess.check_output([sys.executable,'-c','import torch;print(torch.__version__)'],
                                     text=True,env=env,timeout=45).strip()
    expected=REQUEST['expected_torch']
    if not re.fullmatch(r'[0-9][0-9A-Za-z_.+-]{2,60}',observed) or (expected is not None and expected!=observed):
        raise SystemExit('CUDA Torch build mismatch or invalid build identity')
    with tempfile.TemporaryDirectory(prefix='sdpa-operator-') as wd:
        folder=Path(wd)
        for name,(bits,digest) in PAYLOAD.items():
            if hashlib.sha256(bits).hexdigest()!=digest:
                raise SystemExit('Packed worker digest mismatch')
            (folder/name).write_bytes(bits)
        run=subprocess.run([sys.executable,str(folder/'check_mask_cuda.py'),'--expect-torch',observed],
                           capture_output=True,env=env,timeout=120)
        if not 0 < len(run.stdout) <= 262144:
            raise SystemExit('No bounded operator JSON; not a measured result')
        artifact=folder/'report.json'; artifact.write_bytes(run.stdout)
        validated=subprocess.run([sys.executable,str(folder/'verify_operator_artifact.py'),str(artifact),
                                  '--expect-torch',observed],capture_output=True,env=env,timeout=15)
        if validated.returncode!=0:
            raise SystemExit('Operator artifact failed independent validation')
        result=json.loads(artifact.read_bytes())
        gate=json.loads(validated.stdout)
        if run.returncode!=(1 if gate['decision']=='reject_parity' else 0):
            raise SystemExit('Exit code conflicts with verified gate')
        finished={'profile':REQUEST['profile'],'code_sha':REQUEST['code_sha'],'status':'completed',
                  'training_performed':False,'run_kind':('matching_prior_build' if expected else 'exploratory_current_build'),
                  'expected_torch':expected,'evidence':result}
        out=json.dumps(finished,sort_keys=True,allow_nan=False).encode()
        if len(out)>262144: raise SystemExit('Final result too large')
        with (p/'s1-next-result.json').open('xb') as f: f.write(out + b'\n')
        print('S2_MASK_OPERATOR_COMPLETE',gate['decision'],flush=True)
if __name__=='__main__':
    main()
''')
PROFILE='public-ko-stock-v5dev-sdpa-mask-operator'
def build(source,code_sha,expected_torch):
    if not re.fullmatch(r'[0-9a-f]{40}',code_sha):
        raise ValueError('Expected immutable research commit')
    if expected_torch is not None and not re.fullmatch(r'[0-9][0-9A-Za-z_.+-]{2,60}',expected_torch):
        raise ValueError('Expected exact torch build or explicit exploratory mode')
    payload={}
    for name,digest in FILES.items():
        bits=(source/name).read_bytes()
        if hashlib.sha256(bits).hexdigest()!=digest: raise ValueError('Module digest mismatch: '+name)
        ast.parse(bits)
        payload[name]=(bits,digest)
    s='REQUEST = '+repr(dict(profile=PROFILE,code_sha=code_sha,expected_torch=expected_torch))+'\nPAYLOAD = '+repr(payload)+'\n'+TAIL
    compile(s,'pilot.py','exec')
    return s
def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('source',type=Path);pa.add_argument('destination',type=Path)
    pa.add_argument('--code-sha',required=True)
    mx=pa.add_mutually_exclusive_group(required=True)
    mx.add_argument('--torch-build');mx.add_argument('--exploratory',action='store_true')
    a=pa.parse_args()
    with a.destination.open('x') as output:
        output.write(build(a.source,a.code_sha,a.torch_build))
if __name__=='__main__':
    main()
