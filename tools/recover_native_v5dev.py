"""Validate exact native pilot evidence offline without submitting another run."""
import argparse,json,math,re
from pathlib import Path
from v50_mask_pcm import assess,verify_native_results
CODE='63edebb263ea8efdb7acba0516807520b32ef10d'
ENGINE='7074c439a2964c01abe8605eff19d818238015ad'
PROFILE='public-ko-stock-v5dev-sdpa-mask-native'
KERNEL='pymood1/gpt-sovits-s1-next-47746448737/versions/1'
FAIL_STAGES={'request','scratch','source','checkout','hardware','setup','hardware_runtime','frontend','stock_probe_fetch','mask_compare'}
STAMP=re.compile(r'^\d{4}-\d\d-\d\dT\S+Z ')
BOUND=2_000_000

def unique_json(pairs):
    r={}
    for k,v in pairs:
        if k in r:raise ValueError('duplicate JSON key')
        r[k]=v
    return r

def parse(blob, mode):
    if len(blob)>BOUND:raise ValueError('input evidence exceeds bounded size')
    if mode=='actions-log':
        markers=('S1_NEXT_RESULT_BEGIN','S1_NEXT_RESULT_END')
        rows=[STAMP.sub('',l) for l in blob.splitlines()]
        b=[i for i,l in enumerate(rows) if l==markers[0]]
        e=[i for i,l in enumerate(rows) if l==markers[1]]
        if len(b)!=1 or len(e)!=1 or b[0]>=e[0]:raise ValueError('missing or nonunique result block')
        blob='\n'.join(rows[b[0]+1:e[0]])
    def invalid(x):raise ValueError('nonfinite in report')
    r=json.loads(blob,object_pairs_hook=unique_json,parse_constant=invalid)
    if type(r) is not dict:raise ValueError('envelope must be object')
    return r

def validate(r,kernel):
    if kernel!=KERNEL or (r.get('code_sha'),r.get('speed_code_sha'),r.get('profile'))!=(CODE,ENGINE,PROFILE):
        raise ValueError('wrong source pin, engine pin or profile')
    dur=r.get('seconds')
    if r.get('training_performed') is not False or type(dur) not in (int,float) or not math.isfinite(dur) or not 0<=dur<=14400:
        raise ValueError('invalid launcher evidence')
    inner=r.get('mask_comparison')
    if r.get('status')=='failed':
        if r.get('stage') not in FAIL_STAGES or (inner is not None and (
           type(inner) is not dict or inner.get('status')!='failed' or inner.get('mask_only') is not True
           or 'results' in inner)):
            raise ValueError('inconsistent failure report')
        # Do not carry across raw exceptions or anything resembling data.
        return {'verdict':'runtime_failure','launcher_stage':r['stage'],'performance_evidence':False}
    if r.get('status')!='completed' or r.get('stage')!='finished' or type(r.get('logical_gpu_count')) is not int or r['logical_gpu_count']!=1 or type(r.get('probe_exit_code')) is not int or r['probe_exit_code']!=0:
        raise ValueError('invalid native completed envelope')
    host=r.get('host_gpu_count'); t4=r.get('host_t4_count')
    if (type(host) is not int or host not in (1,2) or type(t4) is not int or t4!=host
        or r.get('source_dataset')!='kresnik/zeroth_korean' or r.get('license')!='CC-BY-4.0'
        or not isinstance(r.get('source_revision'),str) or not re.fullmatch('[0-9a-f]{40}',r['source_revision'])):
        raise ValueError('invalid T4 inventory or licensed source')
    fields={'status','stage','mask_only','last_passed_stage','results','torch_build','cuda'}
    if (type(inner) is not dict or set(inner)!=fields or inner['status']!='completed' or inner['stage']!='finished'
        or inner['mask_only'] is not True or inner['last_passed_stage']!='mask_compare'
        or inner['torch_build']!='2.11.0+cu130' or inner['cuda']!='13.0'):
        raise ValueError('invalid native comparison provenance')
    cases=verify_native_results(inner['results'])
    checked={label:assess(case['measured']) for label,case in cases.items()}
    for label,metrics in checked.items():
        actual=cases[label]['gate']
        if any(type(actual[k]) is not type(v) for k,v in metrics.items()):
            raise ValueError('metric gate type mismatch')
    speed=all(g['speed_gate'] for g in checked.values())
    memory=all(g['memory_gate'] for g in checked.values())
    return {'verdict':'verified_completed','performance_evidence':True,'speed_gate_both':speed,
            'memory_gate_both':memory,'gate_by_case':checked}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('--source-version',required=True)
    p.add_argument('--mode',choices=('json','actions-log'),required=True)
    args=p.parse_args()
    with args.path.open('rb') as f:blob=f.read(BOUND+1)
    result=validate(parse(blob.decode('utf-8'),args.mode),args.source_version)
    print(json.dumps(result,indent=2,allow_nan=False))
