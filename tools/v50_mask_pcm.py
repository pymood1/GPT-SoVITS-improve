"""Research-only native FP32 compact-mask comparison.

Confine the exact source change to the candidate arm in an isolated serial worker.
Returned report contains only numeric aggregate measurements and parity counts.
"""
import ast
from contextlib import ExitStack
from dataclasses import dataclass
from importlib import import_module
import math
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch
from build_compact_mask_candidate import candidate_from

LABELS=('short','medium')
SEEDS=(2027,5003,8699)
AUDIT=1889
TORCH='2.11.0+cu130'
MIN_MIB=4*1024**2
DT=32
LAYERS=22

@dataclass(frozen=True)
class Sample:
    pcm: bytes
    rng: tuple
    elapsed: float
    incremental: int
    peak_total: int
    calls: int=0
    chunks: int=0
    diffusion_ms: float=0.

def attn_callable(raw,module,filename):
    def method(data):
        syntax=ast.parse(data)
        klass,=[x for x in syntax.body if isinstance(x,ast.ClassDef) and x.name=='AttnProcessor']
        fn,=[x for x in klass.body if isinstance(x,ast.FunctionDef) and x.name=='__call__']
        future=[x for x in syntax.body if isinstance(x,ast.ImportFrom) and x.module=='__future__']
        out={}
        exec(compile(ast.Module(body=[*future,fn],type_ignores=[]),filename,'exec',
                     dont_inherit=True),module.__dict__,out)
        return out['__call__']
    new=method(candidate_from(raw))
    stock=method(raw)
    deployed=module.AttnProcessor.__call__
    keys=('co_code','co_consts','co_names','co_varnames','co_freevars','co_flags')
    if any(getattr(deployed.__code__,k)!=getattr(stock.__code__,k) for k in keys):
        raise ValueError('Loaded processor differs from pinned source')
    return new

def sample_check(s,audit):
    if (type(s) is not Sample or type(s.pcm) is not bytes or not s.pcm or len(s.pcm)%2
        or not any(s.pcm) or len(s.pcm)>48_000*2*90
        or type(s.rng) is not tuple or len(s.rng)!=2
        or any(type(x) is not bytes or not 0<len(x)<=131072 for x in s.rng)
        or not math.isfinite(s.elapsed) or not 0<s.elapsed<=180
        or any(type(x) is not int or not 0<=x<16*1024**3 for x in (s.incremental,s.peak_total))
        or s.incremental>s.peak_total):
        raise ValueError('Invalid native compact-mask sample')
    if audit:
        if (not 1<=s.chunks<=8 or s.calls!=s.chunks*DT*LAYERS*2
            or not math.isfinite(s.diffusion_ms) or not 0<s.diffusion_ms<=180_000):
            raise ValueError('Compact mask audit did not cover every diffusion call')
    elif (s.calls,s.chunks,s.diffusion_ms)!=(0,0,0.):
        raise ValueError('Instrumented sample supplied for timing')
    return s

def equal(a,b):
    if a.pcm!=b.pcm: raise ValueError('Candidate or replay changed native PCM')
    if a.rng!=b.rng: raise ValueError('Candidate or replay changed CPU or CUDA RNG')

def assess(rows):
    if (type(rows) is not list or len(rows)!=3
        or any(type(p) is not list or len(p)!=6 for p in rows)):
        raise ValueError('Invalid matched measurement rows')
    for a,b,ap,bp,at,bt in rows:
        if (any(type(x) not in (int,float) or not math.isfinite(x) or not 0<x<=180 for x in (a,b))
            or any(type(x) is not int or not 0<=x<16*1024**3 for x in (ap,bp,at,bt)) or ap>at or bp>bt):
            raise ValueError('Invalid matched measurement values')
    stock=median([r[0] for r in rows])
    dt=[1000*(r[0]-r[1]) for r in rows]
    dm=[r[2]-r[3] for r in rows]
    mem=median(dm)
    faster=sum(x>0 for x in dt)
    return dict(stock_median_seconds=stock,compact_median_seconds=median([r[1] for r in rows]),
                paired_gain_ms=median(dt),worst_ms=min(dt),faster_pairs=faster,
                median_incremental_peak_drop_bytes=mem,stock_median_incremental_peak_bytes=median([r[2] for r in rows]),
                compact_median_incremental_peak_bytes=median([r[3] for r in rows]),
                median_absolute_peak_drop_bytes=median([r[4]-r[5] for r in rows]),
                speed_gate=faster==3 and median(dt)>=max(200.,stock*50.),
                memory_gate=all(x>0 for x in dm) and mem>=max(MIN_MIB,.10*median([r[2] for r in rows])))

def compare(render):
    out={}
    for ix,label in enumerate(LABELS):
        def one(seed,arm,audit=False):
            return sample_check(render(label,seed,arm,audit),audit)
        stock=one(AUDIT,'stock'); compact=one(AUDIT,'compact')
        equal(stock,compact)
        atr,act=one(AUDIT,'stock',True),one(AUDIT,'compact',True)
        equal(stock,atr);equal(stock,act)
        if (atr.calls,atr.chunks)!=(act.calls,act.chunks):
            raise ValueError('Stock and candidate followed different native branches')
        measurements=[]
        for j,seed in enumerate(SEEDS):
            order=('stock','compact') if (j+ix)%2==0 else ('compact','stock')
            results={name:one(seed,name) for name in order}
            a,b=results['stock'],results['compact']
            equal(a,b)
            if j==0: replay=a
            measurements.append([a.elapsed,b.elapsed,a.incremental,b.incremental,a.peak_total,b.peak_total])
        equal(replay,one(SEEDS[0],'stock'))
        out[label]=dict(identical_pcm_pairs=3,identical_rng_pairs=3,
                        exact_replay=True,audit_exact=True,audit_chunks=atr.chunks,
                        audit_calls=atr.calls,stock_audit_diffusion_ms=atr.diffusion_ms,
                        compact_audit_diffusion_ms=act.diffusion_ms,measured=measurements,
                        gate=assess(measurements))
    return out

def native(probe,engine,torch,np,render,native_render,root,text,medium):
    if str(torch.__version__)!=TORCH or torch.version.cuda!='13.0':
        raise ValueError('Expected same build as T4 mask operator')
    device=torch.device(engine.configs.device)
    cfm=engine.vits_model.cfm
    processors=[m.processor for m in cfm.estimator.modules() if hasattr(m,'processor')
                and type(m.processor).__name__=='AttnProcessor']
    if len(processors)!=LAYERS or len(set(type(p) for p in processors))!=1:
        raise ValueError('Unexpected native diffusion attention inventory')
    cls=type(processors[0]); module=import_module(cls.__module__)
    path=Path(module.__file__).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Attention resolved outside pinned checkout')
    updated=attn_callable(path.read_bytes(),module,str(path))
    cases=dict(short=text,medium=medium)
    base_attention=module.F.scaled_dot_product_attention
    base_cfm=cfm.inference
    def invoke(label,seed,arm,audit):
        calls=0; cfm_count=0; active=False; events=[]
        stream=torch.cuda.current_stream(device)
        def counted(*a,**kw):
            nonlocal cfm_count,active
            if active or len(a)!=4 or a[3]!=DT or kw.get('inference_cfg_rate')!=1.30:
                raise ValueError('Unexpected native CFM settings')
            if torch.cuda.current_stream(device)!=stream:
                raise ValueError('Unexpected CFM stream')
            cfm_count+=1;active=True
            x,y=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            x.record(stream)
            try: return base_cfm(*a,**kw)
            finally:
                y.record(stream);events.append((x,y));active=False
        def observed(q,k,v,*a,**kw):
            nonlocal calls
            if active:
                m=kw.get('attn_mask')
                b,h,t,_=q.shape
                expected=(b,1,1,k.shape[-2]) if arm=='compact' else (b,h,t,k.shape[-2])
                if m is None or m.dtype!=torch.bool or tuple(m.shape)!=expected:
                    raise ValueError('Expected native bool mask form was not exercised')
                calls+=1
            return base_attention(q,k,v,*a,**kw)
        torch.cuda.synchronize(device)
        base=torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        with ExitStack() as scope:
            if arm=='compact':scope.enter_context(patch.object(cls,'__call__',updated))
            if audit:
                scope.enter_context(patch.object(cfm,'inference',counted))
                scope.enter_context(patch.object(module.F,'scaled_dot_product_attention',observed))
            start=perf_counter()
            audio=native_render(lambda:render(seed,cases[label]),probe)
            torch.cuda.synchronize(device)
            elapsed=perf_counter()-start
        peak=torch.cuda.max_memory_allocated(device)
        if (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
             or torch.get_float32_matmul_precision()!='highest'):
            raise ValueError('Expected native seed path to retain FP32 non-TF32')
        if 'failure_kind' in probe.report:
            raise RuntimeError('Native render failed before recovery')
        if (len(audio)!=1 or audio[0][0]!=48_000
                or np.asarray(audio[0][1]).dtype!=np.int16 or np.asarray(audio[0][1]).ndim!=1):
            raise ValueError('Expected one 48 kHz mono native render')
        return Sample(np.asarray(audio[0][1]).tobytes(),(torch.random.get_rng_state().numpy().tobytes(),
                       torch.cuda.get_rng_state(device).numpy().tobytes()),elapsed,peak-base,peak,calls,cfm_count,
                      sum(a.elapsed_time(b) for a,b in events))
    return compare(invoke)

def verify_native_results(results):
    if type(results) is not dict or set(results)!=set(LABELS):
        raise ValueError('Invalid native case labels')
    for case in results.values():
        fields={'identical_pcm_pairs','identical_rng_pairs','exact_replay','audit_exact',
                'audit_chunks','audit_calls','stock_audit_diffusion_ms','compact_audit_diffusion_ms','measured','gate'}
        if type(case) is not dict or set(case)!=fields or any(type(case[k]) is not int or case[k]!=3
              for k in ('identical_pcm_pairs','identical_rng_pairs')) or any(case[k] is not True for k in ('exact_replay','audit_exact')):
            raise ValueError('Invalid native parity evidence')
        c,n=case['audit_chunks'],case['audit_calls']
        if type(c) is not int or type(n) is not int or not 1<=c<=8 or n!=c*DT*LAYERS*2:
            raise ValueError('Incomplete native mask coverage')
        if any(type(case[k]) not in (int,float) or not math.isfinite(case[k]) or not 0<case[k]<=180_000
               for k in ('stock_audit_diffusion_ms','compact_audit_diffusion_ms')):
            raise ValueError('Invalid audited CFM timing')
        if assess(case['measured'])!=case['gate']:
            raise ValueError('Native metric gate disagrees with data')
    return results
