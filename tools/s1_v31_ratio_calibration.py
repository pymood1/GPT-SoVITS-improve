"""CPU-only retention screen. Calibration from real labels; never approves training."""
import argparse,json,math,statistics
from collections import Counter,defaultdict
from pathlib import Path

STOCK='87133414860ea14ff6620c483a3db5ed07b44be42e2c3fcdad65523a729a745a'
BINS=(20,40,80,160,10**9)
MIN_SUPPORT=50

def band(n):
    if n<1:raise ValueError('Empty phone sequence')
    return next(str(b) for b in BINS if n<=b)

def quantile(xs,p):
    if not xs:raise ValueError('Empty calibration')
    xs=sorted(xs);return xs[math.ceil(p*len(xs))-1]

def measure(row,key):
    if row['assets']['teacher']!=STOCK:raise ValueError('Wrong teacher')
    n=len(row['target_phones']);v=row[key]
    if n<1 or not isinstance(v,list) or not v or any(type(i)!=int or not 0<=i<1024 for i in v):raise ValueError('Invalid tokens')
    return band(n),len(v)/n

def calibrate(old,new):
    if len(old)!=1000 or len(new)!=2000:raise ValueError('Unexpected archive counts')
    if len({r['target_text_sha256'] for r in old+new})!=3000:raise ValueError('Duplicate text identity')
    if sum(r['status']=='structurally_valid' for r in new)!=1981:raise ValueError('Unexpected archive status')
    real=defaultdict(list);stock=defaultdict(list)
    for r in old:
        b,x=measure(r,'real_target');real[b].append(x)
        _,x=measure(r,'target');stock[b].append(x)
    bounds={b:dict(real_count=len(v),real_p01=quantile(v,.01),real_p50=statistics.median(v),real_p95=quantile(v,.95),real_p99=quantile(v,.99),stock_p99=quantile(stock[b],.99)) for b,v in real.items()}
    summary=defaultdict(Counter);ratios=defaultdict(list)
    for r in new:
        b,x=measure(r,'target');c=summary[b];c['total']+=1;ratios[b].append(x)
        if r['status']!='structurally_valid':c['structural_reject']+=1;continue
        c['structural_valid']+=1
        if x>2.5:c['fixed_upper_2_5_reject']+=1
        if b not in bounds or bounds[b]['real_count']<MIN_SUPPORT:c['unsupported_real_band']+=1;continue
        if x>bounds[b]['real_p99']:c['above_real_p99']+=1
        elif x<bounds[b]['real_p01']:c['below_real_p01']+=1
        else:c['within_real_band']+=1
    for b,c in summary.items():
        assert c['total']==c['structural_reject']+c['structural_valid']
        assert c['structural_valid']==sum(c[k] for k in ('unsupported_real_band','above_real_p99','below_real_p01','within_real_band'))
    totals=Counter()
    for c in summary.values():totals.update(c)
    return dict(calibration=bounds,by_phone_band={b:dict(c,ratio_p50=statistics.median(ratios[b]),ratio_p99=quantile(ratios[b],.99)) for b,c in summary.items()},totals=dict(totals),min_real_support=MIN_SUPPORT,scope='Exploratory screen; same V31 data, no independent waveform validation. No training approval or causal claim.',training_approved=False)

def selftest():
    def row(i,n,k,real=None,status='structurally_valid'):
        r=dict(target_text_sha256=str(i),target_phones=[1]*n,target=[1]*k,assets={'teacher':STOCK},status=status)
        if real is not None:r['real_target']=[1]*real
        return r
    old=[row(i,40,64,60+i%20) for i in range(1000)]
    new=[row(1000+i,40 if i<1500 else 10,200 if i<100 else 65,status='quarantined' if i<19 else 'structurally_valid') for i in range(2000)]
    r=calibrate(old,new);t=r['totals'];assert t['total']==2000 and t['structural_valid']==1981 and t['fixed_upper_2_5_reject']==581 and t['unsupported_real_band']==500 and t['above_real_p99']==81 and t['within_real_band']==1400 and not r['training_approved']
    for bad in (new[:-1],new[:-1]+[new[0]]):
        try:calibrate(old,bad)
        except ValueError:pass
        else:raise AssertionError('Bad archive accepted')
    print('V31 ratio calibration: 1000 real / 2000 pseudo, sparse bands, rejection accounting and fail-closed fixtures passed')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--selftest',action='store_true');p.add_argument('--root',type=Path);a=p.parse_args()
    if a.selftest:selftest()
    else:
        def read(prefix):return [json.loads(l) for i in range(2) for l in (a.root/f'{prefix}{i}.jsonl').read_text().splitlines()]
        out=calibrate(read('old-gpu'),read('gpu'));s=json.dumps(out,indent=2,allow_nan=False);(a.root/'v31-ratio.json').write_text(s);print('V31_RATIO_BEGIN');print(s);print('V31_RATIO_END')
