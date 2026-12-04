"""Same-seed isolated v5dev reference probe with opposite-polarity arms."""
import numpy as np
from tools.s1_v38_boundary import TorchOps, _observe
from tools.s1_v43_native_tag import _swap_raw, _without_padding
from tools.s1_v43_reference_tag import TAGS
from tools.s1_v45_polarity_preflight import contrast, evaluate_case, polarity_pair, powers
from tools.s1_v45_seoul_cpu import MEL_BINS

DOSE_DB = -18.
OUTPUT_MIN_DB = 3.
MODES = tuple((t,s) for t in TAGS for s in (0,1))


def aggregate_arms(waves,sr):
    if set(waves)!={"clean",*MODES} or len({len(y) for y in waves.values()})!=1:
        raise ValueError("Incompatible generated arms")
    base=powers(waves["clean"],sr)
    arm={m:powers(waves[m],sr) for m in MODES}
    pooled={t:{k:(arm[t,0][k]+arm[t,1][k])*.5 for k in TAGS} for t in TAGS}
    return {t:dict(own_vs_clean=contrast(pooled[t][t],base[t]),
                   own_vs_wrong=contrast(pooled[t][t],pooled[u][t]),
                   wrong_vs_clean=contrast(pooled[u][t],base[t]))
            for t,u in (TAGS,TAGS[::-1])}


def probe(engine,render,*,render_seed,frontend,ops=None):
    if type(render_seed) is not int or not 0<=render_seed<2**32:
        raise ValueError("Unpinned seed")
    ops=TorchOps() if ops is None else ops
    rng=(0x291938+render_seed)%2**32
    cap,clean=_observe(engine,render,"base",ops,noise_seed=rng)
    y={"clean":_without_padding(clean)}
    refs={}
    def tag(raw,sr,mode):
        freq,pol=mode
        pair=polarity_pair(raw,sr,freq,DOSE_DB)
        if pair is None:
            raise ValueError("Locked input no longer has headroom")
        return pair[pol]
    with _swap_raw(engine,"clone",refs):
        _,sham=_observe(engine,render,"base",ops,expected=cap,noise_seed=rng)
    if sham[1]!=clean[1] or not np.array_equal(sham[0],clean[0]):
        raise ValueError("Non-identical no-op")
    sr,x=refs["clean"]
    if not evaluate_case(x,sr,DOSE_DB,frontend,MEL_BINS)["pass"]:
        raise ValueError("Locked native cache failed V45 positive control")
    for mode in MODES:
        with _swap_raw(engine,mode,refs,apply_tag=tag):
            _,out=_observe(engine,render,"base",ops,expected=cap,noise_seed=rng)
        y[mode]=_without_padding(out)
    return aggregate_arms(y,clean[1])


def panel_summary(rows):
    if len(rows)!=4:
        raise ValueError("Incomplete frozen panel")
    cols=("own_vs_clean","own_vs_wrong","wrong_vs_clean")
    result={t:{k:[min(r[t][k] for r in rows),max(r[t][k] for r in rows)]
               for k in cols} for t in TAGS}
    if not all(np.isfinite(v) for t in result.values() for k in t.values() for v in k):
        raise ValueError("Non-finite diagnostic")
    n=sum(all(r[t][k]>=OUTPUT_MIN_DB for t in TAGS for k in cols[:2]) for r in rows)
    return dict(actual_cases=4,total_native_renders=24,exact_sham_cases=4,
                input_control_passed=4,selected_db=DOSE_DB,output_joint_positive_cases=n,
                supports_specific_path_transfer=n>=3,contrast_ranges_db=result,
                production_approved=False)
