"""Aligned, fixed-mask acoustic checks; not perceptual SNR or a denoiser."""
import json
import numpy as np
from scipy.signal import butter, sosfiltfilt

SR=48000
WINDOW=1440
HOP=720
TINY=1e-18


def frame_keep(mask, xs, n):
    k=np.r_[0,np.cumsum(mask,dtype=np.int64)]
    return (k[xs+n]-k[xs])==n


def measure(wave, active, quiet, *, sr=SR):
    x=np.asarray(wave,dtype=np.float64)
    a,q=np.asarray(active),np.asarray(quiet)
    if (sr!=SR or x.ndim!=1 or not SR<=len(x)<=30*SR
            or a.shape!=x.shape or q.shape!=x.shape or a.dtype!=bool or q.dtype!=bool
            or (a&q).any() or not np.isfinite(x).all() or np.mean(np.abs(x)>=.999)>.01):
        raise ValueError("Need similarly timed unclipped native 48 kHz audio and fixed disjoint masks")
    offsets=np.arange(0,len(x)-WINDOW+1,HOP)
    ma,mq=frame_keep(a,offsets,WINDOW),frame_keep(q,offsets,WINDOW)
    if ma.sum()<15 or mq.sum()<10:
        raise ValueError("Too little speech-active or quiet support to score")
    frames=np.lib.stride_tricks.sliding_window_view(x,WINDOW)[::HOP]
    power=np.mean(frames**2,axis=1)
    anchor=float(np.quantile(power[ma],.75))
    if anchor<1e-12:
        raise ValueError("No reliable active speech level")
    w=np.hanning(WINDOW)
    freqs=np.fft.rfftfreq(WINDOW,1/SR)
    spectral=(np.abs(np.fft.rfft(frames*w,axis=1))**2)*(2/(WINDOW*np.sum(w*w)))
    lo=spectral[:,(freqs>=80)&(freqs<16000)].sum(axis=1)
    hi=spectral[:,(freqs>=8000)&(freqs<16000)].sum(axis=1)
    def db(ratio):
        return float(10*np.log10(max(float(ratio),TINY)))
    return dict(active_frames=int(ma.sum()),quiet_frames=int(mq.sum()),
                floor_p90_drel=db(np.quantile(power[mq],.9)/anchor),
                floor_hf_p90_drel=db(np.quantile(hi[mq],.9)/anchor),
                speech_hf_db=db(float(hi[ma].sum())/max(float(lo[ma].sum()),TINY)),
                dropout_fraction=float(np.mean(power[ma] < .003*anchor)))


def fixture(seed=33):
    """Harmonic synthetic speech-like controls. No real speaker and no model."""
    rng=np.random.default_rng(seed)
    t=np.arange(3*SR)/SR
    active=((.35<=t)&(t<1.22))|((1.66<=t)&(t<2.58))
    quiet=(t<.27)|((1.32<=t)&(t<1.58))|(t>=2.69)
    slo=2*np.pi*(153+seed%45)*t+1.8*np.sin(2*np.pi*.7*t)
    x=((.075*np.sin(slo)+.035*np.sin(3*slo)+.014*np.sin(15*slo)
        +.008*np.sin(2*np.pi*10300*t))*(.72+.22*np.sin(2*np.pi*2.4*t)))*active
    # Base tiny fixed floor. Excluded transition gaps are not scored.
    x+=rng.normal(0,1.2e-6,t.shape)
    return x,active,quiet


def battery(x,active,quiet,*,seed=407,snr_db=36.):
    baseline=measure(x,active,quiet)
    noise=np.random.default_rng(seed).normal(size=x.size)
    noise=sosfiltfilt(butter(6,[2400,14000],btype="bandpass",fs=SR,output="sos"),noise)
    scale=(np.sqrt(np.mean(x[active]**2)/np.mean(noise[active]**2))*10**(-snr_db/20))
    low=sosfiltfilt(butter(10,6200,fs=SR,output="sos"),x)
    drop=x.copy()
    drop[int(.68*SR):int(.9*SR)]=0
    return dict(clean=baseline,attenuated=measure(.31*x,active,quiet),
                hiss_broadband=measure(x+scale*noise,active,quiet),
                bandwidth_cut=measure(low,active,quiet),
                short_dropout=measure(drop,active,quiet))


def sensitivity():
    ds=[]
    for k in range(11,23):
        x,a,q=fixture(k)
        v=battery(x,a,q,seed=k+100)
        base=v["clean"]
        def d(row,metric):
            return v[row][metric]-base[metric]
        ds.append(dict(
            hiss_floor_db=d("hiss_broadband","floor_p90_drel"),
            hiss_hf_db=d("hiss_broadband","floor_hf_p90_drel"),
            bandwidth_speech_hf_db=d("bandwidth_cut","speech_hf_db"),
            dropout_fraction=d("short_dropout","dropout_fraction"),
            dropout_false_noise_db=d("short_dropout","floor_p90_drel"),
            max_gain_only_delta=max(abs(d("attenuated",m)) for m in
               ("floor_p90_drel","floor_hf_p90_drel","speech_hf_db","dropout_fraction"))))
    return dict(fixtures=len(ds),sample_rate=SR,synthetic_controls_only=True,
                real_audio_checked=False,production_approved=False,
                perturbation_delta_range={k:[min(r[k] for r in ds),max(r[k] for r in ds)] for k in ds[0]})


if __name__=="__main__":
    print(json.dumps(sensitivity(),allow_nan=False,sort_keys=True))
