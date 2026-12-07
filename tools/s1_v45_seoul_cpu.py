"""Measure the frozen V45 input control on CPU; do not synthesize or export clips."""
import argparse
import ast
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha1
import io
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1] / "GPT_SoVITS"
PINS = {"TTS_infer_pack/TTS.py":"585b5661acb525dbc2316f37cf5b5095d2ae13d0",
        "module/mel_processing.py":"62c7b40e1348316f06c323ef03c8781f4cd2645d"}
SYMBOLS = {"resample_transform_dict","resample","spec_min","spec_max","norm_spec","mel_fn_v4"}
MEL_BINS = {504:(12,13),616:(16,17)}


def pinned(path):
    data = (ROOT/path).read_bytes()
    if sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()!=PINS[path]:
        raise ValueError("Native implementation pin changed")
    return data


def native_callback():
    import torch
    import torchaudio
    from librosa.filters import mel
    melns={}
    exec(compile(pinned("module/mel_processing.py"),"<native_mel>","exec"),melns)
    def symbol(node):
        if isinstance(node,ast.FunctionDef):
            return node.name
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            return node.targets[0].id
    keep=[node for node in ast.parse(pinned("TTS_infer_pack/TTS.py")).body if symbol(node) in SYMBOLS]
    if len(keep)!=len(SYMBOLS) or {symbol(n) for n in keep}!=SYMBOLS:
        raise ValueError("Native front-end symbols changed")
    ctx=dict(torch=torch,torchaudio=torchaudio,mel_spectrogram_torch=melns["mel_spectrogram_torch"])
    exec(compile(ast.Module(body=keep,type_ignores=[]),"<native_reference>","exec"),ctx)
    basis=mel(sr=32000,n_fft=1280,n_mels=100,fmin=0,fmax=None)
    for f,bins in MEL_BINS.items():
        if tuple(sorted(basis[:,round(f/25)].argsort()[-2:]))!=bins:
            raise ValueError("Native mel tag support changed")
    @torch.inference_mode()
    def apply(signal,sr):
        x=torch.tensor(signal,dtype=torch.float32,device="cpu").unsqueeze(0)
        if sr!=32000:
            x=ctx["resample"](x,sr,32000,"cpu")
        return ctx["norm_spec"](ctx["mel_fn_v4"](x)).squeeze(0).numpy()
    return apply


def run(meta,labels,sound,expected,stage):
    import numpy as np
    from scipy.io import wavfile
    from tools.s1_v39_panel import LABEL_SHA, LOCK_SHA, SOUND_SHA, materialize_panel
    from tools.s1_v39_seoul_feasibility import prepare
    from tools.s1_v39_seoul_segments import measure_windows
    from tools.s1_v39_seoul_sound import catalog,inner_zip
    from tools.s1_v45_polarity_preflight import choose_dose
    stage["phase"]="native_frontend"
    callback=native_callback()
    if expected!=SOUND_SHA:
        raise ValueError("Unpinned source")
    stage["phase"]="lock"
    observed,lock,audit=prepare(meta,labels,sound,expected)
    if audit["decoded_pcm_rows"]!=700 or audit["audited_cv22_pcm_fingerprints"]!=438:
        raise ValueError("Locked corpus checks did not reproduce")
    panel=materialize_panel(observed,lock)
    ids=[c["baseline"]["id"] for c in panel["cases"][:4]]
    lookup={r["id"]:r for r in observed}
    raw={}
    def on_clip(row,pcm,sr):
        key=row["id"]
        if key in raw or row["pcm_sha256"]!=lookup[key]["pcm_sha256"]:
            raise ValueError("Reference digest changed")
        out=io.BytesIO()
        wavfile.write(out,sr,pcm)
        out.seek(0)
        rate,x=wavfile.read(out)
        if rate!=sr or x.dtype!=np.float32 or x.ndim!=1 or not np.array_equal(x,pcm):
            raise ValueError("Native float WAV representation changed")
        raw[key]=x,sr
    stage["phase"]="decode"
    with inner_zip(sound) as z:
        adult,_=catalog(z)
        rows,rejections=measure_windows(z,adult,[lookup[k] for k in ids],on_clip=on_clip)
    if rejections or len(rows)!=4 or set(raw)!=set(ids):
        raise ValueError("Incomplete locked adult references")
    stage["phase"]="input_preflight"
    return dict(status="completed",actual_cases=4,synthesis_performed=False,production_approved=False,
                source=dict(label_sha256=LABEL_SHA,sound_sha256=SOUND_SHA,panel_lock_sha256=LOCK_SHA),
                **choose_dose([raw[k] for k in ids],callback,MEL_BINS))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("meta","labels","sound"):
        parser.add_argument(k,type=Path)
    parser.add_argument("expected")
    args=parser.parse_args()
    stage={"phase":"imports"}
    try:
        with open(os.devnull,"w") as sink,redirect_stdout(sink),redirect_stderr(sink):
            result=run(args.meta,args.labels,args.sound,args.expected,stage)
        print(json.dumps(result,sort_keys=True,allow_nan=False))
    except Exception as e:
        print("V45 CPU error: "+stage["phase"]+"/"+type(e).__name__,file=sys.stderr)
        raise SystemExit(1) from None
