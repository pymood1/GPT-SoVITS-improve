"""Pinned trained v5dev CFM+22-block DiT CPU parity with synthetic features."""
import argparse
import ast
from hashlib import sha256
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import torch

from check_v50_cfg_modulation_cpu import load_weights
from v50_cfg_step_reuse_lab import bitwise, reuse_cpu_step

EXPECTED = {
    "cache_dit.py": "e0c0b0f11dab59154ba8ab13c60ca23e21862ed7c4081b9b796548b6cb5dc500",
    "commons.py": "f1255895385b1655e4afa5d01cf51d5e09e6c31ebb9d4d6726594a9b5af4883c",
    "dit.py": "ba7f11e4b785d51b1deca612a1a7f74311dc1813785d74bc58ff73c6bdce644a",
    "models.py": "5af82f11ac1d96021c2b04ceaf34f7d2eeb1efaf32253caa984fc37e56b584e9",
    "models_v5.py": "0f53b51191473cf080798fc3df405e6c5a3f146c6c0d5298c3f951b013f03087",
    "modules.py": "16caf2cd4c9150254f43d38647571bb610d46d6e01ffe3175384d1c0ffcd040d",
}


def source(root, name):
    raw = (root / name).read_bytes()
    if sha256(raw).hexdigest() != EXPECTED[name]:
        raise ValueError("Frozen source hash mismatch: " + name)
    return raw


def node_exec(raw, name, env):
    node, = [x for x in ast.parse(raw).body if getattr(x,"name",None) == name]
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<pinned:"+name+">", "exec"), env)


def full_model(root, weight):
    names = {}
    exec(compile(source(root, "modules.py"), "<pinned:modules>", "exec"), names)
    env = {"torch": torch, "nn": torch.nn, "os": os}
    node_exec(source(root, "commons.py"), "sequence_mask", env)
    dit = ast.parse(source(root, "dit.py"))
    keep = []
    omitted = set()
    for node in dit.body:
        if isinstance(node, ast.ImportFrom) and node.module == "GPT_SoVITS.f5_tts.model.modules":
            for v in node.names:
                env[v.asname or v.name] = names[v.name]
            omitted.add(node.module)
        elif isinstance(node, ast.ImportFrom) and node.module == "module.commons":
            assert [v.name for v in node.names] == ["sequence_mask"]
            omitted.add(node.module)
        else:
            keep.append(node)
    assert omitted == {"GPT_SoVITS.f5_tts.model.modules","module.commons"}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "<pinned:dit>", "exec"), env)
    # Keep actual native DBCacheMixin; inactive for both arms.
    source(root, "cache_dit.py")
    spec = importlib.util.spec_from_file_location("v50_cache_dit_frozen", root/"cache_dit.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    env["DBCacheMixin"] = mod.DBCacheMixin
    node_exec(source(root, "models.py"), "CFM", env)
    v5 = source(root, "models_v5.py")
    constants = [n for n in ast.parse(v5).body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "V5_TEMPERATURE" for t in n.targets)]
    assert len(constants) == 1
    exec(compile(ast.Module(body=constants, type_ignores=[]), "<pinned:v5 temperature>", "exec"), env)
    node_exec(v5, "CFMV5", env)
    estimator = env["DiT"](dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512,
                           conv_layers=4, use_step_embedding=False)
    cfm = env["CFMV5"](100, estimator)
    w = load_weights(weight)
    state = {k.removeprefix("cfm."): val for k,val in w.items() if k.startswith("cfm.")}
    del w
    cfm.load_state_dict(state, strict=True)
    count = len(state)
    del state
    cfm.eval()
    assert count > 250 and estimator.depth == 22 and cfm.use_static_cache and not cfm.use_step_embedding
    return cfm, count


def measure(cfm, seed, frames, prompt_len, steps):
    estimator = cfm.estimator
    mu = torch.randn(1, frames, 512)
    lengths = torch.tensor([frames], dtype=torch.long)
    prompt = torch.randn(1, 100, prompt_len)
    original = estimator.forward
    stock_trace = []
    candidate_trace = []

    def stock_hook(*args, **kw):
        out = original(*args, **kw)
        stock_trace.append((kw["dbcache_branch"], out[0].clone()))
        return out

    def render():
        rng = torch.Generator(device="cpu").manual_seed(seed)
        before = torch.random.get_rng_state()
        start = perf_counter()
        x = cfm.inference(mu, lengths, prompt, steps, inference_cfg_rate=1.30, generator=rng)
        took = perf_counter() - start
        assert torch.equal(before, torch.random.get_rng_state()), "Unexpected global RNG draw"
        assert torch.isfinite(x).all(), "Non-finite output"
        return x, took, rng.get_state()

    with patch.object(estimator, "forward", stock_hook):
        baseline, stock_s, stock_rng = render()
    with reuse_cpu_step(estimator, lambda b,x:candidate_trace.append((b,x.clone()))) as stats:
        candidate, cpu_s, candidate_rng = render()

    assert len(stock_trace) == len(candidate_trace) == 2*steps
    assert stats.hits == 23*steps and not stats.misses and stats.matched_steps == steps, stats
    for i, ((a, x), (b, y)) in enumerate(zip(stock_trace, candidate_trace)):
        if a != b or a != i%2 or not bitwise(x,y):
            raise AssertionError("Branch velocity mismatch at step/branch " + str((i//2,i%2)))
    assert bitwise(baseline,candidate), "Full CFM output mismatch"
    assert torch.equal(stock_rng,candidate_rng), "Generator state mismatch"
    return dict(frames=frames,prompt_frames=prompt_len,steps=steps,seed=seed,
                velocity_pairs_exact=len(stock_trace),projection_hits=stats.hits,
                cfm_output_bitwise_exact=True, rng_state_match=True, stock_seconds=stock_s,candidate_seconds=cpu_s)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("native",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--steps",type=int,default=32,choices=(4,32))
    args=p.parse_args()
    os.environ.update(GSV_DBCACHE="off", GSVV5_CFM_STATIC_CACHE="1")
    torch.set_num_threads(2)
    torch.manual_seed(1987)
    cfm,count=full_model(args.native,args.checkpoint)
    with torch.inference_mode():
        rows=[measure(cfm,2027,24,9,args.steps),measure(cfm,5003,43,15,args.steps)]
    print(json.dumps(dict(rows=rows,trained_cfm_tensors=count,torch=torch.__version__,
                          x_transformers=importlib.metadata.version("x-transformers"),
                          threads=torch.get_num_threads(),cpu_only=True,synthetic=True,waveform=False),
                     indent=2,allow_nan=False))


if __name__=="__main__":
    main()
