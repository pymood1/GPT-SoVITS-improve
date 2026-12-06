"""Map exact CFG-reuse assumptions to the pinned stock inference source.

Pass is an ABI advisory, never permission to enable reuse on a new commit.
"""
import argparse
import ast
import json
from pathlib import Path


def method(src, klass, name):
    row = [n for n in ast.parse(src).body if isinstance(n,ast.ClassDef) and n.name == klass]
    if len(row) != 1:
        raise ValueError("Missing stock class: " + klass)
    found = [n for n in row[0].body if isinstance(n,ast.FunctionDef) and n.name == name]
    if len(found) != 1:
        raise ValueError("Missing stock method: " + klass + "." + name)
    return found[0]


def calls(tree,given):
    return [n for n in ast.walk(tree) if isinstance(n,ast.Call) and ast.unparse(n.func)==given]


def named(call):
    if any(k.arg is None for k in call.keywords):
        # Known native **step_condition handled explicitly in the call audit.
        return {k.arg or "**": ast.unparse(k.value) for k in call.keywords}
    return {k.arg:ast.unparse(k.value) for k in call.keywords}


def require(check,label):
    if not check:
        raise ValueError("CFG ABI requires re-audit: " + label)


def audit(models, v5, dit, modules):
    sampler=method(models,"CFM","inference")
    branch=calls(sampler,"self.estimator")
    require(len(branch)==2, "two separate estimator calls")
    branch.sort(key=lambda n:n.lineno)
    p,n=(named(call) for call in branch)
    require(all([ast.unparse(arg) for arg in c.args]==["x","prompt_x","x_lens","t_tensor"]
                for c in branch), "matching original argument objects")
    for i,k in enumerate((p,n)):
        require(k.get("dbcache_branch")==str(i) and k.get("infer")=="True"
                and k.get("use_grad_ckpt")=="False" and k.get("text0")=="mu"
                and k.get("static_cache")=="static_cache" and k.get("dbcache")=="dbcache"
                and k.get("**")=="step_condition" and k.get("drop_audio_cond")==("False" if i==0 else "True"),
                "known branch order and keyword control")
    require(p.get("drop_text")=="False" and n.get("drop_text")=="self.cfg_drop_text",
            "known conditioning behavior")
    loops=[i for i in ast.walk(sampler) if isinstance(i,ast.For) and ast.unparse(i.iter)=="range(n_timesteps)"]
    require(len(loops)==1 and all(any(x is c for x in ast.walk(loops[0])) for c in branch),
            "same native timestep loop")
    writes=[n for n in ast.walk(loops[0]) if isinstance(n,ast.Name) and n.id=="t_tensor"
            and isinstance(n.ctx,ast.Store)]
    require(len(writes)==1 and writes[0].lineno < branch[0].lineno,"one timestep binding")
    # Assert a pair-local interval has no extra mutation call on the raw time tensor.
    interval=[c for c in ast.walk(loops[0]) if isinstance(c,ast.Call)
              and branch[0].lineno<c.lineno<branch[1].lineno and c is not branch[1]]
    updates=[a for a in ast.walk(loops[0]) if isinstance(a,ast.Subscript) and isinstance(a.ctx,ast.Store)
             and ast.unparse(a.value)=="t_tensor"]
    require(not updates and not any(isinstance(c.func,ast.Attribute) and ast.unparse(c.func.value)=="t_tensor"
                    for c in interval),"timestep not changed between arms")
    cfg=ast.unparse(method(v5,"CFMV5","__init__"))
    require("self.use_step_embedding = False" in cfg and "self.cfg_drop_text = False" in cfg
            and "self.noise_temperature = V5_TEMPERATURE" in cfg,"v5 method disables extra timestep")
    generator=ast.unparse(method(models,"SynthesizerTrnV3","__init__"))
    require("use_step_embedding" in generator and "version not in {'v5dev', 'v5turbo'}" in generator,
        "v5 estimator constructed without extra timestep module")
    trunk=method(dit,"DiT","trunk")
    t_call=calls(trunk,"self.time_embed")
    require(len(t_call)==1 and [ast.unparse(x) for x in t_call[0].args]==["time"],
            "timestep embedding is branch independent")
    forward=method(dit,"DiT","forward")
    h=calls(forward,"self.head")
    require(len(h)==1 and [ast.unparse(x) for x in h[0].args]==["x","t","residual"],
            "final head uses native timestep")
    expected=(("DiTBlock","forward","self.attn_norm",["x"],{"emb":"t"}),
              ("AdaLayerNormZero","forward","self.linear",["self.silu(emb)"],{}),
              ("AdaLayerNormZero_Final","forward","self.linear",["self.silu(emb)"],{}))
    for klass,fn,callee,args,kwargs in expected:
        selected=calls(method(modules,klass,fn),callee)
        require(len(selected)==1 and [ast.unparse(x) for x in selected[0].args]==args
                and named(selected[0])==kwargs, klass+" audio/step separation")
    head=calls(method(dit,"DiT","head"),"self.norm_out")
    require(len(head)==1 and [ast.unparse(x) for x in head[0].args]==["x","t"], "final modulation uses t")
    return {"native_branch_pair":True,"shared_timestep_binding":True,"positive_then_negative":True,
            "audio_independent_adaptive_projection":True,"enables_new_runtime":False}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path,help="frozen stock snapshot directory")
    args=p.parse_args()
    names=("models.py","models_v5.py","dit.py","modules.py")
    print(json.dumps(audit(*[(args.source/n).read_text() for n in names]),indent=2))
