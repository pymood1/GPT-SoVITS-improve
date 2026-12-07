"""Opt-in research-only Korean S1v3 pseudo-token corpus contracts.

No production changes. No network, no GPU submission. Prepared public
train-only plan required. Synthetic targets are NOT real speech labels.
"""
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

STOCK_SHA = "87133414860ea14ff6620c483a3db5ed07b44be42e2c3fcdad65523a729a745a"
EOS = 1024
POLICY = dict(top_k=15, top_p=1., temperature=1., repetition_penalty=1.35, early_stop_num=511)
NORMAL_STOPS = {"eos_argmax_and_sample", "eos_argmax_only", "eos_sample_only"}


def sha(value):
    return hashlib.sha256(value).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def text_sha(text):
    normalized = "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())
    if not normalized:
        raise ValueError("Empty normalized transcript")
    return sha(normalized.encode("utf-8"))


def digest_ok(s):
    return isinstance(s, str) and re.fullmatch(r"[0-9a-f]{64}", s) is not None


def check_ids(ids, upper):
    if not isinstance(ids, list) or not ids or any(type(i) is not int or not 0 <= i < upper for i in ids):
        raise ValueError("Invalid token sequence")


def validate_plan(plan, base, *, check_files=True):
    """Explicit input inventory; no heldout material can become a prompt or target."""
    if plan.get("schema") != "s1-pseudo-plan-v1" or plan.get("language") != "ko":
        raise ValueError("Unsupported plan")
    assets = plan["assets"]
    if assets.get("teacher") != STOCK_SHA or set(assets) != {"teacher","s2","ssl","frontend"} or not all(map(digest_ok, assets.values())):
        raise ValueError("Missing pinned stock/asset identity")
    held = plan["heldout"]
    if set(held) != {"speakers","text_sha256","audio_sha256","item_ids"}:
        raise ValueError("Incomplete heldout inventory")
    for k in held:
        if not isinstance(held[k], list) or not held[k] or len(set(held[k])) != len(held[k]):
            raise ValueError("Empty or duplicated heldout inventory")
    if not all(digest_ok(v) for k in ("text_sha256","audio_sha256") for v in held[k]):
        raise ValueError("Invalid heldout digest")
    refs, seen_text, seen_audio, seen_items = {}, set(held["text_sha256"]), set(held["audio_sha256"]), set(held["item_ids"])
    for row in plan["references"]:
        if row.get("split") != "train" or not row.get("license") or not row.get("source") or not row.get("revision"):
            raise ValueError("Missing public training provenance")
        key = row["id"]
        th, ah = text_sha(row["text"]), row["audio_sha256"]
        if (not key or key in seen_items or row["speaker"] in held["speakers"]
                or th in seen_text or ah in seen_audio or not digest_ok(ah)):
            raise ValueError("Duplicate or leaked reference")
        path = (base / row["path"]).resolve()
        if not path.is_relative_to(base.resolve()):
            raise ValueError("Reference escapes corpus directory")
        if check_files and file_sha(path) != ah:
            raise ValueError("Reference bytes do not match manifest")
        refs[key] = dict(row, path=str(path), text_sha256=th)
        seen_text.add(th); seen_audio.add(ah); seen_items.add(key)
    if not refs or not plan["targets"]:
        raise ValueError("Empty corpus")
    targets = []
    for row in plan["targets"]:
        key, th = row["id"], text_sha(row["text"])
        if (not key or key in seen_items or th in seen_text or row["ref_id"] not in refs
                or row.get("split") != "train" or not row.get("source") or not row.get("license")
                or type(row["seed"]) is not int or not 0 <= row["seed"] < 2**31):
            raise ValueError("Duplicate, leaked or invalid target")
        seen_text.add(th); seen_items.add(key)
        targets.append(dict(row, text_sha256=th))
    return refs, targets


def make_record(ref, target, ref_phones, target_phones, prompt, ids, trace, assets, phoneme_vocab):
    check_ids(ref_phones, phoneme_vocab)
    check_ids(target_phones, phoneme_vocab)
    check_ids(prompt, EOS)
    reason = trace["stop_reason"]
    reasons = []
    if not ids or len(ids) < 11:
        reasons.append("too_short")
    if len(ids) >= 512 or reason not in NORMAL_STOPS:
        reasons.append("nonterminal_or_cap")
    if ids:
        check_ids(ids, EOS)
    if trace["generated_tokens"] != len(ids):
        raise ValueError("Trace/target count mismatch")
    if reason in NORMAL_STOPS and trace["decoder_steps"] != len(ids)+1:
        raise ValueError("EOS trace alignment mismatch")
    record = dict(schema="s1-pseudo-row-v1", source_kind="pseudo", language="ko",
        ref_id=ref["id"], ref_speaker=ref["speaker"], ref_audio_sha256=ref["audio_sha256"],
        ref_text_sha256=ref["text_sha256"], target_id=target["id"], target_text_sha256=target["text_sha256"],
        ref_source=ref["source"], ref_revision=ref["revision"], ref_license=ref["license"],
        target_source=target["source"], target_license=target["license"],
        ref_phones=ref_phones, target_phones=target_phones, prompt=prompt, target=ids,
        bert_mode="verified_zero_ko", seed=target["seed"], assets=assets, sampler=POLICY,
        stop=trace, status="quarantined" if reasons else "structurally_valid",
        reasons=reasons, quality_audit="pending")
    record["sample_id"] = sha(json.dumps(record, sort_keys=True, separators=(",",":"), allow_nan=False).encode())
    return record


def target_tensors(row, phoneme_vocab, device="cpu", *, require_approved=True):
    """Unpadded prompt-conditioned example; target labels contain one EOS."""
    import torch
    if row["schema"] != "s1-pseudo-row-v1" or row["status"] != "structurally_valid":
        raise ValueError("Rejected pseudo row")
    if require_approved and row["quality_audit"] != "approved":
        raise ValueError("Quality audit pending")
    if row["bert_mode"] != "verified_zero_ko" or row["language"] != "ko":
        raise ValueError("Only verified zero BERT Korean rows supported")
    for k in ("ref_phones","target_phones"):
        check_ids(row[k], phoneme_vocab)
    for k in ("prompt","target"):
        check_ids(row[k], EOS)
    if row["stop"]["stop_reason"] not in NORMAL_STOPS or not 11 <= len(row["target"]) < 512:
        raise ValueError("Invalid terminal contract")
    x = torch.tensor([row["ref_phones"]+row["target_phones"]], dtype=torch.long, device=device)
    b = torch.zeros((1,1024,x.size(1)), dtype=torch.float32, device=device)
    y = torch.tensor([row["prompt"]+row["target"]], dtype=torch.long, device=device)
    labels = torch.tensor([row["target"]+[EOS]], dtype=torch.long, device=device)
    return x,b,y,labels,len(row["prompt"])


def prompted_loss(student_logits, teacher_logits, labels, prompt_len, *, alpha=0., temperature=2.):
    """Return target-only CE+KD; no gradient on prompt positions or teacher."""
    import torch
    from torch.nn import functional as F
    if not 0 <= alpha <= 1 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid loss settings")
    if (student_logits.ndim != 3 or labels.ndim != 2 or prompt_len < 1
            or student_logits.size(1) != labels.size(1)+prompt_len
            or student_logits.size(2) != EOS+1 or student_logits.size(0)!=labels.size(0)):
        raise ValueError("Target boundary mismatch")
    if not bool((labels[:,-1]==EOS).all()) or bool(((labels[:,:-1]<0)|(labels[:,:-1]>=EOS)).any()):
        raise ValueError("Expected exactly one terminal EOS")
    z = student_logits[:,prompt_len:].float()
    ce = F.cross_entropy(z.flatten(0,1), labels.flatten())
    kl = z.new_zeros(())
    if alpha:
        if teacher_logits is None or teacher_logits.shape != student_logits.shape:
            raise ValueError("Teacher/student prefix mismatch")
        t = teacher_logits[:,prompt_len:].detach().float()
        kl = F.kl_div(F.log_softmax(z/temperature,-1),F.softmax(t/temperature,-1),reduction="none").sum(-1).mean()*temperature**2
    loss = (1-alpha)*ce+alpha*kl
    if not bool(torch.isfinite(loss)):
        raise ValueError("Nonfinite loss")
    return loss,ce.detach(),kl.detach()


def generate_one(engine, ref, target, assets):
    """Caller must load pinned stock engine; CLI verifies checkpoint and assets."""
    import torch
    from tools.s1_native_stop_trace import generate
    from tools.evaluate_s1_next_waveforms import features
    model = engine.t2s_model.model
    if model.training or engine.precision != torch.float32 or model.EOS != EOS:
        raise ValueError("Frozen FP32 S1v3 required")
    rx, rb = features(engine, ref["text"], "all_ko")
    tx, tb = features(engine, target["text"], "all_ko")
    b = torch.cat((rb,tb),2)
    if not bool(torch.isfinite(b).all()) or bool(torch.count_nonzero(b)):
        raise ValueError("Nonzero BERT is not supported by compact schema")
    engine._set_prompt_semantic(ref["path"])
    prompt = engine.prompt_cache["prompt_semantic"].reshape(1,-1).long().clone()
    x = torch.cat((rx,tx),1)
    devices = [x.device.index if x.device.index is not None else torch.cuda.current_device()] if x.is_cuda else []
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        torch.random.default_generator.manual_seed(target["seed"])
        if x.is_cuda:
            with torch.cuda.device(x.device):
                torch.cuda.manual_seed(target["seed"])
        y, _, trace = generate(model,x,torch.tensor([x.size(1)],device=x.device),prompt,b,**POLICY)
    return make_record(ref,target,rx.flatten().tolist(),tx.flatten().tolist(),prompt.flatten().tolist(),
        y[:,prompt.size(1):].flatten().tolist(),trace,assets,model.phoneme_vocab_size)


def selftest():
    import torch
    from tempfile import TemporaryDirectory
    assets = dict(teacher=STOCK_SHA,s2="a"*64,ssl="b"*64,frontend="c"*64)
    ref = dict(id="train:r",speaker="train:s",text="안녕하세요",audio_sha256="d"*64,
        path="r.wav",split="train",source="fixture",revision="1",license="fixture")
    target = dict(id="train:t",text="좋은 아침입니다",ref_id=ref["id"],seed=1,split="train",source="fixture",license="fixture")
    held = dict(speakers=["test:s"],text_sha256=[text_sha("다른 문장")],audio_sha256=["e"*64],item_ids=["test:t"])
    plan = dict(schema="s1-pseudo-plan-v1",language="ko",assets=assets,heldout=held,references=[ref],targets=[target])
    def reject(fn):
        try:fn()
        except ValueError:return
        raise AssertionError("Invalid data accepted")
    with TemporaryDirectory() as tmp:
        refs, ts = validate_plan(plan,Path(tmp),check_files=False)
        reject(lambda:validate_plan(dict(plan,targets=[dict(target,text="다른 문장!")]),Path(tmp),check_files=False))
        reject(lambda:validate_plan(dict(plan,targets=[target,target]),Path(tmp),check_files=False))
        reject(lambda:validate_plan(dict(plan,references=[dict(ref,speaker="test:s")]),Path(tmp),check_files=False))
        reject(lambda:validate_plan(dict(plan,references=[dict(ref,path="../r.wav")]),Path(tmp),check_files=False))
    r,t=refs[ref["id"]],ts[0]
    trace=dict(stop_reason="eos_sample_only",generated_tokens=12,decoder_steps=13)
    row=make_record(r,t,[1,2],[3,4],[10,11],list(range(12)),trace,assets,732)
    assert row["status"]=="structurally_valid"
    reject(lambda:target_tensors(row,732))
    x,b,y,l,p=target_tensors(row,732,require_approved=False)
    assert x.tolist()==[[1,2,3,4]] and y[0,:p].tolist()==[10,11]
    assert l.tolist()==[list(range(12))+[EOS]]
    z=torch.randn(1,y.size(1)+1,EOS+1,requires_grad=True)
    teacher=torch.randn_like(z,requires_grad=True)
    loss,ce,kl=prompted_loss(z,teacher,l,p,alpha=.5)
    loss.backward()
    assert z.grad[:,:p].count_nonzero()==0 and z.grad[:,p:].count_nonzero()>0 and teacher.grad is None
    assert ce>0 and kl>=0
    reject(lambda:prompted_loss(z,teacher,l,p+1))
    bad=l.clone();bad[0,0]=EOS
    reject(lambda:prompted_loss(z,teacher,bad,p))
    reject(lambda:make_record(r,t,[1,2],[3,4],[10,11],[EOS]*12,trace,assets,732))
    cap=make_record(r,t,[1,2],[3,4],[10,11],[0]*512,dict(stop_reason="configured_cap",generated_tokens=512,decoder_steps=512),assets,732)
    assert cap["status"]=="quarantined"
    reject(lambda:target_tensors(cap,732,require_approved=False))
    print("S1 pseudo schema, heldout isolation, EOS alignment, quarantine and CE/KD gradients passed")


if __name__=="__main__":
    selftest()
