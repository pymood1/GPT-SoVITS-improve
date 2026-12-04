"""Bind the exact CPU-locked Seoul Corpus panel before any rendering."""
from collections import Counter
from hashlib import sha256
from tools.s1_real_token_fence import band
from tools.s1_v33_panel import _encode
from tools.s1_v39_seoul_segments import SEED, key

LABEL_SHA="63c3f8ffa6976307a732689d6c5be7b2db4ec20f14bf276faf98c886add0d24b"
SOUND_SHA="62809cbc76651c857f0d1042f7d8678eb53eaf070bd19c91430a4db5b4eb2e30"
LOCK_SHA="7a71de12f6a3ba81da47a0d6cb68c3128cfe8eb22db37cd52c7cdfc12889bd3d"
CASE_IDS=tuple(f"v39-{i:02d}" for i in range(1,9))


def materialize_panel(observed, lock, *, expected=LOCK_SHA):
    if (lock["eligible"] is not True or lock["manifest_sha256"]!=expected
            or key(lock["cases"])!=expected
            or tuple(c["case_id"] for c in lock["cases"])!=CASE_IDS):
        raise ValueError("Pinned Seoul CPU selection did not reproduce")
    lookup={row["id"]:row for row in observed}
    if len(lookup)!=len(observed):
        raise ValueError("Duplicate Seoul rows")
    speakers,used_texts,used_pcm=set(),set(),set()
    cases=[]
    for unit in lock["cases"]:
        t,b,h=(lookup[unit[field]] for field in ("target_id","baseline_id","higher_overlap_id"))
        trio=(t,b,h)
        sp={r["speaker_id"] for r in trio}
        texts={r["norm"] for r in trio}
        pcm={r["pcm_sha256"] for r in trio}
        if (len(sp)!=1 or sp&speakers or len(texts)!=3 or texts&used_texts or len(pcm)!=3 or pcm&used_pcm
                or len({r["part"] for r in trio})!=3 or t["pool_role"]!="target"
                or any(r["pool_role"]!="reference" for r in (b,h))):
            raise ValueError("Non-independent locked Seoul cases")
        speakers.update(sp)
        used_texts.update(texts)
        used_pcm.update(pcm)
        def clip(row):
            return {k:row[k] for k in ("id","text")}
        cases.append(dict(case_id=unit["case_id"],render_seed=unit["render_seed"],
                          target=clip(t),baseline=clip(b),higher_overlap=clip(h),
                          phone_band=band(len(t["phone_ids"]))))
    out=dict(seed=SEED,limit=8,cases=cases,selection_manifest_sha256=expected,
             sound_archive_sha256=SOUND_SHA,phone_bands=dict(Counter(c["phone_band"] for c in cases)),
             exclusions={})
    out["manifest_sha256"]=sha256(_encode(out)).hexdigest()
    return out
