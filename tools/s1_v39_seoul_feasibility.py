"""Verify a guarded V39 adult panel on CPU; export only aggregate evidence."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from tools.s1_v39_seoul_metadata import pool, summary, norm
from tools.s1_v39_seoul_sound import catalog, inner_zip, pinned_download
from tools.s1_v39_seoul_segments import bounded_plan, choose_pairs, measure_windows


def verify_catalog_from_candidates(candidates, adult):
    wanted={r["source"].lower() for r in candidates}
    if not wanted or not wanted.issubset(adult):
        raise ValueError("Seoul transcript blocks do not match adult sound source")
    return wanted


def guard_inputs(private, cal, earlier, cv22, earlier_pcm):
    if len(cv22)!=329 or len({r["id"] for r in cv22})!=329 or len(cal)!=260 or len(earlier)!=97 or len({r['speaker_id'] for r in earlier})!=17:
        raise ValueError("Earlier held-out identity guard did not reproduce")
    text=set(private)|{r["text"] for r in (*cal,*earlier)}|{r["text"] for r in cv22}
    hashes=({r["pcm_sha256"] for r in cv22}|set(earlier_pcm))
    if len(earlier_pcm)!=len(cal)+len(earlier):
        raise ValueError("Earlier CV22 audio guard did not reproduce")
    if not text or "" in hashes or not all(re.fullmatch(r"[a-f0-9]{64}",h) for h in hashes):
        raise ValueError("Missing or malformed exclusion guard")
    return {norm(x) for x in text if norm(x)},hashes


def public_report(meta, observed, candidates, rejected, lock, counts, digest, guards):
    out=dict(meta, status="completed", metadata_only=False, audio_checked=True,
             private_exclusions_applied=True, candidate_pcm_rows=len(candidates),
             decoded_pcm_rows=len(observed), pcm_rejections=rejected,
             possible_adult_speakers=len({r["speaker_id"] for r in observed}),
             locked_speakers=len(lock["cases"]), enough_for_pilot=lock["eligible"],
             selection_manifest_sha256=lock["manifest_sha256"], sound_archive_sha256=digest,
             selected_audio_blocks=counts, audited_cv22_pcm_fingerprints=len(guards),
             training_performed=False, synthesis_performed=False, production_approved=False)
    return out


def prepare(repo_meta, labels, sound, expected_sound, *, loaded_frontend=None):
    import torch
    from text.symbols2 import pu_symbols,symbols
    from tools.s1_v37_feasibility import prepare as v37_prepare
    from tools.s1_v33_worker import inventory
    from tools.s1_cv22_short_real_inventory import blocked_from_private

    from tools.s1_cv22_audio_preflight import download,decode_mp3

    digest=pinned_download(sound)
    if digest!=expected_sound:
        raise ValueError("Wrong pinned audio archive digest")
    cv22,_,v37,_=v37_prepare(repo_meta,loaded_frontend=loaded_frontend)  # internally verifies V36 exact manifest
    if not v37["eligible"] or v37["manifest_sha256"]!="5bfd037b973755654da540192ebcf0f52ae6cec0b1f06ab20e7763bd27fbb481":
        raise ValueError("V37 comparison manifest did not reproduce")
    cal,older=inventory(repo_meta)
    previous=[*cal,*older]
    old_audio=download(previous)
    old_pcm=[sha256(decode_mp3(old_audio[r["clip"]]).astype("<f4",copy=False).tobytes()).hexdigest()
             for r in previous]
    forbidden,hashes=guard_inputs(blocked_from_private(repo_meta),cal,older,cv22,old_pcm)
    rows,metadata=pool(labels,blocked=forbidden)
    candidates=bounded_plan(rows)
    with inner_zip(sound) as z:
        adult,counts=catalog(z)
        if counts!=dict(recording_blocks=240,adult_recording_blocks=180,adult_speakers=30,
                        younger_speakers_excluded=10):
            raise ValueError("Wrong Seoul adult recording coverage")
        blocks=verify_catalog_from_candidates(candidates,adult)
        observed,rejected=measure_windows(z,adult,candidates)

    from TTS_infer_pack.TextPreprocessor import TextPreprocessor  # isolated import initialized by V37 prep
    frontend=TextPreprocessor(None,None,torch.device("cpu"),use_multilingual_bert=False,is_half=False)
    ignore={symbols.index(x) for x in (*pu_symbols,"_") if x in symbols}
    cache={}
    with torch.inference_mode():
        for r in observed:
            text=r["text"]
            if text[-1] not in ".!?。！？":
                text+="."
            if text not in cache:
                ids,bert,_=frontend.segment_and_extract_feature_for_text(text,"all_ko","v5dev")
                if not ids or tuple(bert.shape)!=(1024,len(ids)) or torch.count_nonzero(bert).item():
                    raise ValueError("Unexpected native Korean phone contract")
                cache[text]=tuple(None if x in ignore else int(x) for x in ids)
            r["phone_ids"]=cache[text]
    guard_matches=sum(r["pcm_sha256"] in hashes for r in observed)
    rejected["known_cv22_duplicate_pcm"]=guard_matches
    lock=choose_pairs(observed,forbidden_pcm=hashes,forbidden_norm=forbidden)
    report=public_report(summary(rows,metadata),observed,candidates,rejected,lock,len(blocks),digest,hashes)
    return observed,lock,report


def run(repo_meta, labels, sound, expected_sound):
    _,_,report=prepare(repo_meta,labels,sound,expected_sound)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo_meta",type=Path)
    p.add_argument("labels",type=Path)
    p.add_argument("sound",type=Path)
    p.add_argument("expected_sound")
    a=p.parse_args()
    if not re.fullmatch(r"[a-f0-9]{64}",a.expected_sound):
        raise SystemExit("Expected a pinned official sound digest")
    try:
        with open(os.devnull,"w") as sink,redirect_stdout(sink),redirect_stderr(sink):
            outcome=run(a.repo_meta,a.labels,a.sound,a.expected_sound)
        print(json.dumps(outcome,allow_nan=False,sort_keys=True))
    except ModuleNotFoundError as e:
        n=e.name or ""
        n=n if re.fullmatch(r"[A-Za-z0-9_.]{1,60}",n) else "unknown"
        raise SystemExit(f"V39 evaluation failed (missing module: {n})") from None
    except Exception as e:
        raise SystemExit(f"V39 evaluation failed ({type(e).__name__})") from None
