"""Short-real calibration inventory, CPU-only; metadata is not waveform approval."""
import argparse
import hashlib
import json
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

REPO = 'kresnik/zeroth_korean'
SEED = 20261202


def norm(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold() if c.isalnum())


def proxy(text):
    s = norm(text)
    if not 3 <= len(s) <= 20 or not all('가' <= c <= '힣' for c in s):
        return None
    return '3-8' if len(s) <= 8 else ('9-12' if len(s) <= 12 else '13-20')


def inventory(rows, blocked_speakers, blocked_texts, blocked_ids):
    """Count distinct text candidates, partition speakers and reserve disjoint texts.

    Syllable bins are deliberately only a proxy; actual phonemes, audio duration,
    silence/clipping and SSL token extraction still need independent checks.
    """
    blocked_texts = {norm(t) for t in blocked_texts}
    grouped = defaultdict(dict)
    seen_ids = set()
    scanned = 0
    for row in rows:
        scanned += 1
        sid, item, text = str(row['speaker_id']), str(row['id']), row['text']
        n = norm(text)
        b = proxy(text)
        if (sid in blocked_speakers or item in blocked_ids or n in blocked_texts
                or b is None):
            continue
        if item in seen_ids:
            raise ValueError('Duplicate source item ID')
        seen_ids.add(item)
        grouped[sid].setdefault(n, dict(id=item, speaker_id=sid, text=text, proxy_bin=b))
    # Stable partition: no speaker shared between calibration and audit.
    speakers = sorted(grouped)
    random.Random(SEED).shuffle(speakers)
    audit_sp = set(speakers[:max(1, len(speakers)//4)])
    cal_sp = set(speakers)-audit_sp
    by_bin = defaultdict(set)
    for g in grouped.values():
        for n, row in g.items():
            by_bin[row['proxy_bin']].add(n)
    used = set()
    def choose(pool, cap):
        selected = []
        counts = Counter()
        for b in ('3-8', '9-12', '13-20'):
            # Round-robin keeps large speakers from monopolizing selection.
            queues = {s: iter(sorted((r for r in grouped[s].values() if r['proxy_bin']==b),
                        key=lambda r: (hashlib.sha256((str(SEED)+norm(r['text'])).encode()).hexdigest(), r['id'])))
                      for s in sorted(pool)}
            while counts[b] < cap:
                progress = False
                for s in sorted(pool):
                    if counts[b] >= cap:
                        break
                    r = next((r for r in queues[s] if norm(r['text']) not in used), None)
                    if r is not None:
                        used.add(norm(r['text'])); selected.append(r); counts[b] += 1; progress = True
                if not progress:
                    break
        return selected, dict(counts)
    # Audit first to keep its independent texts unavailable to calibration.
    audit, ab = choose(audit_sp, 50)
    cal, cb = choose(cal_sp, 150)
    assert not ({r['speaker_id'] for r in cal} & {r['speaker_id'] for r in audit})
    assert len(used) == len(cal)+len(audit)
    summary = dict(scanned=scanned, candidate_speakers=len(speakers),
        candidate_unique_by_syllable_bin={b:len(v) for b,v in by_bin.items()},
        calibration=dict(rows=len(cal),speakers=len({r['speaker_id'] for r in cal}),bins=cb),
        audit=dict(rows=len(audit),speakers=len({r['speaker_id'] for r in audit}),bins=ab),
        metadata_floor_met=bool(len(cal)>=200 and len(audit)>=60 and len({r['speaker_id'] for r in cal})>=20
            and len({r['speaker_id'] for r in audit})>=8 and all(cb.get(b,0)>=50 and ab.get(b,0)>=15 for b in ('3-8','9-12'))),
        actual_phone_bands_verified=False, waveform_approved=False, training_approved=False)
    return summary, cal, audit


def manifest_exclusions(paths, new_plan):
    speakers, texts, ids = set(), set(), set()
    revision = None
    for path, heldout in paths:
        m=json.loads(Path(path).read_text())
        if m['dataset'] != REPO or m['split'] != 'train':
            raise ValueError('Unexpected corpus manifest')
        if revision is None: revision=m['revision']
        if m['revision'] != revision: raise ValueError('Corpus revision mismatch')
        for pair in m['pairs']:
            if heldout: speakers.add(str(pair['speaker_id']))
            for r in [pair['reference'], *pair['targets']]:
                texts.add(r['text']); ids.add(str(r['id']))
    p=json.loads(Path(new_plan).read_text())
    if p['meta']['revision']!='d55076aef5d04c4fc007b87bdc37a52a0b57ee50' or len(p['targets'])!=9000:
        raise ValueError('Unexpected V31 text plan')
    texts.update(r['text'] for r in p['targets'])
    return revision, speakers, texts, ids


def scan(revision):
    # Remote parquet range reads: fetch only three metadata columns, never audio.
    from huggingface_hub import HfApi,HfFileSystem
    import pyarrow.parquet as pq
    fs=HfFileSystem()
    paths=sorted(p for p in HfApi().list_repo_files(REPO,repo_type='dataset',revision=revision)
                 if p.endswith('.parquet') and 'train' in p.rsplit('/',1)[-1])
    if not paths: raise ValueError('No pinned train parquet')
    for path in paths:
        with fs.open(f'datasets/{REPO}@{revision}/{path}', 'rb', block_size=1024*1024) as stream:
            for batch in pq.ParquetFile(stream).iter_batches(batch_size=4096,columns=['id','speaker_id','text']):
                yield from batch.to_pylist()


def selftest():
    rows=[]
    for s in range(40):
        for j in range(50):
            code=chr(0xac00+s*50+j)
            n=(6,11,16)[j%3]
            rows.append(dict(id=f'{s}:{j}',speaker_id=str(s),text=code+'가'*(n-1)))
    summary, cal, audit=inventory(rows,{'0'}, {rows[50]['text']}, {'1:1'})
    assert summary['scanned']==2000 and summary['metadata_floor_met']
    assert len(cal)==450 and len(audit)==150
    assert not ({r['speaker_id'] for r in cal}&{r['speaker_id'] for r in audit})
    assert not ({norm(r['text']) for r in cal}&{norm(r['text']) for r in audit})
    assert not any(r['speaker_id']=='0' or r['id'] in ('1:0','1:1') for r in cal+audit)
    assert not summary['training_approved'] and not summary['waveform_approved']
    assert inventory(rows[:2],set(),set(),set())[0]['metadata_floor_met'] is False
    try:inventory(rows+[rows[-1]],set(),set(),set())
    except ValueError:pass
    else:raise AssertionError('Duplicate ID accepted')
    assert proxy('12345') is None and proxy('한 글 문장')=='3-8'
    print('Short-real metadata: 2000 rows, disjoint splits, exclusions, sparse/duplicate rejection passed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--selftest',action='store_true');p.add_argument('--root',type=Path);a=p.parse_args()
    if a.selftest:selftest()
    else:
        root=a.root
        paths=[(root/'v30-train.json',False),(root/'v30-validation.json',True),(root/'v17-train.json',False),
               (root/'v17-guard.json',True),(root/'v24-ko.json',True)]
        revision,sp,txt,ids=manifest_exclusions(paths,root/'v31-plan.json')
        summary,cal,audit=inventory(scan(revision),sp,txt,ids)
        summary['revision']=revision
        # Only aggregate counts are exported. Candidate records stay in runner temp.
        (root/'short-real-summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
        print('SHORT_REAL_INVENTORY_BEGIN');print(json.dumps(summary,indent=2,allow_nan=False));print('SHORT_REAL_INVENTORY_END')
