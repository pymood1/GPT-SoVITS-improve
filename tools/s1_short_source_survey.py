"""Survey public Korean short-speech metadata sources; CPU-only, no audio/model."""
import argparse,csv,json,unicodedata
from collections import Counter,defaultdict
from pathlib import Path
CV22="fsicoli/common_voice_22_0";FLEURS="google/fleurs";FLEURS_REV="a007229db5382025945299daf256892d28fa4623";SR=16000
BINS=("3-8","9-12","13-20","21-24")
def norm(text):return "".join(c for c in unicodedata.normalize("NFKC",text).casefold() if c.isalnum())
def text_bin(text):
    s=norm(text)
    if not 3<=len(s)<=24 or sum("가"<=c<="힣" for c in s)<.9*len(s):return None
    return "3-8" if len(s)<=8 else ("9-12" if len(s)<=12 else ("13-20" if len(s)<=20 else "21-24"))
def blocked_from_private(root):
    root=Path(root);texts=set()
    for name in ("v30-train.json","v30-validation.json","v17-train.json","v17-guard.json","v24-ko.json"):
        m=json.loads((root/name).read_text())
        if not m.get("pairs"):raise ValueError(name+": empty manifest")
        for p in m["pairs"]:
            for x in [p["reference"],*p["targets"]]:texts.add(x["text"])
    plan=json.loads((root/"v31-plan.json").read_text())
    if len(plan["targets"])!=9000:raise ValueError("Unexpected V31 plan")
    texts.update(x["text"] for x in plan["targets"]);return texts
def parse_durations(path):
    out={}
    with Path(path).open(encoding="utf-8",newline="") as f:
        for x in csv.DictReader(f,delimiter="\t"):
            clip=x.get("clip") or x.get("path");raw=x.get("duration[ms]") or x.get("duration_ms") or x.get("duration")
            if not clip or raw in (None,""):continue
            ms=int(float(raw))
            if ms<=0:continue
            if clip in out and out[clip]!=ms:raise ValueError("conflicting duration")
            out[clip]=ms
    if not out:raise ValueError("empty duration table")
    return out
def parse_cv(path,split,durations):
    rows=[]
    with Path(path).open(encoding="utf-8",newline="") as f:
        for x in csv.DictReader(f,delimiter="\t",quoting=csv.QUOTE_NONE):
            clip=x.get("path","");speaker=x.get("client_id","");text=x.get("sentence","")
            if not clip or not speaker or not text or clip not in durations:continue
            rows.append(dict(id=f"{split}:{clip}",text=text,seconds=durations[clip]/1000.,role="cal" if split=="train" else "audit",speaker_id=speaker))
    return rows
def parse_fleurs(path,split):
    """Historical FLEURS rows contain non-RFC quotes; recover records from stable tab suffix."""
    rows=[];buf="";genders={"MALE","FEMALE","OTHER",""}
    with Path(path).open(encoding="utf-8",newline="") as f:
        for physical,line in enumerate(f,1):
            buf+=line;c=buf.rstrip("\r\n").split("\t")
            if len(c)<7:continue
            gender=c[-1].strip()
            try:n=int(c[-2].strip())
            except ValueError:continue
            if gender not in genders or n<=0:continue
            ident=c[0].strip();wav=c[1].strip();prefix=c[2:-3]
            if len(prefix)<2:raise ValueError(f"{split}:{physical}: insufficient text fields")
            transcription=prefix[-1].strip().strip('"')
            if not ident or not wav or not transcription:raise ValueError(f"{split}:{physical}: missing required field")
            rows.append(dict(id=f"{split}:{ident}:{wav}",text=transcription,seconds=n/SR,role="cal" if split=="train" else "audit",speaker_id=None));buf=""
    if buf.strip():raise ValueError(f"{split}: unterminated TSV record")
    if not rows:raise ValueError(f"{split}: empty FLEURS TSV")
    return rows
def summarize(rows,blocked=()):
    blocked={norm(x) for x in blocked};speakers=defaultdict(set);seen=set();unique=defaultdict(set)
    for x in rows:
        key=str(x["id"])
        if key in seen:raise ValueError("duplicate id")
        seen.add(key);b=text_bin(x["text"]);n=norm(x["text"])
        if b is None or n in blocked or not .8<=x["seconds"]<=4.5:continue
        role=x["role"];unique[(role,b)].add(n)
        if x.get("speaker_id"):speakers[role].add(str(x["speaker_id"]))
    return dict(counts={role:{b:len(unique[(role,b)]) for b in BINS} for role in ("cal","audit")},
                speaker_counts={role:len(speakers[role]) for role in ("cal","audit")},
                note="unique normalized texts after old/V31 exact-text exclusion; duration .8-4.5s")
def run(root):
    from huggingface_hub import HfApi,hf_hub_download
    blocked=blocked_from_private(root);api=HfApi();out={}
    try:
        cv22_rev=api.dataset_info(CV22).sha;files=set(api.list_repo_files(CV22,repo_type="dataset",revision=cv22_rev));base="transcript/ko"
        needed={f"{base}/{x}" for x in ("clip_durations.tsv","train.tsv","dev.tsv","test.tsv")};missing=needed-files
        if missing:raise ValueError("Korean transcript files missing: "+",".join(sorted(missing)))
        dur=parse_durations(hf_hub_download(CV22,f"{base}/clip_durations.tsv",repo_type="dataset",revision=cv22_rev));cv=[]
        for split in ("train","dev","test"):cv+=parse_cv(hf_hub_download(CV22,f"{base}/{split}.tsv",repo_type="dataset",revision=cv22_rev),split,dur)
        out["cv22"]=dict(repo=CV22,discovered_revision=cv22_rev,license="CC0-1.0",raw_rows=len(cv),**summarize(cv,blocked))
    except Exception as exc:out["cv22"]=dict(repo=CV22,error_type=type(exc).__name__,error=str(exc)[:300])
    try:
        fleurs=[]
        for split,file in (("train","train.tsv"),("dev","dev.tsv"),("test","test.tsv")):
            fleurs+=parse_fleurs(hf_hub_download(FLEURS,f"data/ko_kr/{file}",repo_type="dataset",revision=FLEURS_REV),split)
        out["fleurs"]=dict(repo=FLEURS,revision=FLEURS_REV,license="CC-BY-4.0",raw_rows=len(fleurs),**summarize(fleurs,blocked))
    except Exception as exc:out["fleurs"]=dict(repo=FLEURS,revision=FLEURS_REV,error_type=type(exc).__name__,error=str(exc)[:300])
    if all("counts" not in out[k] for k in ("cv22","fleurs")):raise ValueError("All source surveys failed")
    out["scope"]="Metadata source survey only. CV22 revision is discovered and reported, not yet approved/pinned for training. Source failures are isolated. No audio/model metrics.";out["training_approved"]=False;return out
def selftest():
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as td:
        root=Path(td);dur=root/"d.tsv";dur.write_text("clip\tduration[ms]\na.mp3\t1200\n",encoding="utf-8");assert parse_durations(dur)["a.mp3"]==1200
        cv=root/"cv.tsv";cv.write_text("client_id\tpath\tsentence\ns1\ta.mp3\t가나다라마바사\n",encoding="utf-8");x=parse_cv(cv,"dev",{"a.mp3":1200});assert x[0]["role"]=="audit"
        fl=root/"fl.tsv";fl.write_text('1\tx.wav\t"원문\n둘째줄"\t가나다라마바사\tseg\t16000\tFEMALE\n',encoding="utf-8");y=parse_fleurs(fl,"train");assert len(y)==1 and y[0]["seconds"]==1
        rows=[]
        for role in ("cal","audit"):
            for i in range(40):
                n=(6,10,16,22)[i%4];rows.append(dict(id=f"{role}:{i}",text=chr(0xac00+i)+("가"*(n-1)),seconds=1.5,role=role,speaker_id=f"{role}{i%10}"))
        z=summarize(rows);assert z["counts"]["cal"]["3-8"]==10 and z["speaker_counts"]["audit"]==10
        assert summarize(rows,[x["text"] for x in rows])["counts"]["cal"]["3-8"]==0
        try:summarize(rows+[rows[0]])
        except ValueError:pass
        else:raise AssertionError("duplicate accepted")
    print("Short-source survey: CV/FLEURS malformed-quote recovery, durations, bins, blocking, speakers and duplicates passed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");p.add_argument("--root",type=Path);a=p.parse_args()
    if a.selftest:selftest()
    else:
        out=run(a.root);s=json.dumps(out,indent=2,allow_nan=False);(a.root/"short-source-survey.json").write_text(s);print("SHORT_SOURCE_SURVEY_BEGIN");print(s);print("SHORT_SOURCE_SURVEY_END")
