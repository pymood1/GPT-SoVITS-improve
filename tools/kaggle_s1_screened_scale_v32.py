"""V32 one-allocation screened pseudo expansion and matched evaluation."""
import json,os,shutil,subprocess,sys,time
from collections import Counter
from pathlib import Path
ROOT=Path("/kaggle/tmp/GPT-SoVITS");OUT=Path("/kaggle/working/s1-screened-v32-workers")
def main():
    report={"code_sha":REQUEST["code_sha"],"status":"failed","stage":"mount","training_performed":False,"cfm_synthesis_performed":False,"source_run":46582762591}
    start=time.monotonic();OUT.mkdir(parents=True,exist_ok=False);profile=REQUEST["profile"];assert profile=="public-ko-screened-scale-v32";report["profile"]=profile
    listen=Path("/kaggle/working/s1-screened-v32");listen.mkdir()
    try:
        def source(kernel,sha,cases):
            paths=[p for p in Path("/kaggle/input").rglob("s1-next-result.json") if kernel in p.parts]
            if len(paths)!=1:raise ValueError("Pinned source missing/ambiguous: "+kernel)
            r=json.loads(paths[0].read_text())
            if r["code_sha"]!=sha or r["status"]!="completed" or r.get("actual_cases")!=cases or any(v!=0 for v in r.get("workers",{}).values()):raise ValueError("Pinned source identity mismatch: "+kernel)
            return paths[0].parent
        assert REQUEST["source_kernel"]=="pymood1/gpt-sovits-s1-next-46582762591"
        oldroot=source("gpt-sovits-s1-next-46582762591","0bf6dce581ab6d688eecdfa22b3a837a779ac279",1000)
        v31root=source("gpt-sovits-s1-next-46639424243","d77f2f4971c3e72f98707b14cb4aa35416c8382c",3000)
        v17=source("gpt-sovits-s1-next-45952006429","8edca921ad16e76c9786bcc1c43ad140a06534a2",432)
        v24=source("gpt-sovits-s1-next-46107716436","27fc4a289f8a437665c9657e8d1743a0a4cf5979",320)
        old=oldroot/"s1-synthetic-v30";v31=v31root/"s1-synthetic-v31";report["stage"]="clone";ROOT.mkdir(parents=True,exist_ok=False)
        subprocess.run(["git","init",str(ROOT)],check=True);subprocess.run(["git","-C",str(ROOT),"fetch","--depth","1","https://github.com/pymood1/GPT-SoVITS-improve.git",REQUEST["code_sha"]],check=True)
        subprocess.run(["git","-C",str(ROOT),"checkout","--detach","FETCH_HEAD"],check=True)
        if subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()!=REQUEST["code_sha"]:raise ValueError("Code pin mismatch")
        env=dict(os.environ,HF_HOME="/kaggle/tmp/huggingface",TMPDIR="/kaggle/tmp",PYTHONUNBUFFERED="1",PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/"GPT_SoVITS")]),OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",NCCL_IB_DISABLE="1")
        report["stage"]="runtime_setup";setup_start=time.monotonic();setup=ROOT/"tools/colab_fast_setup.py";original=setup.read_bytes()
        try:
            setup.write_text(original.decode().replace("/content/","/kaggle/tmp/"),encoding="utf-8");subprocess.run([sys.executable,"-u",str(setup)],cwd=ROOT,env=env,check=True)
        finally:setup.write_bytes(original)
        shutil.rmtree("/kaggle/tmp/gpt_sovits_downloads",ignore_errors=True);report["setup_seconds"]=time.monotonic()-setup_start
        gpus=subprocess.check_output(["nvidia-smi","--query-gpu=name","--format=csv,noheader"],text=True).splitlines()
        if len(gpus)!=2 or not all("T4" in x for x in gpus):raise ValueError("Expected two T4 GPUs")
        report["gpu_count"]=2;sys.path[:0]=[str(ROOT),str(ROOT/"GPT_SoVITS")];os.chdir(ROOT);report["stage"]="control_assets"
        from huggingface_hub import hf_hub_download
        remote="lj1995/GPT-SoVITS";revision="8f8857563c040d542de108a2c18b0425abd6c9c5";report["control_asset_revision"]=revision;pretrained=ROOT/"GPT_SoVITS/pretrained_models"
        for relative in ("v2Pro/s2Gv2ProPlus.pth","sv/pretrained_eres2netv2w24s4ep4.ckpt"):
            cached=hf_hub_download(remote,relative,revision=revision);dest=pretrained/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(cached,dest)
        import hashlib
        report["checkpoint_sha256"]={}
        for relative in ("s1v3.ckpt","v2Pro/s2Gv2ProPlus.pth","gsv-v5-pretrained/s2Gv5dev.pth","gsv-v5-pretrained/vocoder.pth"):
            with (pretrained/relative).open("rb") as f:report["checkpoint_sha256"][relative]=hashlib.file_digest(f,"sha256").hexdigest()
        if report["checkpoint_sha256"]!=json.loads((v24/"s1-next-result.json").read_text())["checkpoint_sha256"]:raise ValueError("Control asset drift")
        import tools.kaggle_s1_s2_acoustic_cfg as runner
        runner.OUT=OUT;run_workers=runner.run_workers;error_signature=runner.error_signature;runner.ensure_frontend_resources(env)
        import site
        libs=[str(p) for folder in site.getsitepackages() for p in sorted(Path(folder).glob("nvidia/*/lib")) if p.is_dir()]
        libs.extend(str(p) for p in (Path("/usr/local/cuda/lib64"),Path("/usr/lib/x86_64-linux-gnu")) if p.is_dir())
        env["LD_LIBRARY_PATH"]=os.pathsep.join(dict.fromkeys(libs+[p for p in env.get("LD_LIBRARY_PATH","").split(os.pathsep) if p]))
        report["stage"]="cv22_prepare";meta=listen/"private-meta";meta.mkdir()
        for src,dst in [(old/"train/manifest.json",meta/"v30-train.json"),(old/"validation/manifest.json",meta/"v30-validation.json"),
          (v17/"expanded-alignment/ko_train/manifest.json",meta/"v17-train.json"),(v17/"expanded-alignment/ko_guard/manifest.json",meta/"v17-guard.json"),
          (v24/"ko-factorial-v24/ko/manifest.json",meta/"v24-ko.json"),(v31/"new-text-plan.json",meta/"v31-plan.json")]:shutil.copyfile(src,dst)
        from tools.s1_cv22_short_real_inventory import REPO as CVREPO,REVISION as CVREV,parse_durations,parse_tsv,blocked_from_private,select
        dur=parse_durations(hf_hub_download(CVREPO,"transcript/ko/clip_durations.tsv",repo_type="dataset",revision=CVREV));cvrows=[]
        for split in ("train","dev","test"):cvrows+=parse_tsv(hf_hub_download(CVREPO,f"transcript/ko/{split}.tsv",repo_type="dataset",revision=CVREV),split,dur)
        cvmeta,cal,aud=select(cvrows,blocked_from_private(meta));expected=(260,40,70,65,97,17,25,22)
        got=(cvmeta["calibration"]["rows"],cvmeta["calibration"]["speakers"],cvmeta["calibration"]["bins"]["3-8"],cvmeta["calibration"]["bins"]["9-12"],cvmeta["audit"]["rows"],cvmeta["audit"]["speakers"],cvmeta["audit"]["bins"]["3-8"],cvmeta["audit"]["bins"]["9-12"])
        if not cvmeta["metadata_floor_met"] or got!=expected:raise ValueError("Pinned CV22 metadata selection drift")
        selection=[dict(x,role="cal") for x in cal]+[dict(x,role="audit") for x in aud]
        if not shutil.which("ffmpeg"):subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check","imageio-ffmpeg"],check=True)
        from tools.s1_cv22_audio_preflight import download,audit as audio_audit,decode_mp3
        audio=download(selection);audio_report=audio_audit(selection,audio)
        if not audio_report["audio_floor_met"] or audio_report["accepted"]!=357:raise ValueError("Pinned CV22 audio gate failed")
        report["cv22"]=dict(metadata=cvmeta,audio=audio_report);import soundfile as sf
        wavdir=listen/"cv22";wavdir.mkdir();private_selection=[]
        for i,item in enumerate(selection):
            wav=wavdir/f"case-{i:03}.wav";sf.write(wav,decode_mp3(audio[item["clip"]]),16000,subtype="FLOAT");private_selection.append(dict(case=i,role=item["role"],text=item["text"],path=str(wav)))
        del audio;selection_path=listen/"cv22-selection.json";selection_path.write_text(json.dumps(private_selection,ensure_ascii=False));report["stage"]="archive_validate"
        from tools.s1_synthetic_dataset import text_sha
        archived=[]
        for i in range(2):archived.extend(json.loads(x) for x in (v31/f"gpu{i}/stage-0-rows.jsonl").read_text().splitlines())
        if len(archived)!=2000 or sum(x["status"]=="structurally_valid" for x in archived)!=1981:raise ValueError("V31 row archive mismatch")
        plan=json.loads((v31/"new-text-plan.json").read_text());textmap={x["id"]:x["text"] for x in plan["targets"]}
        if len(textmap)!=9000:raise ValueError("V31 plan mismatch")
        verify=listen/"pseudo-verify.jsonl"
        with verify.open("w") as f:
            for row in archived:
                text=textmap.get(row["target_id"])
                if text is None or text_sha(text)!=row["target_text_sha256"]:raise ValueError("V31 text identity mismatch")
                f.write(json.dumps(dict(target_id=row["target_id"],text=text,target_phones=row["target_phones"]),ensure_ascii=False)+"\\n")
        worker=ROOT/"tools/s1_screened_scale_v32.py"
        def workers(mode,extra):
            commands=[[sys.executable,"-u",str(worker),"--mode",mode,"--shard",str(i),"--output",str(listen/f"gpu{i}"),"--frontend-revision",REQUEST["code_sha"],*extra] for i in range(2)]
            run_workers(commands,[dict(env,CUDA_VISIBLE_DEVICES=str(i)) for i in range(2)],[mode+"0",mode+"1"],report)
        report["stage"]="real_token_calibration";workers("real-counts",["--selection",str(selection_path),"--pseudo-verify",str(verify)])
        real=[];verified=0;worker_assets=None
        for i in range(2):
            x=json.loads((listen/f"gpu{i}/real-counts.json").read_text());real+=x["rows"];verified+=x["pseudo_frontend_verified"];worker_assets=worker_assets or x["assets"]
            if x["assets"]!=worker_assets:raise ValueError("Worker asset mismatch")
        if len(real)!=357 or len({x["case"] for x in real})!=357 or verified!=2000:raise ValueError("Real/pseudo frontend verification incomplete")
        from tools.s1_real_token_fence import fit,validate_real_audit
        calibration=[x for x in real if x["role"]=="cal"];real_audit_rows=[x for x in real if x["role"]=="audit"]
        try:fence=fit(calibration)
        except ValueError as exc:report["token_fence"]=dict(passed=False,error=str(exc));report["training_blocked"]="Real calibration support failed";report["status"]="completed";report["stage"]="finished";return
        real_audit=validate_real_audit(fence,real_audit_rows);report["token_fence"]=dict(fence=fence,real_audit=real_audit,frontend_phones_verified=True,ssl_tokens_verified=True)
        if not real_audit["passed"]:report["training_blocked"]="Independent real token-fence audit failed";report["status"]="completed";report["stage"]="finished";return
        from tools.s1_screened_scale_v32 import screen_archive,screen_gate,audit_plan,waveform_gate
        accepted,rejected,screen=screen_archive(archived,fence);screen["passed"]=screen_gate(real_audit,screen);report["pseudo_screen"]=screen
        if not screen["passed"]:report["training_blocked"]="Screened pseudo retention/diversity gate failed";report["status"]="completed";report["stage"]="finished";return
        screened=listen/"screened-rows.jsonl"
        with screened.open("w") as f:
            for row,_ in accepted:f.write(json.dumps(row,ensure_ascii=False)+"\\n")
        acc_audit,rej_audit=audit_plan(accepted,rejected);ap=listen/"audit-plan.jsonl";report["audit_plan"]=dict(accepted=len(acc_audit),rejected=len(rej_audit),accepted_bands=dict(Counter(z["band"] for _,z in acc_audit)),rejected_reasons=dict(Counter(z["reason"] for _,z in rej_audit)))
        with ap.open("w") as f:
            for label,items in (("accepted",acc_audit),("rejected",rej_audit)):
                for row,z in items:f.write(json.dumps(dict(label=label,text=textmap[row["target_id"]],row=row,band=z["band"],reason=z["reason"]),ensure_ascii=False)+"\\n")
        report["stage"]="screen_waveform_audit";workers("audit",["--audit-plan",str(ap),"--train",str(old/"train")]);report["cfm_synthesis_performed"]=True
        from tools.asr.fasterwhisper_asr import download_model
        download_model("large-v3")
        def score(stage):
            req={"language":"ko","cpu_threads":2,"references":[],"texts":[],"samples":[]}
            for i in range(2):
                local=json.loads((listen/f"gpu{i}"/(stage+"-scoring.json")).read_text());ro,to=len(req["references"]),len(req["texts"]);req["references"]+=local["references"];req["texts"]+=local["texts"]
                req["samples"] += [dict(s,reference_index=s["reference_index"]+ro,text_index=s["text_index"]+to) for s in local["samples"]]
            path=OUT/(stage+"-request.json");path.write_text(json.dumps(req,ensure_ascii=False));asr=OUT/(stage+"-asr.json");sv=OUT/(stage+"-sv.json")
            commands=[[sys.executable,"-u",str(ROOT/"tools/score_s1_fp32_asr.py"),"--source",str(path),"--output",str(asr),"--backend","ct2","--expected-count",str(len(req["samples"]))],[sys.executable,"-u",str(ROOT/"tools/score_s1_stack_waveforms.py"),str(path),"speaker",str(sv)]]
            run_workers(commands,[dict(env,CUDA_VISIBLE_DEVICES=str(i)) for i in range(2)],[stage+"-asr",stage+"-speaker"],report)
            aa,ss=json.loads(asr.read_text()),json.loads(sv.read_text())
            if aa["backend"]!="ct2_cuda_float32" or ss["backend"]!="cuda_fp32" or len(aa["scores"])!=len(req["samples"]) or len(ss["scores"])!=len(req["samples"]):raise ValueError("Scoring incomplete")
            rows=[]
            for q,x,y in zip(req["samples"],aa["scores"],ss["scores"]):
                if any(q[k]!=x[k] for k in ("label","reference_index","text_index")):raise ValueError("ASR identity mismatch")
                rows.append(dict(label=q["label"],reference_index=q["reference_index"],text_index=q["text_index"],char_errors=x["char_errors"],char_count=x["char_count"],speaker_cosine=y["speaker_cosine"]))
            return rows
        scored=score("screen-audit");wave=waveform_gate(scored);report["waveform_gate"]=wave;rejected_scores=[x for x in scored if x["label"]=="rejected"]
        if rejected_scores:
            chars=sum(x["char_count"] for x in rejected_scores);report["rejected_diagnostic"]=dict(cases=len(rejected_scores),cer=sum(x["char_errors"] for x in rejected_scores)/chars,sv=sum(x["speaker_cosine"] for x in rejected_scores)/len(rejected_scores),catastrophic=sum(x["char_errors"]/x["char_count"]>=.5 for x in rejected_scores))
        try:
            sec=OUT/"screen-audit-xlsr.json";log=OUT/"private-xlsr-error.log"
            with log.open("w") as err:p=subprocess.run([sys.executable,"-u",str(ROOT/"tools/score_s1_xlsr_asr.py"),"--source",str(OUT/"screen-audit-request.json"),"--output",str(sec),"--label","accepted"],cwd=ROOT,env=dict(env,CUDA_VISIBLE_DEVICES="0"),stderr=err,timeout=900)
            if p.returncode==0 and sec.is_file():
                x=json.loads(sec.read_text());report["secondary_asr"]=dict(available=True,backend=x["backend"],model=x["model"],revision=x["revision"],aggregate=x["aggregate"])
            else:report["secondary_asr"]=dict(available=False,error_type="subprocess_failure")
        except Exception as exc:report["secondary_asr"]=dict(available=False,error_type=type(exc).__name__)
        if not wave["passed"]:report["training_blocked"]="Accepted pseudo waveform quality gate failed";report["status"]="completed";report["stage"]="finished";return
        if time.monotonic()-start>7200:report["training_blocked"]="Insufficient bounded runtime remaining";report["status"]="completed";report["stage"]="finished";return
        report["stage"]="training";workers("train",["--old",str(old),"--validation",str(old/"validation"),"--screened",str(screened)])
        trained=[json.loads((listen/f"gpu{i}/training.json").read_text()) for i in range(2)];report["training"]=trained;report["training_performed"]=any(x["updates"]>0 for x in trained)
        if not all(x["guard_pass"] for x in trained):raise ValueError("Post-training guard failed")
        matched=abs(trained[0]["tokens"]-trained[1]["tokens"])/max(1,trained[0]["tokens"])<=.02;fractions=[x["pseudo_tokens"]/max(1,x["tokens"]) for x in trained];report["matched_token_budget"]=matched;report["pseudo_fractions"]=fractions
        report["stage"]="validation";vrows=score("validation")
        from tools.s1_synthetic_mixed_v30 import metric
        validation={arm:metric([x for x in vrows if x["label"]==arm]) for arm in ("stock","real","mixed")};report["validation"]=validation
        from tools.s1_generalization_audit import recover_v30
        fake=dict(profile="public-ko-synthetic-mixed-v30",status="completed",training_performed=True,training=trained,validation=validation)
        gen=recover_v30(fake,json.loads((OUT/"validation-request.json").read_text()),json.loads((OUT/"validation-asr.json").read_text()),json.loads((OUT/"validation-sv.json").read_text()))
        gen["arms"]["mixed_1k_control"]=gen["arms"].pop("real");gen["arms"]["screened_expanded"]=gen["arms"].pop("mixed");gen["paired"]["mixed_1k_control"]=gen["paired"].pop("real")
        gen["scope"]="V30 unseen-speaker validation; screened expanded vs matched 1k mixed control, one seed; not production/locked cross-domain proof";report["generalization"]=gen;paired=gen["paired"]["mixed_1k_control"]
        report["eligible_for_listening"]=bool(matched and all(.45<=x<=.55 for x in fractions) and validation["mixed"]["cer"]<=validation["real"]["cer"]+.005 and validation["mixed"]["sv"]>=validation["real"]["sv"]-.005 and paired["new_catastrophic_cases"]==0 and paired["max_speaker_cer_regression"]<=.03)
        report["actual_cases"]=2000;report["expected_cases"]=2000;report["status"]="completed";report["stage"]="finished";report["caveats"]="Research-only one-seed head pilot. CV22 real calibration/audit speaker-disjoint/pinned; pseudo fence never fits on pseudo. Whisper+SV primary, XLS-R secondary. No human listening, production promotion or 10k generation."
    except Exception as exc:
        report["error_type"]=type(exc).__name__;import traceback;(OUT/"private-error.log").write_text(traceback.format_exc(),encoding="utf-8")
        if "error_signature" in locals():report.setdefault("diagnostics",{})["parent"]=error_signature(OUT/"private-error.log")
    finally:
        report["seconds"]=round(time.monotonic()-start,3);Path("/kaggle/working/s1-next-result.json").write_text(json.dumps(report,allow_nan=False,indent=2));print("V32 screened scale",report["status"],report.get("actual_cases",0),flush=True)
if __name__=="__main__":main()
