"""V31 bounded new-text scale-up with staged automatic audit."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
ROOT=Path("/kaggle/tmp/GPT-SoVITS")
OUT=Path("/kaggle/working/s1-synthetic-v31-workers")

def main():
    report={"code_sha":REQUEST["code_sha"],"status":"failed","stage":"mount","training_performed":False,"cfm_synthesis_performed":False,"source_run":45952006429}
    start=time.monotonic()
    OUT.mkdir(parents=True,exist_ok=False)
    profile=REQUEST["profile"]
    assert profile=="public-ko-synthetic-scale-v31-retry"
    report["profile"]=profile
    listen=Path("/kaggle/working/s1-synthetic-v31")
    listen.mkdir()
    try:
        def source(kernel,sha,cases,key):
            paths=[p for p in Path("/kaggle/input").rglob("s1-next-result.json") if kernel in p.parts]
            assert len(paths)==1
            r=json.loads(paths[0].read_text())
            assert r["code_sha"]==sha and r["status"]=="completed" and r[key]==cases and all(v==0 for v in r["workers"].values())
            return paths[0].parent
        kernel="gpt-sovits-s1-next-45952006429"
        assert REQUEST["source_kernel"]=="pymood1/"+kernel
        prior=source(kernel,"8edca921ad16e76c9786bcc1c43ad140a06534a2",432,"actual_cases")
        train=prior/"expanded-alignment/train";kt=prior/"expanded-alignment/ko_train"
        weights=prior/"expanded-alignment-workers"
        report["stage"]="clone"
        ROOT.mkdir(parents=True,exist_ok=False)
        subprocess.run(["git","init",str(ROOT)],check=True)
        subprocess.run(["git","-C",str(ROOT),"fetch","--depth","1","https://github.com/pymood1/GPT-SoVITS-improve.git",REQUEST["code_sha"]],check=True)
        subprocess.run(["git","-C",str(ROOT),"checkout","--detach","FETCH_HEAD"],check=True)
        assert subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()==REQUEST["code_sha"]
        env=dict(os.environ,HF_HOME="/kaggle/tmp/huggingface",TMPDIR="/kaggle/tmp",PYTHONUNBUFFERED="1",
                 PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/"GPT_SoVITS")]),
                 OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",NCCL_IB_DISABLE="1")
        report["stage"]="runtime_setup"
        setup_start=time.monotonic()
        setup=ROOT/"tools/colab_fast_setup.py"
        original=setup.read_bytes()
        try:
            setup.write_text(original.decode().replace("/content/","/kaggle/tmp/"),encoding="utf-8")
            subprocess.run([sys.executable,"-u",str(setup)],cwd=ROOT,env=env,check=True)
        finally:
            setup.write_bytes(original)
        shutil.rmtree("/kaggle/tmp/gpt_sovits_downloads",ignore_errors=True)
        report["setup_seconds"]=time.monotonic()-setup_start
        gpus=subprocess.check_output(["nvidia-smi","--query-gpu=name","--format=csv,noheader"],text=True).splitlines()
        assert len(gpus)==2 and all("T4" in x for x in gpus)
        report["gpu_count"]=2
        sys.path[:0]=[str(ROOT),str(ROOT/"GPT_SoVITS")]
        os.chdir(ROOT)
        report["stage"]="control_assets"
        from huggingface_hub import HfApi,hf_hub_download
        remote="lj1995/GPT-SoVITS"
        revision="8f8857563c040d542de108a2c18b0425abd6c9c5" 
        report["control_asset_revision"]=revision
        pretrained=ROOT/"GPT_SoVITS/pretrained_models"
        for relative in ("v2Pro/s2Gv2ProPlus.pth","sv/pretrained_eres2netv2w24s4ep4.ckpt"):
            cached=hf_hub_download(remote,relative,revision=revision)
            dest=pretrained/relative
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(cached,dest)
        import hashlib
        report["checkpoint_sha256"]={}
        for relative in ("s1v3.ckpt","v2Pro/s2Gv2ProPlus.pth","gsv-v5-pretrained/s2Gv5dev.pth","gsv-v5-pretrained/vocoder.pth"):
            with (pretrained/relative).open("rb") as f:
                report["checkpoint_sha256"][relative]=hashlib.file_digest(f,"sha256").hexdigest()
        report["stage"]="corpus"
        import tools.kaggle_s1_s2_acoustic_cfg as runner
        runner.OUT=OUT
        run_workers=runner.run_workers
        error_signature=runner.error_signature
        runner.ensure_frontend_resources(env)
        old24=source("gpt-sovits-s1-next-46107716436","27fc4a289f8a437665c9657e8d1743a0a4cf5979",320,"actual_cases")
        assert report["checkpoint_sha256"]==json.loads((old24/"s1-next-result.json").read_text())["checkpoint_sha256"]
        from tools.s1_synthetic_scale_v31 import prepare_plan,repair_plan,scale_gate,old_rows
        oldroot=source("gpt-sovits-s1-next-46582762591","0bf6dce581ab6d688eecdfa22b3a837a779ac279",1000,"actual_cases")
        old=oldroot/"s1-synthetic-v30"
        assert len(old_rows(old))==1000
        held=[prior/"expanded-alignment/ko_guard",old24/"ko-factorial-v24/ko",old/"validation"]
        report["stage"]="corpus"
        plan=listen/"new-text-plan.json"
        # The previous notebook completed at platform level and saved the plan,
        # although the research result failed before generation.
        candidates=[p for p in Path("/kaggle/input").rglob("s1-next-result.json") if "gpt-sovits-s1-next-46604688078" in p.parts]
        if len(candidates)==1:
            previous=json.loads(candidates[0].read_text())
            assert previous["code_sha"]=="43737deff4b3d62244217e475ee8070880186b0a" and previous["stage"]=="generation"
            archived=candidates[0].parent/"s1-synthetic-v31/new-text-plan.json"
        else:archived=None
        if archived is not None and archived.is_file():
            raw=json.loads(archived.read_text())
            assert raw["meta"]==previous["text_inventory"]
            report["reused_text_plan"]=True
        else:
            prepare_plan(old,held,plan);raw=json.loads(plan.read_text())
            report["reused_text_plan"]=False
        checked=repair_plan(raw,old,held)
        plan.write_text(json.dumps(checked,ensure_ascii=False))
        meta=checked["meta"];report["text_inventory"]=meta
        if meta["selected"]<2000:
            report["status"]="completed";report["stage"]="finished";report["training_blocked"]="Insufficient distinct licensed new text"
            return
        common=[sys.executable,"-u",str(ROOT/"tools/s1_synthetic_scale_v31.py"),"--old",str(old),"--train",str(old/"train"),
            "--validation",str(old/"validation"),"--heldout",*map(str,held),"--plan",str(plan),"--frontend-revision",REQUEST["code_sha"]]
        def workers(mode,extra):
            commands=[common+["--mode",mode,"--shard",str(i),"--output",str(listen/f"gpu{i}")]+extra for i in range(2)]
            run_workers(commands,[dict(env,CUDA_VISIBLE_DEVICES=str(i)) for i in range(2)],[mode+"0",mode+"1"],report)
        import site
        libs=[str(p) for folder in site.getsitepackages() for p in sorted(Path(folder).glob("nvidia/*/lib")) if p.is_dir()]
        libs.extend(str(p) for p in (Path("/usr/local/cuda/lib64"),Path("/usr/lib/x86_64-linux-gnu")) if p.is_dir())
        env["LD_LIBRARY_PATH"]=os.pathsep.join(dict.fromkeys(libs+[p for p in env.get("LD_LIBRARY_PATH","").split(os.pathsep) if p]))
        from tools.asr.fasterwhisper_asr import download_model
        download_model("large-v3")
        def score(stage):
            req={"language":"ko","cpu_threads":2,"references":[],"texts":[],"samples":[]}
            for i in range(2):
                local=json.loads((listen/f"gpu{i}"/(stage+"-scoring.json")).read_text())
                ro,to=len(req["references"]),len(req["texts"])
                req["references"]+=local["references"];req["texts"]+=local["texts"]
                req["samples"] += [dict(s,reference_index=s["reference_index"]+ro,text_index=s["text_index"]+to) for s in local["samples"]]
            path=OUT/(stage+"-request.json");path.write_text(json.dumps(req,ensure_ascii=False))
            asr=OUT/(stage+"-asr.json");sv=OUT/(stage+"-sv.json")
            commands=[[sys.executable,"-u",str(ROOT/"tools/score_s1_fp32_asr.py"),"--source",str(path),"--output",str(asr),"--backend","ct2","--expected-count",str(len(req["samples"]))],
                      [sys.executable,"-u",str(ROOT/"tools/score_s1_stack_waveforms.py"),str(path),"speaker",str(sv)]]
            run_workers(commands,[dict(env,CUDA_VISIBLE_DEVICES=str(i)) for i in range(2)],[stage+"-asr",stage+"-speaker"],report)
            a,b=json.loads(asr.read_text()),json.loads(sv.read_text())
            assert a["backend"]=="ct2_cuda_float32" and b["backend"]=="cuda_fp32"
            assert len(req["samples"])==len(a["scores"])==len(b["scores"])
            rows=[]
            for q,x,y in zip(req["samples"],a["scores"],b["scores"]):
                assert all(q[k]==x[k] for k in ("label","reference_index","text_index"))
                rows.append(dict(label=q["label"],reference_index=q["reference_index"],text_index=q["text_index"],
                    char_errors=x["char_errors"],char_count=x["char_count"],speaker_cosine=y["speaker_cosine"]))
            return rows
        # ~105 minutes for generation including audit; leave time for scoring/training within Actions cap.
        deadline=time.time()+max(0,6300-(time.monotonic()-start))
        accepted_stages=[];report["stages"]=[];total=1000
        for lo,hi in ((0,2000),(2000,5000),(5000,9000)):
            hi=min(hi,meta["selected"])
            if hi-lo<128 or time.time()>deadline:break
            report["stage"]="generation"
            workers("generate",["--start",str(lo),"--end",str(hi),"--deadline",str(deadline)])
            label=f"stage-{lo}"
            g=[json.loads((listen/f"gpu{i}"/(label+"-generation.json")).read_text()) for i in range(2)]
            report["stage"]="quality_screen"
            # Incomplete stages are saved but not used in this run's learning.
            if any(x["attempts"]!=x["planned"] for x in g):
                report["stages"].append(dict(start=lo,end=hi,generation=g,passed=False,reason="time_budget"))
                break
            gate=scale_gate(g,score(label));report["cfm_synthesis_performed"]=True
            report["stages"].append(dict(start=lo,end=hi,generation=g,**gate))
            if not gate["passed"]:break
            accepted_stages.append(lo);total+=gate["accepted"]
        report["usable_pseudo_rows"]=total
        report["actual_cases"]=1000+sum(s["generation"][i]["attempts"] for s in report["stages"] for i in range(2))
        report["expected_cases"]=1000+meta["selected"]
        if accepted_stages and time.monotonic()-start<8500:
            (listen/"pilot-audit-pass.json").write_text(json.dumps(dict(passed=True,accepted_stages=accepted_stages)))
            report["stage"]="training"
            workers("train",[])
            trained=[json.loads((listen/f"gpu{i}"/"training.json").read_text()) for i in range(2)]
            report["training_performed"]=any(t["updates"]>0 for t in trained)
            report["training"]=trained
            report["stage"]="validation"
            score("validation")
            from tools.s1_generalization_audit import recover_v30
            # Adapter uses the same V30 order, IDs, labels and 48-case manifest. Underlying
            # "real" label now means 1k MIXED control, not real-only.
            from tools.s1_synthetic_mixed_v30 import metric
            req=json.loads((OUT/"validation-request.json").read_text())
            asr=json.loads((OUT/"validation-asr.json").read_text());sv=json.loads((OUT/"validation-sv.json").read_text())
            validation={}
            for arm in ("stock","real","mixed"):
                rows=[dict(char_errors=x["char_errors"],char_count=x["char_count"],speaker_cosine=y["speaker_cosine"]) for x,y in zip(asr["scores"],sv["scores"]) if x["label"]==arm]
                validation[arm]=metric(rows)
            r=recover_v30(dict(profile="public-ko-synthetic-mixed-v30",status="completed",training_performed=True,training=trained,validation=validation),req,asr,sv)
            r["arms"]["mixed_1k"]=r["arms"].pop("real");r["arms"]["mixed_expanded"]=r["arms"].pop("mixed")
            r["paired"]["mixed_1k"]=r["paired"].pop("real")
            r["scope"]="V30 reused validation, single seed, 1k mixed vs expanded mixed; not locked OOD test"
            report["generalization"]=r
            report["matched_token_budget"]=abs(trained[0]["tokens"]-trained[1]["tokens"])/max(1,trained[0]["tokens"])<=.02
            report["arm_mapping"]={"real":"mixed_1k","mixed":"mixed_expanded"}
        else:report["training_blocked"]="No accepted new-text stage or insufficient remaining budget"
        report["status"]="completed";report["stage"]="finished"
        report["caveats"]="Text-only external pseudo labels, no new real audio, Tatoeba provenance retained; automatic subset gates only. V30 validation reused, head-only diagnostic, no independent ASR/listening or release."
    except Exception as exc:
        report["error_type"]=type(exc).__name__
        import traceback
        (OUT/"private-error.log").write_text(traceback.format_exc(),encoding="utf-8")
        if "error_signature" in locals():report.setdefault("diagnostics",{})["parent"]=error_signature(OUT/"private-error.log")
    finally:
        report["seconds"]=round(time.monotonic()-start,3)
        Path("/kaggle/working/s1-next-result.json").write_text(json.dumps(report,allow_nan=False,indent=2))
        print("V31 staged scale",report["status"],report.get("actual_cases",0),flush=True)

if __name__=="__main__":main()
