"""Single source of truth for S1 Kaggle pilot routing, stdlib only.

A GPU request must still be a pinned explicit request commit. Read-only
observation/recovery never enters the GPU launcher. Unknown profiles fail closed.
"""
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
KERNEL=re.compile(r"pymood1/gpt-sovits-s1-next-[0-9]{1,18}")
SHA=re.compile(r"[0-9a-f]{40}")
MASK_OPERATOR='public-ko-stock-v5dev-sdpa-mask-operator'

def match(regex,value):
    return isinstance(value,str) and regex.fullmatch(value) is not None

def load():
    data=json.loads((ROOT/"tools/s1_pilot_profiles.json").read_text())
    for profile,spec in data.items():
        if not re.fullmatch(r"public-[a-z0-9-]+",profile):
            raise ValueError("Invalid profile")
        if set(spec)!={"source_kernel","launcher","timeout_seconds","extra_sources","analysis"}:
            raise ValueError("Invalid profile fields")
        allowed_v1=(profile=="public-ko-seoul-release-v1-benchmark-v44" and
                    spec["extra_sources"].count("pymood1/gpt-sovits-research-45733209444")==1)
        if profile == MASK_OPERATOR:
            if (spec["source_kernel"] is not None or spec["extra_sources"] != []
                or spec["timeout_seconds"] != 300 or spec["analysis"] is not None
                or spec["launcher"] != "tools/kaggle_s1_sdpa_mask_operator.py"):
                raise ValueError("Invalid data-free SDPA profile")
        elif not match(KERNEL,spec["source_kernel"]) or any(not match(KERNEL,x) and not (
                allowed_v1 and x=="pymood1/gpt-sovits-research-45733209444") for x in spec["extra_sources"]):
            raise ValueError("Invalid kernel")
        if len(set([spec["source_kernel"]]+spec["extra_sources"]))!=1+len(spec["extra_sources"]):
            raise ValueError("Duplicate kernel")
        if not re.fullmatch(r"tools/kaggle_s1_[a-z0-9_]+[.]py",spec["launcher"]) or not (ROOT/spec["launcher"]).is_file():
            raise ValueError("Missing launcher")
        if type(spec["timeout_seconds"]) is not int or not 0<spec["timeout_seconds"]<=14400:
            raise ValueError("Invalid bounded timeout")
        if spec["analysis"] not in (None,"screening"):
            raise ValueError("Invalid analysis")
    return data

def validate(req,parent):
    if not match(SHA,req.get("code_sha")) or req["code_sha"]!=parent:
        raise ValueError("Request must pin immediate parent")
    profile=req.get("profile")
    source=req.get("source_kernel")
    common={"code_sha","profile","source_kernel"}
    if profile=="public-fleurs-ko-observe":
        if set(req)!=common or not match(KERNEL,source):raise ValueError("Invalid observation")
        return True,False
    if profile in ("public-ko-v51-neutral-pitch-recover","public-ko-v52-voiced-neutral-recover","public-ko-v53-zeroth-panel-recover"):
        if set(req)!=common|{"expected_result_sha"} or source!="pymood1/gpt-sovits-s1-next-45952006429" or req.get("expected_result_sha")!="8edca921ad16e76c9786bcc1c43ad140a06534a2":
            raise ValueError("Invalid pinned neutral pitch recovery")
        return True,True
    if profile in ("public-ko-v47-listen-audit-recover","public-ko-v48-local-pitch-recover","public-ko-v49-guarded-pitch-recover"):
        if set(req)!=common|{"expected_result_sha"} or source!="pymood1/gpt-sovits-s1-next-45840975381" or req.get("expected_result_sha")!="44b7d4787507da12b710c5d088d0299c2487ce32":
            raise ValueError("Invalid pinned matched listening audit")
        return True,True
    if profile=="public-ko-v32-asr-recover":
        if set(req)!=common|{"expected_result_sha"} or source!="pymood1/gpt-sovits-s1-next-46918187088" or req.get("expected_result_sha")!="b5127ab84f313065bae51646a38d49c015059a85":
            raise ValueError("Invalid pinned V32 ASR recovery")
        return True,True
    if profile=="public-ko-v30-generalization-recover":
        if set(req)!=common|{"expected_result_sha"} or source!="pymood1/gpt-sovits-s1-next-46582762591" or req.get("expected_result_sha")!="0bf6dce581ab6d688eecdfa22b3a837a779ac279":
            raise ValueError("Invalid pinned V30 recovery")
        return True,True
    if profile in ("public-ko-cv22-short-real-inventory-recover","public-ko-v35-feasibility-recover","public-ko-v36-feasibility-recover","public-ko-v37-feasibility-recover","public-ko-v39-seoul-feasibility-recover","public-ko-v45-seoul-polarity-recover"):
        if set(req)!=common|{"expected_result_sha"} or source!="pymood1/gpt-sovits-s1-next-46639424243" or req.get("expected_result_sha")!="d77f2f4971c3e72f98707b14cb4aa35416c8382c":
            raise ValueError("Invalid pinned CV22 short-real inventory recovery")
        return True,True
    if profile=="public-ko-short-source-survey-recover":
        if set(req)!=common|{"expected_result_sha"} or source!="pymood1/gpt-sovits-s1-next-46639424243" or req.get("expected_result_sha")!="d77f2f4971c3e72f98707b14cb4aa35416c8382c":
            raise ValueError("Invalid pinned short-source survey recovery")
        return True,True
    if profile=="public-ko-cv17-short-real-inventory-recover":
        if set(req)!=common|{"expected_result_sha"} or source!="pymood1/gpt-sovits-s1-next-46639424243" or req.get("expected_result_sha")!="d77f2f4971c3e72f98707b14cb4aa35416c8382c":
            raise ValueError("Invalid pinned CV17 inventory recovery")
        return True,True
    if profile=="public-ko-short-real-inventory-recover":
        if set(req)!=common|{"expected_result_sha"} or source!="pymood1/gpt-sovits-s1-next-46639424243" or req.get("expected_result_sha")!="d77f2f4971c3e72f98707b14cb4aa35416c8382c":
            raise ValueError("Invalid pinned short-real inventory recovery")
        return True,True
    if profile=="public-ko-v31-audit-recover":
        if set(req)!=common|{"expected_result_sha"} or source!="pymood1/gpt-sovits-s1-next-46639424243" or req.get("expected_result_sha")!="d77f2f4971c3e72f98707b14cb4aa35416c8382c":
            raise ValueError("Invalid pinned V31 recovery")
        return True,True
    if profile=="public-ko-stock-v5dev-sdpa-mask-native-recover":
        if set(req)!=common|{"expected_result_sha"} or source!="pymood1/gpt-sovits-s1-next-47746448737" or req.get("expected_result_sha")!="63edebb263ea8efdb7acba0516807520b32ef10d":
            raise ValueError("Invalid pinned native mask recovery")
        return True,True
    if profile=="public-fleurs-ko-recover":
        if set(req)!=common|{"expected_result_sha"} or not match(KERNEL,source) or not match(SHA,req.get("expected_result_sha")):
            raise ValueError("Invalid recovery")
        return True,True
    if not isinstance(profile,str):raise ValueError("Invalid profile")
    spec=load().get(profile)
    if profile == MASK_OPERATOR:
        if not spec or set(req)!=common or source is not None:
            raise ValueError("SDPA operator cannot mount any kernel")
        return False,False
    if not spec or set(req)!=common or source!=spec["source_kernel"]:
        raise ValueError("Unknown profile or mismatched source")
    return False,False

def pilot(req):
    observe,_=validate(req,req.get("code_sha"))
    if observe:raise ValueError("Read-only request cannot launch GPU")
    return load()[req["profile"]]

def selftest():
    data=load()
    for p,s in data.items():
        req=dict(code_sha="a"*40,profile=p,source_kernel=s["source_kernel"])
        assert validate(req,"a"*40)==(False,False)
        assert pilot(req)==s
        try:validate(dict(req,source_kernel="pymood1/gpt-sovits-s1-next-1"),"a"*40)
        except ValueError:pass
        else:raise AssertionError("Wrong source accepted")
    for profile,expected in (("public-ko-factorial-v26",["45990209360","46006831134","46107716436","46177409316"]),("public-ko-replay-v27",["46107716436"])):
        assert [s.rsplit("-",1)[-1] for s in data[profile]["extra_sources"]]==expected
    req=dict(code_sha="a"*40,profile="public-fleurs-ko-observe",source_kernel="pymood1/gpt-sovits-s1-next-1")
    assert validate(req,"a"*40)==(True,False)
    assert validate(dict(req,profile="public-fleurs-ko-recover",expected_result_sha="b"*40),"a"*40)==(True,True)
    for bad in (dict(req,profile="unknown"),dict(req,extra=True),dict(req,source_kernel="other/private"),dict(req,code_sha="b"*40)):
        try:validate(bad,"a"*40)
        except ValueError:pass
        else:raise AssertionError("Invalid request accepted")
    try:pilot(req)
    except ValueError:pass
    else:raise AssertionError("Observer reached GPU launcher")
    print(f"S1 pilot registry: {len(data)} profiles, pinned sources and read-only guards passed")

if __name__=="__main__":selftest()
