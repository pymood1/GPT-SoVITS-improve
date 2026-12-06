"""Check real v5dev prompt preparation against a resident CPU prototype."""
import argparse
import ast
import json
import statistics
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from bench_stock_v5dev_reference_encoder_cpu import make_native_reference, equal_fp32_bits, check
from stock_v5dev_prompt_reference_cpu import CPUPromptReferenceMemo


def native_prompt_runner(source):
    text = source.read_text()
    tree = ast.parse(text)
    fn, = [x for x in ast.walk(tree) if isinstance(x, ast.FunctionDef)
           and x.name == "using_vocoder_synthesis"]
    stmts = fn.body
    begin, = [i for i,s in enumerate(stmts) if isinstance(s, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == "prompt_semantic_tokens"
                      for t in s.targets)]
    end, = [i for i,s in enumerate(stmts) if isinstance(s, ast.Assign)
            and any(isinstance(t, ast.Tuple)
                    and [n.id for n in t.elts if isinstance(n, ast.Name)] == ["fea_ref", "ge"]
                    for t in s.targets)]
    lines = text.splitlines()
    block = "\n".join(lines[stmts[begin].lineno-1:stmts[end].end_lineno])
    code = "def baseline(self):\n"+textwrap.indent(textwrap.dedent(block),"    ")+"\n    return fea_ref, ge\n"
    ns = {"torch": torch}
    exec(compile(code,str(source),"exec"), ns)
    return ns["baseline"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tts_source", type=Path)
    args = p.parse_args()
    baseline = native_prompt_runner(args.tts_source)
    torch.set_num_threads(2)
    torch.manual_seed(4379)
    model = make_native_reference(args.root.resolve())
    model.quantizer.vq.layers[0]._codebook.embed.normal_(0,.1)
    phones = [3, 23, 12, 51, 2, 39, 4, 5, 23, 41]
    raw = torch.randn(1,1025,150)
    prompt = {"prompt_semantic": torch.randint(1024, (75,)), "phones": phones,
              "refer_spec": [(raw, None)]}
    engine = SimpleNamespace(prompt_cache=prompt, configs=SimpleNamespace(device="cpu"),
                             precision=torch.float32,vits_model=model)
    memo = CPUPromptReferenceMemo()
    cases = {}
    measured, orig = [], []

    def run(name, hits, *, timed=False, exact=True):
        prev = memo.hits
        rng = torch.random.get_rng_state()
        start = time.perf_counter_ns()
        actual = memo.get(engine.vits_model, prompt)
        elapsed = (time.perf_counter_ns()-start)/1e6
        check(memo.hits-prev==int(hits), name+" hit policy")
        start = time.perf_counter_ns()
        expected = baseline(engine)
        stock = (time.perf_counter_ns()-start)/1e6
        if exact:
            check(all(equal_fp32_bits(a,b) for a,b in zip(actual,expected)),name+" features")
            check(torch.equal(rng,torch.random.get_rng_state()), name+" RNG")
        if timed:
            measured.append(elapsed)
            orig.append(stock)
        cases[name] = "hit" if hits else "miss"
        return actual

    with torch.no_grad():
        run("cold", False)
        for _ in range(12):
            run("warm with native fresh views", True, timed=True)
        prompt["phones"] = phones.copy()
        run("same phone values in fresh list", True)
        prompt["phones"][0] = 4
        run("phone list mutation", False)
        run("phone mutation stabilized", True)
        prompt["prompt_semantic"][0] = 3
        run("versioned semantic mutation", False)
        prompt["refer_spec"] = [(raw, torch.tensor([]))]
        run("irrelevant secondary tuple field", True)
        raw.mul_(.93)
        run("versioned spectrum mutation", False)
        prompt["refer_spec"] = [(raw.clone(), None)]
        run("same bytes new spectrum identity", False)
        prompt["refer_spec"] = [raw]
        run("bare tensor spectrum", False)
        pair = run("defensive feature clones", True)
        for t in pair:
            t.zero_()
        run("cloned output does not poison cache", True)
        with torch.inference_mode():
            run("inference mode bypass", False)
        run("return to no_grad after bypass", False)
        engine.vits_model = make_native_reference(args.root.resolve())
        engine.vits_model.quantizer.vq.layers[0]._codebook.embed.normal_(0,.1)
        run("reloaded model miss", False)
        run("reloaded model warm", True)
        memo.clear()
        run("explicit clear", False)

    print(json.dumps({"torch":torch.__version__,"cases":cases,
                      "warm_exact_pairs":len(measured),
                      "cpu_reference_direct_p50_ms":statistics.median(orig),
                      "cpu_reference_cache_p50_ms":statistics.median(measured),
                      "scope":"Native prompt input and reference encoder, synthetic weights and inputs. No PCM."},
                     indent=2))


if __name__ == "__main__":
    main()
