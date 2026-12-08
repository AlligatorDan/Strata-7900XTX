"""Fetch step of the engine commit KB: public GitHub REST (commits, releases, tags) and search (merged PRs) into ./raw/*.json.
Needs the GitHub CLI logged in (read-only public data).  Cached: a file already in raw/ is not fetched again.
fetch2.py and fetch3.py add more repositories and queries (they reuse the helpers of this file).  Run: python fetch.py"""
import subprocess, json, os, sys, time, urllib.parse, shutil
if any(a in ("-h", "--help") for a in sys.argv[1:]):
    print(__doc__); sys.exit(0)
GH=shutil.which("gh") or "gh"
RAW="raw"
SINCE="2026-06-01"
def gh(args):
    r=subprocess.run([GH,"api"]+args,capture_output=True,text=True,encoding="utf-8")
    return r.returncode,r.stdout,r.stderr
def cached(name,args):
    p=os.path.join(RAW,name)
    if os.path.exists(p):
        return open(p,encoding="utf-8").read()
    for i in range(4):
        rc,o,e=gh(args)
        if rc==0:
            open(p,"w",encoding="utf-8").write(o); return o
        if "rate limit" in e.lower() or "403" in e:
            print("ratelimit, sleep 65",e[:100]); time.sleep(65); continue
        print("ERR",name,e[:200]); open(p+".err","w").write(e); return None
    return None
SMALL={"ikawrakow/ik_llama.cpp":"2026-06-01","kvcache-ai/ktransformers":SINCE,"EricLBuehler/mistral.rs":SINCE,"mlc-ai/mlc-llm":SINCE,
"turboderp-org/exllamav3":SINCE,"ROCm/hipBLASLt":SINCE,"ROCm/composable_kernel":SINCE,"lemonade-sdk/lemonade":SINCE,"Niko1221/Strata":"2026-11-01","ollama/ollama":SINCE,"W61k3r/LexiSuite-Releases":SINCE}
BIG=["ggml-org/llama.cpp","vllm-project/vllm","sgl-project/sglang","NVIDIA/TensorRT-LLM"]
TOPICQ={
"speculative":'MTP OR speculative OR drafter OR eagle OR "draft model"',
"moe":'MoE OR expert OR offload OR "cpu-moe" OR "n-cpu-moe"',
"kvcache":'"KV cache" OR kv-cache OR "kv cache" OR "cache quant"',
"quant":'quant OR GGUF OR FP4 OR NVFP4 OR MXFP4 OR "IQ" OR int4 OR fp8',
"amd":'ROCm OR HIP OR Vulkan OR AMD OR RDNA OR gfx1100 OR gfx11',
"gemm":'GEMM OR hipBLASLt OR autotune OR tuning OR tune',
"kernels":'WMMA OR MMQ OR MMVQ OR kernel OR "flash attention" OR fattn',
"sched":'scheduler OR batching OR "continuous batching" OR chunked OR prefix',
"decode":'decode OR throughput OR performance OR speedup OR faster',
"prefill":'prefill OR "prompt processing" OR "ubatch"',
"model":'"support" OR "add model" OR Qwen3 OR Qwen',
"fix":'fix OR regression OR bug OR crash',
}
os.makedirs(RAW,exist_ok=True)
for repo,since in SMALL.items():
    n=repo.replace("/","__")
    if "LexiSuite" in repo:
        cached(f"{n}_releases.json",[f"repos/{repo}/releases","--paginate"])
        cached(f"{n}_commits.json",[f"repos/{repo}/commits?since={since}T00:00:00Z&per_page=100","--paginate"])
        continue
    cached(f"{n}_commits.json",[f"repos/{repo}/commits?since={since}T00:00:00Z&per_page=100","--paginate"])
    cached(f"{n}_releases.json",[f"repos/{repo}/releases?per_page=100"])
    cached(f"{n}_tags.json",[f"repos/{repo}/tags?per_page=100"])
for repo in BIG:
    n=repo.replace("/","__")
    cached(f"{n}_releases.json",[f"repos/{repo}/releases?per_page=100","--paginate"])
    for t,q in TOPICQ.items():
        for pg in (1,2,3):
            qq=f'repo:{repo} is:pr is:merged merged:>={SINCE} {q}'
            p=f"{n}_pr_{t}_{pg}.json"
            if not os.path.exists(os.path.join(RAW,p)): time.sleep(2.2)
            o=cached(p,["-X","GET","search/issues","-f",f"q={qq}","-f","per_page=100","-f",f"page={pg}","-f","sort=updated"])
            if not o: break
            try:
                d=json.loads(o)
                if len(d["items"])<100: break
            except Exception: break
print("done")
