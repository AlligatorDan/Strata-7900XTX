import json,glob,os,re,collections
RAW="raw"
def load(p):
    s=open(p,encoding="utf-8").read();dec=json.JSONDecoder();i=0;out=[]
    while i<len(s):
        while i<len(s) and s[i].isspace(): i+=1
        if i>=len(s):break
        o,i=dec.raw_decode(s,i); out+= o if isinstance(o,list) else [o]
    return out
TOP=["decode-speed","prefill-speed","speculative-MTP-drafter","MoE-expert-offload","KV-cache","quantisation","AMD-ROCm-HIP-Vulkan","GEMM-autotuning-hipBLASLt","kernels-WMMA-MMQ-MMVQ","scheduling-batching","new-model-support","correctness-regression","API-tooling"]
R={
"decode-speed":r"\b(decod\w*|tg\d*|token generation|tok/s|t/s|throughput|speed ?up|faster|latency|perf(ormance)?|optimi[sz]\w*|cuda graph|hip graph|graphs?)\b",
"prefill-speed":r"\b(prefill|prompt processing|pp\d+|ubatch|time to first token|ttft|chunked prefill)\b",
"speculative-MTP-drafter":r"\b(mtp|specul\w*|drafter?s?|draft\w*|eagle\d?|medusa|ngram|lookahead|dflash|multi-token)\b",
"MoE-expert-offload":r"\b(moe|experts?|offload\w*|cpu-moe|n-cpu-moe|ffn_(up|down|gate)_exps|ep|expert[- ]parallel\w*|a3b|hybrid cpu|ktransformers|amx)\b",
"KV-cache":r"\b(kv|kv[- ]?cache|cache quant\w*|paged ?attention|prefix cach\w*|radix|swa|sliding window|cache type|cache-type|lmcache|turboquant|mla)\b",
"quantisation":r"\b(quant\w*|gguf|fp4|nvfp4|mxfp4|fp8|int[48]|iq\d\w*|q[2-8]_[0-9a-z_]+|awq|gptq|exl[23]|imatrix|bnb|trellis|ggml_type|dequant\w*)\b",
"AMD-ROCm-HIP-Vulkan":r"\b(rocm|hip\w*|vulkan|amd|rdna\d?|gfx\d+\w*|radeon|mi\d{2,3}\w*|rocwmma|hipblaslt|ck|composable[_ ]kernel|aiter|strix|rx ?7\d00|navi|xdna|npu)\b",
"GEMM-autotuning-hipBLASLt":r"\b(gemm\w*|hipblaslt|hipblas|rocblas|cublas\w*|cutlass|autotun\w*|auto-tun\w*|tuning|tuned|tunable|grouped[- ]gemm|matmul|mul_mat\w*|tensile|triton)\b",
"kernels-WMMA-MMQ-MMVQ":r"\b(wmma|mmq|mmvq|mmf|mma|kernels?|flash[- ]?attn\w*|fattn|flashinfer|tile|tensor cores?|rocwmma|mfma|fused|fusion|fuse\w*|cutlass|cute|ptx|sm\d{2,3}\w*)\b",
"scheduling-batching":r"\b(schedul\w*|batch\w*|continuous batching|chunked|prefix|disaggregat\w*|pd disagg\w*|slots?|concurren\w*|queue|preempt\w*|overlap|async|pipeline|parallel\w*|router)\b",
"new-model-support":r"\b(support|add|adds|implement\w*|new model|qwen\d?\.?\d*\w*|llama ?\d|gemma ?\d|deepseek\w*|glm\S*|kimi\S*|minimax\S*|mistral\S*|gpt-oss|nemotron\w*|phi-?\d|olmo\w*|granite\w*|mamba\w*|vl|vision|multimodal|omni|step\d?\S*|ernie\S*|hunyuan\S*)\b",
"correctness-regression":r"\b(fix\w*|bug\w*|regress\w*|crash\w*|revert\w*|hotfix|correct\w*|nan|overflow|segfault|leak\w*|broken|wrong|incorrect|race|deadlock|hang\w*)\b",
"API-tooling":r"\b(api|cli|server|sdk|docs?|readme|ci|test\w*|build|cmake|docker\w*|release|bump|chore|ui|webui|openai|tool[- ]?call\w*|json|schema|grammar|parser|chat template|python|rust|lint|format|deps?|dependenc\w*|install\w*|packag\w*|config\w*|logging|log)\b",
}
RC={k:re.compile(v,re.I) for k,v in R.items()}
# stricter: new-model-support needs model-ish word, API-tooling weak. Applied via order below.
def classify(title):
    t=[k for k,c in RC.items() if c.search(title)]
    if "new-model-support" in t and not re.search(r"\b(qwen|llama|gemma|deepseek|glm|kimi|minimax|mistral|gpt-oss|nemotron|phi|olmo|granite|mamba|vl|vision|multimodal|omni|step|ernie|hunyuan|model|models|support)\b",title,re.I): t.remove("new-model-support")
    return t or ["other"]
NOTUS=re.compile(r"\b(cuda|blackwell|hopper|sm\d{2,3}|h100|h200|b200|gb200|metal|apple|mlx|npu|tpu|xpu|ascend|intel|sycl|openvino|cann|musa|mthreads|hexagon|snapdragon|windows arm|jetson|nvfp4|tensorrt|trtllm|cute ?dsl|wasm|webgpu|android|ios|opencl|adreno|xe|xe2|xe3|powervr|imagination|samsung|vega\d*|gfx9\d*|vega20|mali|qualcomm|sycl|arc)\b",re.I)
AMDRE=re.compile(r"\b(rocm|hip|vulkan|amd|rdna\d?|gfx\d+\w*|radeon|hipblaslt|rocwmma|ck|composable|aiter|mi\d{2,3}\w*|strix|7900)\b",re.I)
AMDREPOS={"ROCm/hipBLASLt","ROCm/composable_kernel","lemonade-sdk/lemonade","warpfront/hipfire","marbink/xtx","shisa-ai/hipEngine"}
GPUS=re.compile(r"(RX ?7\d00 ?\w*|7900 ?\w*|W7900|MI[23]\d\d\w*|RTX ?\d{4}\w*|H100|H200|B200|GB200|A100|L40S?|Apple M\d\w*|M\d (?:Max|Ultra|Pro)|Strix Halo|RX ?9070\w*|Radeon[\w ]{0,20})",re.I)
BEN=re.compile(r"(t/s|tok/s|tokens?/s|tokens per second|speed-?up|\b\d+(?:\.\d+)?\s?(?:x|×)\b|\b\d+(?:\.\d+)?\s?%|pp\d+|tg\d+|ms\b)",re.I)
def applic(repo,title,tags):
    t=title
    amd=bool(AMDRE.search(t)); notus=bool(NOTUS.search(t)) and not amd
    llama=repo in("ggml-org/llama.cpp","ikawrakow/ik_llama.cpp")
    if notus and not re.search(r"gfx1100|rdna ?3(?!\.5)|7900",t,re.I): return "no","title names a non-gfx1100 target (CUDA/NVIDIA/Metal/NPU/OpenCL/Intel/Vega/etc.)"
    if amd and re.search(r"\b(mi\d{2,3}\w*|gfx9\d*|gfx12\d*|cdna\d?|rdna4|strix|xdna|npu|9070)\b",t,re.I) and not re.search(r"gfx1100|rdna ?3(?!\.5)|7900",t,re.I): return "unknown","AMD item but names MI/gfx9/gfx12/gfx1151/RDNA3.5/RDNA4/Strix, not gfx1100 explicitly"
    if amd and not llama and repo not in AMDREPOS and ("vllm" in repo or "sglang" in repo): return "unknown","AMD path in a server engine; RDNA3 + MoE-offload usage unverified"
    if llama and (set(tags)&{"MoE-expert-offload","speculative-MTP-drafter","kernels-WMMA-MMQ-MMVQ","quantisation","AMD-ROCm-HIP-Vulkan","decode-speed","prefill-speed","KV-cache"}): return "yes","same engine family we run (ggml/GGUF, HIP/Vulkan backends); likely portable"
    if repo in AMDREPOS: return "unknown","AMD-focused repo; applies if code path covers gfx1100 and our model type"
    if set(tags)&{"MoE-expert-offload","speculative-MTP-drafter"}: return "unknown","technique relevant, engine not our runtime; idea transferable only"
    return "unknown","not assessed beyond title"
def score(it):
    s=4 if re.search(r"gfx1100|rdna ?3(?!\.5)|7900",it["title"],re.I) else 0;t=set(it["tags"])
    w={"MoE-expert-offload":3,"speculative-MTP-drafter":3,"AMD-ROCm-HIP-Vulkan":3,"kernels-WMMA-MMQ-MMVQ":2,"decode-speed":2,"prefill-speed":2,"GEMM-autotuning-hipBLASLt":2,"KV-cache":1,"quantisation":1}
    for k,v in w.items():
        if k in t:s+=v
    if it["repo"] in("ggml-org/llama.cpp","ikawrakow/ik_llama.cpp"): s+=2
    if it.get("bench"):s+=2
    if it["applicable"]=="yes":s+=3
    if it["applicable"]=="no":s-=6
    if "correctness-regression" in t and s<6:s-=1
    return s
items={}
def add(repo,kind,id_,date,author,title,status,url,body=None,extra=None):
    key=(repo,kind,id_)
    if key in items: return
    title=(title or "").strip()
    tags=classify(title)
    it=dict(repo=repo,kind=kind,id=id_,date=(date or "")[:10],author=author,title=title[:300],tags=tags,status=status,url=url)
    if body:
        lines=[l.strip()[:220] for l in body.splitlines() if l.strip()]
        tab=[l for l in lines if l.startswith("|")][:14]
        sp=[l for l in lines if BEN.search(l) and not l.startswith("|") and len(l)<220][:5]
        hw=sorted(set(m.group(0).strip() for m in GPUS.finditer(body)))[:6]
        if tab or (sp and re.search(r"(t/s|tok/s|speed|faster|pp\d+|tg\d+)",body,re.I)):
            it["bench"]=tab+sp if tab else sp
            it["bench_hw_mentions"]=hw
    if extra: it.update(extra)
    it["applicable"],it["applicable_why"]=applic(repo,title,tags)
    it["score"]=score(it)
    items[key]=it
# commits
meta={}
STRATA_CUT=None
rels=load(f"{RAW}/Niko1221__Strata_releases.json")
for r in rels:
    if r.get("tag_name")=="v0.2.27": STRATA_CUT=(r.get("published_at") or r.get("created_at"))
meta["strata_v0.2.27_release_date"]=STRATA_CUT
for f in sorted(glob.glob(f"{RAW}/*_commits.json")):
    n=os.path.basename(f)[:-len("_commits.json")]
    repo=n.replace("__","/").replace("ROCm/hipBLASLt-via-rocm-libraries","ROCm/hipBLASLt")
    cs=load(f)
    for c in cs:
        d=c["commit"]["author"]["date"]
        if repo=="Niko1221/Strata" and STRATA_CUT and d<=STRATA_CUT: continue
        a=(c.get("author") or {}).get("login")
        msg=c["commit"]["message"].split("\n")[0]
        add(repo,"commit",c["sha"][:10],d,a,msg,"merged",c["html_url"])
# PRs
topic_totals=collections.defaultdict(dict)
for f in sorted(glob.glob(f"{RAW}/*_pr_*.json")):
    b=os.path.basename(f); m=re.match(r"(.+?)_pr_(.+)_(\d)\.json$",b)
    repo=m.group(1).replace("__","/");topic=m.group(2);pg=m.group(3)
    d=json.loads(open(f,encoding="utf-8").read())
    if pg=="1": topic_totals[repo][topic]=d["total_count"]
    for p in d["items"]:
        add(repo,"pr",p["number"],(p.get("pull_request") or {}).get("merged_at") or p.get("closed_at"),(p.get("user") or {}).get("login"),p["title"],"merged",p["html_url"],body=p.get("body"))
# releases
rel={}
for f in sorted(glob.glob(f"{RAW}/*_releases.json")):
    n=os.path.basename(f)[:-len("_releases.json")]
    repo=n.replace("__","/").replace("ROCm/hipBLASLt-via-rocm-libraries","ROCm/rocm-libraries(hipBLASLt monorepo releases)")
    try: rs=load(f)
    except Exception: rs=[]
    rel[repo]=[(r.get("published_at") or r.get("created_at") or "")[:10] for r in rs if (r.get("published_at") or r.get("created_at") or "")>="2026-06-01"]
    # release items for LexiSuite
    if "LexiSuite" in repo:
        for r in rs:
            dt=(r.get("published_at") or r.get("created_at") or "")
            if dt>="2026-06-01":
                add(repo,"release",r.get("tag_name"),dt,None,(r.get("name") or r.get("tag_name") or "")+" | "+(r.get("body") or "").replace("\n"," ")[:200],"released(unverified, closed source)",r["html_url"])
OUT=list(items.values())
OUT.sort(key=lambda x:(x["repo"],x["date"]))
with open("items.jsonl","w",encoding="utf-8") as fo:
    for it in OUT: fo.write(json.dumps(it,ensure_ascii=False)+"\n")
json.dump(dict(releases=rel,topic_totals=topic_totals,meta=meta),open("meta.json","w"),indent=1)
print(len(OUT),collections.Counter(i["repo"] for i in OUT))
print(rel.keys(),{k:len(v) for k,v in rel.items()},meta)
