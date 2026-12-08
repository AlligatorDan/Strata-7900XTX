exec(open("fetch.py").read().split("os.makedirs(RAW")[0])
Q={"amd":'ROCm OR HIP OR Vulkan OR AMD OR RDNA',"amd2":'gfx1100 OR gfx11 OR rocWMMA OR hipblaslt',
"quant":'quant OR GGUF OR FP4 OR NVFP4 OR MXFP4',"quant2":'IQ OR int4 OR fp8 OR "Q4_K"'}
for repo in ["ggml-org/llama.cpp","vllm-project/vllm","sgl-project/sglang","NVIDIA/TensorRT-LLM"]:
    n=repo.replace("/","__")
    for t,q in Q.items():
        for pg in (1,2,3):
            p=f"{n}_pr_{t}_{pg}.json"
            if not os.path.exists(os.path.join(RAW,p)): time.sleep(2.2)
            o=cached(p,["-X","GET","search/issues","-f",f"q=repo:{repo} is:pr is:merged merged:>={SINCE} {q}","-f","per_page=100","-f",f"page={pg}","-f","sort=updated"])
            if not o: break
            if len(json.loads(o)["items"])<100: break
print("done3")
