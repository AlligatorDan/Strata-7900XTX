exec(open("fetch.py").read().split("os.makedirs(RAW")[0])
os.makedirs(RAW,exist_ok=True)
for repo in ["warpfront/hipfire","marbink/xtx","guoqingbao/xinfer","shisa-ai/hipEngine","igorls/ninfer"]:
    n=repo.replace("/","__")
    cached(f"{n}_commits.json",[f"repos/{repo}/commits?since={SINCE}T00:00:00Z&per_page=100","--paginate"])
    cached(f"{n}_releases.json",[f"repos/{repo}/releases?per_page=100"])
cached("ROCm__hipBLASLt-via-rocm-libraries_commits.json",["repos/ROCm/rocm-libraries/commits?path=projects/hipblaslt&since=2026-06-01T00:00:00Z&per_page=100","--paginate"])
cached("ROCm__hipBLASLt-via-rocm-libraries_releases.json",["repos/ROCm/rocm-libraries/releases?per_page=30"])
print("done2")
