import json
import re
import subprocess
import sys
import urllib.request

FALLBACK_MSG = "[mamba] fallback vers Mamba pur PyTorch + torch.compile"
CAUSAL_API = "https://api.github.com/repos/Dao-AILab/causal-conv1d/releases?per_page=15"
MAMBA_API = "https://api.github.com/repos/state-spaces/mamba/releases?per_page=15"


def pick_wheel(releases: list[dict], cp_tag: str, torch_mm: str, cu_major: str, abi: str) -> str | None:
    cu_pat = re.compile(rf"(?:^|[+_-])cu{re.escape(cu_major)}(?=[a-zA-Z_+.-]|$)")
    torch_pat = re.compile(rf"torch{re.escape(torch_mm)}(?=[a-zA-Z_+.-]|$)")
    abi_pat = re.compile(rf"cxx11abi{re.escape(abi)}(?=[_+.-]|$)")
    cp_pat = re.compile(rf"(?:^|[-_]){re.escape(cp_tag)}(?:[-_.]|$)")

    for rel in releases:
        for asset in rel.get("assets", []):
            name = asset.get("name", "")
            url = asset.get("browser_download_url", "")
            if not name.endswith(".whl") or "linux_x86_64" not in name:
                continue
            if cu_pat.search(name) and torch_pat.search(name) and abi_pat.search(name) and cp_pat.search(name):
                return url
    return None


def fetch_releases(url: str) -> list[dict]:
    req = urllib.request.Request(url, headers={"User-Agent": "JEPA-DINOv3-Motion-installer"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    try:
        import torch
    except Exception as exc:
        print(f"[mamba] torch indisponible ({exc}) -> {FALLBACK_MSG}")
        return 0

    if not torch.cuda.is_available() or not torch.version.cuda:
        print(f"[mamba] CUDA indisponible -> {FALLBACK_MSG}")
        return 0

    cp_tag = f"cp{sys.version_info[0]}{sys.version_info[1]}"
    torch_mm = ".".join(torch.__version__.split("+")[0].split(".")[:2])
    cu_major = torch.version.cuda.split(".")[0]
    abi = "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE"
    print(f"[mamba] runtime: {cp_tag} torch={torch_mm} cu{cu_major} cxx11abi{abi}", flush=True)

    try:
        causal_releases = fetch_releases(CAUSAL_API)
        mamba_releases = fetch_releases(MAMBA_API)
    except Exception as exc:
        print(f"[mamba] echec API GitHub ({exc}) -> {FALLBACK_MSG}")
        return 0

    causal_whl = pick_wheel(causal_releases, cp_tag, torch_mm, cu_major, abi)
    mamba_whl = pick_wheel(mamba_releases, cp_tag, torch_mm, cu_major, abi)
    if not causal_whl or not mamba_whl:
        print(f"[mamba] wheel manquant (causal={bool(causal_whl)}, mamba={bool(mamba_whl)}) -> {FALLBACK_MSG}")
        return 0

    print(f"[mamba] install:\n  {causal_whl}\n  {mamba_whl}", flush=True)
    proc = subprocess.run([sys.executable, "-m", "pip", "install", "-q", causal_whl, mamba_whl])
    if proc.returncode != 0:
        print(f"[mamba] echec pip (rc={proc.returncode}) -> {FALLBACK_MSG}")
        return 0

    smoke = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch; from mamba_ssm import Mamba; "
            "m=Mamba(64).cuda(); x=torch.randn(2,16,64,device='cuda'); "
            "assert m(x).shape==(2,16,64); print('[mamba] smoke test OK')",
        ]
    )
    if smoke.returncode != 0:
        print(f"[mamba] echec smoke test -> {FALLBACK_MSG}")
        return 0

    print("[mamba] mamba-ssm pret (CUDA).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
