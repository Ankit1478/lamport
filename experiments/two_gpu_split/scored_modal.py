"""The scored pair on two H100: Lamport's plan against the engine default. Spends money.

uvx modal run experiments/two_gpu_split/scored_modal.py              # preflight, then the pairs
uvx modal run experiments/two_gpu_split/scored_modal.py::preflight   # no GPU

On two H100, vLLM's all-reduce is a FlashInfer kernel that has to be compiled or downloaded. A
plain pip install has neither the compiler nor the kernels. vLLM's own image downloads them while
it is built (docker/Dockerfile, "flashinfer download-kernels"), and so does this one.
"""

from __future__ import annotations

import io
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal

ROOT = "/work/experiments/two_gpu_split"
WHEEL = (
    "https://github.com/inferphysics/lamport/releases/download/v0.5.0/"
    "lamport-0.5.0-cp310-abi3-manylinux_2_28_x86_64.whl"
    "#sha256=1ffb869c25089bbc61209eb1bf0de4508cee68e74a5b9dbf1a4ebeea779b69c5"
)
LOCAL = "/models/Qwen3-4B"  # put there by smoke_modal.py::fetch
HERE = Path(__file__).parent

app = modal.App("lamport-two-gpu-scored")
models = modal.Volume.from_name("lamport-models")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.34.0", f"lamport @ {WHEEL}")
    .run_commands("flashinfer download-kernels")
    .env({"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"})
    .add_local_file(HERE / "scored.py", f"{ROOT}/scored.py")
    .add_local_dir(HERE / "h100", f"{ROOT}/h100")
)


@app.function(image=image, timeout=5 * 60, retries=0, volumes={"/models": models})
def preflight() -> str:
    """No GPU: kernels, launches and model are all there."""
    import importlib.metadata as md

    sys.path.insert(0, ROOT)
    import scored as s

    files = [s.HERE / "plan.vllm.json", s.HERE / "default.vllm.json", Path(LOCAL, "config.json")]
    missing = [str(f) for f in files if not f.exists()]
    versions = {d.metadata["Name"]: d.version for d in md.distributions()
                if d.metadata["Name"] in {"vllm", "lamport", "torch"}
                or d.metadata["Name"].startswith("flashinfer")}  # fmt: skip
    kernels = [str(p) for p in Path(sys.prefix).rglob("*trtllm_mnnvl*") if p.suffix != ".py"]
    if missing or not kernels:
        raise RuntimeError(f"missing {missing}, all-reduce kernels {kernels}, {versions}")
    return f"preflight ok: {versions}, all-reduce kernels {kernels[:4]}"


@app.function(image=image, gpu="H100!:2", cpu=16, memory=32768, timeout=35 * 60, retries=0,
              volumes={"/models": models}, max_containers=1)  # "!": never H200  # fmt: skip
def scored() -> bytes:
    sys.path.insert(0, ROOT)
    import scored as s

    out = Path("/models/runs", time.strftime("scored-%Y%m%dT%H%M%SZ", time.gmtime()))
    out.mkdir(parents=True)
    for file, cmd in {
        "nvidia-smi-q": ["nvidia-smi", "-q"],
        "nvidia-smi-topo": ["nvidia-smi", "nvlink", "--status"],
        "packages": [sys.executable, "-m", "pip", "freeze"],
    }.items():
        done = subprocess.run(cmd, capture_output=True, text=True, check=False)
        (out / f"{file}.txt").write_text(done.stdout + done.stderr)
    try:
        s.run(LOCAL, out)
    except Exception as e:  # return the logs of a failed run
        (out / "error.txt").write_text(f"{type(e).__name__}: {e}\n")
        print(f"FAILED {type(e).__name__}: {e}", flush=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(out, "scored")
    return buf.getvalue()


@app.local_entrypoint()
def main() -> None:
    dest = HERE / "results"
    dest.mkdir(exist_ok=True)
    print(preflight.remote(), flush=True)
    with tarfile.open(fileobj=io.BytesIO(scored.remote())) as tar:
        tar.extractall(dest, filter="data")
