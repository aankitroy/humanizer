"""Host Humanizer on Modal: the web app and Ollama share one T4 GPU container
that starts on the first request and shuts down after SCALEDOWN seconds idle.

One-time setup (downloads the model into a Modal Volume):
    ./deploy.sh setup
Deploy / redeploy:
    ./deploy.sh
"""

import json
import os
import subprocess
import time

import modal

MODEL_FILE = "humanizer-12b-IQ2_XS-QAT.gguf"
MODEL_URL = f"https://huggingface.co/npario/humanizer/resolve/main/{MODEL_FILE}"
MODEL_SHA256 = "383e5ca8f1f48ab5f65013adbc1965fa70d1d1afa6c45d932c34b854e38edbb5"
VOL = "/models"                      # Modal Volume mount
OLLAMA_MODELS = f"{VOL}/ollama"      # Ollama's model store, kept on the volume
LOCAL_MODELS = "/tmp/ollama"         # fast local copy made at container start
CUDA_CACHE = f"{VOL}/cuda-cache"     # NVIDIA kernel compile cache, kept between cold starts
SCALEDOWN = 120                      # seconds idle before the GPU shuts down
# Same as models/Modelfile (minus FROM).
MODELFILE_PARAMS = """PARAMETER num_ctx 8192
PARAMETER temperature 1.0
PARAMETER top_p 0.95
PARAMETER top_k 0
PARAMETER min_p 0
PARAMETER repeat_penalty 1.0
"""

HERE = os.path.dirname(os.path.abspath(__file__))

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "ca-certificates", "zstd")
    .run_commands("curl -fsSL https://ollama.com/install.sh | sh")
    .pip_install_from_requirements(os.path.join(HERE, "requirements.txt"))
    .env({"OLLAMA_MODELS": OLLAMA_MODELS, "OLLAMA_HOST": "127.0.0.1:11434", "OLLAMA_KEEP_ALIVE": "-1"})
    .add_local_dir(
        HERE, "/root/humanizer",
        ignore=[".venv", ".git", "models", "__pycache__", ".env", ".vincent", "styles/private", "*.gguf"],
    )
)

volume = modal.Volume.from_name("humanizer-models", create_if_missing=True)
app = modal.App("humanizer", image=image)

# The page password is read from .env at deploy time (deploy.sh loads it).
password = modal.Secret.from_dict({"HUMANIZER_PASSWORD": os.environ.get("HUMANIZER_PASSWORD", "")})


def start_ollama() -> subprocess.Popen:
    proc = subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            subprocess.run(["curl", "-sf", "http://127.0.0.1:11434/api/version"], check=True, capture_output=True)
            return proc
        except subprocess.CalledProcessError:
            time.sleep(0.5)
    raise RuntimeError("Ollama didn't start")


@app.function(volumes={VOL: volume}, timeout=1800, cpu=2, memory=4096)
def setup():
    """Download the GGUF from Hugging Face, verify it, and register it with Ollama on the volume."""
    gguf = f"{VOL}/{MODEL_FILE}"
    if not os.path.exists(gguf):
        print("Downloading model (3.9 GB)…")
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", gguf + ".part", MODEL_URL], check=True)
        os.rename(gguf + ".part", gguf)
    digest = subprocess.run(["sha256sum", gguf], check=True, capture_output=True, text=True).stdout.split()[0]
    if digest != MODEL_SHA256:
        os.remove(gguf)
        raise RuntimeError(f"Checksum mismatch ({digest}); deleted the file, run setup again")
    print("Checksum OK")

    with open("/tmp/Modelfile", "w") as f:
        f.write(f"FROM {gguf}\n" + MODELFILE_PARAMS)
    proc = start_ollama()
    try:
        subprocess.run(["ollama", "create", "humanizer", "-f", "/tmp/Modelfile"], check=True)
    finally:
        proc.terminate()
    volume.commit()
    print("Model ready.")


@app.function(
    gpu="T4", cpu=2, memory=8192, volumes={VOL: volume}, secrets=[password],
    scaledown_window=SCALEDOWN, timeout=3600, max_containers=1,
)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    import sys

    if not os.environ.get("HUMANIZER_PASSWORD"):
        raise RuntimeError("HUMANIZER_PASSWORD is empty; refusing to serve the app without a password")
    sys.path.insert(0, "/root/humanizer")
    # Ollama's small random reads from the network volume crawl (~15 MB/s, ~4 min to load),
    # but one sequential copy to local disk takes ~5 s. Serve the model from the local copy.
    t = time.time()
    subprocess.run(["cp", "-r", OLLAMA_MODELS, LOCAL_MODELS], check=True)
    os.environ["OLLAMA_MODELS"] = LOCAL_MODELS
    # Ollama's CUDA kernels are compiled on first use (~2 min on a fresh machine).
    # Keeping NVIDIA's compile cache on the volume cuts a cold first rewrite to ~10 s.
    os.makedirs(CUDA_CACHE, exist_ok=True)
    os.environ.update(CUDA_CACHE_PATH=CUDA_CACHE, CUDA_CACHE_MAXSIZE=str(4 << 30))
    print(f"Copied model to local disk in {time.time() - t:.1f}s")
    start_ollama()
    # Voices and styles added in the hosted page are kept on the volume.
    os.environ["HUMANIZER_DATA_DIR"] = f"{VOL}/data"
    from app import app as fastapi_app, build_prompt, OPTIONS, MODEL
    fastapi_app.state.after_save = volume.commit

    # Load the model and run one short rewrite with the app's real prompt and settings,
    # so the GPU kernels a rewrite needs are compiled (or read from the cache) now,
    # not during the user's first request. Then save any new ones for next time.
    t = time.time()
    warm = {"model": MODEL, "raw": True, "stream": False, "keep_alive": -1,
            "prompt": build_prompt("We leverage cutting-edge synergies to deliver seamless value. " * 20),
            "options": {**OPTIONS, "num_predict": 32}}
    subprocess.run(["curl", "-sf", "http://127.0.0.1:11434/api/generate", "-d", json.dumps(warm)],
                   check=True, capture_output=True)
    print(f"Model loaded and warmed on GPU in {time.time() - t:.1f}s")
    volume.commit()

    return fastapi_app

