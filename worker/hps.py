"""HPSv3 for the render box: its venv (/opt/hpsv3-venv, hpsv3_requirements.txt), its weights (MizzenAI/HPSv3
HPSv3.safetensors and the Qwen2-VL-7B-Instruct base it builds on, both pinned, ungated, Apache-2.0; ~33 GB) and a
call that scores pictures in hps_score.py after freeing the GPU. Used by "retry until it looks real" to pick the best
of each round's renders and to break ties. docs/specs/2026-11-28-realism-retry.md
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import krea
import models

HERE = os.path.dirname(os.path.abspath(__file__))
VENV = "/opt/hpsv3-venv"
REQUIREMENTS = os.path.join(HERE, "hpsv3_requirements.txt")
CONFIG_TEMPLATE = os.path.join(HERE, "hpsv3_config.yaml")
SCRIPT = os.path.join(HERE, "hps_score.py")
REPO, REVISION = "MizzenAI/HPSv3", "4f81e3e09edd82fe3c5f636444c721b592a735ca"
BASE_REPO, BASE_REVISION = "Qwen/Qwen2-VL-7B-Instruct", "eed13092ef92e448dd6875b2a00151bd3f7db0ac"
MODEL_DIR = f"/opt/models/hpsv3/{REVISION[:12]}"
BASE_DIR = f"/opt/models/qwen2-vl-7b/{BASE_REVISION[:12]}"
UNIT, BASE_UNIT = f"hpsv3/{REVISION[:12]}", f"qwen2-vl-7b/{BASE_REVISION[:12]}"  # their copies in the model mirror


def _requirements_hash():
    with open(REQUIREMENTS, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def ensure_env(progress=lambda msg: None):
    """Create or update /opt/hpsv3-venv when hpsv3_requirements.txt changed."""
    marker = os.path.join(VENV, ".requirements")
    want = _requirements_hash()
    if os.path.exists(marker) and open(marker).read().strip() == want:
        return
    progress("installing the realism scorer (first use, a few minutes)")
    if not os.path.exists(os.path.join(VENV, "bin", "python")):
        subprocess.run([sys.executable, "-m", "venv", VENV], check=True)
    subprocess.run([os.path.join(VENV, "bin", "pip"), "install", "-q", "--upgrade", "pip"], check=True)
    subprocess.run([os.path.join(VENV, "bin", "pip"), "install", "-q", "-r", REQUIREMENTS], check=True)
    with open(marker, "w") as f:
        f.write(want)


def ensure_weights(progress=lambda msg: None):
    from huggingface_hub import hf_hub_download, snapshot_download

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    krea._ensure(UNIT, MODEL_DIR, lambda: hf_hub_download(REPO, "HPSv3.safetensors", revision=REVISION,
                                                          local_dir=MODEL_DIR),
                 progress, "downloading the realism scorer (first use, ~17 GB)")
    krea._ensure(BASE_UNIT, BASE_DIR, lambda: snapshot_download(BASE_REPO, revision=BASE_REVISION, local_dir=BASE_DIR,
                                                                allow_patterns=["*.json", "*.safetensors", "merges.txt",
                                                                                "vocab.json", "tokenizer*"]),
                 progress, "downloading the realism scorer's base model (first use, ~16 GB)")


def _config(work):
    """The HPSv3 config with the local base model filled in."""
    with open(CONFIG_TEMPLATE) as f:
        text = f.read().replace("__BASE_MODEL__", BASE_DIR)
    path = os.path.join(work, "hpsv3.yaml")
    with open(path, "w") as f:
        f.write(text)
    return path


def score(items, progress=lambda msg: None):
    """items: [{"prompt", "images": [paths]}] -> one HPSv3 score per item (the mean over its pictures; higher =
    preferred)."""
    ensure_env(progress)
    ensure_weights(progress)
    models.release_all()  # its own process needs the GPU; the render model loads again afterwards
    work = tempfile.mkdtemp(prefix="hps-")
    req = {"config": _config(work), "checkpoint": os.path.join(MODEL_DIR, "HPSv3.safetensors"),
           "result": os.path.join(work, "result.json"), "items": items}
    with open(os.path.join(work, "request.json"), "w") as f:
        json.dump(req, f)
    progress("realism scorer: loading")
    proc = subprocess.Popen([os.path.join(VENV, "bin", "python"), SCRIPT, os.path.join(work, "request.json")],
                            stdout=subprocess.PIPE, text=True)
    try:
        for line in proc.stdout:
            if line.startswith("{"):
                progress(f"realism scorer: {json.loads(line).get('item')}/{len(items)}")
            models.check_cancel()
        code = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()  # its GPU memory is free only once it is gone
    try:
        with open(req["result"]) as f:
            result = json.load(f)
    except (OSError, ValueError):
        result = {}
    scores = result.get("scores")
    if code != 0 or not isinstance(scores, list) or len(scores) != len(items) or \
            not all(isinstance(x, (int, float)) for x in scores):
        raise RuntimeError(result.get("error") or f"the realism scorer failed (exit {code}); see the worker log")
    print(json.dumps({"event": "hps", "load_seconds": result.get("load_seconds"), "seconds": result.get("seconds"),
                      "items": len(items)}), flush=True)
    return [float(x) for x in scores]
