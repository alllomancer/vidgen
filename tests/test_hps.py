"""HPSv3 scorer plumbing (worker/hps.py, hps_score.py) with the subprocess faked: pinned weights, config with the
local base model and flash-attention off, GPU freed first, scores read back, failures raised.
docs/specs/2026-11-28-realism-retry.md"""
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _stubs  # noqa: E402

_stubs.install("worker")
import hps  # noqa: E402
import models  # noqa: E402

assert hps.REVISION == "4f81e3e09edd82fe3c5f636444c721b592a735ca" and hps.REPO == "MizzenAI/HPSv3"
assert hps.BASE_REVISION == "eed13092ef92e448dd6875b2a00151bd3f7db0ac" and hps.BASE_REPO == "Qwen/Qwen2-VL-7B-Instruct"
reqs = open(hps.REQUIREMENTS).read()
assert "hpsv3==1.0.0" in reqs and "transformers==4.45.2" in reqs and "torch==2.9.0+cu128" in reqs
for pin in ("matplotlib==", "tensorboard==", "trl==0.11.4", "peft==", "deepspeed=="):  # its import chain needs them
    assert pin in reqs, pin
template = open(hps.CONFIG_TEMPLATE).read()
assert "disable_flash_attn2: True" in template and 'model_name_or_path: "__BASE_MODEL__"' in template

events = []
hps.ensure_env = lambda progress=None: events.append("env")
hps.ensure_weights = lambda progress=None: events.append("weights")
models.release_all = lambda: events.append("release")
models.check_cancel = lambda: None


class FakeProc:
    def __init__(self, cmd, scores=None, code=0, error=None):
        self.code = code
        req = json.load(open(cmd[-1]))
        events.append(("request", req))
        events.append(("config", open(req["config"]).read()))
        json.dump({"error": error} if error else {"scores": scores(req["items"]), "load_seconds": 12.0, "seconds": 3.0},
                  open(req["result"], "w"))
        self.stdout = io.StringIO("".join(json.dumps({"item": i + 1}) + "\n" for i in range(len(req["items"]))))

    def wait(self):
        return self.code

    def poll(self):
        return self.code


items = [{"prompt": "a cafe", "images": ["a.png"]}, {"prompt": "a cafe", "images": ["b1.png", "b2.png"]}]
hps.subprocess.Popen = lambda cmd, **kw: FakeProc(cmd, lambda it: [3.5, 4.25][:len(it)])
assert hps.score(items) == [3.5, 4.25]
assert events[:3] == ["env", "weights", "release"]
req = [e for e in events if isinstance(e, tuple) and e[0] == "request"][-1][1]
assert req["items"] == items and req["checkpoint"] == os.path.join(hps.MODEL_DIR, "HPSv3.safetensors")
config = [e for e in events if isinstance(e, tuple) and e[0] == "config"][-1][1]
assert f'model_name_or_path: "{hps.BASE_DIR}"' in config and "__BASE_MODEL__" not in config
for proc in (lambda cmd, **kw: FakeProc(cmd, code=1, error="ImportError: deepspeed"),
             lambda cmd, **kw: FakeProc(cmd, lambda it: [1.0]),
             lambda cmd, **kw: FakeProc(cmd, lambda it: ["x", 2.0])):
    hps.subprocess.Popen = proc
    try:
        hps.score(items)
        raise AssertionError("must raise")
    except RuntimeError:
        pass
iam = open(os.path.join(os.path.dirname(hps.HERE), "terraform", "iam.tf")).read()
assert "models/hpsv3/*" in iam and "models/qwen2-vl-7b/*" in iam, "the mirror may keep the scorer's weights"

print("test_hps: ok")
