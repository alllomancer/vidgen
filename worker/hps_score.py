"""Scores pictures with HPSv3 (human-preference reward, ICCV 2025) in /opt/hpsv3-venv: one model load, then every
item. Higher = preferred (more natural colour and light, fewer artifacts, per its authors).

    python hps_score.py request.json
    request: {"config", "checkpoint", "result", "items": [{"prompt", "images": [paths]}]}
    result:  {"scores": [mean score per item], "load_seconds", "seconds"} or {"error"}
docs/specs/2026-11-28-realism-retry.md
"""
import json
import sys
import time


def main(request_path):
    with open(request_path) as f:
        req = json.load(f)
    try:
        from hpsv3 import HPSv3RewardInferencer

        t0 = time.time()
        inferencer = HPSv3RewardInferencer(config_path=req["config"], checkpoint_path=req["checkpoint"], device="cuda")
        load, t1 = round(time.time() - t0, 1), time.time()
        scores = []
        for item in req["items"]:
            images = list(item["images"])
            rewards = inferencer.reward(prompts=[item["prompt"]] * len(images), image_paths=images)
            mus = [float(r[0].item()) for r in rewards]  # each reward is (mu, sigma); mu is the score
            scores.append(sum(mus) / len(mus))
            print(json.dumps({"item": len(scores)}), flush=True)
        result = {"scores": scores, "load_seconds": load, "seconds": round(time.time() - t1, 1)}
    except Exception as e:  # noqa: BLE001 - the worker reads the reason from the result file
        result = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
    with open(req["result"], "w") as f:
        json.dump(result, f)
    sys.exit(0 if "scores" in result else 1)


if __name__ == "__main__":
    main(sys.argv[1])
