"""Retry until it looks real: the loop (stops, prompts, seeds, files, skip) and the API's checks.
docs/specs/2026-11-28-realism-retry.md"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _stubs  # noqa: E402

_stubs.install("worker", os.path.join("lambda", "api"))
import realism_check as rc  # noqa: E402
import handler as h  # noqa: E402


def fake(job_type, scores, verdict_extra=None):
    """run/check/copy/seeds fakes: try n scores scores[n-1] and suggests "better n"."""
    runs, copies, n = [], [], [0]
    calls.clear()

    def run(p):
        runs.append(p)
        n[0] += 1
        if job_type == "photos":
            return {"photo_1_key": "outputs/m/j/photo_1.png", "scenes": [{"photo": 1, "text": "x"}], "seed": p["seed"]}
        return {"video_key": "outputs/m/j/video.mp4", "keyframe_key": "outputs/m/j/keyframe.png", "seed": p["seed"]}

    def check_one(p, res, best=None, history=()):
        calls.append((best, [dict(h) for h in history]))
        s = scores[n[0] - 1]
        if isinstance(s, str):
            return {"skipped": s} if s.startswith("skipped") else {"error": s}
        v = {"score": s, "signs": [f"sign {n[0]}"], "_images": [f"try{n[0]}.png"]}
        v.update({"prompt": f"better {n[0]}"} if job_type == "video" else {"scenes": [f"better {n[0]}"]})
        return v

    def copy(key, name):
        copies.append((key, name))
        return f"outputs/m/j/{name}"

    seeds = iter(range(100, 200))
    return run, check_one, copy, (lambda: next(seeds)), runs, copies


progress = []
calls = []  # (best images, history) each check got
# ---- photos: 7 5 6 3 then six without a better score: stops after try 10, keeps try 4
scores = [7, 5, 6, 3, 4, 4, 4, 4, 4, 4, 1]
run, check_one, copy, seeds, runs, copies = fake("photos", scores)
params = {"scenes": [{"shot": {"where": "a cafe"}}], "count": 1, "realism_check": True, "realism_retries": 25,
          "reference_keys": ["avatars/m/dana/a.png"], "loras": [{"name": "x"}]}
out = rc.retry("photos", params, run, check_one, copy, progress.append, seeds)
assert len(runs) == 10 and out["realism_retry"]["tries"] == 10 and out["realism_retry"]["best_try"] == 4, out["realism_retry"]
assert out["realism_retry"]["stopped"] == "no better score in 6 tries"
assert out["photo_1_key"] == "outputs/m/j/attempt_4_photo_1.png" and out["realism"]["score"] == 3
assert [a["score"] for a in out["realism_retry"]["attempts"]] == scores[:10]
assert all(f"attempt_{i}_key" in out for i in range(1, 11)) and out["attempt_7_key"] == "outputs/m/j/attempt_7_photo_1.png"
# try 1 as asked; then a new seed and the best attempt's scene each time; avatar and LoRAs never change
assert runs[0]["scenes"] == [{"shot": {"where": "a cafe"}}]
assert [r["scenes"][0]["prompt"] for r in runs[1:]] == ["better 1", "better 2", "better 2", "better 4", "better 4",
                                                         "better 4", "better 4", "better 4", "better 4"]
assert len({r["seed"] for r in runs}) == 10
assert all(r["reference_keys"] == params["reference_keys"] and r["loras"] == params["loras"] for r in runs)
assert all("realism_check" not in r and "realism_retries" not in r for r in runs), "the loop checks; the render doesn't"
assert progress[0] == "try 1/25" and progress[4] == "try 5/25 · best 3/10", progress
# a seed given with the job: try 1 uses it
run, check_one, copy, seeds, runs, copies = fake("photos", [0])
rc.retry("photos", dict(params, seed=42), run, check_one, copy, progress.append, seeds)
assert runs[0]["seed"] == 42

# ---- video: stops at score 0; the clip and its keyframe are copied per try
run, check_one, copy, seeds, runs, copies = fake("video", [6, 2, 0, 5])
out = rc.retry("video", {"prompt": "a boat", "seconds": 5, "realism_check": True, "realism_retries": 25},
               run, check_one, copy, progress.append, seeds)
assert len(runs) == 3 and out["realism_retry"]["stopped"] == "score 0" and out["realism_retry"]["best_try"] == 3
assert [r["prompt"] for r in runs] == ["a boat", "better 1", "better 2"]
assert out["video_key"] == "outputs/m/j/attempt_3_video.mp4" and out["keyframe_key"] == "outputs/m/j/attempt_3_keyframe.png"
assert ("outputs/m/j/keyframe.png", "attempt_2_keyframe.png") in copies
assert out["realism_retry"]["attempts"][1] == {"try": 2, "score": 2, "signs": ["sign 2"], "prompt": "better 1", "seed": 101,
                                               "picked": True}

# ---- all tries used
run, check_one, copy, seeds, runs, copies = fake("video", [5, 4, 3])
out = rc.retry("video", {"prompt": "p", "realism_retries": 3}, run, check_one, copy, progress.append, seeds)
assert len(runs) == 3 and out["realism_retry"]["stopped"] == "3 tries" and out["realism"]["score"] == 3

# ---- a skipped (sexual) or failed check stops the loop and keeps the best so far
run, check_one, copy, seeds, runs, copies = fake("photos", [4, "skipped: the AI-look check doesn't critique sexual images"])
out = rc.retry("photos", params, run, check_one, copy, progress.append, seeds)
assert len(runs) == 2 and out["realism_retry"]["stopped"].startswith("skipped") and out["photo_1_key"].endswith("attempt_1_photo_1.png")
run, check_one, copy, seeds, runs, copies = fake("photos", ["skipped: x"])
out = rc.retry("photos", params, run, check_one, copy, progress.append, seeds)
assert len(runs) == 1 and out["realism"] == {"skipped": "skipped: x"} and out["photo_1_key"].endswith("attempt_1_photo_1.png")
run, check_one, copy, seeds, runs, copies = fake("video", [3, "the check failed: boom"])
out = rc.retry("video", {"prompt": "p", "realism_retries": 25}, run, check_one, copy, progress.append, seeds)
assert len(runs) == 2 and out["realism_retry"]["stopped"] == "the check failed: boom" and out["realism"]["score"] == 3

# ---- the check gets the best try's pictures and the history (scores, prompts, which is best)
run, check_one, copy, seeds, runs, copies = fake("photos", [6, 4, 5])
out = rc.retry("photos", dict(params, realism_retries=3), run, check_one, copy, progress.append, seeds)
assert [b for b, _ in calls] == [None, None, None], "no side-by-side compare any more: the score (and scorer) decide"
# OPRO-style history: scored tries, worst first and best last, the best marked
assert [(h["try"], h["score"], h["best"]) for h in calls[2][1]] == [(1, 6, False), (2, 4, True)], calls[2][1]
assert "_images" not in out["realism"], "internal picture paths stay out of the result"

# ---- the score decides, so the kept attempt is always the lowest-scoring one (a comparison that kept saying "B" made
# a worse try the best, seen live 2026-11-28); the comparison only breaks a tie, and only when it agreed both ways
run, check_one, copy, seeds, runs, copies = fake("video", [10, 10, 6, 10, 10, 10])
verdicts = iter([None, "B", "A", "B", "B", "B"])
def compared(p, res, best=None, history=(), real=check_one):
    v = real(p, res, best, history)
    c = next(verdicts)
    if c:
        v["compared"] = c
    return v
out = rc.retry("video", {"prompt": "p", "realism_retries": 6}, run, compared, copy, progress.append, seeds)
assert out["realism_retry"]["best_try"] == 3 and out["realism"]["score"] == 6, out["realism_retry"]
assert out["video_key"].endswith("attempt_3_video.mp4"), "the kept file is the lowest-scoring try"
best = {"score": 5, "verdict": {"score": 5, "points": 9}}
assert rc._better({"score": 4, "points": 8}, best) and not rc._better({"score": 5, "points": 10, "compared": "B"}, best)
assert rc._better({"score": 5, "points": 9, "compared": "B"}, best), "a tie: an agreeing comparison decides"
assert not rc._better({"score": 5, "points": 9, "compared": "unsure"}, best) and not rc._better({"score": 5, "points": 9}, best)
assert rc._better({"score": 3}, {"score": 4, "verdict": {"score": 4}}), "a verdict without points: 2 per score step"

# ---- with the scorer: rounds of 3 renders of one prompt; the scorer picks which one the critic sees
def scorer_fakes(scores_per_render, verdict_scores):
    """renders get HPSv3 scores in order; each round's pick gets the next critic score."""
    run, check_one, copy, seeds, runs, copies = fake("photos", verdict_scores)
    checked, hps_calls, screened = [], [], []
    vs = iter(verdict_scores)
    def check(p, res, best=None, history=()):
        checked.append(p["seed"])
        s = next(vs)
        return {"score": s, "points": 2 * s, "signs": [f"s{len(checked)}"], "scenes": [f"better {len(checked)}"],
                "_images": [f"r{len(checked)}.png"]}
    it = iter(scores_per_render)
    def hps(items):
        hps_calls.append([i["images"] for i in items])
        return [next(it) for _ in items]
    pictures = lambda res: [f"pic{res['seed']}.png"]  # noqa: E731
    screen = lambda paths: screened.append(list(paths)) or False  # noqa: E731
    return run, check, copy, seeds, runs, checked, hps, hps_calls, pictures, screen, screened

run, check, copy, seeds, runs, checked, hps, hps_calls, pictures, screen, screened = scorer_fakes(
    [0.1, 0.9, 0.5,   0.2, 0.3, 0.8,   0.4, 0.1, 0.2,   0.7, 0.6, 0.5], [6, 4, 5, 5])
out = rc.retry("photos", dict(params, realism_retries=25), run, check, copy, progress.append, seeds,
               pictures=pictures, hps=hps, screen=screen)
rr = out["realism_retry"]
assert rr["rounds_of"] == 3 and rr["tries"] == 12 and rr["stopped"] == "no better score in 2 rounds", rr
assert [len(c) for c in hps_calls] == [3, 3, 3, 3] and len(screened) == 4 and all(len(x) == 3 for x in screened)
# round seeds: [100 101 102] [101 103 104] [104 105 106] [104 107 108]; picks by scorer: 101, 104, then the kept
# best seed 104 (with the new prompt) wins rounds 3 and 4
assert checked == [101, 104, 104, 104], checked
assert rr["best_try"] == 6 and out["realism"]["score"] == 4 and out["photo_1_key"].endswith("attempt_6_photo_1.png")
# round 2 rendered the round-1 suggestion; round 3 kept round 2's best seed (104) and tried two new ones
assert [r["scenes"][0].get("prompt") for r in runs[3:6]] == ["better 1"] * 3 and runs[6]["seed"] == 104
picked = [a["try"] for a in rr["attempts"] if a.get("picked")]
assert picked == [2, 6, 7, 10] and all(a["score"] is None for a in rr["attempts"] if not a.get("picked"))
assert rr["attempts"][1]["hps"] == 0.9 and rr["attempts"][1]["score"] == 6
# a tie on points goes to the higher scorer value
assert rc._better({"score": 4, "points": 8}, {"score": 4, "verdict": {"score": 4, "points": 8}, "hps": 0.3}, 0.5)
assert not rc._better({"score": 4, "points": 8}, {"score": 4, "verdict": {"score": 4, "points": 8}, "hps": 0.6}, 0.5)
# sexual content in a round: screened before the scorer, the loop stops
run, check, copy, seeds, runs, checked, hps, hps_calls, pictures, screen, screened = scorer_fakes([0.1] * 9, [6, 4])
out = rc.retry("photos", dict(params, realism_retries=25), run, check, copy, progress.append, seeds,
               pictures=pictures, hps=hps, screen=lambda paths: len(checked) == 1)
assert out["realism_retry"]["stopped"] == rc.SKIPPED and len(hps_calls) == 1 and out["realism"]["score"] == 6
# the scorer failing: the round's first render is checked, the loop goes on
run, check, copy, seeds, runs, checked, hps, hps_calls, pictures, screen, screened = scorer_fakes([], [6, 0])
out = rc.retry("photos", dict(params, realism_retries=25), run, check, copy, progress.append, seeds,
               pictures=pictures, hps=lambda items: (_ for _ in ()).throw(RuntimeError("no venv")), screen=screen)
assert checked == [100, 103] and out["realism_retry"]["stopped"] == "score 0" and out["realism"]["score"] == 0  # then 1 per round
# the last round is cut to the tries left
run, check, copy, seeds, runs, checked, hps, hps_calls, pictures, screen, screened = scorer_fakes([0.5] * 5, [6, 5])
out = rc.retry("photos", dict(params, realism_retries=5), run, check, copy, progress.append, seeds,
               pictures=pictures, hps=hps, screen=screen)
assert out["realism_retry"]["tries"] == 5 and [len(c) for c in hps_calls] == [3, 2]

# ---- the runners upload to fixed names, so each render overwrites the last: the scorer and the critic must judge
# each render's own copy (they judged the last render three times, seen in review 2026-11-28)
store, made_n = {}, [0]
def run_fixed(p):
    made_n[0] += 1
    store["outputs/m/j/photo_1.png"] = f"render {made_n[0]} seed {p['seed']}"  # overwritten every time
    return {"photo_1_key": "outputs/m/j/photo_1.png", "scenes": [{"photo": 1, "text": "x"}]}
def copy_fixed(key, name):
    store[f"outputs/m/j/{name}"] = store[key]
    return f"outputs/m/j/{name}"
seen_by_scorer, seen_by_critic = [], []
def pictures_fixed(res):
    seen_by_scorer.append(store[res["photo_1_key"]])
    return [res["photo_1_key"]]
def hps_fixed(items):
    return [{"render 1": 0.2, "render 2": 0.9, "render 3": 0.4}.get(store[i["images"][0]].split(" seed")[0], 0.0)
            for i in items]
def check_fixed(p, res, best=None, history=()):
    seen_by_critic.append(store[res["photo_1_key"]])
    return {"score": 0, "points": 0, "signs": [], "scenes": ["s"], "_images": []}
seed_iter = iter(range(500, 600))
out = rc.retry("photos", dict(params, realism_retries=3), run_fixed, check_fixed, copy_fixed, progress.append,
               lambda: next(seed_iter), pictures=pictures_fixed, hps=hps_fixed, screen=lambda paths: False)
assert seen_by_scorer == ["render 1 seed 500", "render 2 seed 501", "render 3 seed 502"], seen_by_scorer
assert seen_by_critic == ["render 2 seed 501"], "the critic sees the render the scorer picked"
assert store[out["photo_1_key"]] == "render 2 seed 501" and out["realism_retry"]["best_try"] == 2

# ---- the scorer failing once: one render per round from then on (no wasted renders)
run, check, copy, seeds, runs, checked, hps, hps_calls, pictures, screen, screened = scorer_fakes([], [6, 5, 4])
out = rc.retry("photos", dict(params, realism_retries=5), run, check, copy, progress.append, seeds,
               pictures=pictures, hps=lambda items: (_ for _ in ()).throw(RuntimeError("ImportError: tensorboard")),
               screen=screen)
assert len(runs) == 5 and len(checked) == 3, (len(runs), checked)  # round 1: 3 renders, then 1 + 1
assert "rounds_of" not in out["realism_retry"]

# ---- a render failing on a later try keeps the best so far; on try 1 it fails the job
run, check_one, copy, seeds, runs, copies = fake("photos", [5, 3, 9])
def failing(p, real=run):
    if len(runs) == 2:
        runs.append(p)
        raise RuntimeError("the content filter flagged the photo")
    return real(p)
out = rc.retry("photos", params, failing, check_one, copy, progress.append, seeds)
assert out["realism_retry"]["stopped"] == "try 3 failed: the content filter flagged the photo", out["realism_retry"]
assert out["realism_retry"]["best_try"] == 2 and out["photo_1_key"].endswith("attempt_2_photo_1.png")
try:
    rc.retry("photos", params, lambda p: (_ for _ in ()).throw(RuntimeError("OOM")), check_one, copy, progress.append, seeds)
    raise AssertionError("a first try that fails fails the job")
except RuntimeError:
    pass


class JobCancelled(Exception):
    pass


# ---- cancel / time-out after a scored try: the best is kept; before any: the job is cancelled
run, check_one, copy, seeds, runs, copies = fake("video", [6, 4, 5])
def cancel_on_3(p, real=run):
    if len(runs) == 2:
        raise JobCancelled("cancelled")
    return real(p)
out = rc.retry("video", {"prompt": "p", "realism_retries": 25}, cancel_on_3, check_one, copy, progress.append, seeds)
assert out["realism_retry"]["stopped"] == "cancelled" and out["realism"]["score"] == 4
run, check_one, copy, seeds, runs, copies = fake("video", [6, 4])
def check_cancel_on_2(p, res, best=None, history=(), real=check_one):
    if len(runs) == 2:
        raise JobCancelled("timed out after 360 min")
    return real(p, res, best, history)
out = rc.retry("video", {"prompt": "p", "realism_retries": 25}, run, check_cancel_on_2, copy, progress.append, seeds)
assert out["realism_retry"]["stopped"] == "cancelled" and out["realism_retry"]["best_try"] == 1
try:
    rc.retry("video", {"prompt": "p", "realism_retries": 25}, lambda p: (_ for _ in ()).throw(JobCancelled("cancelled")),
             check_one, copy, progress.append, seeds)
    raise AssertionError("cancelling the first try cancels the job")
except JobCancelled:
    pass

# ---- every progress line of a try carries "try n/N · best x/10 · "; cleared at the end
labels = []
run, check_one, copy, seeds, runs, copies = fake("photos", [4, 2, 0])
rc.retry("photos", params, run, check_one, copy, progress.append, seeds, label=labels.append)
assert labels == ["try 1/25 · ", "try 2/25 · best 4/10 · ", "try 3/25 · best 2/10 · ", ""], labels

# ---- API: which jobs may retry
for body in [{"type": "video", "prompt": "a boat", "realism_check": True, "realism_retries": 26},
             {"type": "video", "prompt": "a boat", "realism_check": True, "realism_retries": 0.5},
             {"type": "video", "prompt": "a boat", "realism_retries": 5},
             {"type": "video", "prompt": "a boat", "realism_check": True, "realism_retries": 5, "seconds": 10},
             {"type": "video", "prompt": "a boat", "realism_check": True, "realism_retries": 5, "variations": 2},
             {"type": "video", "prompt": "a boat", "realism_check": True, "realism_retries": 5, "plan_only": True},
             {"type": "story", "story": "x", "realism_check": True, "realism_retries": 5},
             {"type": "write", "premise": "x", "realism_retries": 5}]:
    try:
        h._realism_retries(dict(body))
        raise AssertionError(body)
    except ValueError:
        pass
b = {"type": "video", "prompt": "a boat", "realism_check": True, "realism_retries": 25}
assert h._realism_retries(b) == 25 and b["seconds"] == 5, "a video with retries is a 5 s clip"
assert h._realism_retries({"type": "photos"}) is None
queued = []
h._queue_job = lambda client, job_type, params, **kw: queued.append(params) or h._resp(202, {})
h._resolve_avatars = lambda client, requested: [{"name": "dana", "reference_key": "k", "reference_keys": ["k"]}]
for extra, ok in [({"scenes": [{"prompt": "x"}], "count": 1}, True), ({"scenes": [{"prompt": "x"}, {"prompt": "y"}]}, False),
                  ({"scenes": [{"prompt": "x"}], "count": 3}, False),
                  ({"series": {"where": "a cafe"}, "count": 2}, False)]:
    r = h.create_job("m", dict({"type": "photos", "avatar": "dana", "realism_check": True, "realism_retries": 25}, **extra))
    assert (r["statusCode"] == 202) is ok, (extra, r)
assert queued[-1]["realism_retries"] == 25 and queued[-1]["count"] == 1

print("test_realism_retry: ok")
