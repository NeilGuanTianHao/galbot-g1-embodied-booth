import sys, time, os, shutil
from data import *

run = R / sys.argv[1]


def finish(state):
    write(run / "result.json", dict(status=state, ended=time.time()))


def guard():
    h = health()
    need(time.time() - h["ts"] < 18 and not h["busy"], "原平台正在运行或状态已过期")
    card = next(
        g for g in h["gpu"] if g["id"] == int(os.environ["CUDA_VISIBLE_DEVICES"])
    )
    need(not card["busy"] and card["used"] < 2500, "GPU 正在使用")


guard()
from engine import Engine
import torch

guard()
e = Engine(run, "cuda")
c = e.cfg
if (run / "stop").exists():
    finish("stopped")
    sys.exit()
e.build()
step, best, bad = 0, float("inf"), 0
if len(sys.argv) > 2:
    step, best, bad = e.restore(run / sys.argv[2])
    lines = [
        x
        for x in (run / "metrics.jsonl").read_text().splitlines()
        if json.loads(x)["step"] <= step
    ]
    (run / "metrics.jsonl").write_text("\n".join(lines) + "\n")
stop = run / "stop"
last = step


def log(m):
    with (run / "metrics.jsonl").open("a") as f:
        f.write(json.dumps(m, allow_nan=False) + "\n")
    print(m, flush=True)


for n in range(step + 1, c["steps"] + 1):
    if stop.exists():
        break
    start = time.time()
    m = e.update(n)
    m["seconds"] = round(time.time() - start, 3)
    m["gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    step = n
    improved = False
    if not stop.exists() and (n % c["validation"] == 0 or n == c["steps"]):
        print("验证中", n, flush=True)
        m.update(e.validate())
        if "val" in m:
            improved = m["val"] < best
            if improved:
                best = m["val"]
            bad = 0 if improved else bad + 1
            m.update(best=best, bad=bad)
    log(m)
    early = c["patience"] > 0 and bad >= c["patience"] and n < c["steps"]
    if improved or early or n % c["save"] == 0 or n == c["steps"] or stop.exists():
        need(shutil.disk_usage(R).free > 2**30 * (10 if e.lora else 45), "快照空间不足")
        e.save(n, best, bad, improved)
        last = n
    if early or stop.exists():
        break
if last != step:
    e.save(step, best, bad, False)
finish(
    "completed"
    if step == c["steps"]
    else "stopped" if stop.exists() else "early_stopped"
)
