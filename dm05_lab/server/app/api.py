from data import *
import time, os, sys, threading, subprocess, shutil, uuid
from typing import Literal
from fastapi import FastAPI, Request, Response, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict
from starlette.middleware.trustedhost import TrustedHostMiddleware

app = FastAPI(title="DM0.5 LAB · G1", version="1.0")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
lock = threading.RLock()
active = {}


@app.middleware("http")
async def guard(req: Request, call_next):
    if req.method != "GET" and (
        req.headers.get("X-DM05") != "1"
        or req.headers.get("origin", "http://127.0.0.1:7875")
        not in ("http://127.0.0.1:7875", "http://localhost:7875")
    ):
        return Response(status_code=403)
    res = await call_next(req)
    res.headers["Cache-Control"] = "no-store"
    res.headers["X-Frame-Options"] = "DENY"
    return res


@app.exception_handler(ValueError)
async def invalid(req, exc):
    return JSONResponse({"detail": str(exc)}, status_code=400)


@app.get("/")
def index():
    return FileResponse("/lab/index.html")


@app.get("/ui.js")
def js():
    return FileResponse("/lab/ui.js", media_type="text/javascript")


@app.get("/ui.css")
def css():
    return FileResponse("/lab/ui.css", media_type="text/css")


from fsdp_g1_v1.g1_profile import settings,DIGEST,RAW
from pydantic import model_validator
class Config(BaseModel):
    profile: Literal["standard","dm05_original"]="standard"
    @model_validator(mode="before")
    @classmethod
    def preset(cls,v):
        if isinstance(v,dict) and v.get("profile")=="dm05_original":
            if any(k in v and v[k]!=value for k,value in settings().items()):
                raise ValueError("Original profile is locked")
            return {**v,**settings()}
        return v
    @model_validator(mode="after")
    def check_standard(self):
        if self.profile=="standard" and (self.patience is None or self.validation is None):
            raise ValueError("standard profile needs intervals")
        return self
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    name: str = Field(min_length=1, max_length=80)
    dataset: str = Field(pattern="^[a-f0-9]{32}$")
    base: Literal["base", "mem"] = "base"
    mode: Literal["full", "lora"] = "lora"
    rank: Literal[8, 16, 32, 64] = 16
    flow: Literal[1, 2, 4, 8] = 1
    reward: Literal["off", "return", "manual", "advantage"] = "off"
    gamma: float = Field(default=0.92, ge=0.5, le=1)
    beta: float = Field(default=3, ge=0, le=8)
    gpu: Literal[0, 1] = 0
    batch: int = Field(default=1, ge=1, le=64)
    steps: int = Field(default=1000, ge=1, le=200000)
    lr: float = Field(default=0.0001, gt=0, le=0.005)
    validation: int | None = Field(default=100, ge=1, le=100000)
    save: int = Field(default=200, ge=1, le=100000)
    patience: int | None = Field(default=5, ge=0, le=200)
    warmup: int = Field(default=50, ge=0, le=50000)
    seed: int = Field(default=42, ge=0, le=999999)


class Score(BaseModel):
    score: float | None = Field(ge=0, le=1)


def scores(i):
    return read(R / (i + ".scores.json"), {})


@app.get("/api/v1/datasets")
def versions():
    result = []
    for v in health()["datasets"]:
        try:
            d, eps, p = dataset(v["id"])
            result.append(
                dict(
                    **d,
                    scored=len(scores(v["id"])),
                    success=sum(e["success"] is True for e in eps),
                )
            )
        except (KeyError, OSError, ValueError) as err:
            result.append(dict(**v, error=str(err)))
    return result


@app.get("/api/v1/datasets/{key}")
def detail(key: str):
    d, eps, p = dataset(key)
    return dict(**d, episodes=eps, scores=scores(key))


@app.get("/api/v1/datasets/{key}/preview")
def preview(key: str, ep: int, frame: int, cam: int):
    d, eps, p = dataset(key)
    need(
        0 <= ep < len(eps) and 0 <= frame < eps[ep]["length"] and 0 <= cam < 3, "帧越界"
    )
    return Response(
        image(p, ep, frame, cam),
        media_type=(
            "image/png" if image(p, ep, frame, cam)[:4] == b"\x89PNG" else "image/jpeg"
        ),
    )


@app.get("/api/v1/datasets/{key}/series/{ep}")
def series(key: str, ep: int):
    _, eps, p = dataset(key)
    need(0 <= ep < len(eps), "轨迹越界")
    with np.load(p / f"ep{ep}.npz") as f:
        return {k: f[k].round(5).tolist() for k in ("actions", "state")}


@app.put("/api/v1/datasets/{key}/scores/{ep}")
def score(key: str, ep: int, b: Score):
    with lock:
        _, eps, p = dataset(key)
        need(0 <= ep < len(eps) and eps[ep]["split"] == "train", "仅训练轨迹可评分")
        s = scores(key)
        if b.score is None:
            s.pop(str(ep), None)
        else:
            s[str(ep)] = b.score
        write(R / (key + ".scores.json"), s)
        return s


def system():
    h = health()
    h.pop("datasets", None)
    return dict(
        **h,
        freeGB=round(shutil.disk_usage(R).free / 2**30, 1),
        stale=time.time() - h["ts"] > 18,
        active=list(active),
    )


app.get("/api/v1/system")(system)


def check(c, s=None):
    d, eps, p = dataset(c.dataset)
    s = scores(c.dataset) if s is None else s
    if c.reward == "manual":
        need(
            len(s) >= 2 and len(set(s.values())) >= 2,
            "请先为至少两条训练轨迹给出不同的评分",
        )
    if c.reward in ["return", "advantage"]:
        need(
            all(isinstance(x["success"], bool) for x in eps if x["split"] == "train"),
            "存在未知结果",
        )
        need(
            c.gamma < 1 and not (c.beta == 0),
            "启用奖励时，请使用小于 1 的折扣和正的强度",
        )
    need(c.reward == "off" or c.beta > 0, "加权强度必须为正")
    h = system()
    base = "DM05" if c.base == "base" else "DM05-MEM-Robodojo-Sim"
    need((Path("/weights") / base / "model.safetensors").is_file(), "未找到权重")
    reasons = []
    if h["stale"]:
        reasons.append("服务器状态过期")
    if h["busy"]:
        reasons.append("π0.5 作业或队列运行中")
    if active:
        reasons.append("已有 DM0.5 任务")
    if not any(
        not g["busy"] and g["used"] < 2500 and g["id"] == c.gpu for g in h["gpu"]
    ):
        reasons.append("所选 GPU 未空闲")
    if h["freeGB"] < (30 if c.mode == "lora" else 130):
        reasons.append("快照盘空间不足")
    if c.profile=="dm05_original":
        if not {0,1}.issubset({g["id"] for g in h["gpu"] if not g["busy"] and g["used"]<2500}):
            reasons.append("DM05 FSDP1 requires both GPU 0 and GPU 1 idle")
        if h["freeGB"]<300:reasons.append("DM05 requires 300 GiB free")
    return dict(
        blocked=reasons,
        windows=d["train_windows"],
        fingerprint=d["fingerprint"],
        contract=d["contract"],
        dataset_name=d["name"],
        version=d["version"],
        scores=s if c.reward == "manual" else {},
    )


@app.post("/api/v1/jobs/check")
def preflight(c: Config):
    return check(c)


@app.post("/api/v1/jobs")
def create(c: Config):
    with lock:
        snap = check(c)
        snap.pop("blocked")
        r = R / uuid.uuid4().hex
        r.mkdir()
        write(
            r / "spec.json",
            dict(**snap, id=r.name, created=time.time(), config=c.model_dump(), **(dict(profile_sha256=DIGEST,original=RAW) if c.profile=="dm05_original" else {})),
        )
        return job(r.name)


def folder(i):
    need(
        re.fullmatch("[a-f0-9]{32}", i) and (R / i / "spec.json").is_file(), "未知实验"
    )
    return R / i


def checkpoints(r):
    if read(r/"spec.json")["config"].get("profile")=="dm05_original":
        return sorted(int(p.parent.name.split("-")[1]) for p in r.glob("checkpoint-*/complete.json") if any(p.parent.glob("model*.safetensors")))
    return sorted(
        [
            int(p.parent.name[5:])
            for p in r.glob("step-*/complete.json")
            if (p.parent / "resume.pt").exists()
        ]
    )


def metrics(r):
    p = r / "metrics.jsonl"
    return (
        [json.loads(x) for x in p.read_text().splitlines() if x.endswith("}")]
        if p.exists()
        else []
    )


@app.get("/api/v1/jobs/{i}")
def job(i: str):
    with lock:
        r = folder(i)
        s = read(r / "spec.json")
        ms = metrics(r)
        st = read(r / "result.json", dict(status="draft"))
        if i not in active and st["status"] in ("running", "stopping"):
            st["status"] = "interrupted"
        if i in active and (r / "stop").exists():
            st["status"] = "stopping"
        return dict(
            **s,
            **st,
            checkpoints=checkpoints(r),
            best=read(r / "best.json"),
            last=ms[-1] if ms else {},
            evaluation=next((m for m in reversed(ms) if "val" in m), None),
            sampling=read(r / "sampling.json", {}).get("effective"),
        )


@app.get("/api/v1/jobs")
@app.get("/api/v1/experiments")
def jobs():
    return sorted(
        [job(p.parent.name) for p in R.glob("*/spec.json")], key=lambda j: -j["created"]
    )


def monitor(i, proc):
    code = proc.wait()
    with lock:
        r = folder(i)
        if code or read(r / "result.json")["status"] in ("running", "stopping"):
            write(
                r / "result.json", dict(status="failed", code=code, ended=time.time())
            )
        active.pop(i, None)


def launch(i, resume):
    with lock:
        r = folder(i)
        j = job(i)
        c = Config(**j["config"])
        dual=c.profile=="dm05_original"
        if dual:
            need(not resume,"Model-only checkpoints do not support resume")
            need(j.get("profile_sha256")==DIGEST and j.get("original")==RAW,"Original profile changed")
        if resume:
            need(
                j["status"] in ("interrupted", "failed", "stopped")
                and j["checkpoints"]
                and j["checkpoints"][-1] < c.steps,
                "无可用恢复点",
            )
        else:
            need(j["status"] == "draft", "仅可启动草稿")
        info = check(c, j["scores"])
        need(j["fingerprint"] == info["fingerprint"], "源版本发生更改")
        need(not info["blocked"], " / ".join(info["blocked"]))
        (r / "stop").unlink(missing_ok=True)
        cmd = [sys.executable, "-u", "/lab/fsdp_g1_v1/launch.py" if dual else "/lab/train.py", i]
        if resume:
            cmd.append("step-" + str(j["checkpoints"][-1]))
        with (r / "train.log").open("ab") as f:
            proc = subprocess.Popen(
                cmd,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES="0,1" if dual else str(c.gpu)),
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        active[i] = proc
        write(r / "result.json", dict(status="running", started=time.time()))
        threading.Thread(target=monitor, args=(i, proc), daemon=True).start()
        return job(i)


@app.post("/api/v1/jobs/{i}/start")
def start(i: str):
    return launch(i, False)


@app.post("/api/v1/jobs/{i}/resume")
def resume(i: str):
    return launch(i, True)


@app.post("/api/v1/jobs/{i}/stop")
def stop(i: str):
    with lock:
        r = folder(i)
        need(i in active, "任务未运行")
        (r / "stop").touch()
        return dict(status="stopping")


@app.get("/api/v1/experiments/{i}/metrics")
def history(i: str):
    return metrics(folder(i))


@app.get("/api/v1/jobs/{i}/logs")
def logs(i: str):
    f = folder(i) / "train.log"
    if not f.exists():
        return ""
    with f.open("rb") as stream:
        stream.seek(max(0, f.stat().st_size - 16000))
        return stream.read().decode("utf8", errors="replace")


@app.get("/api/v1/models")
def models():
    return [j for j in jobs() if j["checkpoints"]]


@app.get("/api/v1/models/{i}/{step}/download")
def export(i: str, step: int):
    r = folder(i)
    need(i not in active and step in checkpoints(r), "快照未完成或实验未结束")

    def stream():
        with subprocess.Popen(
            ["tar", "--exclude=resume.pt", "-C", str(r), "-cf", "-", (f"checkpoint-{step}" if (r/f"checkpoint-{step}"/"complete.json").is_file() else f"step-{step}")],
            stdout=subprocess.PIPE,
        ) as proc:
            try:
                while chunk := proc.stdout.read(1024 * 1024):
                    yield chunk
            finally:
                proc.stdout.close()

    return StreamingResponse(
        stream(),
        media_type="application/x-tar",
        headers={"Content-Disposition": f'attachment; filename="DM05-{i}-{step}.tar"'},
    )
