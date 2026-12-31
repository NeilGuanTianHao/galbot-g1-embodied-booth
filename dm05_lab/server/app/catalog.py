"""Read-only publisher. Never expose the LAB database or account tables to Docker."""

import json, sqlite3, time, subprocess, traceback
from pathlib import Path

root = Path("/data2/dm05-lab/catalog")


def save(x):
    tmp = root / "health.tmp"
    tmp.write_text(json.dumps(x, ensure_ascii=False))
    tmp.replace(root / "health.json")


def refresh():
    db = sqlite3.connect(
        "file:/data/pi05-g1/database/lab.sqlite?mode=ro", uri=True, timeout=3
    )
    try:
        db.execute("begin")
        versions = []
        for (doc,) in db.execute("select doc from versions order by created desc"):
            v = json.loads(doc)
            k = v.get("contract") or {}
            if (
                v.get("status") == "ready"
                and k.get("confirmed")
                and k.get("format") == "mcap-left-position-v1"
            ):
                versions.append(
                    {key: v[key] for key in ["id", "name", "version", "contract"]}
                )
        busy = []
        for table in (
            "jobs",
            "assessments",
            "autoconfig",
            "runtime",
            "tasks",
            "training_queue",
        ):
            for status, enabled in db.execute(
                f"select json_extract(doc,'$.status'),json_extract(doc,'$.enabled') from {table}"
            ):
                if (
                    status
                    in (
                        "loading",
                        "connecting",
                        "starting",
                        "running",
                        "queued",
                        "stopping",
                        "cancelling",
                        "probing",
                    )
                    or enabled
                ):
                    busy.append(table)
                    break
    finally:
        db.close()

    def query(typ, q):
        return [
            s.split(", ")
            for s in subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-" + typ + "=" + q,
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=4,
            )
            .strip()
            .splitlines()
        ]

    cards = query(
        "gpu",
        "index,name,memory.total,memory.used,utilization.gpu,temperature.gpu,uuid",
    )
    used = [row[0] for row in query("compute-apps", "gpu_uuid,pid")]
    save(
        dict(
            ts=time.time(),
            datasets=versions,
            busy=busy,
            gpu=[
                dict(
                    id=int(i),
                    name=n,
                    total=int(t),
                    used=int(m),
                    util=int(u),
                    temp=int(h),
                    busy=g in used,
                )
                for i, n, t, m, u, h, g in cards
            ],
        )
    )


while True:
    try:
        refresh()
    except Exception:
        traceback.print_exc()
        save(dict(ts=0, busy=["数据或 GPU 状态读取失败"], gpu=[], datasets=[]))
    time.sleep(4)
