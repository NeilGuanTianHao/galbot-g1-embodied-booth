"""Supervise only the worker's own training child. Never requeue a failed job."""
import time
import subprocess
import shutil
from backend.core import read,write
from training.rolling import GIB,disk_state


def failure_reason(log,code):
    if log.is_file():
        with log.open("rb") as f:
            f.seek(max(0,log.stat().st_size-32768))
            tail=f.read().decode(errors="replace").lower()
        for name,tokens in (
            ("GPU OOM",("out of memory","resource_exhausted","cuda_error_out_of_memory","failed to allocate")),
            ("FSDP communication",("nccl error","ncclunhandled","collective operation","all-reduce failed","rendezvous timeout")),
            ("nonfinite",("nonfinite","non-finite","out of range float","floatingpointerror")),
            ("GPU fault",("cuda_error","gpu has fallen","cuda error","xid error")),
            ("checkpoint",("orbax","ocdbt","checkpoint","no space left","ioerror","oserror"))):
            if any(t in tail for t in tokens):return f"{name} · exit {code} · train.log"
    return f"训练进程退出码 {code}，请查看 train.log"


class Watch:
    def __init__(self,folder,cards):
        self.folder=folder
        self.expected={x["uuid"] for x in cards if int(x["index"]) in (0,1)}
        self.next=0
        self.since=time.monotonic()
        self.progress=None

    def tick(self):
        now=time.monotonic()
        if now<self.next:return
        self.next=now+30
        free=shutil.disk_usage((self.folder/"checkpoints").resolve(strict=True)).free
        plan=read(self.folder/"retention.json",{})
        status=disk_state(free,plan.get("estimate",60*GIB))
        write(self.folder/"watch.json",status)
        raw=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.total,ecc.errors.uncorrected.volatile.total",
            "--format=csv,noheader,nounits"],text=True,timeout=10)
        found=set()
        for row in raw.strip().splitlines():
            idx,uuid,total,ecc=(x.strip() for x in row.split(","))
            if idx not in ("0","1"):continue
            if not total.isdigit() or int(total)<=0 or (ecc.isdigit() and int(ecc)>0):
                raise RuntimeError("GPU fault: invalid memory or uncorrectable ECC")
            found.add(uuid)
        if len(found)!=2 or found!=self.expected:raise RuntimeError("GPU disappeared or device UUID changed")
        marks=[]
        for name in ("metrics.jsonl","metadata.json","validation-progress.json","retention.json"):
            p=self.folder/name
            marks.append(p.stat().st_mtime_ns if p.is_file() else 0)
        if marks!=self.progress or read(self.folder/"disk.json",{}).get("paused"):
            self.since=now
            self.progress=marks
        elif now-self.since>1800:
            raise RuntimeError("GPU/FSDP watchdog: no progress for 30 minutes")


def stop_child(proc):
    if proc.poll() is not None:return
    proc.terminate()
    try:proc.wait(timeout=90)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=20)
