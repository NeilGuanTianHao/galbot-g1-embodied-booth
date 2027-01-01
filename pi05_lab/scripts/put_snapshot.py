"""One new observation via the existing read-only LAB bridge, then offline CPU inference."""
import fcntl
import json
import os
import time

from backend.core import D, db, need, now, read, shadow_busy, uid, write
from g1_observe import free, lease, ROOT


def capture(*, grasp=False):
    with (D/"logs/put-shadow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        free()
        bridge = read(ROOT/"bridge.json")
        need(not lease() and not bridge["busy"] and 0 <= now()-bridge["time"] < 3, "Bridge busy")
        with db() as c:
            need(not shadow_busy(c), "Other session")
        p = ROOT/uid()
        p.mkdir(mode=0o700)
        write(p/"spec.json",dict(step=59211 if grasp else 12788,skill="GRASP" if grasp else "PUT",
                                 readonly=True,source="cpu_snapshot"))
        print(p.name,flush=True)
        start = time.monotonic()
        try:
            while time.monotonic()-start < 25:
                need(lease() in (None,p.name),"Another session")
                need(not (p/"closed.json").exists() and not (p/"failure.json").exists(),"Observer failure")
                write(ROOT/"lease.json",dict(id=p.name,time=now()))
                if read(p/"frame.json",{}).get("frame",0) >= 8:
                    break
                time.sleep(.18)
            else:
                raise TimeoutError("No fresh observation")
        finally:
            (p/"stop").touch()
            for _ in range(110):
                if (p/"closed.json").exists():
                    break
                time.sleep(.1)
        need(read(p/"closed.json",{}).get("code")==0,"Bridge close failed")
        return p


if __name__ == "__main__":
    need(os.environ.get("JAX_PLATFORMS")=="cpu" and os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    from training.shadow import main
    import psutil
    need(psutil.virtual_memory().available>32*2**30,"Insufficient host memory")
    folder=capture()
    main(folder.name,frozen=True)
    record=read(folder/"offline.json")
    print(json.dumps(dict(frame=record["frame"],flags=record["guard"]["flags"],
                          raw_peak=record["sim"]["peak_rad_s"],preview_peak=record["guard"]["sim"]["peak_rad_s"],
                          width=record["state"][7],clipped=record["guard"]["clipped"])),flush=True)
