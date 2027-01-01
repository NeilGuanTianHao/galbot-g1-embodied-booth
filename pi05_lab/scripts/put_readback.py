"""G1 PUT readback. No controller acquisition, command delivery or policy import."""
import bisect
import ctypes
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time

from g1_observe import ROOT, NAMES, free, lease, load

SDK = Path("/opt/galbot/galbot_sdk/linux-x86_64-gcc940/lib/libgalbot_sdk.so")
KNOWN = "3457a048f0988478d73480f03bfab250b4191948757accb35939217ae3a9bf49"


def idle():
    b = load(ROOT/"bridge.json")
    if lease() or b.get("busy", True) or not 0 <= time.time()-b["time"] < 3:
        raise RuntimeError("Observer busy or unavailable")
    free()


def probe():
    if ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) != 0:
        raise RuntimeError("Cannot disable dumps")
    if hashlib.sha256(SDK.read_bytes()).hexdigest() != KNOWN:
        raise RuntimeError("Unverified SDK version")
    from galbot_sdk.g1 import GalbotRobot, SensorType
    idle()
    robot = GalbotRobot()
    if not robot.init({SensorType.LEFT_ARM_CAMERA}, False):
        raise RuntimeError("Read-only SDK initialization failed")
    rows = {}
    try:
        time.sleep(1)
        idle()
        info = robot.get_device_information()
        if info.get("model") != "G1":
            raise RuntimeError("Unexpected device")
        groups = ["left_arm", "left_gripper"]
        names = [n for g in groups for n in robot.get_joint_names(True, [g])]
        if names != NAMES:
            raise RuntimeError("Unexpected joint order " + str(names))
        result = dict(model="G1", firmware=info.get("firmware_version"), sdk_sha256=KNOWN,
                      joints=names, timestamp=time.time(), control=False,
                      sdk_local_controller={g: robot.get_active_controller(g) for g in groups})
        pos, widths = {}, {}
        stop = time.monotonic()+10
        poll = 0
        while time.monotonic() < stop:
            if time.monotonic() > poll:
                idle()
                poll = time.monotonic()+2
            if lease() or load(ROOT/"bridge.json").get("busy", True):
                raise RuntimeError("New observation detected")
            arm = robot.get_joint_states(groups, [])
            width = robot.get_gripper_state("left_gripper")
            by_name = {s.joint_name: s for s in arm}
            if width is not None and width.timestamp_ns > 0:
                widths[int(width.timestamp_ns)] = float(width.width)
            if all(n in by_name for n in names):
                grip = by_name[names[-1]]
                t = int(grip.timestamp_ns)
                if t > 0:
                    pos[t] = float(grip.position)
            time.sleep(.003)
        print('feedback counts', len(pos), len(widths), 'latest ns', max(pos,default=0), max(widths,default=0),flush=True)
        clocks = sorted(widths)
        previous = -1
        skew = []
        for t in sorted(pos):
            i = bisect.bisect_left(clocks,t)
            choices = [v for v in clocks[max(0,i-1):i+1] if v > previous]
            if not choices:
                continue
            other = min(choices,key=lambda x:abs(x-t))
            if abs(other-t)>2_000_000:
                continue
            previous = other
            skew.append(abs(t-other)/1e6)
            a, b = pos[t], widths[other]
            if not all(math.isfinite(x) and 0 <= x <= .12 for x in [a,b]):
                raise ValueError("Invalid width feedback")
            rows[t] = (a*1000, b*1000)
        idle()
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()
    if len(rows) < 5:
        raise RuntimeError("Insufficient paired feedback within 2 ms")
    gap = max(abs(a-b) for a,b in rows.values())
    values = [a for a,b in rows.values()]
    result.update(samples=len(rows), exact=skew.count(0), max_skew_ms=max(skew),
                  max_diff_mm=gap, range_mm=[min(values), max(values)],
                  distinct_mm=len(set(map(round, values))), physical_calibration=False,
                  first_ns=str(min(rows)), last_ns=str(max(rows)))
    print(json.dumps(result, allow_nan=False), flush=True)
    if gap > .05:
        raise RuntimeError("SDK feedback mismatch")


if __name__ == "__main__":
    with (ROOT.parent/"logs/put-shadow.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        probe()
