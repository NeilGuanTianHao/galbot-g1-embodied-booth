"""PUT shadow diagnostics only. No device, publisher or controller access."""
import json
from pathlib import Path

import numpy as np

from training.g1_preview import ARM
from training.put_replay import require, stitch


def sdk_state(raw):
    q = np.asarray(raw, dtype=np.float64).copy()
    require(q.shape == (8,) and np.isfinite(q).all() and 0 <= q[7] <= .12, "Invalid G1 feedback")
    q[7] *= 1000
    return q


def starts(folder):
    folder = Path(folder)
    samples = []
    for i, ep in enumerate(json.loads((folder/"quality.json").read_text())["episodes"]):
        if ep["split"] == "train":
            with np.load(folder/f"ep{i}.npz", allow_pickle=False) as z:
                samples.append(z["state"][0,:7])
    a = np.asarray(samples, dtype=float)
    require(a.shape == (50,7) and np.isfinite(a).all(), "PUT v1 training starts")
    d = abs(a[:,None] - a[None]).max(axis=-1)
    np.fill_diagonal(d, np.inf)
    # Descriptive leave-one-out reference, not a hardware limit.
    return a, float(np.percentile(d.min(axis=1), 95))


def evaluate(preview, reference, frame, record):
    require(frame["device"] == "G1" and frame["frame"] == record["frame"]
            and str(frame["clock"]["base"]) == str(record["clock"]), "Observation mismatch")
    require(0 <= frame["skew"] <= 20 and 0 <= frame["joint_skew"] <= 12, "Timing mismatch")
    q = sdk_state(frame["state"])
    require(np.allclose(q,record["state"],rtol=0,atol=2e-5), "State or gripper units mismatch")
    require(np.allclose(q[:7],[frame["pose"][k] for k in ARM],rtol=0,atol=1e-6), "Pose mismatch")
    raw = np.asarray(record["action"],dtype=float)
    require(raw.shape == (50,8) and np.isfinite(raw).all(), "Invalid output")
    limits = np.array([preview.speed[k] for k in ARM])
    path = stitch(q[:7], np.zeros(7), raw[:,:7], limits)
    check = preview.check(frame["pose"], path)
    require("links" in check, "Incomplete robot pose")
    grip = np.clip(raw[:,7], 0, 100)
    bad = int(np.count_nonzero(grip != raw[:,7]))
    delta = abs(np.diff(np.vstack([q[:7],path]),axis=0))*30
    samples, radius = reference
    distance = float(np.min(np.max(abs(samples-q[:7]),axis=1)))
    # No conversion of this display-only result to physical gripper commands.
    flags = ["read_only","physical_mapping_unverified","scene_unverified"]
    if distance > radius:
        flags.append("outside_start")
    if bad:
        flags.append("raw_grip")
    if record["sim"]["speed"]:
        flags.append("raw_speed")
    if check["speed"] or (delta > .9*limits + 1e-8).any():
        flags.append("speed")
    if check["angles"] or record["sim"]["angles"]:
        flags.append("angles")
    if check["contacts"] or record["sim"]["contacts"]:
        flags.append("contacts")
    if grip[0] < 50 <= q[7] or grip[0] >= 50 > q[7]:
        flags.append("grip_transition")
    return dict(version=1, execution_allowed=False, flags=flags, sim=check,
                start_distance=distance, start_p95=radius, clipped=bad,
                max_grip_change=float(abs(grip-raw[:,7]).max()),
                end_error=float(abs(path[-1]-raw[-1,:7]).max()),
                first_rad=float(abs(path[0]-q[:7]).max()),
                values=np.column_stack((path,grip)).round(8).tolist())
