"""Replay terminal demonstration frames with the PUT policy. No hardware or control transport."""
import fcntl
import hashlib
import os
from pathlib import Path
import sys

from backend.core import D, EX, PRO, db, get, need, read, write
from grasp_v1_eval import JOB, VERSION, check_idle

PUT = "42c9ff15997c499e9a80217079a06d55"
PV = "9e1648b1ba78473684b503554f164e25"
STEP = 12788


def run(folder):
    check_idle(0)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", JAX_PLATFORMS="cuda",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false")
    import jax
    import numpy as np
    from training.runner import Batches, make
    from training.put_replay import first_open
    from openpi.models import model
    from openpi.shared.nnx_utils import module_jit
    from openpi import transforms

    need(jax.default_backend() == "gpu" and len(jax.devices()) == 1, "Expected one GPU")
    with db() as conn:
        row = get(conn, "models", f"{PUT}-{STEP}")
        need(not row["archived"] and row["dataset"] == PV, "Bad PUT record")
    datasets = []
    for job, version in [(JOB, VERSION), (PUT, PV)]:
        cfg = read(EX / job / "config.json")
        need(cfg["dataset"] == version and not cfg["fixture"], "Dataset mismatch")
        need(hashlib.sha256((PRO / version / "SHA256SUMS").read_bytes()).hexdigest()
             == cfg["manifest_sha256"], "Manifest changed")
        contract = cfg["contract"]
        if datasets:
            for key in ("views", "format", "units", "frame", "gripper", "state_names", "action_names", "axes"):
                need(contract[key] == previous[key], "IO mismatch: " + key)
        previous = contract
        datasets.append(Batches(PRO / version, contract, 50))
    grasp, put = datasets
    need(put.axes == dict(state=list(range(8)), actions=list(range(8))), "Unexpected mask")
    prompt, = {x["task"] for x in put.meta["episodes"]}
    cp = EX / PUT / "checkpoints" / str(STEP)
    need(read(cp / "assets/g1/norm_stats.json") == read(PRO / PV / "assets/g1/norm_stats.json"),
         "PUT normalization mismatch")
    starts = {i: np.load(put.path / f"ep{i}.npz")["state"][0]
              for i, x in enumerate(put.meta["episodes"]) if x["split"] == "train"}
    need(len(starts) == 50, "Unexpected reference split")
    inputs, records = [], []
    for data in datasets:
        end = 0
        for i, episode in enumerate(data.meta["episodes"]):
            start, end = end, end + episode["length"]
            if episode["split"] != "validation":
                continue
            idx = end - 1 if data is grasp else start
            row = data.reader[idx]
            pose = row["observation.state"].numpy().copy()
            np.testing.assert_allclose(pose, np.load(data.path / f"ep{i}.npz")["state"][idx-start], atol=1e-6)
            images = {k: (row[put.views[v]].numpy().transpose(1, 2, 0)*255).round().astype(np.uint8)
                      for k, v in zip(model.IMAGE_KEYS, ("base", "left", "right"))}
            raw = dict(image=images, image_mask={k: np.bool_(True) for k in images}, state=pose.copy(), prompt=prompt)
            packed = transforms.PadStatesAndActions(32)(put.tokenize(transforms.Normalize(
                put.stats, use_quantiles=True)(raw)))
            if data is put:
                ref = put.item((i, 0, start))
                # Compare pre-batch inputs, including the scalar camera masks.
                ref.pop("actions")
                jax.tree.map(np.testing.assert_array_equal, packed, ref)
            inputs.append(packed)
            gap, nearest = min((float(abs(pose[:7]-p[:7]).max()), j) for j, p in starts.items())
            records.append(dict(group="grasp_end" if data is grasp else "put_start", dataset_index=i,
                                frame=idx-start, nearest_put_train=nearest, nearest_gap_rad=gap,
                                nearest_grip_diff=float(abs(pose[7]-starts[nearest][7])),
                                grip_feedback=float(pose[7]), state=pose.tolist()))
    need(len(records) == 24, "Unexpected sample count")
    check_idle(0, loaded=True)
    net = make(cfg).model.load(model.restore_params((cp / "params").resolve()), remove_extra_params=False)
    net.eval()
    sample = module_jit(net.sample_actions)
    result = []
    for seed in (173, 174, 175):
        for offset in range(0, len(records), 8):
            check_idle(0, loaded=True)
            batch = jax.tree.map(lambda *a: np.stack(a), *inputs[offset:offset+8])
            obs = jax.device_put(model.Observation.from_dict(batch))
            out = np.asarray(sample(jax.random.fold_in(jax.random.key(seed), offset), obs))
            need(out.shape == (8, 50, 32) and not out[..., 8:].any() and np.isfinite(out).all(), "Bad output")
            pred = put.unscale(out)
            need(np.isfinite(pred).all(), "Invalid targets")
            for r, y in zip(records[offset:offset+8], pred, strict=True):
                delta = abs(y[0, :7] - r["state"][:7])
                result.append(dict(**r, seed=seed, first_gap_rad=float(delta.max()),
                                   axis=int(delta.argmax()+1), first_grip=float(y[0, 7]),
                                   opens_at=first_open(y[:, 7])))
            print("completed", seed, offset+8, flush=True)
    write(folder / "probe.json", dict(job=PUT, step=STEP, version=PV, prompt=prompt, rows=result))


if __name__ == "__main__":
    with (D / "logs/put-shadow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(Path(sys.argv[1]))
