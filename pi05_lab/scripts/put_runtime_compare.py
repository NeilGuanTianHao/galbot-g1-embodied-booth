"""Compare PUT checkpoints on saved observations without connecting to a robot."""
import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

from backend.core import D, EX, PRO, db, gpu, need, read, shadow_busy, write
from backend.mcap_rules import CAMERAS
from backend.shadow_worker import STEPS, valid
from training.shadow import JOB, PROMPT


def check_idle(index, *, loaded=False):
    with db() as conn:
        need(not shadow_busy(conn), "Another shadow session is active")
        active = conn.execute(
            "SELECT 1 FROM tasks WHERE json_extract(doc,'$.kind') IN ('train','autoconfig') "
            "AND json_extract(doc,'$.status') IN ('queued','running') LIMIT 1"
        ).fetchone()
        need(not active, "A LAB GPU job is active")
    card = next(x for x in gpu() if x["index"] == index)
    need(all(x["pid"] == os.getpid() for x in card["processes"]), "GPU has another process")
    if not loaded:
        need(card["free"] >= 30000 and card["util"] < 10, "GPU is not available")


def run(args):
    check_idle(args.gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    import jax
    import numpy as np
    from flax import nnx
    from openpi import transforms
    from openpi.models import model
    from training.g1_preview import ARM, Preview
    from training.runner import Batches, make

    need(jax.default_backend() == "gpu" and len(jax.devices()) == 1, "Expected one CUDA device")
    job = EX / JOB
    cfg = read(job / "config.json")
    need(cfg["mode"] == "full" and not cfg["fixture"], "Unexpected experiment")
    need(cfg["contract"]["views"] == CAMERAS and
         cfg["contract"]["axes"] == {"state": list(range(8)), "actions": list(range(8))},
         "Unexpected input contract")
    root = PRO / cfg["dataset"]
    data = Batches(root, cfg["contract"], 50)
    need(all(x["task"] == PROMPT for x in data.meta["episodes"]), "Unexpected prompt")
    cases = []
    for session in args.session:
        folder = D / "runtime" / session
        need(read(folder / "closed.json", {}).get("code") == 0, "Incomplete capture session")
        buf = folder / "input.npz"
        with np.load(buf, allow_pickle=False) as source:
            meta = json.loads(str(source["meta"]))
            images = {key: source[view] for key, view in zip(model.IMAGE_KEYS, ("base", "left", "right"), strict=True)}
        need(meta["device"] == "G1" and meta["skew"] <= 20 and meta["joint_skew"] <= 12,
             "Invalid observation")
        need(read(folder / "frame.json")["frame"] == meta["frame"], "Capture changed")
        need(all(a.shape == (224, 224, 3) and a.dtype == np.uint8 and a.std() > 1 for a in images.values()),
             "Invalid camera data")
        state = np.asarray(meta["state"], dtype=np.float32)
        need(state.shape == (8,) and np.isfinite(state).all(), "Invalid robot state")
        width = float(state[-1] * 1000)
        stats = data.stats["state"]
        settings = {"width_mm_proxy": width, "train_q01": float(stats.q01[-1]),
                    "train_q99": float(stats.q99[-1])}
        for label, value in settings.items():
            state[-1] = value
            obs = dict(image=images, image_mask={k: np.bool_(True) for k in images},
                       state=state.copy(), prompt=PROMPT)
            packed = transforms.PadStatesAndActions(32)(
                data.tokenize(transforms.Normalize(data.stats, use_quantiles=True)(obs)))
            inputs = model.Observation.from_dict(jax.tree.map(lambda a: jax.device_put(np.expand_dims(a, 0)), packed))
            cases.append(dict(session=session, frame=meta["frame"], input_sha256=hashlib.sha256(buf.read_bytes()).hexdigest(),
                              width_mm=width, setting=label, value=value, state=state.copy(), pose=meta["pose"], inputs=inputs))

    preview = Preview()
    velocity_limits = np.asarray([preview.speed[joint] for joint in ARM])
    model_config = make(cfg).model
    infer = None
    results = []
    for step in sorted(STEPS):
        check_idle(args.gpu, loaded=True)
        with db() as conn:
            need(valid(conn, step), f"Checkpoint {step} unavailable")
        checkpoint = job / "checkpoints" / str(step)
        need(read(checkpoint / "assets/g1/norm_stats.json") == read(root / "assets/g1/norm_stats.json"),
             "Normalization differs")
        print(f"Loading checkpoint {step}", flush=True)
        net = model_config.load(model.restore_params(checkpoint / "params"), remove_extra_params=False)
        net.eval()
        graph, weights = nnx.split(net)
        if infer is None:
            @jax.jit
            def infer(params, key, obs):
                return nnx.merge(graph, params).sample_actions(key, obs)
            np.asarray(infer(weights, jax.random.key(173), cases[0]["inputs"]))
        for case in cases:
            check_idle(args.gpu, loaded=True)
            for seed in (173, 174, 175):
                beg = time.monotonic()
                output = np.asarray(infer(weights, jax.random.key(seed), case["inputs"]))
                duration = (time.monotonic() - beg) * 1000
                need(output.shape == (1, 50, 32) and np.isfinite(output).all() and not output[..., 8:].any(),
                     "Unexpected model output")
                pred = data.unscale(output)[0]
                need(pred.shape == (50, 8) and np.isfinite(pred).all(), "Unexpected prediction")
                angle_samples = np.vstack([case["state"][:7], pred[:, :7]])
                speeds = np.abs(np.diff(angle_samples, axis=0)) * 30
                sim = preview.check(case["pose"], pred)
                need(not sim.get("missing"), "Incomplete body feedback")
                opens = np.flatnonzero(pred[:, 7] >= 50)
                results.append(dict(
                    step=step, seed=seed, **{k: case[k] for k in
                        ("session", "frame", "input_sha256", "width_mm", "setting", "value")},
                    inference_ms=duration, first_over=(np.flatnonzero(speeds[0] > velocity_limits) + 1).tolist(),
                    later_over=int((speeds[1:] > velocity_limits).any(axis=1).sum()),
                    first_peak=float(speeds[0].max()), angle_over=sim["angles"],
                    contacts=sim["contacts"], grip_min=float(pred[:, 7].min()),
                    grip_max=float(pred[:, 7].max()), grip_out=int(((pred[:, 7] < 0) | (pred[:, 7] > 100)).sum()),
                    grip_cross_50=int(opens[0] + 1) if len(opens) else None))
        del net, weights
        print(f"Finished checkpoint {step}", flush=True)
    write(args.output, dict(job=JOB, dataset=cfg["dataset"], device=jax.devices()[0].device_kind,
                            boot_source="saved observations", results=results))


def main():
    import re

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=(0, 1), default=0)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("session", nargs="+")
    args = parser.parse_args()
    if not all(re.fullmatch(r"[0-9a-f]{32}", x) for x in args.session):
        parser.error("invalid session ID")
    if args.output.exists():
        parser.error("output already exists")
    with (D / "logs" / "put-shadow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
