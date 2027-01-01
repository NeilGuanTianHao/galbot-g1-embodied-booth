"""Offline, paired GPU evaluation of the three saved GRASP V1 checkpoints."""
import argparse
import fcntl
import gc
import hashlib
import os
import time
from pathlib import Path

from backend.core import D, EX, PRO, db, get, need, read, write
from put_runtime_compare import check_idle

JOB = "d4bb2a482c0e42a3819363ad500ea15b"
VERSION = "ecf2285b8d874d6492d266fd9589fa22"
STEPS = (59211, 39474, 19737)


def run(output, batch_size):
    check_idle(0)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", JAX_PLATFORMS="cuda",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false")
    import jax
    import numpy as np
    from flax import nnx
    from training.runner import Batches, make
    from openpi.models import model

    need(jax.default_backend() == "gpu" and len(jax.devices()) == 1, "Expected one GPU")
    job = EX / JOB
    dataset = PRO / VERSION
    cfg = read(job / "config.json")
    metadata = read(job / "metadata.json")
    with db() as conn:
        need(get(conn, "jobs", JOB)["status"] == "completed", "Training is incomplete")
        for step in STEPS:
            entry = get(conn, "models", f"{JOB}-{step}")
            need(not entry["archived"] and entry["dataset"] == VERSION, "Unavailable model")
    need(cfg["mode"] == "full" and not cfg["fixture"] and cfg["dataset"] == VERSION, "Wrong job")
    need(metadata["total"] == metadata["trainable"] and metadata["end_step"] == max(STEPS), "Incomplete Full")
    need(hashlib.sha256((dataset / "SHA256SUMS").read_bytes()).hexdigest() == cfg["manifest_sha256"],
         "Dataset manifest changed")
    data = Batches(dataset, cfg["contract"], 50)
    need(data.axes == dict(state=list(range(8)), actions=list(range(8))), "Invalid mask")
    device = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    keys = data.indices["validation"]
    ids = sorted(set(i for i, _, _ in keys))
    need(len(ids) == 18 and len(keys) == 4590, "Unexpected split")
    review = read(dataset / "review.json")["items"]
    for i in ids:
        need(review[i]["origin"] == data.meta["episodes"][i]["origin"], "Wrong episode")
    write(output / "test.json", dict(job=JOB, dataset=VERSION, steps=STEPS, batch=batch_size, seed=173,
          device=jax.devices()[0].device_kind, windows=len(keys), episodes=ids, horizon=50))
    print("loading", len(keys), "windows", flush=True)
    batches = []
    for offset in range(0, len(keys), batch_size):
        if offset % (batch_size * 30) == 0:
            print("data", offset, flush=True)
            check_idle(0, loaded=True)
        selected = keys[offset:offset+batch_size]
        padded = selected + [selected[-1]] * (batch_size - len(selected))
        obs, actions = data.batch(padded, device)
        reference = np.stack([data.episodes[i][j:j+50] for i, j, _ in padded])
        np.testing.assert_allclose(data.unscale(actions), reference, atol=0.0001, rtol=0.0001)
        batches.append((obs, len(selected)))
    config = make(cfg).model
    infer = None
    for step in STEPS:
        check_idle(0, loaded=True)
        cp = job / "checkpoints" / str(step)
        need((cp / "_CHECKPOINT_METADATA").is_file() and (cp / "train_state").is_dir(), "Incomplete save")
        need(read(cp / "assets/g1/norm_stats.json") == read(dataset / "assets/g1/norm_stats.json"),
             "Normalization mismatch")
        print("restore", step, flush=True)
        net = config.load(model.restore_params(cp / "params"), remove_extra_params=False)
        net.eval()
        graph, weights = nnx.split(net)
        if infer is None:
            @jax.jit
            def infer(weights, key, obs):
                return nnx.merge(graph, weights).sample_actions(key, obs)
        predictions = []
        start = time.monotonic()
        for n, (obs, length) in enumerate(batches):
            if n % 40 == 0:
                check_idle(0, loaded=True)
                print(step, n, len(batches), round(time.monotonic() - start, 1), flush=True)
            y = np.asarray(infer(weights, jax.random.fold_in(jax.random.key(173), n), obs))
            need(y.shape == (batch_size, 50, 32) and np.isfinite(y).all() and not y[..., 8:].any(),
                 "Invalid sample")
            predictions.append(data.unscale(y[:length]).astype(np.float32))
        pred = np.concatenate(predictions)
        need(pred.shape == (len(keys), 50, 8) and np.isfinite(pred).all(), "Invalid predictions")
        with (output / f"{step}.tmp").open("wb") as f:
            np.savez(f, keys=np.asarray(keys), pred=pred)
        (output / f"{step}.tmp").replace(output / f"{step}.npz")
        print("complete", step, len(pred), flush=True)
        del weights, net, pred, predictions
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=16, choices=(4, 8, 16, 32))
    args = parser.parse_args()
    with (D / "logs/put-shadow.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, args.batch)
