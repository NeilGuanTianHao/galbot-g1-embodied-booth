"""Read-only diagnostics for published PUT demonstrations and saved validation runs."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def stats(samples, limits):
    speeds = np.vstack(samples)
    flags = speeds > limits
    peaks = speeds.max(axis=1)
    return {
        "n": len(peaks), "over": int(flags.any(axis=1).sum()),
        "joints": flags.sum(axis=0).tolist(),
        "p50": float(np.median(peaks)), "p95": float(np.percentile(peaks, 95)),
        "peak": float(peaks.max()),
    }


def summarize_demo(dataset):
    quality = read(dataset / "quality.json")
    review = read(dataset / "review.json")
    fps = review["fps"]
    require(fps == 30 and review["id"] == "9e1648b1ba78473684b503554f164e25", "PUT v1 required")
    urdf = Path(__file__).resolve().parents[1] / "configs/g1-description/urdf/galbot_one_golf_fixed_base.urdf"
    robot = ET.parse(urdf)
    limits = np.array([float(robot.find(f'.//joint[@name="left_arm_joint{i}"]/limit').get("velocity"))
                       for i in range(1, 8)])
    require(np.allclose(limits, 1.5), "Recheck report assumptions for a new URDF")
    measurements = collections.defaultdict(list)
    validation = {}
    episodes = []
    offsets = range(-9, 16)
    lag_errors = []
    for index, (meta, item) in enumerate(zip(quality["episodes"], review["items"], strict=True)):
        require(meta["origin"] == item["origin"], "Episode origin mismatch")
        ep = item["episode"]["index"]
        with np.load(dataset / f"ep{index}.npz", allow_pickle=False) as block:
            state, target = (block[k].astype(float) for k in ("state", "actions"))
            clock = block["timestamp"]
        require(state.shape == target.shape == (meta["length"], 8), "Incorrect state/action shape")
        require(np.isfinite(state).all() and np.isfinite(target).all(), "Non-finite input")
        require(np.allclose(np.diff(clock), 1 / fps, atol=1e-5), "Unexpected sampling grid")
        arm, goal = state[:, :7], target[:, :7]
        gap = np.abs(goal - arm) * fps
        feedback = np.abs(np.diff(arm, axis=0)) * fps
        commands = np.abs(np.diff(goal, axis=0)) * fps
        measurements["gap"].append(gap)
        measurements["initial"].append(gap[:1])
        measurements["feedback"].append(feedback)
        measurements["commands"].append(commands)
        # Positive lag compares the target now with measured feedback later.
        # Keep exactly the same target frames at every lag within the episode.
        base = np.arange(9, len(arm) - 15)
        lag_errors.append([np.abs(goal[base] - arm[base + shift]).mean() for shift in offsets])
        opening = np.flatnonzero(target[:, 7] >= 50)
        require(len(opening) and opening[0] > 0 and np.all(np.diff(opening) == 1)
                and opening[-1] == len(target) - 1, "Expected a single opening")
        episode = {
            "ep": ep, "file": Path(item["episode"]["source_segment"]["file"]).name,
            "split": meta["split"], "frames": len(arm), "opens": int(opening[0]),
            "initial": float(gap[0].max()), "gap": stats([gap], limits)["over"],
            "feedback": stats([feedback], limits)["over"],
            "peak_feedback": float(feedback.max()), "peak_frame": int(feedback.max(axis=1).argmax() + 1),
        }
        episodes.append(episode)
        if meta["split"] == "validation":
            require(ep not in validation, "Duplicate validation episode")
            validation[ep] = target[:, 7]
    errors = np.asarray(lag_errors)
    summary = {
        "dataset": review["id"], "episodes": episodes,
        "metrics": {name: stats(values, limits) for name, values in measurements.items()},
        "lag": dict(offsets=list(offsets), mae=errors.mean(axis=0).tolist(),
                    best_per_episode=[list(offsets)[i] for i in errors.argmin(axis=1)]),
    }
    return summary, validation


def summarize_predictions(folder, validation):
    expected = {(ep, start) for ep, seq in validation.items() for start in range(len(seq) - 49)}
    require(len(expected) == 983, "Incomplete validation set")
    reference = read(folder / "all.json")
    results = {}
    for step in ("4263", "8526", "12788"):
        source = folder / f"all-{step}.json"
        records = read(source)
        require(len(records) == len(expected) and
                {(x["ep"], x["start"]) for x in records} == expected, "Missing or duplicated window")
        windows = []
        for row in records:
            ep, start = row["ep"], row["start"]
            crossing = np.flatnonzero(validation[ep][start:start+50] >= 50)
            truth = int(crossing[0]) if len(crossing) else None
            kind = "hold" if truth is None else "open" if truth == 0 else "release"
            require(truth == row["truth"] and kind == row["kind"], "Saved validation labels differ")
            pred = row["pred"]
            require(pred is None or 0 <= pred < 50, "Bad prediction index")
            windows.append(dict(ep=ep, start=start, truth=truth, pred=pred, sustained=row["sustained"],
                                peak=round(row["max"], 3), minimum=round(row["min"], 3)))
        hold = [w for w in windows if w["truth"] is None]
        errors = [w for w in hold if w["pred"] is not None]
        require(len(errors) == reference[step]["all"]["premature"], "Hold count mismatch")
        results[step] = dict(windows=windows, sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data, validation = summarize_demo(args.dataset)
    data["runs"] = summarize_predictions(args.evaluation, validation)
    serialized = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("put_offline_review.html").read_text(encoding="utf-8")
    require(template.count("__REPORT_DATA__") == 1, "Invalid report template")
    args.output.mkdir(parents=True, exist_ok=True)
    html = template.replace("__REPORT_DATA__", serialized.replace("<", r"\u003c"))
    (args.output / "PUT-offline.html").write_text(html, encoding="utf-8")
    (args.output / "metrics.json").write_text(serialized, encoding="utf-8")
    print(json.dumps(data["metrics"]))
    lag = data["lag"]
    print("lag", lag["offsets"][int(np.argmin(lag["mae"]))], min(lag["mae"]), lag["mae"][9],
          collections.Counter(lag["best_per_episode"]))


if __name__ == "__main__":
    main()
