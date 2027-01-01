"""Reproduce PUT offline P0 diagnostics from frozen LAB evidence using CPU only."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from backend.core import D, PRO, need, read, write
from training.g1_preview import ARM, Preview
from training.put_replay import ReleaseReference, compare_release, first_open, stitch
from training.put_replay import choose_reference, predict_warnings, replay_timing

DATASET = PRO / "9e1648b1ba78473684b503554f164e25"
SESSIONS = ("37ec25b51d71438fb690c56815caf14d", "4612dca55e9c4c0fafe0e8e9b056486d",
            "769b8461651944888da9f2731280e644")


def distribution(values):
    values = np.asarray(values)
    need(np.isfinite(values).all(), "Invalid metric")
    return {key: float(x) for key, x in zip(("min", "p50", "p95", "max"),
            np.percentile(values, [0, 50, 95, 100]), strict=True)}


def timing(folder):
    episodes = read(DATASET / "review.json")["items"]
    rows = {item["episode"]["index"]: read(folder / f'source-{item["episode"]["index"]}.json')
            for item in episodes}
    need(len(rows) == 56 and all(rows.values()), "Incomplete source audit")
    metrics = {}
    for name, sample in rows[3].items():
        if name in ("counts", "video"):
            continue
        if isinstance(sample, dict):
            metrics[name] = distribution([d[name]["best_ms"] for d in rows.values()])
        else:
            metrics[name] = distribution([d[name] for d in rows.values()])
    metrics["velocity_flags"] = sum(row["velocity_count"] for row in rows.values())
    metrics["sensor_samples"] = sum(row["counts"][1] for row in rows.values())
    return metrics, {ep: rows[ep]["video"] for ep in (3, 14)}


def release(folder, reference):
    quality = read(DATASET / "quality.json")
    plan = read(DATASET / "review.json")
    train = []
    validation = {}
    for i, (meta, item) in enumerate(zip(quality["episodes"], plan["items"], strict=True)):
        need(meta["origin"] == item["origin"], "Episode order")
        with np.load(DATASET / f"ep{i}.npz", allow_pickle=False) as block:
            state, target = block["state"], block["actions"]
        if meta["split"] == "train":
            train.append(("train", state, target))
        else:
            need(meta["split"] == "validation", "Unexpected split")
            validation[item["episode"]["index"]] = (state, target)
    need(len(train) == 50 and len(validation) == 6, "PUT v1 split")
    detector = ReleaseReference.fit(train)
    scores = choose_reference(detector)
    write(folder/"training_selection.json", scores)
    estimates = {ep: predict_warnings(states, detector, scores[0]) for ep, (states, _) in validation.items()}
    expected = {(ep, start) for ep, (state, _) in validation.items() for start in range(len(state)-49)}
    results, rows = {}, []
    for step in (4263, 8526, 12788):
        data = read(reference / f"all-{step}.json")
        need(len(data) == len(expected) == 983 and {(r["ep"], r["start"]) for r in data} == expected,
             "Missing/duplicate windows")
        counts, confusion, hold, baseline_counts = Counter(), Counter(), Counter(), Counter()
        for row in data:
            ep, start = row["ep"], row["start"]
            state, target = validation[ep]
            truth = first_open(target[start:start+50, 7])
            need(truth == row["truth"], "Held-out timing mismatch")
            pred = row["pred"]
            label = compare_release(pred, truth)
            counts[label] += 1
            response = detector.flag(state[start, :7], pred)
            remaining = int(estimates[ep][start])
            warning = pred is not None and pred + 5 < remaining
            # Assess only windows beginning in the holding phase. A separate
            # table counts warnings after the reference has already opened.
            if label == "already_open":
                counts["post_open_warnings"] += int(warning)
            else:
                expected_early = label in ("premature", "early")
                key = ("tp" if expected_early else "fp") if warning else ("fn" if expected_early else "tn")
                confusion[key] += 1
                before = response["warning"]
                baseline_counts[("tp" if expected_early else "fp") if before else ("fn" if expected_early else "tn")] += 1
            if label == "premature":
                hold["detected"] += int(warning)
                hold["sustained"] += int(row["sustained"])
                hold["last10"] += int(pred >= 40)
            rows.append(dict(step=step, ep=ep, start=start, truth=truth, pred=pred, label=label,
                             sustained=row["sustained"], warning=warning, remaining=remaining))
        baseline = read(reference/"all.json")[str(step)]["all"]
        need(all(counts[k] == baseline[v] for k, v in [("early","early"),("premature","premature"),
             ("missed","missed"),("late","late"),("on_time","within5")]), "Evaluation changed")
        results[step] = dict(counts=dict(counts), comparison=dict(confusion), hold=dict(hold),
                             baseline=dict(baseline_counts), selected=scores[0])
    with (folder/"release.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return results, rows


def speed_stats(speeds, limits):
    speeds = np.abs(np.asarray(speeds))
    return dict(frames=len(speeds), over=int((speeds > limits).any(axis=1).sum()),
                speed=distribution(speeds.max(axis=1)))


def moving_demo_replay(limits):
    """Compare first transitions and path distortion on recorded, moving demonstrations."""
    before, after, changes, end_errors, release_errors = [], [], [], [], []
    delays, release_delays, peaks, final_errors = [], [], [], []
    for index, meta in enumerate(read(DATASET / "quality.json")["episodes"]):
        if meta["split"] != "validation":
            continue
        with np.load(DATASET / f"ep{index}.npz") as block:
            arm = block["state"][:, :7].astype(float)
            targets = block["actions"].astype(float)
        for start in range(len(arm)-49):
            path = targets[start:start+50, :7]
            velocity = (arm[start]-arm[max(0, start-1)])*30
            joined = stitch(arm[start], velocity, path, limits)
            timing = replay_timing(arm[start], velocity, path, limits)
            delays.append(timing["delay_ms"][-1])
            peaks.append(timing["peak"])
            final_errors.append(timing["endpoint_error"])
            before.append((path[0]-arm[start])*30)
            after.append((joined[0]-arm[start])*30)
            diff = abs(joined-path)
            changes.append(float(diff.mean()))
            end_errors.append(float(diff[-1].max()))
            crossing = first_open(targets[start:start+50, 7])
            if crossing is not None and crossing > 0:
                release_errors.append(float(diff[crossing].max()))
                release_delays.append(timing["delay_ms"][crossing])
    need(len(before) == 983 and len(release_errors) == 294, "Moving validation windows")
    return dict(before=speed_stats(before, limits), after=speed_stats(after, limits),
                stretch=dict(peak=max(peaks), end_error=max(final_errors), delay_ms=distribution(delays),
                             release_ms=distribution(release_delays), extended=int(np.count_nonzero(delays))),
                change=distribution(changes), end_error=distribution(end_errors),
                release_error=distribution(release_errors))


def paths(folder):
    preview = Preview()
    limits = np.array([preview.speed[j] for j in ARM])
    need(np.allclose(limits, 1.5), "Check URDF")
    first_raw, first_new, full_raw, full_new, changed, endpoint = [], [], [], [], [], []
    seams_raw, seams_new, acc_raw, acc_new, tracked, details = [], [], [], [], [], []
    for session in SESSIONS:
        p = D / "runtime" / session
        need(read(p/"spec.json")["step"] == 12788 and read(p/"closed.json")["code"] == 0, "Session status")
        frames = {f["frame"]: f for f in map(json.loads, (p/"frames.jsonl").read_text().splitlines())}
        observations = list(map(json.loads, (p/"predictions.jsonl").read_text().splitlines()))
        old_raw = old_new = None
        previous_clock = None
        for record in observations:
            frame = frames[record["frame"]]
            need(str(frame["clock"]["base"]) == record["clock"], "Wrong input frame")
            actual = np.array(frame["state"][:7])
            action = np.array(record["action"], dtype=float)
            need(action.shape == (50, 8) and np.isfinite(action).all(), "Prediction dimensions")
            path = action[:, :7]
            raw = np.diff(np.vstack([actual, path]), axis=0)*30
            blended = stitch(actual, np.zeros(7), path, limits)
            new = np.diff(np.vstack([actual, blended]), axis=0)*30
            first_raw.append(raw[0])
            first_new.append(new[0])
            full_raw.extend(raw)
            full_new.extend(new)
            changed.extend(np.abs(blended-path).mean(axis=1))
            endpoint.append(float(np.max(np.abs(blended[-1]-path[-1]))))
            simulated = preview.check(frame["pose"], blended)
            need("links" in simulated, "Missing robot pose")
            # Replanning diagnostic anchored to the prior forecast, never fed to hardware.
            # Use measured inference completion intervals, not assumed fixed refresh.
            current_clock = record["time"]
            if previous_clock is not None:
                gap = current_clock-previous_clock
                need(0 < gap < 49/30, "Unusable prediction interval")
                stride = max(1, int(round(gap*30)))
                prior = old_new[stride-1]
                previous = old_new[stride-2] if stride > 1 else old_anchor
                velocity = (prior-previous)*30
                raw_prior = old_raw[stride-1]
                raw_previous = old_raw[stride-2] if stride > 1 else old_raw_anchor
                merged = stitch(prior, velocity, path, limits)
                seams_raw.append((path[0]-raw_prior)*30)
                seams_new.append((merged[0]-prior)*30)
                acc_raw.append(np.max(np.abs(seams_raw[-1]-(raw_prior-raw_previous)*30))*30)
                acc_new.append(np.max(np.abs(seams_new[-1]-velocity))*30)
                tracked.append(float(np.max(np.abs(merged[0]-path[0]))))
            else:
                prior = actual
                raw_prior = actual
                merged = blended
            old_raw, old_new = path, merged
            old_anchor, old_raw_anchor = prior, raw_prior
            previous_clock = current_clock
            details.append(dict(session=session, frame=record["frame"], before=float(np.max(abs(raw[0]))),
                                after=float(np.max(abs(new[0]))), angle_flags=simulated["angles"],
                                contact_pairs=len(simulated["contacts"]), final_error=endpoint[-1]))
    need(len(details) == 366 and len(seams_raw) == 363, "Replay count")
    with (folder/"motion.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=details[0].keys())
        writer.writeheader()
        writer.writerows(details)
    return dict(moving=moving_demo_replay(limits),
                first_raw=speed_stats(first_raw, limits), first_new=speed_stats(first_new, limits),
                full_raw=speed_stats(full_raw, limits), full_new=speed_stats(full_new, limits),
                seams_raw=speed_stats(seams_raw, limits), seams_new=speed_stats(seams_new, limits),
                seam_acc_raw=distribution(acc_raw), seam_acc_new=distribution(acc_new),
                seam_displacement=distribution(tracked), mean_change=float(np.mean(changed)),
                max_endpoint_error=max(endpoint), angle_flags=sum(x["angle_flags"] for x in details),
                contact_flags=sum(x["contact_pairs"] > 0 for x in details))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    clocks, video = timing(args.folder)
    alarm, rows = release(args.folder, args.evaluation)
    motion = paths(args.folder)
    result = dict(clocks=clocks, alarm=alarm, motion=motion)
    write(args.folder/"summary.json", result)
    print(json.dumps(dict(alarm=alarm, motion=motion)), flush=True)
    template = Path(__file__).with_name("put_p0_report.html")
    if template.exists():
        page = template.read_text(encoding="utf-8")
        content = json.dumps(dict(**result, video=video, rows=rows), allow_nan=False, separators=(",", ":"))
        (args.folder/"PUT-P0.html").write_text(page.replace("__DATA__", content), encoding="utf-8")


if __name__ == "__main__":
    main()
