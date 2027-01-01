"""Read-only PUT v1 raw clock audit and synchronized three-camera frame review."""
import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
from mcap.reader import make_reader
from PIL import Image, ImageDraw

from adapters.mcap_schema import TOPICS, VIEWS, model
from backend.core import D, PRO, need, read, write
from backend.mcap_rules import JOINTS

DATA = PRO / "9e1648b1ba78473684b503554f164e25"
FEEDBACK, TARGET = TOPICS[3:5]
WBC = "singorix/wbcs/wbc_info"
ARM = "left_arm"


def ns(ts):
    return ts.sec * 10**9 + ts.nanosec


def align(x, y, offsets):
    # Compare equal time spans for every candidate delay, without crossing episodes.
    tx, a = x
    ty, b = y
    keep = (tx + offsets[0] >= ty[0]) & (tx + offsets[-1] <= ty[-1])
    need(keep.sum() > 40 and np.all(np.diff(ty) > 0), "Unusable clock")
    errors = []
    for dt in offsets:
        t = tx[keep] + dt
        right = np.searchsorted(ty, t).clip(1, len(ty)-1)
        weight = ((t - ty[right-1]) / (ty[right] - ty[right-1]))[:, None]
        estimate = b[right-1] + weight * (b[right] - b[right-1])
        errors.append(float(np.abs(estimate - a[keep]).mean()))
    return dict(best_ms=int(offsets[np.argmin(errors)] // 10**6),
                zero=errors[list(offsets).index(0)], minimum=min(errors))


def clock_audit(path, start, end):
    samples = {k: [] for k in (TARGET, FEEDBACK, WBC)}
    classes = {}
    with path.open("rb") as stream:
        for schema, channel, message in make_reader(stream, validate_crcs=True).iter_messages(topics=list(samples)):
            if schema.id not in classes:
                classes[schema.id] = model(schema)
            msg = classes[schema.id].FromString(message.data)
            stamp = ns(msg.header.timestamp)
            key = channel.topic
            if not start <= stamp <= end:
                continue
            if key == TARGET:
                group = msg.target_group_trajectory_map.get(ARM)
                if group is None:
                    continue
                joints = group.group_commands[0].joint_commands
                samples[key].append((stamp, message.log_time, [j.position for j in joints]))
            elif key == FEEDBACK:
                arm = msg.joint_sensor_map[ARM]
                need(list(arm.name) == JOINTS[:7], "Feedback ordering")
                samples[key].append((stamp, message.log_time, list(arm.position), ns(arm.header.timestamp),
                                     list(arm.velocity)))
            else:
                info = msg.joint_info
                indices = [list(info.names).index(j) for j in JOINTS[:7]]
                arrays = [[getattr(info, k)[i] for i in indices] for k in
                          ("target_pos", "command_pos", "pvt_pos", "state_pos")]
                samples[key].append((stamp, message.log_time, *arrays))
    def array(k, j):
        return np.asarray([row[j] for row in samples[k]])
    def signal(k, clock=0, values=2):
        return array(k, clock), array(k, values)
    feedback, target = signal(FEEDBACK), signal(TARGET)
    result = {"counts": [len(samples[k]) for k in (TARGET, FEEDBACK, WBC)]}
    for key, tag in [(FEEDBACK, "state"), (TARGET, "target"), (WBC, "wbc")]:
        result[tag+"_header_minus_log_ms"] = float(np.median(array(key, 0) - array(key, 1)) / 1e6)
    result["sensor_header_minus_arm_ms"] = float(np.median(feedback[0] - array(FEEDBACK, 3)) / 1e6)
    result["velocity_count"] = int((np.abs(array(FEEDBACK, 4)) > 1.5).any(axis=1).sum())
    result["velocity_peak"] = float(np.abs(array(FEEDBACK, 4)).max())
    offsets = np.arange(-50, 201, 2, dtype=np.int64) * 10**6
    wbc_goal, wbc_command, pvt, state = [signal(WBC, 0, j) for j in (2, 3, 4, 5)]
    for name, first, second in [
        ("raw_headers", target, feedback), ("arm_clock", target, signal(FEEDBACK, 3)),
        ("record_clock", signal(TARGET, 1), signal(FEEDBACK, 1)),
        ("target_to_wbc", target, wbc_goal), ("wbc_to_command", wbc_goal, wbc_command),
        ("command_to_pvt", wbc_command, pvt), ("pvt_to_state", pvt, state),
        ("command_to_state", wbc_command, state), ("wbc_to_sensor", state, feedback),
    ]:
        result[name] = align(first, second, offsets)
    return result


def review_frames(path, item, out, sequence):
    ep = item["episode"]["index"]
    mapping = read(Path("/data2/pi05-g1/data-studio/mcap-review") / item["snapshot"] / f"{ep:04d}/mapping.json")
    views = [VIEWS[x] for x in ("head_left", "left_hand", "right_hand")]
    times = {key: [] for key in views}
    frames = {key: {} for key in views}
    codecs = {key: av.CodecContext.create("h264", "r") for key in views}
    def decode(key, packet):
        try:
            batch = codecs[key].decode(packet)
        except av.error.InvalidDataError:
            if frames[key]:
                raise
            return
        for frame in batch:
            if frame.pts is not None:
                scale = min(384/frame.width, 288/frame.height)
                frames[key][frame.pts] = frame.reformat(width=round(scale*frame.width),
                    height=round(scale*frame.height), format="rgb24").to_image()
    classes = {}
    with path.open("rb") as stream:
        for schema, channel, message in make_reader(stream, validate_crcs=True).iter_messages(topics=views):
            key = channel.topic
            if schema.id not in classes:
                classes[schema.id] = model(schema)
            msg = classes[schema.id].FromString(message.data)
            need(msg.format == "H264", "Unsupported video")
            packet = av.Packet(msg.data)
            packet.pts = len(times[key])
            times[key].append(ns(msg.header.timestamp))
            decode(key, packet)
    skew = {}
    for key in views:
        decode(key, None)
        need(times[key] == mapping["topic_ns"][key], "Camera clocks changed")
        ids = mapping["indices"][key]
        skew[key] = float(np.abs(np.array(times[key])[ids] - mapping["preview_ns"]).max()/1e6)
        need(skew[key] <= 20 and set(ids) <= set(frames[key]), "Incomplete video mapping")
    folder = out / f"ep{ep}"
    folder.mkdir(exist_ok=True)
    with np.load(DATA / f"ep{sequence}.npz") as data:
        a, s = data["actions"], data["state"]
    need(len(a) == len(mapping["preview_ns"]), "Unexpected segment boundaries")
    for n in range(len(a)):
        panel = Image.new("RGB", (1152, 316), "#102627")
        for j, key in enumerate(views):
            image = frames[key][mapping["indices"][key][n]]
            panel.paste(image, (384*j+(384-image.width)//2, (288-image.height)//2))
        ImageDraw.Draw(panel).text((12,295), f"EP {ep}   FRAME {n}    {n/30:.3f} s    GRIP TARGET {a[n,7]:.2f}    FEEDBACK {s[n,7]:.2f}", fill="white")
        panel.save(folder / f"{n}.jpg", quality=88)
    for start in range(0, len(a), 80):
        sheet = Image.new("RGB", (960, 8*188), "#102627")
        for row, n in enumerate(range(start, min(len(a),start+80), 10)):
            with Image.open(folder / f"{n}.jpg") as frame:
                sheet.paste(frame.crop((0,0,768,288)).resize((480,180)), (0, row*188))
            mid = min(n+5, len(a)-1)
            with Image.open(folder / f"{mid}.jpg") as frame:
                sheet.paste(frame.crop((0,0,768,288)).resize((480,180)), (480,row*188))
            for col, index in enumerate([n,mid]):
                ImageDraw.Draw(sheet).text((480*col+2,row*188),str(index),fill="yellow",stroke_width=2,stroke_fill="black")
        sheet.save(out/f"sheet-{ep}-{start}.jpg", quality=88)
    return dict(skew=skew, frames=len(a), grip_target=a[:,7].tolist(), grip_feedback=s[:,7].tolist(),
                angles=s[:,:7].round(5).tolist(), targets=a[:,:7].round(5).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = read(DATA / "review.json")
    items = list(enumerate(plan["items"]))
    items.sort(key=lambda row: row[1]["episode"]["index"] not in (3, 14))
    for i, item in items:
        ep = item["episode"]
        path = D/"datasets/raw/data1219"/item["raw_sha256"]/"put"/Path(ep["source_segment"]["file"]).name
        with path.open("rb") as handle:
            need(hashlib.file_digest(handle, "sha256").hexdigest() == ep["mcap_sha256"], "Source digest")
        record = clock_audit(path, ep["preview_start_ns"], ep["preview_end_ns"])
        if ep["index"] in (3, 14):
            record["video"] = review_frames(path, item, args.output, i)
        write(args.output/f"source-{ep['index']}.json", record)
        print(ep["index"], record["raw_headers"]["best_ms"], flush=True)


if __name__ == "__main__":
    main()
