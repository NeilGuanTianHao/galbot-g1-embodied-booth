"""Publication constraints for the verified structure of the data1219 recordings."""
import re

FORMAT = "mcap-left-position-v1"
CAMERAS = {"base":"head_left", "left":"left_hand", "right":"right_hand"}
JOINTS = [f"left_arm_joint{i}" for i in range(1,8)] + ["left_gripper_joint1"]
FIELDS = [name + ".position" for name in JOINTS]
PARTS = {"left_arm": list(range(7)), "left_gripper": [7]}
SYNC = ("30 Hz · 按消息头时间戳，使用审核帧映射读取原始视频。"
        "相机偏差上限 20 ms，传感器最近帧 12 ms，左臂和夹爪分别使用 34 / 100 ms 内最近已发目标。")


def reason(cap, episode, review):
    if cap.get("source") != "mcap" or not re.fullmatch(r"data1219/[\w-]+",cap["repo"]):
        return "不支持的 MCAP 来源"
    segment=episode.get("source_segment",{})
    if cap.get("purpose") not in ("unverified","capture") or segment.get("review_status") not in ("ok",None):
        return "采集端未通过或批次仅限历史审核"
    if "index" not in segment or "file" not in segment:
        return "缺少原始片段标识"
    if cap.get("fps") != 30 or not re.fullmatch("[a-f0-9]{64}",cap.get("raw_sha256","")):
        return "采样频率或原件摘要不符"
    if not set(CAMERAS.values()).issubset(episode["videos"]):
        return "缺少头部或腕部视频"
    if any(not review[k] or not set(review[k]).issubset(PARTS) for k in ("state","actions")):
        return "当前 MCAP 只支持左臂和左夹爪监督"
    if episode.get("errors"):
        return "轨迹存在质检错误"
    stats = episode.get("stats",{})
    target = stats.get("singorix/wbcs/target",{})
    if target.get("max_gap_ms",float("inf")) > 100:
        return "控制目标缺失或间隔超过 100 ms"
    if any(item.get("non_increasing",0) or item.get("max_offset_ms",0)>20 for item in stats.values()):
        return "时间戳不连续或相机偏差超过 20 ms"
    if not re.fullmatch("[a-f0-9]{64}",episode.get("mcap_sha256","")):
        return "缺少片段校验值"
    return ""


def mask(review):
    return {k:sorted(i for part in review[k] for i in PARTS[part]) for k in ("state","actions")}
