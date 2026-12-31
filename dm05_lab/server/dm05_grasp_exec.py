#!/usr/bin/env python3
"""
DM0.5-G1 真机闭环抓取执行脚本 (v3: 224x224 Letterbox + 异步推理 + Temporal Ensembling 时间集成平滑 + 夹爪防抖)
"""
import argparse
import base64
import collections
import io
import json
import math
import signal
import sys
import threading
import time
import urllib.request

import av
import numpy as np
from PIL import Image

JOINTS = [
    "left_arm_joint1",
    "left_arm_joint2",
    "left_arm_joint3",
    "left_arm_joint4",
    "left_arm_joint5",
    "left_arm_joint6",
    "left_arm_joint7",
    "left_gripper_joint1",
]

TASK_PROMPTS = {
    "cow": "Grasp the blue cow with the left hand",
    "tiger": "Grasp the red tiger with the left hand",
    "chick": "Grasp the yellow chick with the left hand",
}


def encode_rgb_jpeg_b64(rgb: np.ndarray, quality: int = 90) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def frame_to_letterbox_224(f) -> np.ndarray:
    """与训练集/g1_observe.py 100% 一致的 224x224 等比缩放 + 居中黑边填充。"""
    w, h = f.width, f.height
    ratio = min(224.0 / w, 224.0 / h)
    nw, nh = round(w * ratio), round(h * ratio)
    x = f.reformat(width=nw, height=nh, format="rgb24").to_ndarray()
    out = np.zeros((224, 224, 3), dtype=np.uint8)
    y0, x0 = (224 - nh) // 2, (224 - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = x
    return out


def interp_chunk(actions: np.ndarray, f_idx: float) -> np.ndarray:
    """对 (50, 8) 动作块做连续线性插值，消除离散跳变。"""
    n = len(actions)
    if f_idx <= 0.0:
        return actions[0]
    if f_idx >= n - 1:
        return actions[-1]
    i0 = int(math.floor(f_idx))
    frac = f_idx - i0
    return (1.0 - frac) * actions[i0] + frac * actions[i0 + 1]


def temporal_ensemble(chunks, now: float, decay_k: float) -> np.ndarray | None:
    """ACT 风格 Temporal Ensembling：对所有覆盖当前时刻的重叠动作块按指数衰减加权平均。"""
    num = np.zeros(8, dtype=np.float64)
    den = 0.0
    for actions, t_obs in chunks:
        age_frames = (now - t_obs) * 30.0
        if age_frames < 0.0:
            age_frames = 0.0
        if age_frames > len(actions) - 1:
            continue
        pred = interp_chunk(actions, age_frames)
        # 越新的预测权重略高，但仍平滑融合历史重叠预测
        w = math.exp(-decay_k * age_frames)
        num += w * pred
        den += w
    if den <= 0.0:
        # 若所有块均已过期，回退到最新块的末帧
        if chunks:
            return chunks[-1][0][-1].copy()
        return None
    return num / den


def call_dm05(url: str, prompt: str, state_8: list, imgs_b64: dict, timeout: float = 10.0):
    payload = {
        "observation": {
            "prompt": prompt,
            "control_mode": "joint",
            "speed": "0.5",
            "state": state_8,
            "images": imgs_b64,
        }
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    actions = np.asarray(data["actions"], dtype=np.float64)
    if actions.shape != (50, 8) or not np.isfinite(actions).all():
        raise RuntimeError(f"DM0.5 返回异常动作形状或非有限值: {actions.shape}")
    latency_ms = (data.get("metadata") or {}).get("latency_ms")
    return actions, latency_ms


def main():
    parser = argparse.ArgumentParser(description="DM0.5-G1 闭环抓取执行器 v3 (Temporal Ensembling)")
    parser.add_argument("--task", choices=list(TASK_PROMPTS.keys()), default="cow",
                        help="预设抓取目标: cow(蓝牛) / tiger(红虎) / chick(黄鸡)")
    parser.add_argument("--prompt", default="", help="自定义英文指令（覆盖 --task）")
    parser.add_argument("--url", default="http://127.0.0.1:7891/v1/infer", help="DM0.5 推理服务地址")
    parser.add_argument("--duration", type=float, default=45.0, help="最长运行时长（秒，默认 45）")
    parser.add_argument("--hz", type=float, default=30.0, help="控制下发频率 Hz（默认 30）")
    parser.add_argument("--max-speed", type=float, default=0.90, help="左臂关节最大角速度 rad/s（默认 0.90）")
    parser.add_argument("--max-track-err", type=float, default=0.35, help="命令相对实测位置最大超前量 rad（默认 0.35）")
    parser.add_argument("--te-window", type=int, default=6, help="Temporal Ensembling 融合的最近动作块数量（默认 6）")
    parser.add_argument("--te-decay", type=float, default=0.06, help="Temporal Ensembling 指数衰减系数（默认 0.06）")
    parser.add_argument("--arm-ema", type=float, default=0.35, help="左臂 30Hz 一阶低通滤波系数 alpha（默认 0.35）")
    parser.add_argument("--grip-speed", type=float, default=0.10, help="夹爪速度 m/s（默认 0.10）")
    parser.add_argument("--grip-effort", type=float, default=15.0, help="夹爪力度（默认 15.0）")
    parser.add_argument("--grip-deadband-mm", type=float, default=5.0, help="夹爪防抖死区 mm（默认 5.0）")
    parser.add_argument("--dry-run", action="store_true", help="只读测试：读取真机画面与关节并推理，不下发运动指令")
    parser.add_argument("--no-open-gripper", action="store_true", help="启动前不自动张开夹爪")
    args = parser.parse_args()

    prompt = (args.prompt.strip() or TASK_PROMPTS[args.task]).rstrip(".")

    health_url = args.url.rsplit("/", 2)[0] + "/health"
    try:
        with urllib.request.urlopen(health_url, timeout=3.0) as r:
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status}")
    except Exception as e:
        print(f"[错误] DM0.5 策略服务不可达 ({health_url}): {e}", file=sys.stderr)
        sys.exit(1)

    from galbot_sdk.g1 import GalbotRobot, JointCommand, SensorType, ControlStatus, SensorStatus

    stop_event = threading.Event()
    def on_sig(*_):
        if not stop_event.is_set():
            stop_event.set()
            print("\n[停止] 收到中断信号，正在安全停止...", flush=True)
    signal.signal(signal.SIGINT, on_sig)
    signal.signal(signal.SIGTERM, on_sig)

    sensors = {
        "1": SensorType.HEAD_LEFT_CAMERA,
        "2": SensorType.LEFT_ARM_CAMERA,
        "3": SensorType.RIGHT_ARM_CAMERA,
    }
    packets = {k: collections.deque(maxlen=16) for k in sensors}
    decoders = {k: av.CodecContext.create("h264", "r") for k in sensors}
    for dec in decoders.values():
        dec.thread_count = 1

    obs_lock = threading.Lock()
    latest_rgb = {}
    latest_q = {"q": None, "ts": 0.0}

    plan_lock = threading.Lock()
    chunk_ring = collections.deque(maxlen=max(1, args.te_window))
    plan_meta = {"seq": 0, "error": None}

    closing = {"v": False}

    def on_video(key, img):
        if closing["v"]:
            return
        if img.get("format") == "H264":
            packets[key].append((int(img["header"]["timestamp_ns"]), bytes(img["data"])))

    def drain_cameras():
        updated = {}
        for k, q in packets.items():
            last_f = None
            while q:
                ts, raw = q.popleft()
                pkt = av.Packet(raw)
                pkt.pts = ts
                try:
                    frames = decoders[k].decode(pkt)
                except av.error.InvalidDataError:
                    continue
                if frames:
                    last_f = frames[-1]
            if last_f is not None:
                updated[k] = (frame_to_letterbox_224(last_f), time.monotonic())
        if updated:
            with obs_lock:
                latest_rgb.update(updated)

    def read_joints(robot):
        states = robot.get_joint_states(["left_arm", "left_gripper"], [])
        by_name = {x.joint_name: x for x in states}
        if not all(n in by_name for n in JOINTS):
            return None
        q = np.array([float(by_name[n].position) for n in JOINTS], dtype=np.float64)
        if not np.isfinite(q).all() or not (0.0 <= q[7] <= 0.13):
            return None
        with obs_lock:
            latest_q["q"] = q
            latest_q["ts"] = time.monotonic()
        return q

    def infer_worker():
        while not stop_event.is_set():
            with obs_lock:
                if len(latest_rgb) < 3 or latest_q["q"] is None:
                    snap = None
                else:
                    t_obs = time.monotonic()
                    if any((t_obs - latest_rgb[k][1]) > 1.0 for k in ("1", "2", "3")):
                        snap = None
                    else:
                        snap = (
                            t_obs,
                            latest_q["q"].copy(),
                            {k: latest_rgb[k][0].copy() for k in ("1", "2", "3")},
                        )
            if snap is None:
                time.sleep(0.02)
                continue

            t_obs, q_snap, rgb_snap = snap
            state_8 = q_snap[:7].tolist() + [float(q_snap[7] * 1000.0)]
            imgs_b64 = {k: encode_rgb_jpeg_b64(rgb_snap[k]) for k in ("1", "2", "3")}
            try:
                actions, latency_ms = call_dm05(args.url, prompt, state_8, imgs_b64)
            except Exception as e:
                with plan_lock:
                    plan_meta["error"] = str(e)
                stop_event.set()
                return

            with plan_lock:
                chunk_ring.append((actions, t_obs))
                plan_meta["seq"] += 1
                seq = plan_meta["seq"]
                n_buf = len(chunk_ring)

            comp_idx = min(int(round((time.monotonic() - t_obs) * 30.0)), len(actions) - 1)
            print(
                f"[推理 #{seq:03d}] latency={latency_ms}ms | TE_chunks={n_buf}/{args.te_window} | "
                f"cur_grip={q_snap[7]*1000:.1f} -> pred_grip={actions[comp_idx,7]:.1f} | "
                f"max_djoint={np.max(np.abs(actions[comp_idx,:7]-q_snap[:7])):.3f} rad",
                flush=True,
            )
            if args.dry_run and seq >= 5:
                stop_event.set()
                return

    print("============================================================", flush=True)
    print(f"  DM0.5-G1 策略抓取执行 v3 ({'只读 DRY-RUN' if args.dry_run else '真机执行 EXECUTE'})", flush=True)
    print(f"  目标指令 : {prompt}", flush=True)
    print(f"  图像对齐 : 224x224 等比 Letterbox 黑边填充", flush=True)
    print(f"  平滑架构 : Temporal Ensembling (window={args.te_window}, decay={args.te_decay}) + EMA({args.arm_ema}) @ {args.hz:.0f}Hz", flush=True)
    print(f"  安全限幅 : max_speed={args.max_speed} rad/s | grip_deadband={args.grip_deadband_mm}mm | 限时 {args.duration}s", flush=True)
    print("  按 Ctrl+C 随时立即安全停止", flush=True)
    print("============================================================", flush=True)

    robot = GalbotRobot()
    active_sensors = []
    if not robot.init(set(sensors.values()), False):
        print("[错误] GalbotRobot SDK 初始化失败，请检查机器人是否开机且网络连通。", file=sys.stderr)
        sys.exit(2)

    worker = None
    try:
        info = robot.get_device_information()
        print(f"[SDK] 已连接设备: {info}", flush=True)
        for k, s in sensors.items():
            cb = lambda img, key=k: on_video(key, img)
            if robot.subscribe_video_data(s, cb) != SensorStatus.SUCCESS:
                raise RuntimeError(f"订阅相机失败: {s}")
            active_sensors.append(s)

        print("[等待] 正在等待三路相机首帧与关节反馈...", flush=True)
        t_wait = time.monotonic()
        q0 = None
        while not stop_event.is_set():
            drain_cameras()
            q0 = read_joints(robot)
            with obs_lock:
                n_cam = len(latest_rgb)
            if n_cam == 3 and q0 is not None:
                break
            if time.monotonic() - t_wait > 12.0:
                raise RuntimeError(f"等待传感器超时 (已收到相机={n_cam}/3, joints={'OK' if q0 is not None else 'NONE'})")
            time.sleep(0.03)

        if stop_event.is_set():
            return

        print(f"[就绪] 当前左臂关节(rad): {np.round(q0[:7], 3).tolist()} | 夹爪: {q0[7]*1000:.1f} mm", flush=True)

        # 启动前若夹爪未张开（< 85mm），自动张开到 100mm，避免模型误判为“已抓取完成”而在原地保持
        if not args.dry_run and not args.no_open_gripper and q0[7] < 0.085:
            print(f"[准备] 检测到夹爪当前为 {q0[7]*1000:.1f} mm（未全开），正在自动张开至 100 mm...", flush=True)
            t_open = time.monotonic()
            while not stop_event.is_set() and (time.monotonic() - t_open) < 2.5:
                pkt_open = []
                for j_i in range(7):
                    c = JointCommand()
                    c.position = float(q0[j_i])
                    pkt_open.append(c)
                cg = JointCommand()
                cg.position = 0.10
                cg.velocity = float(args.grip_speed)
                cg.effort = float(args.grip_effort)
                pkt_open.append(cg)
                robot.set_joint_commands(pkt_open, joint_names=JOINTS, time_from_start_s=0.0)
                time.sleep(0.05)
                drain_cameras()
                q_chk = read_joints(robot)
                if q_chk is not None:
                    q0 = q_chk
                    if q0[7] >= 0.085:
                        break
            print(f"[准备] 夹爪已张开至 {q0[7]*1000:.1f} mm，开始执行抓取策略。", flush=True)

        worker = threading.Thread(target=infer_worker, daemon=True)
        worker.start()

        t_first = time.monotonic()
        while not stop_event.is_set():
            drain_cameras()
            read_joints(robot)
            with plan_lock:
                if len(chunk_ring) > 0 or plan_meta["error"] is not None:
                    break
            if time.monotonic() - t_first > 15.0:
                raise RuntimeError("等待首次 DM0.5 推理超时")
            time.sleep(0.02)

        t_start = time.monotonic()
        dt = 1.0 / max(args.hz, 1.0)
        max_step_rad = args.max_speed * dt
        deadband_m = args.grip_deadband_mm / 1000.0
        arm_alpha = float(np.clip(args.arm_ema, 0.05, 1.0))

        cmd_arm = q0[:7].copy()
        filt_arm = q0[:7].copy()
        cmd_grip_m = float(np.clip(q0[7], 0.0, 0.10))
        ema_grip_m = cmd_grip_m
        cmd_count = 0

        while not stop_event.is_set() and (time.monotonic() - t_start) < args.duration:
            tick_t0 = time.monotonic()
            drain_cameras()
            q_cur = read_joints(robot)

            with plan_lock:
                err = plan_meta["error"]
                chunks_snap = list(chunk_ring)

            if err is not None:
                raise RuntimeError(f"后台推理线程异常: {err}")

            if args.dry_run or not chunks_snap or q_cur is None:
                time.sleep(0.02)
                continue

            # Temporal Ensembling 融合所有重叠动作块
            ens = temporal_ensemble(chunks_snap, tick_t0, args.te_decay)
            if ens is None:
                time.sleep(0.01)
                continue

            target_arm = ens[:7]
            raw_grip = float(np.clip(ens[7], 0.0, 100.0))

            # 1) 左臂 7 关节：EMA 一阶低通滤波 + 速度限幅 + 跟踪偏差护栏
            filt_arm = (1.0 - arm_alpha) * filt_arm + arm_alpha * target_arm
            delta_arm = filt_arm - cmd_arm
            max_d = float(np.max(np.abs(delta_arm)))
            if max_d > max_step_rad:
                delta_arm = delta_arm * (max_step_rad / max_d)
            next_arm = cmd_arm + delta_arm

            track_diff = next_arm - q_cur[:7]
            max_track = float(np.max(np.abs(track_diff)))
            if max_track > args.max_track_err:
                next_arm = q_cur[:7] + track_diff * (args.max_track_err / max_track)
            cmd_arm = next_arm

            # 2) 夹爪防抖：滞回阈值 + EMA 平滑 + 死区过滤
            if raw_grip <= 25.0:
                desired_grip_m = 0.0
                ema_grip_m = 0.0
            elif raw_grip >= 75.0:
                desired_grip_m = 0.10
                ema_grip_m = 0.10
            else:
                ema_grip_m = 0.80 * ema_grip_m + 0.20 * (raw_grip / 1000.0)
                desired_grip_m = float(np.clip(ema_grip_m, 0.0, 0.10))

            if (
                abs(desired_grip_m - cmd_grip_m) >= deadband_m
                or (desired_grip_m in (0.0, 0.10) and desired_grip_m != cmd_grip_m)
            ):
                cmd_grip_m = desired_grip_m

            packet = []
            for j_i in range(7):
                c = JointCommand()
                c.position = float(cmd_arm[j_i])
                packet.append(c)
            cg = JointCommand()
            cg.position = float(cmd_grip_m)
            cg.velocity = float(args.grip_speed)
            cg.effort = float(args.grip_effort)
            packet.append(cg)

            status = robot.set_joint_commands(packet, joint_names=JOINTS, time_from_start_s=0.0)
            if status != ControlStatus.SUCCESS:
                raise RuntimeError(f"SDK 拒绝关节指令: {status}")
            cmd_count += 1

            elapsed = time.monotonic() - tick_t0
            if elapsed < dt:
                time.sleep(dt - elapsed)

        stop_event.set()
        if worker is not None:
            worker.join(timeout=3.0)
        with plan_lock:
            n_infer = plan_meta["seq"]
        if args.dry_run:
            print(f"[DRY-RUN] 已完成 {n_infer} 轮 v3 Temporal Ensembling 只读验证，未下发运动指令。", flush=True)
        else:
            print(f"[结束] 共完成 {n_infer} 轮异步推理，连续下发 {cmd_count} 步平滑控制指令。", flush=True)
    finally:
        stop_event.set()
        closing["v"] = True
        time.sleep(0.08)
        for s in reversed(active_sensors):
            try:
                robot.unsubscribe_video_data(s)
            except Exception:
                pass
        time.sleep(0.1)
        try:
            robot.request_shutdown()
            robot.wait_for_shutdown()
            robot.destroy()
        except Exception:
            pass
        print("[SDK] 已安全断开机器人连接。", flush=True)


if __name__ == "__main__":
    main()
