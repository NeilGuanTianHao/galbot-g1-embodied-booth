#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 PI0.5-G1 策略客户端 v2（运行在机器人 192.168.31.167）
支持 --shadow（只读安全验证，默认）、--reset-only（仅复位起始姿态）与 --live（v2 优化真机闭环执行）。

v2 核心优化（针对提前合爪、下探深度不足、抓不稳）：
1. 30Hz 对齐高频闭环：默认 --exec-steps 10, --step-dt 0.033, --speed 0.70 rad/s（逐帧下发）
2. 时序集成平滑（Temporal Ensembling）：相邻动作块重叠段加权融合，减少块切换抖动
3. 夹爪到位门控（Position Gate）：预测合爪时先等手臂追到目标深度（误差 <= 0.06 rad），再触发合爪
4. 二值强力夹紧 + 闭合停顿：滞回二值化（<45 直接全闭 0mm，力度 28N）+ 首次闭合原地停顿 0.35s 待夹稳再抬臂

契约对齐（mcap-left-position-v1）：
- 3 路相机（224x224 黑边等比居中 RGB）：
  base  = HEAD_LEFT_CAMERA
  left  = LEFT_ARM_CAMERA
  right = RIGHT_ARM_CAMERA
- 8 维状态与动作：
  [left_arm_joint1..7 (rad), left_gripper (0..100 刻度 ≈ width_m * 1000)]
"""

import argparse
import base64
import json
import os
import signal
import sys
import time
import urllib.request

os.environ.setdefault("GALBOT_CONFIG_DIR", "/userdata/config/pw1")
_ld = os.environ.get("LD_LIBRARY_PATH", "")
if "/data/galbot/lib" not in _ld:
    os.environ["LD_LIBRARY_PATH"] = "/usr/lib/aarch64-linux-gnu:/data/galbot/lib" + (":" + _ld if _ld else "")
    os.environ["PYTHONPATH"] = "/data/galbot/lib" + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    os.execv(sys.executable, [sys.executable] + sys.argv)
if "/data/galbot/lib" not in sys.path:
    sys.path.insert(0, "/data/galbot/lib")

import cv2
import numpy as np
from galbot_sdk.g1 import ControlStatus, GalbotRobot, SensorType


TASK_PROMPTS = {
    "chick": "Grasp the yellow chick with the left hand.",
    "tiger": "Grasp the red tiger with the left hand.",
    "cow": "Grasp the blue cow with the left hand.",
    "put": "Put into basket with the left hand",
}

# 0706 实机标定 URDF 左臂 7 关节真实限位 (rad)
LEFT_ARM_LIMITS = [
    (-3.004, 3.004),
    (-1.608, 1.608),
    (-2.917, 2.917),
    (-2.568, 1.870),
    (-2.917, 2.917),
    (-0.822, 0.735),
    (-1.538, 1.538),
]

# 抓取起始准备姿态（与训练数据起始构型对齐，左夹爪全开 0.10 m）
START_Q = [2.7226, -1.5382, -0.6290, -2.1685, -0.1197, -0.7431, 0.0224]
START_GRIP_M = 0.10


def encode_letterbox_224_b64(pkt) -> str:
    if not pkt or not pkt.get("data"):
        return ""
    raw = pkt["data"]
    buf = np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray)) else np.asarray(raw, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        return ""
    h, w = bgr.shape[:2]
    ratio = min(224.0 / w, 224.0 / h)
    nw, nh = round(w * ratio), round(h * ratio)
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((224, 224, 3), dtype=np.uint8)
    y0, x0 = (224 - nh) // 2, (224 - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = resized
    ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return ""
    return base64.b64encode(enc.tobytes()).decode("ascii")


def post_json(url: str, payload: dict, timeout=10.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(url: str, timeout=5.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def clamp_q(q_vec):
    return [
        max(lo, min(hi, float(q_vec[j])))
        for j, (lo, hi) in enumerate(LEFT_ARM_LIMITS)
    ]


def main():
    parser = argparse.ArgumentParser(description="Galbot G1 PI0.5-G1 策略测试客户端 v2")
    parser.add_argument("--server", default="http://192.168.31.37:8100", help="推理服务地址（默认 39474:8100）")
    parser.add_argument("--task", choices=list(TASK_PROMPTS.keys()), default="chick", help="快捷任务提示词")
    parser.add_argument("--prompt", default="", help="自定义提示词（覆盖 --task）")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--shadow", action="store_true", help="只读 Shadow 验证：只推理并评估安全性，不下发任何运动（默认）")
    mode.add_argument("--live", action="store_true", help="受控真机闭环执行（带多重护栏 + v2 到位门控）")

    # v2 动力学与闭环控制参数
    parser.add_argument("--speed", type=float, default=0.70, help="真机最大关节速度 rad/s（v2 默认 0.70，硬上限 1.0）")
    parser.add_argument("--max-step-rad", type=float, default=0.40, help="单次推理首步允许的最大关节跳变 rad（默认 0.40）")
    parser.add_argument("--exec-steps", type=int, default=10, help="每次推理执行动作块前 N 步（30Hz 下 10 步 = 0.33s）")
    parser.add_argument("--step-dt", type=float, default=0.033, help="真机下发步进间隔 s（默认 0.033s ≈ 30Hz）")
    parser.add_argument("--duration", type=float, default=25.0, help="运行时长（秒），0 表示持续直到 Ctrl+C（默认 25s）")
    parser.add_argument("--ensemble-alpha", type=float, default=0.65, help="时序集成新块权重 (0..1，1.0 表示关闭融合，默认 0.65)")

    # v2 夹爪到位门控与施力参数
    parser.add_argument("--grip-close-thresh", type=float, default=45.0, help="触发闭合的预测阈值（0..100 刻度，默认 45）")
    parser.add_argument("--grip-open-thresh", type=float, default=70.0, help="闭合后重新张开的预测阈值（滞回，默认 70）")
    parser.add_argument("--grip-force", type=float, default=28.0, help="夹爪闭合力度 N（默认 28N，上限 40N）")
    parser.add_argument("--grip-gate-rad", type=float, default=0.06, help="合爪前要求手臂到位误差 <= 此值 rad（默认 0.06）")
    parser.add_argument("--grip-gate-timeout", type=float, default=0.45, help="合爪到位门控最长等待时间 s（默认 0.45s）")
    parser.add_argument("--grip-close-dwell", type=float, default=0.35, help="首次合爪后原地停顿等待夹稳时间 s（默认 0.35s）")

    # 复位参数
    parser.add_argument("--reset", action="store_true", help="抓取前自动张开左夹爪(100mm)并回抓取起始准备姿态")
    parser.add_argument("--reset-only", action="store_true", help="仅张开左夹爪并回抓取起始准备姿态，不执行推理")
    args = parser.parse_args()

    is_live = bool(args.live or args.reset_only)
    prompt = args.prompt.strip() or TASK_PROMPTS[args.task]
    max_speed = max(0.10, min(float(args.speed), 1.00))
    grip_force = max(8.0, min(float(args.grip_force), 40.0))
    alpha = max(0.1, min(float(args.ensemble_alpha), 1.0))

    # 1. 非仅复位模式下，先检查推理服务器健康状态
    if not args.reset_only:
        try:
            health = get_json(f"{args.server}/health", timeout=5.0)
        except Exception as exc:
            raise RuntimeError(
                f"无法连接推理服务 {args.server}/health ({exc})；请先启动对应的推理服务脚本"
            ) from exc
        print(
            f"SERVER OK: job={health.get('job')} ({health.get('name')}) step={health.get('step')} "
            f"device={health.get('device')}",
            flush=True,
        )
        print(
            f"MODE={'LIVE-v2' if is_live else 'SHADOW(READONLY)'} PROMPT={prompt!r} | "
            f"speed={max_speed:.2f} exec={args.exec_steps} dt={args.step_dt:.3f}s "
            f"alpha={alpha:.2f} grip_force={grip_force:.0f}N gate={args.grip_gate_rad:.2f}rad dwell={args.grip_close_dwell:.2f}s",
            flush=True,
        )
    else:
        print("MODE=RESET_ONLY (open left_gripper=100mm & move left_arm to START_Q)", flush=True)

    stop_flag = False

    def _on_sig(signum, frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    r = GalbotRobot()
    assert r.init({
        SensorType.HEAD_LEFT_CAMERA,
        SensorType.LEFT_ARM_CAMERA,
        SensorType.RIGHT_ARM_CAMERA,
    }), "GalbotRobot init failed"
    try:
        time.sleep(2.0)
        bms = r.get_bms_information()
        print(f"BMS: charging={bms.get('charging_status')} soc={bms.get('battery_level'):.1f}%", flush=True)
        if is_live and bms.get("charging_status") is not False:
            raise RuntimeError("机器人处于充电状态，拒绝进入真机执行模式")

        if is_live:
            st_c = r.start_controller("left_arm")
            print(f"start_controller(left_arm) -> {st_c}", flush=True)
            if st_c != ControlStatus.SUCCESS:
                raise RuntimeError(f"无法启动 left_arm 控制器: {st_c}（请检查急停与 WORKING_MODE）")
            time.sleep(0.3)

            if args.reset or args.reset_only:
                print("RESET: opening left_gripper (100mm) and moving left_arm to START_Q...", flush=True)
                r.set_gripper_command("left_gripper", START_GRIP_M, 0.08, 15.0, False)
                time.sleep(0.5)
                reset_speed = min(max_speed, 0.35)
                st_r = r.set_joint_positions(START_Q, ["left_arm"], [], True, reset_speed, 12.0)
                if st_r != ControlStatus.SUCCESS:
                    raise RuntimeError(f"复位到抓取起始姿态失败: {st_r}")
                time.sleep(0.35)
                print("RESET OK: left_arm at START_Q, left_gripper=100mm", flush=True)
                if args.reset_only:
                    return

        t_start = time.monotonic()
        cycles = 0
        first_errs = []
        infer_ms_list = []

        # v2 状态变量：夹爪二值状态 + 上一动作块剩余轨迹（用于时序集成平滑）
        # put 任务起手往往夹着较宽的玩偶（20~60mm），因此初始闭合判定放宽到 <75mm
        gs0 = r.get_gripper_state("left_gripper")
        init_closed_thresh = 75.0 if args.task == "put" else 40.0
        grip_is_closed = bool(gs0 is not None and (gs0.width * 1000.0) < init_closed_thresh)
        prev_tail_q = None  # list of 7-dim arm targets remaining from previous chunk

        while not stop_flag:
            now = time.monotonic()
            if args.duration > 0 and (now - t_start) >= args.duration:
                break

            b_b64 = encode_letterbox_224_b64(r.get_rgb_data(SensorType.HEAD_LEFT_CAMERA))
            l_b64 = encode_letterbox_224_b64(r.get_rgb_data(SensorType.LEFT_ARM_CAMERA))
            r_b64 = encode_letterbox_224_b64(r.get_rgb_data(SensorType.RIGHT_ARM_CAMERA))
            if not (b_b64 and l_b64 and r_b64):
                time.sleep(0.03)
                continue

            q_cur = [float(v) for v in r.get_joint_positions(joint_groups=["left_arm"])]
            gs = r.get_gripper_state("left_gripper")
            grip_mm = float(gs.width * 1000.0) if gs is not None else 100.0
            state_8 = q_cur + [grip_mm]

            t_req = time.monotonic()
            res = post_json(f"{args.server}/infer", {
                "base": b_b64,
                "left": l_b64,
                "right": r_b64,
                "state": state_8,
                "prompt": prompt,
            }, timeout=10.0)
            rtt_ms = (time.monotonic() - t_req) * 1000.0
            if not res.get("ok"):
                print(f"INFER_ERR: {res.get('error')}", flush=True)
                time.sleep(0.15)
                continue

            actions = res["actions"]  # 50 x 8
            inf_ms = float(res["inference_ms"])
            infer_ms_list.append(inf_ms)
            cycles += 1

            n_exec = min(args.exec_steps, len(actions))
            first_q = actions[0][:7]
            end_q = actions[n_exec - 1][:7]
            first_max = max(abs(a - b) for a, b in zip(first_q, q_cur))
            chunk_span = max(abs(a - b) for a, b in zip(end_q, q_cur))
            first_errs.append(first_max)
            grips = [row[7] for row in actions[:n_exec]]

            # 允许在真实 URDF 边界外 0.12 rad 内做平滑钳位
            in_limits = all(
                all((lo - 0.12) <= row[j] <= (hi + 0.12) for j, (lo, hi) in enumerate(LEFT_ARM_LIMITS))
                for row in actions[:n_exec]
            )

            print(
                f"[{now - t_start:5.1f}s] #{cycles:3d} gpu={inf_ms:5.1f}ms rtt={rtt_ms:5.1f}ms | "
                f"first_max={first_max:.3f}rad span({n_exec})={chunk_span:.3f}rad "
                f"in_lim={in_limits} | grip={grip_mm:5.1f}mm pred=[{min(grips):5.1f},{max(grips):5.1f}] "
                f"closed={grip_is_closed}",
                flush=True,
            )

            if not is_live:
                time.sleep(0.2)
                continue

            # ---- 受控真机执行（限位 + 单步跳变护栏） ----
            if not in_limits:
                print("GUARD STOP: 预测动作超出 URDF 安全限位，本周期跳过执行！", flush=True)
                prev_tail_q = None
                time.sleep(0.08)
                continue
            if first_max > args.max_step_rad:
                print(
                    f"GUARD STOP: 首步跳变 {first_max:.3f} rad > 阈值 {args.max_step_rad:.3f} rad，跳过本周期！",
                    flush=True,
                )
                prev_tail_q = None
                time.sleep(0.08)
                continue

            # ---- v2 时序集成平滑：仅融合左臂 7 关节，夹爪保留新预测的精确时序 ----
            exec_q_list = []
            for k in range(len(actions)):
                new_q = [float(actions[k][j]) for j in range(7)]
                if prev_tail_q is not None and k < len(prev_tail_q) and alpha < 1.0:
                    blended = [
                        alpha * new_q[j] + (1.0 - alpha) * prev_tail_q[k][j]
                        for j in range(7)
                    ]
                    exec_q_list.append(clamp_q(blended))
                else:
                    exec_q_list.append(clamp_q(new_q))

            # ---- 逐帧执行前 n_exec 步（30Hz 对齐） ----
            executed_steps = 0
            for k in range(n_exec):
                if stop_flag:
                    break
                t_step = time.monotonic()
                tgt_q = exec_q_list[k]
                st_m = r.set_joint_positions(tgt_q, ["left_arm"], [], False, max_speed, 5.0)
                if st_m != ControlStatus.SUCCESS:
                    print(f"ARM_CMD_WARN: {st_m}", flush=True)
                    break

                pred_grip = float(actions[k][7])

                # v2 夹爪滞回二值控制 + 到位门控 + 闭合停顿
                if (not grip_is_closed) and (pred_grip < args.grip_close_thresh):
                    # 1) 到位门控：等待手臂追上 tgt_q（确保下探深度到位再合爪）
                    t_gate0 = time.monotonic()
                    gate_err = 999.0
                    while not stop_flag:
                        q_now = [float(v) for v in r.get_joint_positions(joint_groups=["left_arm"])]
                        gate_err = max(abs(a - b) for a, b in zip(tgt_q, q_now))
                        if gate_err <= args.grip_gate_rad:
                            break
                        if (time.monotonic() - t_gate0) >= args.grip_gate_timeout:
                            break
                        r.set_joint_positions(tgt_q, ["left_arm"], [], False, max_speed, 5.0)
                        time.sleep(0.025)
                    wait_s = time.monotonic() - t_gate0
                    print(
                        f"  -> [GRIP GATE] wait={wait_s:.2f}s arm_err={gate_err:.3f}rad | "
                        f"CLOSE (0mm, {grip_force:.0f}N) + dwell {args.grip_close_dwell:.2f}s",
                        flush=True,
                    )
                    # 2) 全闭强力夹紧
                    r.set_gripper_command("left_gripper", 0.0, 0.08, grip_force, False)
                    grip_is_closed = True
                    # 3) 原地停顿等待手指物理合拢抓稳，再继续后续抬臂动作
                    if args.grip_close_dwell > 0 and not stop_flag:
                        time.sleep(args.grip_close_dwell)
                    # 合爪并停顿后立即结束当前块，立刻重新采样视觉闭环（避免旧块过期）
                    executed_steps = k + 1
                    prev_tail_q = None
                    break

                elif grip_is_closed and (pred_grip > args.grip_open_thresh):
                    # 放置任务同样启用到位门控，防止还没移到篮子上方就提前松爪掉落
                    t_gate0 = time.monotonic()
                    gate_err = 999.0
                    while not stop_flag:
                        q_now = [float(v) for v in r.get_joint_positions(joint_groups=["left_arm"])]
                        gate_err = max(abs(a - b) for a, b in zip(tgt_q, q_now))
                        if gate_err <= args.grip_gate_rad:
                            break
                        if (time.monotonic() - t_gate0) >= args.grip_gate_timeout:
                            break
                        r.set_joint_positions(tgt_q, ["left_arm"], [], False, max_speed, 5.0)
                        time.sleep(0.025)
                    wait_s = time.monotonic() - t_gate0
                    print(
                        f"  -> [GRIP OPEN GATE] wait={wait_s:.2f}s arm_err={gate_err:.3f}rad | "
                        f"OPEN (100mm) + dwell 0.25s",
                        flush=True,
                    )
                    r.set_gripper_command("left_gripper", 0.10, 0.08, 15.0, False)
                    grip_is_closed = False
                    if not stop_flag:
                        time.sleep(0.25)
                    executed_steps = k + 1
                    prev_tail_q = None
                    break

                executed_steps = k + 1
                remain = args.step_dt - (time.monotonic() - t_step)
                if remain > 0.002:
                    time.sleep(remain)

            # 保存剩余未执行轨迹，供下一周期做时序集成平滑
            if executed_steps == n_exec and n_exec < len(exec_q_list):
                prev_tail_q = exec_q_list[n_exec:]
            else:
                prev_tail_q = None

        if cycles > 0:
            print(
                f"SUMMARY: cycles={cycles} avg_gpu={sum(infer_ms_list)/len(infer_ms_list):.1f}ms "
                f"max_first_err={max(first_errs):.3f}rad avg_first_err={sum(first_errs)/len(first_errs):.3f}rad",
                flush=True,
            )
    finally:
        r.request_shutdown()
        r.wait_for_shutdown()
        r.destroy()


if __name__ == "__main__":
    main()
