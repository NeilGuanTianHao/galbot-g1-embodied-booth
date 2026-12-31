#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 + Dexmal MaaS DM0.5 + SAM 3 混合纠偏与自主重试抓取脚本
将《一键SAM3_Qwen_PI05_自主抓取》与《一键PI05_SAM3混合纠偏抓取》全套策略移植到 Dexmal MaaS DM0.5：
  1. 抓前头部+左腕 SAM 3 四级姿态无关确认（细粒度 -> toy+色 -> object+色 -> 纯HSV色块兜底，兼容躺倒玩偶）；
  2. Dexmal DM0.5 (ft:dm05-2026-12-21:24b0d3) 10 FPS 大块平滑闭环执行 + 官方 A22 URDF 精确钳位；
  3. 左腕 D405 深度传感器近距辅助合爪（6.5-17.5cm + 目标颜色确认，防止悬停迟迟不闭合）；
  4. 临合爪前调用左腕 SAM 3 + D405 水平居中微调（锁定离左夹爪最近目标，±3.5cm 限幅，12cm 背景排斥）；
  5. 合爪后等待 1.40s 物理停稳读取真实夹爪间距（6-82mm 判抓稳，杜绝 32mm 假阳性）；
  6. 抓稳后立即走四段防划托盘安全抬起回 START_Q 并保持闭合；空抓/超时自动安全抬起并最多重试 3 轮（共 4 次）！
"""

import argparse
import base64
import math
import os
import signal
import sys
import time

os.environ.setdefault("GALBOT_CONFIG_DIR", "/userdata/config/pw1")
_ld = os.environ.get("LD_LIBRARY_PATH", "")
if "/data/galbot/lib" not in _ld:
    os.environ["LD_LIBRARY_PATH"] = "/usr/lib/aarch64-linux-gnu:/data/galbot/lib" + (":" + _ld if _ld else "")
    os.environ["PYTHONPATH"] = "/data/galbot/lib" + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    os.execv(sys.executable, [sys.executable] + sys.argv)
if "/data/galbot/lib" not in sys.path:
    sys.path.insert(0, "/data/galbot/lib")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import cv2
import numpy as np
from galbot_sdk.g1 import ControlStatus, GalbotRobot, SensorType
from maas_g1_shadow import MODEL_ID, call

from sam3_visual_servo_grasp import (
    LeftArmKinematics,
    START_GRIP_M,
    START_Q,
    URDF_PATH,
    decode_bgr,
    http_get_json,
    sam3_find_targets,
)
from pi05_sam3_hybrid_grasp import (
    check_wrist_proximity_grasp,
    run_wrist_micro_align,
    safe_lift_retreat_and_return,
    wait_gripper_settled,
)


# 官方 A22 长臂 URDF (galbot_one_golf.urdf) 精确关节限位
URDF_LEFT_ARM_LIMITS = [
    (-3.0040, 3.0040),
    (-1.6080, 1.6080),
    (-2.9169, 2.9169),
    (-2.5679, -0.3000),
    (-2.9169, 2.9169),
    (-0.8226, 0.7353),
    (-1.5380, 1.5380),
]

TASK_CFGS = {
    "chick": {
        "prompt": "Grasp the yellow chick with the left hand.",
        "sam_prompt": "yellow chick plush toy",
        "color": "yellow",
    },
    "cow": {
        "prompt": "Grasp the blue cow with the left hand.",
        "sam_prompt": "blue cow plush toy",
        "color": "blue",
    },
    "tiger": {
        "prompt": "Grasp the red tiger with the left hand.",
        "sam_prompt": "red tiger plush toy",
        "color": "red",
    },
}


def clamp_q(q_vec):
    return [max(lo, min(hi, float(q_vec[j]))) for j, (lo, hi) in enumerate(URDF_LEFT_ARM_LIMITS)]


def encode_cam_b64(packet) -> str:
    if not packet or not packet.get("data"):
        raise RuntimeError("Camera frame missing")
    raw = packet["data"]
    buf = np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray)) else np.asarray(raw, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("Camera decode failed")
    h, w = img.shape[:2]
    if max(h, w) > 640:
        scale = 640.0 / max(h, w)
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_LINEAR)
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("Camera encode failed")
    return "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")


def read_state_m(robot: GalbotRobot):
    """读取 7 维关节角(rad) + 左夹爪开口宽度(m)"""
    q = [float(v) for v in robot.get_joint_positions(joint_groups=["left_arm"])]
    gs = robot.get_gripper_state("left_gripper")
    if len(q) != 7 or gs is None:
        raise RuntimeError("Failed to read left_arm or left_gripper state")
    grip_m = float(gs.width)
    state = q + [grip_m]
    if not all(math.isfinite(x) for x in state):
        raise RuntimeError("Non-finite robot state")
    return q, grip_m, state


def load_api_key() -> str:
    key = os.environ.get("DEXMAL_API_KEY", "").strip()
    if not key:
        p = os.path.expanduser("~/.config/dexmal/maas_api_key")
        if os.path.isfile(p):
            key = open(p, "r", encoding="utf-8").read().strip()
    if not key:
        raise RuntimeError("DEXMAL_API_KEY is missing (check ~/.config/dexmal/maas_api_key)")
    return key


def pick_head_nearest_left(cands, img_w: int = 1280, img_h: int = 992):
    """多只同类玩偶时优先选择离左臂夹爪最近的前左候选"""
    if not cands:
        return None
    w = max(1.0, float(img_w))
    h = max(1.0, float(img_h))
    return min(cands, key=lambda c: math.hypot(c["center_xy"][0] / w - 0.35, c["center_xy"][1] / h - 0.72))


def pullback_less_forward_x(robot: GalbotRobot, kin: LeftArmKinematics, pullback_x_m: float = 0.05) -> bool:
    """合爪前在 base_link 下沿水平 -X 方向（少向前，向机身方向）平稳回退 pullback_x_m（默认 5cm），保持高度 z 与姿态不变"""
    if pullback_x_m <= 1e-4:
        return False
    try:
        T_ee_live, _, _ = kin.anchor_from_live_robot(robot)
        T_tip = T_ee_live @ kin.T_ee_tip
        p0 = T_tip[:3, 3].copy()
        R0 = T_tip[:3, :3].copy()
        # base_link +X 指向前方托盘，故 x - pullback_x_m 为“少向前 5cm”，且不抬高 z
        p_pb = np.array([p0[0] - float(pullback_x_m), p0[1], p0[2]], dtype=np.float64)
        q_cur = [float(v) for v in robot.get_joint_positions(joint_groups=["left_arm"])]
        q_pb, perr, _ = kin.solve_ik_tip(p_pb, R0, q_cur, max_iter=70, rot_weight=0.25)
        if perr <= 0.025:
            print(
                f"  -> [LESS-FORWARD -X] Retract {pullback_x_m*100:.1f}cm horizontally "
                f"(x={p0[0]:.3f} -> {p_pb[0]:.3f}m, z={p0[2]:.3f}m unchanged, ik_err={perr*1000:.1f}mm)",
                flush=True,
            )
            robot.set_joint_positions(q_pb, ["left_arm"], [], True, 0.22, 6.0)
            time.sleep(0.12)
            return True
        print(f"  -> [LESS-FORWARD -X] IK err too large ({perr*1000:.1f}mm), skipped", flush=True)
    except Exception as exc:
        print(f"  -> [LESS-FORWARD -X] Warning ({exc}), skipped", flush=True)
    return False


def main():
    parser = argparse.ArgumentParser(description="Galbot G1 + Dexmal DM0.5 + SAM 3 混合纠偏自主抓取")
    parser.add_argument("--task", choices=["chick", "cow", "tiger"], default="chick", help="抓取目标（默认 chick）")
    parser.add_argument("--prompt", default="", help="自定义英文提示词（留空按 --task 自动匹配）")
    parser.add_argument("--model-id", default=MODEL_ID, help="Dexmal MaaS 模型 ID")
    parser.add_argument("--sam3-url", default="http://192.168.31.37:8001", help="SAM 3 视觉服务地址（GPU 0）")
    parser.add_argument("--no-sam3", action="store_true", help="关闭 SAM 3 确认与腕部微调（纯 DM0.5 模式）")
    parser.add_argument("--dry-run", action="store_true", help="只读推理校验，不下发真机运动")
    parser.add_argument("--live", action="store_true", help="真机闭环抓取")
    parser.add_argument("--reset", action="store_true", help="抓取前自动开爪并安全复位至 START_Q")
    parser.add_argument("--max-retries", type=int, default=3, help="空抓/超时自动重试次数（默认 3，共最多 4 轮）")
    parser.add_argument("--exec-steps", type=int, default=18, help="每次云端推理执行步数（默认 18 步）")
    parser.add_argument("--step-dt", type=float, default=0.08, help="单步间隔 s（默认 0.08s）")
    parser.add_argument("--speed", type=float, default=0.55, help="左臂最大速度 rad/s（默认 0.55）")
    parser.add_argument("--max-jump-rad", type=float, default=0.55, help="首步最大跳变护栏 rad（默认 0.55）")
    parser.add_argument("--limit-margin-rad", type=float, default=0.15, help="单步预测大幅越界拦截容差 rad")
    parser.add_argument("--duration", type=float, default=45.0, help="单轮最大时长 s（默认 45s）")
    parser.add_argument("--ensemble-alpha", type=float, default=0.70, help="块间平滑权重（默认 0.70）")
    parser.add_argument("--grip-close-m", type=float, default=0.035, help="合爪触发阈值 m（默认 0.035m = 35mm）")
    parser.add_argument("--grip-force", type=float, default=22.0, help="合爪力度 N（默认 22N）")
    parser.add_argument("--grip-settle-s", type=float, default=1.40, help="合爪后等待物理停稳时间 s（默认 1.40s）")
    parser.add_argument("--grip-min-mm", type=float, default=6.0, help="抓稳判定最小夹爪间距 mm（默认 6.0）")
    parser.add_argument("--grip-max-mm", type=float, default=82.0, help="抓稳判定最大夹爪间距 mm（默认 82.0）")
    parser.add_argument("--micro-max-cm", type=float, default=3.5, help="临合爪腕部 SAM3+D405 水平微调最大幅度 cm（默认 3.5，0=关闭）")
    parser.add_argument("--micro-iters", type=int, default=2, help="腕部微调最大迭代次数（默认 2）")
    parser.add_argument("--less-forward-cm", "--wrist-pullback-cm", dest="less_forward_cm", type=float, default=2.0,
                        help="夹取前沿水平 -X（少向前）回退距离 cm（默认 2.0，保持高度不变，0=关闭）")
    parser.add_argument("--prox-grasp-cm", type=float, default=17.5, help="D405 腕部传感器近距辅助合爪阈值 cm（默认 17.5，0=关闭）")
    parser.add_argument("--prox-hits", type=int, default=2, help="D405 近距连续确认周期数（默认 2）")
    args = parser.parse_args()

    is_live = bool(args.live) and (not args.dry_run)
    cfg = TASK_CFGS[args.task]
    prompt = args.prompt.strip() or cfg["prompt"]
    sam_prompt = cfg["sam_prompt"]
    target_color = cfg["color"]
    use_sam3 = not args.no_sam3
    key = load_api_key()

    # 1. 核对 Dexmal MaaS 云端部署状态 + SAM 3 健康检查
    models = call("/api/v1/model", key)
    m_info = next((m for m in models if m.get("id") == args.model_id), None)
    if not m_info or m_info.get("status") != "success":
        raise RuntimeError(f"Dexmal MaaS model {args.model_id!r} not ready: {m_info}")
    print(f"[MAAS OK] model={args.model_id} status={m_info.get('status')} | MODE={'LIVE' if is_live else 'DRY_RUN'}", flush=True)

    if use_sam3:
        try:
            sh = http_get_json(f"{args.sam3_url.rstrip('/')}/health", timeout=4.0)
            print(f"[SAM3 OK] {sh.get('model')} on {sh.get('device')} peak={sh.get('peak_vram_mib')} MiB", flush=True)
        except Exception as exc:
            print(f"[SAM3 WARN] SAM 3 不可达 ({exc})，降级为无 SAM 3 纯 DM0.5+D405 模式", flush=True)
            use_sam3 = False

    print(
        f"[TASK] prompt={prompt!r} color={target_color} sam3={use_sam3} "
        f"micro={args.micro_max_cm:.1f}cm prox={args.prox_grasp_cm:.1f}cm retries={args.max_retries}",
        flush=True,
    )

    stop_flag = False
    def _on_sig(sig, frame):
        nonlocal stop_flag
        stop_flag = True
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    kin = LeftArmKinematics(URDF_PATH, gripper_tip_z=0.135)
    r = GalbotRobot()
    assert r.init({
        SensorType.HEAD_LEFT_CAMERA,
        SensorType.LEFT_ARM_CAMERA,
        SensorType.LEFT_ARM_DEPTH_CAMERA,
    }), "GalbotRobot init failed"

    try:
        time.sleep(2.0)
        bms = r.get_bms_information()
        print(f"BMS: charging={bms.get('charging_status')} soc={bms.get('battery_level'):.1f}%", flush=True)
        if is_live and bms.get("charging_status") is not False:
            raise RuntimeError("Robot is charging or charging_status unavailable; refusing LIVE motion")

        K_wrist = r.get_camera_intrinsic(SensorType.LEFT_ARM_CAMERA)["K"]
        if is_live:
            st_c = r.start_controller("left_arm")
            print(f"start_controller(left_arm) -> {st_c}", flush=True)
            if st_c != ControlStatus.SUCCESS:
                raise RuntimeError(f"start_controller failed: {st_c}")
            time.sleep(0.3)

        max_attempts = 1 + (max(0, int(args.max_retries)) if is_live else 0)
        alpha = max(0.10, min(1.0, float(args.ensemble_alpha)))
        max_speed = max(0.10, min(0.90, float(args.speed)))

        for attempt in range(1, max_attempts + 1):
            if stop_flag:
                break
            print(f"\n================ DEXMAL + SAM3 ATTEMPT {attempt}/{max_attempts} ================", flush=True)

            # Step 1: 防划托盘安全复位至 START_Q
            if is_live and (args.reset or attempt > 1):
                q_chk = [float(v) for v in r.get_joint_positions(joint_groups=["left_arm"])]
                if max(abs(a - b) for a, b in zip(q_chk, START_Q)) > 0.25:
                    print("[Step 1] Arm away from START_Q -> 4-stage safe lift & return...", flush=True)
                    st_r = safe_lift_retreat_and_return(
                        r, kin, lift_m=0.04, collinear_y_m=0.22,
                        post_collinear_lift_m=0.12, open_gripper_after_lift=True,
                    )
                else:
                    print("[Step 1] Opening left_gripper (0.10m) & aligning START_Q...", flush=True)
                    r.set_gripper_command("left_gripper", START_GRIP_M, 0.08, 15.0, False)
                    time.sleep(0.45)
                    st_r = r.set_joint_positions(START_Q, ["left_arm"], [], True, 0.25, 12.0)
                if st_r != ControlStatus.SUCCESS:
                    raise RuntimeError(f"Reset to START_Q failed: {st_r}")
                time.sleep(0.35)

            kin.anchor_from_live_robot(r)

            # Step 2: 头部+腕部 SAM 3 姿态无关目标确认（含 object+色 与 纯HSV色块兜底）
            if use_sam3:
                bgr_h0 = decode_bgr(r.get_rgb_data(SensorType.HEAD_LEFT_CAMERA))
                bgr_w0 = decode_bgr(r.get_rgb_data(SensorType.LEFT_ARM_CAMERA))
                head_cands, res_h0, used_p = sam3_find_targets(
                    args.sam3_url, bgr_h0, sam_prompt, target_color, "head_left", min_score=0.40, return_mask=False
                ) if bgr_h0 is not None else ([], {}, "")
                pre_cand = pick_head_nearest_left(
                    head_cands, res_h0.get("image_width", 1280), res_h0.get("image_height", 992)
                )
                wrist_cands = []
                if bgr_w0 is not None:
                    wrist_cands, _, _ = sam3_find_targets(
                        args.sam3_url, bgr_w0, sam_prompt, target_color, "left_hand", min_score=0.35, return_mask=False
                    )
                if pre_cand is None and not wrist_cands:
                    print(f"[Step 2] TARGET_NOT_FOUND ({sam_prompt!r}) in both Head & Wrist -> 安全中止！", flush=True)
                    break
                print(
                    f"[Step 2] HEAD+WRIST SAM3 ({used_p}): "
                    f"head={pre_cand['bbox_xyxy'] if pre_cand else 'N/A'} "
                    f"(score={pre_cand['score']:.3f} / {len(head_cands)} cands) | "
                    f"wrist={'FOUND(' + str(len(wrist_cands)) + ')' if wrist_cands else 'NOT_IN_FOV'}",
                    flush=True,
                )

            # Step 3: Dexmal DM0.5 主闭环 + D405 近距辅助 + 临合爪腕部 SAM 3 最近目标微调 + 1.40s 停稳判别
            grip_is_closed = False
            micro_align_done = False
            outcome = "TIMEOUT"
            prev_tail_q = None
            t0 = time.monotonic()
            dur_limit = args.duration if is_live else min(args.duration, 4.0)
            cycles = 0
            prox_hits = 0

            def _do_micro_align_and_close(trigger_tag: str) -> str:
                nonlocal grip_is_closed, micro_align_done
                # 先水平少向前退 5cm（-X 方向，不抬高 z），解除夹爪过前遮挡后再对准与合爪
                if args.less_forward_cm > 0.1:
                    pullback_less_forward_x(r, kin, pullback_x_m=args.less_forward_cm / 100.0)
                if use_sam3 and (not micro_align_done) and args.micro_max_cm > 0.1:
                    micro_align_done = True
                    print(f"  -> [{trigger_tag}] Running Wrist SAM3+D405 nearest-target micro-alignment...", flush=True)
                    tdx, tdy = run_wrist_micro_align(
                        r, kin, K_wrist, args.sam3_url, sam_prompt, target_color,
                        max_shift_m=args.micro_max_cm / 100.0, max_iters=args.micro_iters, tol_mm=8.0,
                    )
                    print(f"  -> [{trigger_tag}] Micro-align applied: dx={tdx*1000:+.1f}mm dy={tdy*1000:+.1f}mm", flush=True)
                print(f"  -> [GRIP CLOSE] 0mm ({args.grip_force:.0f}N) + settle {args.grip_settle_s:.2f}s...", flush=True)
                r.set_gripper_command("left_gripper", 0.0, 0.08, args.grip_force, False)
                grip_is_closed = True
                w_mm = wait_gripper_settled(r, min_wait_s=args.grip_settle_s, max_wait_s=args.grip_settle_s + 0.50)
                print(
                    f"  -> [GRIP CHECK] settled width={w_mm:.1f}mm "
                    f"(success range [{args.grip_min_mm:.1f}, {args.grip_max_mm:.1f}]mm)",
                    flush=True,
                )
                return "GRASPED" if (args.grip_min_mm <= w_mm <= args.grip_max_mm) else "EMPTY_GRASP"

            while not stop_flag and outcome == "TIMEOUT" and (time.monotonic() - t0) < dur_limit:
                q_cur, grip_m, state = read_state_m(r)
                head_pkt = r.get_rgb_data(SensorType.HEAD_LEFT_CAMERA)
                wrist_pkt = r.get_rgb_data(SensorType.LEFT_ARM_CAMERA)
                images = {
                    "cam_high": encode_cam_b64(head_pkt),
                    "cam_left_wrist": encode_cam_b64(wrist_pkt),
                }
                t_req = time.monotonic()
                data = call("/api/v1/action", key, {
                    "model_id": args.model_id,
                    "prompt": prompt,
                    "state": state,
                    "images": images,
                })
                rtt_s = time.monotonic() - t_req
                actions = data.get("actions") if isinstance(data, dict) else None
                if not isinstance(actions, list) or not actions:
                    raise RuntimeError("Empty action sequence from Dexmal MaaS")

                cycles += 1
                n_exec = min(args.exec_steps, len(actions))

                clamped_cnt = 0
                for k in range(n_exec):
                    row = actions[k]
                    if (not isinstance(row, list)) or len(row) != 8 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in row):
                        raise RuntimeError(f"Invalid action at step {k}")
                    for j, (lo, hi) in enumerate(URDF_LEFT_ARM_LIMITS):
                        v = float(row[j])
                        if v < (lo - args.limit_margin_rad) or v > (hi + args.limit_margin_rad):
                            raise RuntimeError(f"Gross joint limit violation: step {k}, joint {j+1} = {v:.4f}")
                        if v < lo or v > hi:
                            clamped_cnt += 1
                    if not (-0.02 <= float(row[7]) <= 0.14):
                        raise RuntimeError(f"Gripper action out of range at step {k}: {row[7]}")

                first_q = clamp_q(actions[0][:7])
                first_max = max(abs(a - b) for a, b in zip(first_q, q_cur))
                grips_mm = [float(row[7]) * 1000.0 for row in actions[:n_exec]]

                is_prox_tgt, z_d405, prox_cr = False, 9.99, 0.0
                if args.prox_grasp_cm > 0.1:
                    bgr_w = decode_bgr(wrist_pkt)
                    is_prox_tgt, z_d405, prox_cr = check_wrist_proximity_grasp(
                        r, bgr_w, target_color, prox_max_m=args.prox_grasp_cm / 100.0, prox_min_m=0.065
                    )
                    if cycles >= 3 and first_max <= 0.18 and is_prox_tgt:
                        prox_hits += 1
                    else:
                        prox_hits = 0
                d405_str = f" d405={z_d405*100:4.1f}cm" if z_d405 < 1.0 else " d405=N/A"
                print(
                    f"  [{time.monotonic()-t0:5.1f}s] ep={attempt} #{cycles:2d} rtt={rtt_s:4.2f}s | "
                    f"first_max={first_max:.3f}rad clamped={clamped_cnt} grip={grip_m*1000:5.1f}mm "
                    f"pred=[{min(grips_mm):5.1f},{max(grips_mm):5.1f}]mm{d405_str}",
                    flush=True,
                )

                if not is_live:
                    time.sleep(0.2)
                    continue
                if (not grip_is_closed) and args.prox_grasp_cm > 0.1 and prox_hits >= args.prox_hits:
                    print(
                        f"  -> [D405 PROXIMITY] 目标玩偶已逼近夹爪 (z={z_d405*100:.1f}cm, color={prox_cr:.3f}, hits={prox_hits})！",
                        flush=True,
                    )
                    outcome = _do_micro_align_and_close("D405 PROXIMITY")
                    prev_tail_q = None
                    break
                if rtt_s > 6.0:
                    print(f"  [GUARD_SKIP] Stale cloud response ({rtt_s:.2f}s > 6.0s)", flush=True)
                    prev_tail_q = None
                    continue
                if first_max > args.max_jump_rad:
                    print(f"  [GUARD_SKIP] first_max={first_max:.3f}rad > {args.max_jump_rad}rad", flush=True)
                    prev_tail_q = None
                    time.sleep(0.1)
                    continue

                exec_q_list = []
                for k in range(len(actions)):
                    nq = clamp_q(actions[k][:7])
                    if prev_tail_q is not None and k < len(prev_tail_q) and alpha < 1.0:
                        exec_q_list.append(clamp_q([alpha * nq[j] + (1.0 - alpha) * prev_tail_q[k][j] for j in range(7)]))
                    else:
                        exec_q_list.append(nq)

                executed = 0
                for k in range(n_exec):
                    if stop_flag:
                        break
                    t_s = time.monotonic()
                    tgt_q = exec_q_list[k]
                    st_m = r.set_joint_positions(tgt_q, ["left_arm"], [], False, max_speed, 5.0)
                    if st_m != ControlStatus.SUCCESS:
                        raise RuntimeError(f"Arm command failed: {st_m}")

                    pred_grip_m = float(actions[k][7])
                    if (not grip_is_closed) and (pred_grip_m < args.grip_close_m):
                        t_g0 = time.monotonic()
                        while not stop_flag and (time.monotonic() - t_g0) < 0.60:
                            qn = [float(v) for v in r.get_joint_positions(joint_groups=["left_arm"])]
                            if max(abs(a - b) for a, b in zip(tgt_q, qn)) <= 0.045:
                                break
                            r.set_joint_positions(tgt_q, ["left_arm"], [], False, max_speed, 5.0)
                            time.sleep(0.025)
                        outcome = _do_micro_align_and_close("DM0.5 CLOSE")
                        executed = k + 1
                        prev_tail_q = None
                        break

                    executed = k + 1
                    rem = args.step_dt - (time.monotonic() - t_s)
                    if rem > 0.002:
                        time.sleep(rem)

                prev_tail_q = exec_q_list[n_exec:] if (executed == n_exec and n_exec < len(exec_q_list)) else None

            if not is_live:
                print("\n>>> [DRY_RUN_OK] Dexmal DM0.5 + SAM 3 链路校验通过（未下发运动）。", flush=True)
                break

            # Step 4: 按夹爪间距判别结果处理（成功立即安全回退保持；失败自动抬起重试）
            if outcome == "GRASPED":
                print("[Step 4] 夹爪确认已夹住玩偶！执行防划托盘四段安全抬起并保持回 START_Q...", flush=True)
                st_ret = safe_lift_retreat_and_return(
                    r, kin, lift_m=0.04, collinear_y_m=0.22,
                    post_collinear_lift_m=0.12, open_gripper_after_lift=False,
                )
                time.sleep(0.25)
                gs_f = r.get_gripper_state("left_gripper")
                w_f = float(gs_f.width * 1000.0) if gs_f is not None else 0.0
                print(f"[Step 4] 已回到 START_Q (status={st_ret}) | 最终夹爪间距={w_f:.1f}mm（保持闭合不松开）", flush=True)
                if args.grip_min_mm <= w_f <= args.grip_max_mm:
                    print("\n>>> [SUCCESS] Dexmal DM0.5 + SAM 3 抓取成功并保持在初始位姿！", flush=True)
                    break
                print(f">>> [DROPPED] 回初始位姿过程中玩偶脱落 (width={w_f:.1f}mm)", flush=True)
            else:
                print(f"[Step 4] 本轮未夹取成功 (outcome={outcome})", flush=True)

            if attempt < max_attempts:
                print(f">>> [RETRY] 立即准备第 {attempt + 1}/{max_attempts} 轮安全抬起并重抓...", flush=True)
            else:
                print("\n>>> [FAILED] 达到最大重试次数，执行最终安全抬起复位...", flush=True)
                safe_lift_retreat_and_return(
                    r, kin, lift_m=0.04, collinear_y_m=0.22,
                    post_collinear_lift_m=0.12, open_gripper_after_lift=True,
                )
    finally:
        r.request_shutdown()
        r.wait_for_shutdown()
        r.destroy()


if __name__ == "__main__":
    main()
