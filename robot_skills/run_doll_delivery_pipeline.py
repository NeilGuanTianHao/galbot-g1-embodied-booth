#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 芯枢未来展台 — 端到端一键抓取与交付总控链路

三条链路对应三种玩偶：
  - cow   : 蓝色小牛 (Grasp the blue cow)
  - chick : 黄色小鸡 (Grasp the yellow chick)
  - tiger : 红色小老虎 (Grasp the red tiger)

完整 7 步执行顺序：
  [1/7] 停止小盖实时语音控制台的上身动作，并释放 SingoriX 运动控制权
  [2/7] 恢复机器人基准工作姿态 (restore_pose_R001GBDDAAAE0706.py)
  [3/7] 执行 B -> A 横移，移动到柜子前抓取位 (move_B_to_A.py, ArUco 34)
  [4/7] 启动/校验 192.168.31.37 (SAM3 + PI0.5 V2 4500) 并执行 SAM3+Qwen+PI0.5 自主编排抓取
  [5/7] 执行 A -> B 横移，带玩偶回到桌前交付位 (move_A_to_B.py, ArUco 45)
  [6/7] 执行左臂骨架视觉追踪交付与力矩松爪 (pose_track_and_release.py --arm left --live --speed 1.3)
  [7/7] 交付成功后，重新开启小盖实时语音控制台的上身动作（锁腿部高度 + 上身迎宾）
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from typing import List, Optional

ROBOT_HOST = os.getenv("G1_ROBOT_HOST", f"{os.getenv('G1_ROBOT_USER', 'galbot')}@{os.getenv('G1_ROBOT_IP', '192.168.31.167')}")
LAB_HOST = os.getenv("G1_GPU_HOST", f"{os.getenv('G1_GPU_USER', 'root')}@{os.getenv('G1_GPU_IP', '192.168.31.37')}")
CONSOLE_URL = os.getenv("VOICE_BACKEND_URL", "http://127.0.0.1:8788")
SHOWCASE_URL = os.getenv("HALO_BASE", "http://127.0.0.1:8765")

DOLL_MAP = {
    "cow": ("蓝色小牛", "Grasp the blue cow"),
    "chick": ("黄色小鸡", "Grasp the yellow chick"),
    "tiger": ("红色小老虎", "Grasp the red tiger"),
}

ORIN_SDK_ENV = (
    "GALBOT_CONFIG_DIR=/userdata/config/pw1 "
    "LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/data/galbot/lib "
    "PYTHONPATH=/data/galbot/lib"
)


def _post_json(url: str, body: Optional[dict] = None, timeout: float = 5.0) -> Optional[dict]:
    try:
        data = json.dumps(body or {}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", "ignore"))
    except Exception:
        return None


def _sync_showcase(body: dict) -> None:
    """异步推送真实机器人执行环节到 Showcase 展示屏 (http://127.0.0.1:8765/display)，失败静默忽略。"""
    def _send():
        _post_json(f"{SHOWCASE_URL}/api/v1/live/sync", body, timeout=1.5)
    threading.Thread(target=_send, daemon=True).start()


def _run_ssh_stream_with_showcase(
    host: str,
    remote_cmd: str,
    *,
    doll_key: str,
    delivery_mode: str,
) -> None:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, remote_cmd]
    print(f"    >> SSH {host}: {remote_cmd}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="ignore",
        bufsize=1,
    )
    assert proc.stdout is not None
    completed = 0
    for line in proc.stdout:
        print(line, end="", flush=True)
        if "[Step 2/7]" in line:
            _sync_showcase({"kind": "stage", "stage": "RESTORE", "doll": doll_key, "item_index": 1, "completed": completed})
        elif "[Step 3/7]" in line or "B → A 横移" in line:
            _sync_showcase({"kind": "stage", "stage": "MOVE_B_TO_A", "doll": doll_key, "item_index": 1, "completed": completed})
        elif "[Step 4/7]" in line or "SAM3 视觉标定相对位姿抓取" in line:
            _sync_showcase({"kind": "stage", "stage": "GRASP", "doll": doll_key, "item_index": 1, "completed": completed})
        elif "轮重试" in line:
            import re as _re
            m_ret = _re.search(r"准备第\s*(\d+)/(\d+)\s*轮重试", line)
            nxt_att = int(m_ret.group(1)) if m_ret else 2
            _sync_showcase({"kind": "stage", "stage": "GRASP_RETRY", "doll": doll_key, "attempt": nxt_att, "item_index": 1, "completed": completed})
        elif "GRASPED]" in line:
            _sync_showcase({"kind": "stage", "stage": "GRASPED", "doll": doll_key, "item_index": 1, "completed": completed})
        elif "[Step 5/7]" in line or "A → B 横移" in line:
            _sync_showcase({"kind": "stage", "stage": "MOVE_A_TO_B", "doll": doll_key, "item_index": 1, "completed": completed})
        elif "[Step 6/7]" in line:
            st = "PLACE_BASKET" if delivery_mode == "basket" else "HANDOVER"
            _sync_showcase({"kind": "stage", "stage": st, "doll": doll_key, "item_index": 1, "completed": completed})
        elif "PLACED_BASKET]" in line or "DELIVERED_HAND]" in line:
            completed += 1
            _sync_showcase({"kind": "stage", "stage": "PLACED", "doll": doll_key, "item_index": 1, "completed": completed})
    rc = proc.wait()
    if rc != 0:
        _sync_showcase({"kind": "stage", "stage": "FAILED", "doll": doll_key, "item_index": 1, "completed": completed})
        raise RuntimeError(f"远程命令执行失败 (exit={rc}): {remote_cmd}")


def _run_ssh(host: str, remote_cmd: str, *, tty: bool = False, check: bool = True) -> int:
    cmd: List[str] = ["ssh"]
    if tty:
        cmd.append("-t")
    cmd.extend(["-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, remote_cmd])
    print(f"    >> SSH {host}: {remote_cmd}", flush=True)
    proc = subprocess.run(cmd)
    if check and proc.returncode != 0:
        raise RuntimeError(f"远程命令执行失败 (exit={proc.returncode}): {remote_cmd}")
    return proc.returncode


def step_banner(idx: int, total: int, title: str) -> float:
    print("\n" + "=" * 66, flush=True)
    print(f"  [Step {idx}/{total}] {title}", flush=True)
    print("=" * 66, flush=True)
    return time.time()


def step_done(t0: float, title: str) -> None:
    print(f"  [OK] {title} 完成 (耗时 {time.time() - t0:.1f}s)", flush=True)


def run_pipeline(
    doll_key: str,
    *,
    skip_restore: bool = False,
    max_retries: int = 3,
    delivery_mode: str = "hand",
) -> None:
    if doll_key not in DOLL_MAP:
        raise ValueError(f"未知玩偶类型: {doll_key}，可选: {list(DOLL_MAP)}")

    doll_zh, instruction = DOLL_MAP[doll_key]
    delivery_zh = "SAM3 自适应放置进篮子" if delivery_mode == "basket" else "左臂骨架交付"
    total_steps = 7
    t_all = time.time()

    print("=" * 66, flush=True)
    print(f"  Galbot G1 全流程玩偶抓取与{delivery_zh}链路 — 目标：{doll_zh} ({instruction})", flush=True)
    print(f"  Robot: {ROBOT_HOST} | Lab: {LAB_HOST} | Console: {CONSOLE_URL}", flush=True)
    print("=" * 66, flush=True)

    # 并发后台预检 192.168.31.37 (仅需 SAM3 视觉服务，已切换为视觉标定相对位姿抓取，不再依赖 PI0.5)
    lab_err: List[Optional[Exception]] = [None]

    def _precheck_lab():
        try:
            _run_ssh(
                LAB_HOST,
                "/home/user/sam3-deploy/ensure_sam3_server.sh",
                check=True,
            )
        except Exception as exc:
            lab_err[0] = exc

    lab_thread = threading.Thread(target=_precheck_lab, daemon=True)
    lab_thread.start()

    # ------------------------------------------------------------------
    # [1/7] 停止小盖实时语音控制台的上身动作 & 仅在有占用时释放 SingoriX 控制权
    # ------------------------------------------------------------------
    t0 = step_banner(1, total_steps, "停止小盖实时语音控制台上身动作并释放 SingoriX 控制权")
    res = _post_json(f"{CONSOLE_URL}/api/motion/stop", {}, timeout=2.0)
    if res and res.get("ok"):
        print(f"    已通知本地控制台停止上身动作: {res.get('message', '')}", flush=True)
    _run_ssh(
        ROBOT_HOST,
        "NEED_REL=0; "
        "if pkill -f '[g]1_upper_body_reception|[g]albot_reception' 2>/dev/null; then sleep 0.8; NEED_REL=1; fi; "
        "if [ -f /userdata/log/Authority_arbitrator/gate_last_holder.toml ] && grep -q 'phase=granted' /userdata/log/Authority_arbitrator/gate_last_holder.toml 2>/dev/null; then NEED_REL=1; fi; "
        "if [ \"$NEED_REL\" = '1' ]; then "
        "LD_LIBRARY_PATH=/data/galbot/lib/reception/python3/lib:/data/galbot/lib:/usr/lib/aarch64-linux-gnu "
        "python3 /home/galbot/g1_tools/release_singorix_authority.py >/dev/null 2>&1 || true; "
        "fi; echo '[Authority] SingoriX ready for SDK'",
        check=True,
    )
    step_done(t0, "停止上身动作并释放控制权")

    # ------------------------------------------------------------------
    # [Steps 2-6/7] 单进程板端极速全流程：恢复姿态+张爪 -> B->A -> 抓取 -> A->B -> 左臂交付
    # ------------------------------------------------------------------
    lab_thread.join()
    if lab_err[0] is not None:
        raise RuntimeError(f"192.168.31.37 推理服务预检失败: {lab_err[0]}")

    t0 = step_banner(
        2,
        total_steps,
        f"单进程极速执行 [Step 2~6]：恢复姿态 -> B->A -> 抓{doll_zh} -> A->B -> {delivery_zh}",
    )
    _sync_showcase({
        "kind": "start",
        "dolls": [doll_key],
        "delivery_mode": delivery_mode,
        "request_text": f"{doll_zh}（{delivery_zh}）",
    })
    extra = " --skip-restore" if skip_restore else ""
    _run_ssh_stream_with_showcase(
        ROBOT_HOST,
        f"set -o pipefail; {ORIN_SDK_ENV} python3 -u /home/galbot/g1_tools/g1_fast_doll_pipeline.py "
        f"--doll {doll_key} --delivery-mode {delivery_mode} --max-retries {int(max_retries)}{extra} "
        f"2>&1 | grep -v --line-buffered NvMMLiteBlockCreate",
        doll_key=doll_key,
        delivery_mode=delivery_mode,
    )
    step_done(t0, f"单进程全流程 ({doll_zh} 抓取与{delivery_zh})")

    # ------------------------------------------------------------------
    # [7/7] 重新开启小盖实时语音控制台的上身动作（锁腿高 + 迎宾）
    # ------------------------------------------------------------------
    t0 = step_banner(7, total_steps, "重新开启小盖实时语音控制台上身动作（锁腿部高度）")
    res = _post_json(f"{CONSOLE_URL}/api/motion/start", {}, timeout=8.0)
    if res and res.get("ok"):
        print(f"    已通过本地控制台重新开启上身动作: {res.get('message', '')}", flush=True)
    else:
        print("    本地控制台未响应，直接通过 SSH 拉起板端 start_xiaogai_reception.sh...", flush=True)
        _run_ssh(
            ROBOT_HOST,
            "setsid -f bash /home/galbot/g1_tools/start_xiaogai_reception.sh "
            "</dev/null >/tmp/xiaogai_reception_unified.log 2>&1; echo '[Motion] started'",
            check=True,
        )
    step_done(t0, "重新开启小盖上身动作")
    _sync_showcase({"kind": "stage", "stage": "COMPLETE", "doll": doll_key, "item_index": 1, "completed": 1})

    print("\n" + "=" * 66, flush=True)
    print(f"  [ALL DONE] {doll_zh} 全流程抓取与交付已完成！总耗时 {time.time() - t_all:.1f}s", flush=True)
    print("=" * 66, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Galbot G1 全流程玩偶抓取与交付链路")
    parser.add_argument("--doll", required=True, choices=["cow", "chick", "tiger"], help="目标玩偶: cow / chick / tiger")
    parser.add_argument("--delivery-mode", default="hand", choices=["hand", "basket"], help="交付方式: hand(左臂骨架人手交付) / basket(SAM3自适应放置进篮子)")
    parser.add_argument("--skip-restore", action="store_true", help="跳过第 2 步恢复基准姿态")
    parser.add_argument("--max-retries", type=int, default=3, help="抓取最大重试次数 (默认 3)")
    args = parser.parse_args()
    try:
        run_pipeline(
            args.doll,
            skip_restore=args.skip_restore,
            max_retries=args.max_retries,
            delivery_mode=args.delivery_mode,
        )
        return 0
    except KeyboardInterrupt:
        print("\n[INTERRUPTED] 用户手动中断流程！", flush=True)
        return 130
    except Exception as exc:
        print(f"\n[FAILED] 流程中断: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
