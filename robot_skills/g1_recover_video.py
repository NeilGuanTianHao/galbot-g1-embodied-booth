#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 三路视频通道一键检修与恢复工具
检查并自动修复：
  1. 192.168.31.167 SSH 连通性
  2. 192.168.31.167 端 g1_showcase_video_server.py (:18104) 进程与端口监听（异常自动重启）
  3. 本机 Windows SSH 端口转发隧道 (127.0.0.1:18104 -> 192.168.31.167:18104)
  4. 本机 127.0.0.1:18104 TCP 连通性实测校验
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time

ROBOT_IP = os.getenv("G1_ROBOT_IP", "192.168.31.167").strip()
ROBOT_USER = os.getenv("G1_ROBOT_USER", "galbot").strip()
ROBOT_HOST = f"{ROBOT_USER}@{ROBOT_IP}"
REMOTE_VIDEO_PORT = int(os.getenv("G1_REMOTE_VIDEO_PORT", "18104"))
VIDEO_PORT = int(os.getenv("G1_VIDEO_PORT", "18104"))


def _tcp_open(host: str, port: int, timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _ssh(cmd: str, timeout: float = 10.0) -> tuple[int, str]:
    try:
        p = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", ROBOT_HOST, cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=timeout,
        )
        return p.returncode, p.stdout.strip()
    except Exception as exc:
        return 1, str(exc)


def _kill_local_tunnels() -> None:
    if os.name == "nt":
        ps = (
            f"Get-CimInstance Win32_Process | Where-Object {{ $_.Name -eq 'ssh.exe' -and $_.CommandLine -match ':{VIDEO_PORT}:' }} "
            "| ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)
    else:
        subprocess.run(["pkill", "-f", f"127.0.0.1:{VIDEO_PORT}:127.0.0.1:{REMOTE_VIDEO_PORT}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)


def _start_local_tunnel() -> None:
    cmd = [
        "ssh", "-NT",
        "-o", "BatchMode=yes",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3",
        "-L", f"127.0.0.1:{VIDEO_PORT}:127.0.0.1:{REMOTE_VIDEO_PORT}",
        ROBOT_HOST,
    ]
    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
        subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=creationflags)
    else:
        subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def main() -> int:
    force_restart = "--force-restart" in sys.argv
    print(f"================ G1 三路视频通道一键检修 ({ROBOT_HOST}:{VIDEO_PORT}) ================", flush=True)

    # 1. SSH 连通性
    rc, out = _ssh("echo SSH_OK", timeout=6.0)
    if rc != 0 or "SSH_OK" not in out:
        print(f"[FAIL 1/4] 无法 SSH 连接机器人 {ROBOT_HOST}：{out}", flush=True)
        print("  可能原因：机器人已关机、断网或 Wi-Fi/网线未连通。", flush=True)
        return 1
    print(f"[PASS 1/4] 机器人 {ROBOT_HOST} SSH 连通正常", flush=True)

    # 2. 检查/恢复机器人端 g1_showcase_video_server.py (:18104)
    rc2, out2 = _ssh(f"ss -tln | grep -q ':{REMOTE_VIDEO_PORT} ' && echo REMOTE_UP || echo REMOTE_DOWN")
    if force_restart or "REMOTE_UP" not in out2:
        print(f"[FIX  2/4] 机器人端 :{REMOTE_VIDEO_PORT} 未监听或强制重启 -> 正在重启 g1_showcase_video_server.py ...", flush=True)
        _ssh(
            "pkill -f '[g]1_showcase_video_server.py' 2>/dev/null || true; sleep 0.6; "
            "GALBOT_CONFIG_DIR=/userdata/config/pw1 LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/data/galbot/lib PYTHONPATH=/data/galbot/lib "
            "nohup python3 -u /home/galbot/g1_tools/g1_showcase_video_server.py >/tmp/g1_showcase_video.log 2>&1 </dev/null & "
            "echo LAUNCHED",
            timeout=10.0,
        )
        ok_remote = False
        for _ in range(15):
            time.sleep(0.8)
            _, st = _ssh(f"ss -tln | grep -q ':{REMOTE_VIDEO_PORT} ' && echo REMOTE_UP || echo REMOTE_DOWN")
            if "REMOTE_UP" in st:
                ok_remote = True
                break
        if not ok_remote:
            _, tail = _ssh("tail -n 15 /tmp/g1_showcase_video.log 2>/dev/null")
            print(f"[FAIL 2/4] 机器人端视频服务拉起超时！最近日志：\n{tail}", flush=True)
            return 2
        print(f"[PASS 2/4] 机器人端 g1_showcase_video_server.py (:{REMOTE_VIDEO_PORT}) 已重启并就绪", flush=True)
    else:
        print(f"[PASS 2/4] 机器人端 g1_showcase_video_server.py (:{REMOTE_VIDEO_PORT}) 运行正常", flush=True)

    # 3. 检查/重建本机 SSH 隧道 127.0.0.1:18104
    if force_restart or not _tcp_open("127.0.0.1", VIDEO_PORT, timeout=1.0):
        print(f"[FIX  3/4] 本机 127.0.0.1:{VIDEO_PORT} 隧道离线 -> 正在清理僵尸隧道并重建...", flush=True)
        _kill_local_tunnels()
        time.sleep(0.3)
        _start_local_tunnel()
        ok_local = False
        for _ in range(16):
            time.sleep(0.35)
            if _tcp_open("127.0.0.1", VIDEO_PORT, timeout=0.8):
                ok_local = True
                break
        if not ok_local:
            print(f"[FAIL 3/4] 本机 SSH 隧道 127.0.0.1:{VIDEO_PORT} 建立失败！", flush=True)
            return 3
        print(f"[PASS 3/4] 本机 SSH 隧道 127.0.0.1:{VIDEO_PORT} -> {ROBOT_IP}:{REMOTE_VIDEO_PORT} 已重建", flush=True)
    else:
        print(f"[PASS 3/4] 本机 SSH 隧道 127.0.0.1:{VIDEO_PORT} 监听正常", flush=True)

    # 4. 最终端到端校验
    if _tcp_open("127.0.0.1", VIDEO_PORT, timeout=1.5):
        print(f"[PASS 4/4] 三路视频通道恢复完成！刷新操作台/展示屏即可看到实时画面。", flush=True)
        return 0
    print(f"[FAIL 4/4] 127.0.0.1:{VIDEO_PORT} 最终连接校验失败。", flush=True)
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
