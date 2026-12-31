#!/usr/bin/env python3
"""
Galbot G1 展台系统一键自检并恢复迎宾状态脚本
================================================
目标恢复状态：
  1. 192.168.31.37 : SAM 3 (:8001) + 智元语音网关 (:8013 -> SenseVoice/Paraformer/CosyVoice/llm_proxy) + vLLM Qwen2.5-14B (:8011)
  2. 192.168.31.167: 上身交互迎宾动作 (:8799, 锁腿高 + 头部视觉) + 三路相机推流 (:18104)
  3. 本机 PC       : 相机隧道 (:18104) + 观众展示屏 (:8765) + 小盖实时语音控制台 (:8788, FREE 迎宾模式 + 动作开启)

自检如有任何未达标项，汇总列出未达标项及可能原因（急停、充电中、低电量、控制权占用、GPU 显存不足、网络不通等）。
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

ROBOT_IP = os.getenv("G1_ROBOT_IP", "192.168.31.167")
ROBOT_USER = os.getenv("G1_ROBOT_USER", "galbot")
GPU_IP = os.getenv("G1_GPU_IP", "192.168.31.37")
GPU_USER = os.getenv("G1_GPU_USER", "root")

_SCRIPTS_DIR = Path(__file__).resolve().parent
_BUNDLE_ROOT = Path(os.getenv("G1_BUNDLE_ROOT", str(_SCRIPTS_DIR.parent))).resolve()
VENV_PY = os.getenv("G1_PY") or sys.executable
VOICE_DIR = os.getenv("G1_VOICE_DIR") or str(_BUNDLE_ROOT / "voice")
SHOWCASE_DIR = os.getenv("G1_SHOWCASE_DIR") or str(_BUNDLE_ROOT / "showcase")

_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass
class CheckItem:
    name: str
    status: str  # "PASS" | "WARN" | "FAIL"
    detail: str
    probable_causes: List[str]


def _http_json(url: str, method: str = "GET", payload: Optional[dict] = None, timeout: float = 3.5) -> Tuple[bool, Any]:
    try:
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with _NO_PROXY.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return True, json.loads(raw)
            except Exception:
                return True, raw
    except Exception as exc:
        return False, str(exc)


def _port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False


def _ssh(target: str, cmd: str, timeout: float = 15.0) -> Tuple[int, str, str]:
    try:
        p = subprocess.run(
            [
                "ssh",
                "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=accept-new",
                "-o", "ConnectTimeout=8",
                target,
                cmd,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except subprocess.TimeoutExpired:
        return -1, "", f"SSH timeout ({timeout}s)"
    except Exception as exc:
        return -1, "", str(exc)


def _spawn_detached(cmd: List[str], cwd: str, env_extra: Optional[dict] = None) -> None:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    if env_extra:
        env.update(env_extra)
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
    else:
        subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )


def _print_section(title: str) -> None:
    print(f"\n{'=' * 66}")
    print(f"  {title}")
    print(f"{'=' * 66}", flush=True)


def main() -> int:
    results: List[CheckItem] = []

    print("=" * 66)
    print("  Galbot G1 展台系统一键自检与迎宾状态恢复")
    print(f"  GPU 服务器: {GPU_IP}   机器人本体: {ROBOT_IP}   本机: 127.0.0.1")
    print("=" * 66, flush=True)

    # =========================================================================
    # 1. GPU 服务器 192.168.31.37 自检与恢复
    # =========================================================================
    _print_section(f"[1/3] 检查并恢复 GPU 服务器 ({GPU_IP})")
    gpu_target = f"{GPU_USER}@{GPU_IP}"
    rc_gpu, out_gpu, err_gpu = _ssh(gpu_target, "echo OK", timeout=8)
    if rc_gpu != 0:
        results.append(CheckItem(
            name=f"GPU 服务器 SSH ({GPU_IP})",
            status="FAIL",
            detail=f"SSH 连接失败: {err_gpu or out_gpu}",
            probable_causes=[
                f"GPU 服务器 {GPU_IP} 未开机或未接入同一局域网",
                "本机代理/VPN 劫持了 192.168.31.x 路由",
                "SSH 免密登录配置失效",
            ],
        ))
    else:
        print(f"  [OK] SSH 连通 {GPU_IP}", flush=True)
        # 1a. SAM 3 (:8001)
        ok_sam, sam_data = _http_json(f"http://{GPU_IP}:8001/health", timeout=3.0)
        if not (ok_sam and isinstance(sam_data, dict) and sam_data.get("ok")):
            print("  [RECOVER] SAM 3 (:8001) 未就绪，正在尝试拉起...", flush=True)
            _ssh(gpu_target, "/home/user/sam3-deploy/ensure_sam3_server.sh", timeout=30)
            time.sleep(3)
            ok_sam, sam_data = _http_json(f"http://{GPU_IP}:8001/health", timeout=4.0)
        if ok_sam and isinstance(sam_data, dict) and sam_data.get("ok"):
            results.append(CheckItem("SAM 3 视觉分割 (:8001)", "PASS", f"就绪 ({sam_data.get('device', 'GPU')})", []))
            print("  [PASS] SAM 3 (:8001) 就绪", flush=True)
        else:
            _, gpu_mem, _ = _ssh(gpu_target, "nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader", timeout=6)
            results.append(CheckItem(
                name="SAM 3 视觉分割 (:8001)",
                status="FAIL",
                detail=f"未就绪 ({sam_data}) | 显存: {gpu_mem}",
                probable_causes=[
                    "GPU 0 显存被其他大型推理/训练任务占满，导致 SAM 3 OOM 无法启动",
                    "请检查 37 服务器 /home/user/sam3-deploy/sam3_service.log",
                ],
            ))
            print("  [FAIL] SAM 3 (:8001) 仍未就绪", flush=True)

        # 1b. 智元语音网关 (:8013 -> SenseVoiceSmall + Paraformer + CosyVoice + llm_proxy) & vLLM (:8011)
        ok_br, br_data = _http_json(f"http://{GPU_IP}:8013/health", timeout=3.5)
        ok_vllm, vllm_data = _http_json(f"http://{GPU_IP}:8011/v1/models", timeout=3.5)
        need_voice_recover = (
            not (ok_br and isinstance(br_data, dict) and br_data.get("ok"))
            or not (ok_vllm and isinstance(vllm_data, dict) and vllm_data.get("data"))
        )
        if need_voice_recover:
            print("  [RECOVER] 智元语音网关 (:8013) 或 vLLM (:8011) 未就绪，正在执行 ensure_voice_37.sh...", flush=True)
            _ssh(gpu_target, "/data2/g1-voice-37/ensure_voice_37.sh", timeout=30)
            for _ in range(15):
                time.sleep(3)
                ok_br, br_data = _http_json(f"http://{GPU_IP}:8013/health", timeout=3.0)
                ok_vllm, vllm_data = _http_json(f"http://{GPU_IP}:8011/v1/models", timeout=3.0)
                if (ok_br and isinstance(br_data, dict) and br_data.get("ok")) and (ok_vllm and isinstance(vllm_data, dict) and vllm_data.get("data")):
                    break

        if ok_br and isinstance(br_data, dict) and br_data.get("asr") and br_data.get("tts") and br_data.get("llm_proxy"):
            results.append(CheckItem(
                "智元语音服务 (ASR + CosyVoice + LLM代理)",
                "PASS",
                "SenseVoiceSmall / 流式 Paraformer / CosyVoice-300M-SFT / llm_proxy 全部在线",
                [],
            ))
            print("  [PASS] 智元 ASR + CosyVoice TTS + LLM 代理全部在线", flush=True)
        else:
            missing = []
            if isinstance(br_data, dict):
                if not br_data.get("asr"):
                    missing.append("ASR(18765)")
                if not br_data.get("tts"):
                    missing.append("CosyVoice(18093)")
                if not br_data.get("llm_proxy"):
                    missing.append("llm_proxy(18092)")
            results.append(CheckItem(
                name="智元语音服务 (ASR + CosyVoice + LLM代理)",
                status="FAIL",
                detail=f"部分或全部未就绪: {', '.join(missing) or br_data}",
                probable_causes=[
                    "37 服务器 /data2/g1-x2-lab 的 systemd 服务（g1x2-asr / g1x2-tts / g1x2-llm）未启动或 GPU 0 显存不足",
                    "网关 agibot_voice_bridge_37.py (:8013) 异常退出，可查看 /data2/g1-voice-37/logs/agibot_bridge_8013.log",
                ],
            ))
            print(f"  [FAIL] 智元语音服务异常: {missing or br_data}", flush=True)

        if ok_vllm and isinstance(vllm_data, dict) and vllm_data.get("data"):
            results.append(CheckItem("本地 vLLM 推理引擎 (:8011)", "PASS", "Qwen2.5-14B-Instruct (Prefix Caching) 就绪", []))
            print("  [PASS] vLLM Qwen2.5-14B (:8011) 就绪", flush=True)
        else:
            results.append(CheckItem(
                name="本地 vLLM 推理引擎 (:8011)",
                status="FAIL",
                detail=f"未就绪 ({vllm_data})",
                probable_causes=[
                    "vLLM 正在冷加载 14B 权重（完整冷启动需约 60 秒，可稍等半分钟后再复检）",
                    "GPU 1 显存被其他任务占用导致加载失败，请查 /data2/g1-voice-37/logs/vllm_8011.log",
                ],
            ))
            print("  [FAIL] vLLM (:8011) 未就绪", flush=True)

    # =========================================================================
    # 2. 机器人本体 192.168.31.167 体检与恢复迎宾动作
    # =========================================================================
    _print_section(f"[2/3] 检查并恢复机器人本体 ({ROBOT_IP})")
    robot_target = f"{ROBOT_USER}@{ROBOT_IP}"
    rc_rb, out_rb, err_rb = _ssh(robot_target, "echo OK", timeout=8)
    robot_charging: Optional[bool] = None
    robot_battery: Optional[float] = None
    robot_fault_detected = False

    if rc_rb != 0:
        results.append(CheckItem(
            name=f"机器人本体连接 ({ROBOT_IP})",
            status="FAIL",
            detail=f"SSH 连接失败: {err_rb or out_rb}",
            probable_causes=[
                "机器人未开机、刚重启尚未完成引导，或电池彻底耗尽自动关机",
                "机器人 Wi-Fi/网线未接入 192.168.31.x 局域网，或 IP 已变动",
                "电脑端 Clash/VPN TUN 虚拟网卡可能造成 ping 假通，请以 SSH 连通性为准",
            ],
        ))
        print(f"  [FAIL] 无法连接机器人 {ROBOT_IP}: {err_rb}", flush=True)
    else:
        print(f"  [OK] SSH 连通机器人 {ROBOT_IP}", flush=True)

        # 2a. 检查 SingoriX 控制权占用
        _, auth_out, _ = _ssh(
            robot_target,
            "grep -q 'phase=granted' /userdata/log/Authority_arbitrator/gate_last_holder.toml 2>/dev/null && echo GRANTED || echo FREE",
            timeout=6,
        )
        if "GRANTED" in auth_out:
            print("  [RECOVER] 检测到 SingoriX 控制权被占用，正在自动释放...", flush=True)
            _ssh(
                robot_target,
                "pkill -f '[g]albot_reception' 2>/dev/null || true; sleep 0.5; "
                "LD_LIBRARY_PATH=/data/galbot/lib/reception/python3/lib:/data/galbot/lib:/usr/lib/aarch64-linux-gnu "
                "python3 /home/galbot/g1_tools/release_singorix_authority.py >/dev/null 2>&1 || true",
                timeout=15,
            )

        # 2b. 检查三路相机推流 (:18104)
        _, cam_out, _ = _ssh(robot_target, "ss -tln | grep -q ':18104 ' && echo UP || echo DOWN", timeout=6)
        if "UP" not in cam_out:
            print("  [RECOVER] 板端三路相机服务 (:18104) 未运行，正在拉起（等待 SDK 初始化）...", flush=True)
            _ssh(
                robot_target,
                "bash -lc 'GALBOT_CONFIG_DIR=/userdata/config/pw1 LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/data/galbot/lib PYTHONPATH=/data/galbot/lib nohup python3 -u /home/galbot/g1_tools/g1_showcase_video_server.py >/tmp/g1_showcase_video.log 2>&1 </dev/null &'",
                timeout=10,
            )
            for _ in range(6):
                time.sleep(2)
                _, cam_out, _ = _ssh(robot_target, "ss -tln | grep -q ':18104 ' && echo UP || echo DOWN", timeout=6)
                if "UP" in cam_out:
                    break
        if "UP" in cam_out:
            results.append(CheckItem("板端三路相机推流 (:18104)", "PASS", "运行中", []))
            print("  [PASS] 板端三路相机推流 (:18104) 运行中", flush=True)
        else:
            results.append(CheckItem(
                name="板端三路相机推流 (:18104)",
                status="FAIL",
                detail="端口 18104 未监听",
                probable_causes=[
                    "板端 gmsl_service_daemon 相机驱动未就绪（刚重启需等待 15-30s）",
                    "请查看板端 /tmp/g1_showcase_video.log",
                ],
            ))
            print("  [FAIL] 板端三路相机推流未启动", flush=True)

        # 2c. 检查上身迎宾服务 (:8799) + 电量/充电 + 控制器 FAULT
        ok_rec, rec_data = _http_json(f"http://{ROBOT_IP}:8799/status", timeout=3.5)
        need_rec_restart = not (ok_rec and isinstance(rec_data, dict) and rec_data.get("ok"))
        if ok_rec and isinstance(rec_data, dict):
            robot_charging = rec_data.get("charging_status")
            robot_battery = rec_data.get("battery_level")
            # 未充电但 vision_ready=False 且 battery_level=None -> 僵尸空壳，需要重启
            if robot_charging is False and not rec_data.get("vision_ready"):
                need_rec_restart = True
            if robot_charging is None and robot_battery is None:
                need_rec_restart = True

        if need_rec_restart:
            print("  [RECOVER] 正在重启板端上身迎宾动作服务 (start_xiaogai_reception.sh)...", flush=True)
            _ssh(
                robot_target,
                "setsid -f bash /home/galbot/g1_tools/start_xiaogai_reception.sh </dev/null >/tmp/xiaogai_reception_unified.log 2>&1",
                timeout=10,
            )
            for _ in range(12):
                time.sleep(2)
                ok_rec, rec_data = _http_json(f"http://{ROBOT_IP}:8799/status", timeout=3.0)
                if ok_rec and isinstance(rec_data, dict):
                    if rec_data.get("charging_status") is True:
                        break
                    if rec_data.get("battery_level") is not None and rec_data.get("vision_ready"):
                        break

        if ok_rec and isinstance(rec_data, dict):
            robot_charging = rec_data.get("charging_status")
            robot_battery = rec_data.get("battery_level")

        # 检查最近日志中是否存在 ControlStatus.FAULT
        _, log_tail, _ = _ssh(
            robot_target,
            "grep -v NvMMLiteBlockCreate /tmp/xiaogai_reception_unified.log 2>/dev/null | tail -n 25",
            timeout=6,
        )
        if "ControlStatus.FAULT" in log_tail:
            robot_fault_detected = True

        # 电量与充电诊断
        if robot_battery is None:
            results.append(CheckItem(
                name="机器人电池与充电状态 (BMS)",
                status="FAIL",
                detail="未能读取到电量数据",
                probable_causes=[
                    "板端迎宾服务尚未完成 SDK 初始化，或机器人刚开机 BMS 节点未就绪",
                ],
            ))
        elif robot_charging is True:
            results.append(CheckItem(
                name="机器人电池与充电状态 (BMS)",
                status="FAIL",
                detail=f"当前电量 {robot_battery}%，状态：【正在充电中】",
                probable_causes=[
                    "机器人正插着充电线！充电期间系统处于安全保护/只读待机，手臂与底盘不会执行动作",
                    "请拔掉充电线后，机器人会自动激活迎宾动作（或再次运行本脚本复检）",
                ],
            ))
            print(f"  [FAIL] 机器人正在充电中 ({robot_battery}%)，无法进入运动迎宾状态！", flush=True)
        elif robot_battery < 15.0:
            results.append(CheckItem(
                name="机器人电池与充电状态 (BMS)",
                status="WARN",
                detail=f"当前电量 {robot_battery}%（未充电，电量偏低）",
                probable_causes=[
                    "电量低于 15%，随时可能触发低电保护或导致底盘/伺服 FAULT，建议尽快充电",
                ],
            ))
            print(f"  [WARN] 机器人电量偏低: {robot_battery}%", flush=True)
        else:
            results.append(CheckItem(
                "机器人电池与充电状态 (BMS)",
                "PASS",
                f"电量 {robot_battery}%，未充电",
                [],
            ))
            print(f"  [PASS] 机器人电量 {robot_battery}%（未充电）", flush=True)

        # 上身迎宾动作与头部视觉诊断
        if robot_charging is True:
            results.append(CheckItem(
                name="上身交互迎宾动作与视觉 (:8799)",
                status="FAIL",
                detail="因机器人正在充电，迎宾动作处于只读待机暂停状态",
                probable_causes=[
                    "正在充电中，拔掉充电线后自动恢复",
                ],
            ))
        elif robot_fault_detected:
            results.append(CheckItem(
                name="上身交互迎宾动作与视觉 (:8799)",
                status="FAIL",
                detail="板端控制器返回 ControlStatus.FAULT（手臂与头部无法驱动）",
                probable_causes=[
                    "急停开关（红色急停按钮）可能被按下未旋出，请顺时针旋出急停按钮",
                    "机器人刚结束充电/低电保护或碰撞保护，关节伺服处于锁死 FAULT 状态（需解除急停或重启机器人本体）",
                    "机器人正在充电中",
                ],
            ))
            print("  [FAIL] 控制器返回 ControlStatus.FAULT（疑似急停/伺服保护）！", flush=True)
        elif ok_rec and isinstance(rec_data, dict) and rec_data.get("active") and rec_data.get("vision_ready"):
            results.append(CheckItem(
                "上身交互迎宾动作与视觉 (:8799)",
                "PASS",
                f"迎宾动作已激活，头部视觉就绪 ({rec_data.get('img_size')})",
                [],
            ))
            print("  [PASS] 上身迎宾动作与头部视觉全部就绪", flush=True)
        else:
            results.append(CheckItem(
                name="上身交互迎宾动作与视觉 (:8799)",
                status="FAIL",
                detail=f"状态异常: {rec_data}",
                probable_causes=[
                    "板端头部相机未就绪或 g1_upper_body_reception.py 初始化失败",
                    "急停开关可能被按下，或 SingoriX 控制权未完全释放",
                    "请检查板端 /tmp/xiaogai_reception_unified.log",
                ],
            ))
            print(f"  [FAIL] 上身迎宾服务异常: {rec_data}", flush=True)

    # =========================================================================
    # 3. 本机 PC 隧道、展示屏与语音控制台自检与恢复
    # =========================================================================
    _print_section("[3/3] 检查并恢复本机 PC 展台与语音控制台")

    # 3a. 相机隧道 127.0.0.1:<LOCAL_VIDEO_PORT> -> 167:18104
    local_vid_port = int(os.getenv("G1_VIDEO_PORT", "18104"))
    if not _port_open("127.0.0.1", local_vid_port, timeout=1.0) and rc_rb == 0:
        print(f"  [RECOVER] 三路相机 SSH 隧道 (:{local_vid_port}) 未开启，正在后台拉起...", flush=True)
        _spawn_detached(
            ["ssh", "-NT", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", "ExitOnForwardFailure=yes",
             "-o", "ServerAliveInterval=30", "-L", f"127.0.0.1:{local_vid_port}:127.0.0.1:18104", robot_target],
            cwd=VOICE_DIR,
        )
        time.sleep(2.0)
    if _port_open("127.0.0.1", local_vid_port, timeout=1.0):
        results.append(CheckItem(f"本机相机视频隧道 (127.0.0.1:{local_vid_port})", "PASS", "已连通", []))
        print(f"  [PASS] 相机视频隧道 (:{local_vid_port}) 已连通", flush=True)
    else:
        results.append(CheckItem(
            name=f"本机相机视频隧道 (127.0.0.1:{local_vid_port})",
            status="FAIL",
            detail=f"本地端口 {local_vid_port} 未监听",
            probable_causes=[
                f"机器人 {ROBOT_IP} 未连通或板端 :18104 未启动",
                "SSH 隧道建立失败",
            ],
        ))
        print(f"  [FAIL] 相机视频隧道 (:{local_vid_port}) 未连通", flush=True)

    # 3b. 观众展示屏 127.0.0.1:8765
    ok_sc, sc_bms = _http_json("http://127.0.0.1:8765/api/v1/robot/bms", timeout=2.5)
    if not ok_sc:
        print("  [RECOVER] 观众展示屏 (:8765) 未运行，正在后台启动...", flush=True)
        _spawn_detached(
            [VENV_PY, "-m", "uvicorn", "app.main:create_app", "--factory",
             "--host", "0.0.0.0", "--port", "8765", "--no-access-log"],
            cwd=SHOWCASE_DIR,
            env_extra={"ROBOT_MODE": "mock"},
        )
        for _ in range(8):
            time.sleep(1.0)
            ok_sc, sc_bms = _http_json("http://127.0.0.1:8765/api/v1/robot/bms", timeout=2.0)
            if ok_sc:
                break
    if ok_sc:
        bms_online = isinstance(sc_bms, dict) and sc_bms.get("online")
        results.append(CheckItem(
            "观众展示屏 (http://127.0.0.1:8765/display)",
            "PASS" if bms_online else "WARN",
            f"运行中 | 电量上报={'在线' if bms_online else '离线'}",
            [] if bms_online else ["展示屏已启动，但板端 :8799 未返回电量（请看上方机器人本体诊断项）"],
        ))
        print(f"  [{'PASS' if bms_online else 'WARN'}] 观众展示屏 (:8765) 运行中 (电量上报={'在线' if bms_online else '离线'})", flush=True)
    else:
        results.append(CheckItem(
            name="观众展示屏 (http://127.0.0.1:8765/display)",
            status="FAIL",
            detail=f"启动失败或端口无响应 ({sc_bms})",
            probable_causes=[
                "端口 8765 被僵尸进程占用，或 Python 虚拟环境路径异常",
            ],
        ))
        print("  [FAIL] 观众展示屏 (:8765) 无响应", flush=True)

    # 3c. 小盖实时语音控制台 127.0.0.1:8788 -> 恢复为迎宾模式（FREE + 上身动作开）
    ok_vc, vc_health = _http_json("http://127.0.0.1:8788/api/health", timeout=3.0)
    if not ok_vc:
        print("  [RECOVER] 小盖语音控制台 (:8788) 未运行，正在后台启动（智元语音后端）...", flush=True)
        _spawn_detached(
            [VENV_PY, os.path.join(VOICE_DIR, "pc_mic_robot_speaker.py")],
            cwd=VOICE_DIR,
            env_extra={
                "XIAOGAI_VOICE_BACKEND": "agibot",
                "AGIBOT_VOICE_BRIDGE_URL": f"http://{GPU_IP}:8013",
                "XIAOGAI_ROBOT_HOST": robot_target,
                "XIAOGAI_ROBOT_IP": ROBOT_IP,
            },
        )
        for _ in range(10):
            time.sleep(1.0)
            ok_vc, vc_health = _http_json("http://127.0.0.1:8788/api/health", timeout=2.5)
            if ok_vc:
                break

    if ok_vc and isinstance(vc_health, dict):
        # 检查会话模式：若卡在单向播报期或未复位，重置到 FREE 自由迎宾模式
        ok_st, vc_state = _http_json("http://127.0.0.1:8788/api/state", timeout=2.5)
        if ok_st and isinstance(vc_state, dict) and vc_state.get("mode") != "FREE":
            print(f"  [RECOVER] 语音状态机当前为 {vc_state.get('mode')}，正在复位为 FREE 迎宾模式...", flush=True)
            _http_json("http://127.0.0.1:8788/api/reset", method="POST", payload={}, timeout=3.0)

        # 若未在充电且控制台检测上身动作未激活，调用 /api/motion/start
        mstat = vc_health.get("motion") or {}
        if robot_charging is not True and not mstat.get("active"):
            print("  [RECOVER] 通知控制台激活上身迎宾动作 (/api/motion/start)...", flush=True)
            _http_json("http://127.0.0.1:8788/api/motion/start", method="POST", payload={}, timeout=4.0)
            time.sleep(2.5)
            ok_vc, vc_health = _http_json("http://127.0.0.1:8788/api/health", timeout=3.0)

        svcs = (vc_health or {}).get("services") or {}
        all_voice_ok = bool(svcs.get("asr") and svcs.get("tts") and svcs.get("qwen4"))
        if all_voice_ok:
            results.append(CheckItem(
                "小盖实时语音控制台 (http://127.0.0.1:8788/)",
                "PASS",
                f"在线 | backend={vc_health.get('voice_backend')} | 模式=FREE 迎宾 | ASR/TTS/LLM 全绿",
                [],
            ))
            print("  [PASS] 小盖语音控制台 (:8788) 已就绪（迎宾模式）", flush=True)
        else:
            bad = [k for k in ("asr", "tts", "qwen4") if not svcs.get(k)]
            results.append(CheckItem(
                name="小盖实时语音控制台 (http://127.0.0.1:8788/)",
                status="FAIL",
                detail=f"控制台已启动，但后端服务离线: {', '.join(bad)}",
                probable_causes=[
                    f"GPU 服务器 {GPU_IP} 上对应的 {', '.join(bad)} 服务未就绪（见第 1 节诊断）",
                ],
            ))
            print(f"  [FAIL] 语音控制台后端部分离线: {bad}", flush=True)
    else:
        results.append(CheckItem(
            name="小盖实时语音控制台 (http://127.0.0.1:8788/)",
            status="FAIL",
            detail=f"启动失败或无响应 ({vc_health})",
            probable_causes=[
                "端口 8788 被残留进程占用，或 Python 依赖异常",
            ],
        ))
        print("  [FAIL] 小盖语音控制台 (:8788) 无响应", flush=True)

    # =========================================================================
    # 4. 最终自检报告汇总
    # =========================================================================
    _print_section("自检汇总报告")
    failed = [r for r in results if r.status == "FAIL"]
    warned = [r for r in results if r.status == "WARN"]

    for r in results:
        tag = {"PASS": "[PASS]", "WARN": "[WARN]", "FAIL": "[FAIL]"}[r.status]
        print(f"  {tag} {r.name:<40} | {r.detail}")

    print("-" * 66)
    if not failed and not warned:
        print("  ✅ 全部达标！系统已恢复至【语音模型 + 上身交互动作】双开迎宾模式！")
        print("  - 语音控制台 : http://127.0.0.1:8788/")
        print("  - 观众展示屏 : http://127.0.0.1:8765/display")
        print(f"  - 机器人视觉 : http://{ROBOT_IP}:8799/")
        return 0

    if failed:
        print(f"\n  ❌ 发现 {len(failed)} 项未达标（请重点排查以下可能原因）：")
        for idx, r in enumerate(failed, 1):
            print(f"\n  {idx}. 【未达标】{r.name}")
            print(f"     现象：{r.detail}")
            for c in r.probable_causes:
                print(f"     可能原因：{c}")

    if warned:
        print(f"\n  ⚠️ 发现 {len(warned)} 项警告：")
        for idx, r in enumerate(warned, 1):
            print(f"  {idx}. {r.name} — {r.detail}")
            for c in r.probable_causes:
                print(f"     提示：{c}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
