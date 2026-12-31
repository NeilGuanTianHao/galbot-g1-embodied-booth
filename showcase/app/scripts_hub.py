"""Unified G1 Script Hub API & HTML Dashboard for :8765/scripts.

Provides catalog listing, live script health audit (py_compile + file existence),
one-click execution with live log polling, and job termination.
"""
from __future__ import annotations

import asyncio
import os
import py_compile
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

_SHOWCASE_DIR = Path(__file__).resolve().parent.parent
_BUNDLE_ROOT = Path(os.getenv("G1_BUNDLE_ROOT", str(_SHOWCASE_DIR.parent))).resolve()
SCRIPTS_DIR = Path(os.getenv("G1_SCRIPTS_DIR", "") or str(_BUNDLE_ROOT / "scripts"))
VOICE_DIR = Path(os.getenv("G1_VOICE_DIR", "") or str(_BUNDLE_ROOT / "voice"))
DM05_DIR = Path(os.getenv("G1_DM05_DIR", "") or str(_BUNDLE_ROOT / "dm05_lab"))
HTML_FILE = SCRIPTS_DIR / "G1_脚本总控台.html"

CATALOG: list[dict[str, Any]] = [
    # 1. 迎宾与全系统启动
    {"id": "recover_video", "cat": "迎宾与自检", "name": "一键检修恢复视频通道", "file": "一键检修恢复视频通道.cmd", "dir": "scripts", "desc": "自动排查并修复 167 三路视频服务(:18104) 与本机 SSH 视频转发隧道", "terminal": False},
    {"id": "selfcheck", "cat": "迎宾与自检", "name": "一键自检并恢复迎宾状态", "file": "一键自检并恢复迎宾状态.cmd", "dir": "scripts", "desc": "9项全链路自检（电量/充电/相机/37服务/8799）并自动恢复迎宾模式", "terminal": False},
    {"id": "integrated_reception", "cat": "迎宾与自检", "name": "一键启动迎宾（操作台集成版）", "file": "一键启动迎宾_操作台集成版.cmd", "dir": "scripts", "desc": "静默拉起语音后端并打开操作台，右上角直接切麦启动迎宾", "terminal": True},
    {"id": "master_launch", "cat": "迎宾与自检", "name": "一键启动全套展台系统", "file": "一键启动_全套展台系统.cmd", "dir": "scripts", "desc": "拉起 GPU 37（SAM3/ASR/TTS/vLLM）+ 167 迎宾/三路视频 + 展示屏 + 操作台", "terminal": True},
    {"id": "showcase_only", "cat": "迎宾与自检", "name": "一键启动 Showcase 展示界面", "file": "一键启动_Showcase展示界面.cmd", "dir": "scripts", "desc": "启动本机 :8765 观众展示屏（/display）与操作台（/operator）", "terminal": True},
    {"id": "sam3_gpu", "cat": "迎宾与自检", "name": "检测/启动 SAM 3 视觉服务", "file": "启动SAM3视觉服务_GPU0.cmd", "dir": "scripts", "desc": "检测并确保 192.168.31.37:8001 SAM 3 分割服务在线（GPU 1 隔离）", "terminal": False},

    # 2. 一键全流程抓取与交付
    {"id": "full_cow_hand", "cat": "全流程抓取与交付", "name": "全流程：抓蓝色小牛并手递", "file": "一键全流程_抓蓝色小牛并交付.cmd", "dir": "scripts", "desc": "恢复姿态 → B→A → 左臂抓蓝色小牛 → A→B → 骨架追踪手递", "terminal": False},
    {"id": "full_tiger_hand", "cat": "全流程抓取与交付", "name": "全流程：抓红色小老虎并手递", "file": "一键全流程_抓红色小老虎并交付.cmd", "dir": "scripts", "desc": "恢复姿态 → B→A → 左臂抓红色小虎 → A→B → 骨架追踪手递", "terminal": False},
    {"id": "full_chick_hand", "cat": "全流程抓取与交付", "name": "全流程：抓黄色小鸡并手递", "file": "一键全流程_抓黄色小鸡并交付.cmd", "dir": "scripts", "desc": "恢复姿态 → B→A → 右臂抓黄色小鸡 → A→B → 骨架追踪手递", "terminal": False},
    {"id": "full_cow_basket", "cat": "全流程抓取与交付", "name": "全流程：抓蓝色小牛进篮子", "file": "一键全流程_抓蓝色小牛并放进篮子.cmd", "dir": "scripts", "desc": "恢复姿态 → B→A → 左臂抓蓝色小牛 → A→B → SAM 3 自适应入篮", "terminal": False},
    {"id": "full_tiger_basket", "cat": "全流程抓取与交付", "name": "全流程：抓红色小老虎进篮子", "file": "一键全流程_抓红色小老虎并放进篮子.cmd", "dir": "scripts", "desc": "恢复姿态 → B→A → 左臂抓红色小虎 → A→B → SAM 3 自适应入篮", "terminal": False},
    {"id": "full_chick_basket", "cat": "全流程抓取与交付", "name": "全流程：抓黄色小鸡进篮子", "file": "一键全流程_抓黄色小鸡并放进篮子.cmd", "dir": "scripts", "desc": "恢复姿态 → B→A → 右臂抓黄色小鸡 → A→B → 右臂平滑贝塞尔入篮", "terminal": False},

    # 3. 姿态、底盘移动与夹爪控制
    {"id": "restore_pose", "cat": "姿态移动与夹爪", "name": "一键恢复基准初始姿态", "file": "一键恢复姿态_192.168.31.190.cmd", "dir": "scripts", "desc": "停止上身迎宾并恢复双臂/头部/腿部初始姿态（保持静立不切回迎宾）", "terminal": False},
    {"id": "move_b2a", "cat": "姿态移动与夹爪", "name": "底盘横移：B点 → A点", "file": "一键执行_B到A.cmd", "dir": "scripts", "desc": "从展示台（ArUco 45）视觉闭环横移至新 A 点玩偶柜前（ArUco 34）", "terminal": False},
    {"id": "move_a2b", "cat": "姿态移动与夹爪", "name": "底盘横移：A点 → B点", "file": "一键执行_A到B.cmd", "dir": "scripts", "desc": "从玩偶柜前（ArUco 34）视觉闭环横移回展示台（ArUco 45）", "terminal": False},
    {"id": "grip_open", "cat": "姿态移动与夹爪", "name": "打开左臂夹爪 (100mm)", "file": "一键打开左臂夹爪.cmd", "dir": "scripts", "desc": "将左臂夹爪张开至最大开口 100mm", "terminal": False},
    {"id": "grip_close", "cat": "姿态移动与夹爪", "name": "关闭左臂夹爪", "file": "一键关闭左臂夹爪.cmd", "dir": "scripts", "desc": "闭合左臂夹爪", "terminal": False},
    {"id": "torque_release", "cat": "姿态移动与夹爪", "name": "左臂力矩感应松爪测试", "file": "一键力矩感应松爪_左臂.cmd", "dir": "scripts", "desc": "启动左臂六维力矩/夹爪感应自动松爪测试", "terminal": False},

    # 4. 单步视觉抓取与交付调试
    {"id": "grasp_cow", "cat": "视觉抓取与交付调试", "name": "单步视觉标定抓蓝色小牛", "file": "一键视觉标定抓取_蓝色小牛.cmd", "dir": "scripts", "desc": "左臂抓蓝色小牛（交互菜单：dry-run / 实机抓 / 抓+入篮）", "terminal": True},
    {"id": "grasp_tiger", "cat": "视觉抓取与交付调试", "name": "单步视觉标定抓红色小虎", "file": "一键视觉标定抓取_红色小虎.cmd", "dir": "scripts", "desc": "左臂抓红色小虎（交互菜单：dry-run / 实机抓 / 抓+入篮）", "terminal": True},
    {"id": "grasp_chick", "cat": "视觉抓取与交付调试", "name": "单步视觉标定抓黄色小鸡", "file": "一键视觉标定抓取_黄色小鸡.cmd", "dir": "scripts", "desc": "右臂抓黄色小鸡（交互菜单：dry-run / 实机抓 / 抓+入篮）", "terminal": True},
    {"id": "grasp_3in1", "cat": "视觉抓取与交付调试", "name": "三合一视觉标定抓取菜单", "file": "一键视觉标定抓取_三合一.cmd", "dir": "scripts", "desc": "交互式选择牛/虎/鸡及实机/dry-run 模式（独立终端窗口）", "terminal": True},
    {"id": "basket_place", "cat": "视觉抓取与交付调试", "name": "单步 SAM 3 自适应入篮", "file": "一键视觉放置进篮子.cmd", "dir": "scripts", "desc": "头部 SAM 3 识别篮子中心并执行防碰桌平滑贝塞尔入篮（交互菜单）", "terminal": True},
    {"id": "pose_left", "cat": "视觉抓取与交付调试", "name": "左臂骨架追踪交付与松爪", "file": "一键骨架交付与松爪_左臂.cmd", "dir": "scripts", "desc": "左臂 TensorRT 骨架追踪顾客手部并自适应力控松爪", "terminal": False},
    {"id": "pose_right", "cat": "视觉抓取与交付调试", "name": "右臂骨架追踪交付与松爪", "file": "一键骨架交付与松爪_右臂.cmd", "dir": "scripts", "desc": "右臂 TensorRT 骨架追踪顾客手部并自适应力控松爪", "terminal": False},
    {"id": "sam3_viewer", "cat": "视觉抓取与交付调试", "name": "打开 SAM 3 实时查看与标注", "file": "打开SAM3视觉实时查看与标注.cmd", "dir": "scripts", "desc": "启动本地 SAM 3 实时摄像头分割画面查看器", "terminal": True},
    {"id": "pose_readonly", "cat": "视觉抓取与交付调试", "name": "骨架追踪只读测试（零运动）", "file": "骨架追踪只读测试.cmd", "dir": "scripts", "desc": "仅测试骨架识别与坐标输出，不下发任何机械臂运动", "terminal": False},

    # 5. 语音与迎宾独立控制（备用）
    {"id": "voice_console", "cat": "语音与迎宾（备用）", "name": "独立启动小盖语音控制台 (:8788)", "file": "启动电脑麦_机器人播报控制台.cmd", "dir": "voice", "desc": "独立启动 :8788 网页语音控制台（日常推荐直接用操作台右上角）", "terminal": True},
    {"id": "reception_start", "cat": "语音与迎宾（备用）", "name": "单独启动 167 上身迎宾动作", "file": "启动小盖语音迎宾_192.168.31.167.cmd", "dir": "voice", "desc": "在 192.168.31.167 上单独拉起 g1_upper_body_reception 守护进程", "terminal": False},
    {"id": "reception_stop", "cat": "语音与迎宾（备用）", "name": "单独停止 167 上身迎宾动作", "file": "停止小盖语音迎宾_192.168.31.167.cmd", "dir": "voice", "desc": "停止 192.168.31.167 上的上身迎宾动作并释放机械臂控制权", "terminal": False},
]


def _resolve_path(item: dict[str, Any]) -> Path:
    base = VOICE_DIR if item["dir"] == "voice" else SCRIPTS_DIR
    return base / item["file"]


class _Job:
    def __init__(self, job_id: str, script_id: str, name: str, proc: subprocess.Popen | None):
        self.job_id = job_id
        self.script_id = script_id
        self.name = name
        self.proc = proc
        self.lines: deque[str] = deque(maxlen=600)
        self.started_at = time.time()
        self.finished_at: float | None = None
        self.returncode: int | None = None
        self.done = False


_JOBS: dict[str, _Job] = {}
_JOBS_LOCK = threading.Lock()


class RunReq(BaseModel):
    script_id: str


def _run_audit_sync() -> dict[str, Any]:
    py_dirs = [SCRIPTS_DIR, VOICE_DIR]
    py_total = 0
    py_errors: list[dict[str, str]] = []
    for d in py_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.py")):
            py_total += 1
            try:
                py_compile.compile(str(p), doraise=True)
            except Exception as exc:
                py_errors.append({"file": str(p), "error": str(exc)})

    items_out = []
    missing = 0
    for item in CATALOG:
        fp = _resolve_path(item)
        exists = fp.is_file()
        if not exists:
            missing += 1
        mtime = time.strftime("%Y-%m-%d %H:%M", time.localtime(fp.stat().st_mtime)) if exists else "-"
        items_out.append({
            **item,
            "path": str(fp),
            "exists": exists,
            "mtime": mtime,
            "size": fp.stat().st_size if exists else 0,
        })

    return {
        "ok": True,
        "py_total": py_total,
        "py_errors": py_errors,
        "cmd_total": len(CATALOG),
        "cmd_missing": missing,
        "items": items_out,
    }


def _linux_command_for(item: dict[str, Any]) -> str:
    """Build native Linux command when Script Hub runs on Ubuntu/37 server."""
    sid = item["id"]
    py = shlex.quote(sys.executable)
    robot = shlex.quote(os.getenv("G1_ROBOT_HOST", f"{os.getenv('G1_ROBOT_USER', 'galbot')}@{os.getenv('G1_ROBOT_IP', '192.168.31.167')}"))
    ssh_r = f"ssh -o BatchMode=yes -o ConnectTimeout=8 {robot}"
    sdk_env = "GALBOT_CONFIG_DIR=/userdata/config/pw1 LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/data/galbot/lib PYTHONPATH=/data/galbot/lib"
    scr = shlex.quote(str(SCRIPTS_DIR))
    bundle = shlex.quote(str(_BUNDLE_ROOT))

    mapping = {
        "recover_video": f"{py} -u {scr}/g1_recover_video.py",
        "selfcheck": f"{py} -u {scr}/g1_selfcheck_and_recover.py",
        "integrated_reception": f"bash {bundle}/linux/start_all_37.sh",
        "master_launch": f"bash {bundle}/linux/start_all_37.sh",
        "showcase_only": f"bash {bundle}/linux/status_37.sh",
        "sam3_gpu": "bash /home/user/sam3-deploy/ensure_sam3_server.sh",
        "full_cow_hand": f"{py} -u {scr}/run_doll_delivery_pipeline.py --doll cow",
        "full_tiger_hand": f"{py} -u {scr}/run_doll_delivery_pipeline.py --doll tiger",
        "full_chick_hand": f"{py} -u {scr}/run_doll_delivery_pipeline.py --doll chick",
        "full_cow_basket": f"{py} -u {scr}/run_doll_delivery_pipeline.py --doll cow --delivery-mode basket",
        "full_tiger_basket": f"{py} -u {scr}/run_doll_delivery_pipeline.py --doll tiger --delivery-mode basket",
        "full_chick_basket": f"{py} -u {scr}/run_doll_delivery_pipeline.py --doll chick --delivery-mode basket",
        "restore_pose": (
            f"curl -s --max-time 2 -X POST http://127.0.0.1:8788/api/motion/stop >/dev/null 2>&1 || true; "
            f"{ssh_r} \"pkill -f '[g]1_upper_body_reception' 2>/dev/null || true; sleep 0.6; "
            f"{sdk_env} python3 -u /home/galbot/g1_tools/restore_pose_R001GBDDAAAE0706.py --yes\""
        ),
        "move_b2a": f"{ssh_r} \"{sdk_env} python3 -u /home/galbot/g1_tools/move_B_to_A.py\"",
        "move_a2b": f"{ssh_r} \"{sdk_env} python3 -u /home/galbot/g1_tools/move_A_to_B.py\"",
        "grip_open": f"{ssh_r} \"{sdk_env} python3 -u /home/galbot/g1_tools/left_gripper_open.py\"",
        "grip_close": f"{ssh_r} \"{sdk_env} python3 -u /home/galbot/g1_tools/left_gripper_close.py\"",
        "torque_release": f"{ssh_r} \"{sdk_env} python3 -u /home/galbot/g1_tools/torque_release_gripper.py --arm left --live\"",
        "grasp_cow": f"bash /home/user/sam3-deploy/ensure_sam3_server.sh && {ssh_r} \"python3 -u /home/galbot/g1_tools/visual_cow_grasp.py --live --max-retries 2\"",
        "grasp_tiger": f"bash /home/user/sam3-deploy/ensure_sam3_server.sh && {ssh_r} \"python3 -u /home/galbot/g1_tools/visual_tiger_grasp.py --live --max-retries 2\"",
        "grasp_chick": f"bash /home/user/sam3-deploy/ensure_sam3_server.sh && {ssh_r} \"python3 -u /home/galbot/g1_tools/visual_chick_grasp.py --live --max-retries 2\"",
        "grasp_3in1": f"echo 'Linux 网页端请直接使用上方单步牛/虎/鸡卡片，或在终端运行 visual_calibrated_grasp.py'",
        "basket_place": f"bash /home/user/sam3-deploy/ensure_sam3_server.sh && {ssh_r} \"python3 -u /home/galbot/g1_tools/visual_basket_place.py --live\"",
        "pose_left": f"{ssh_r} \"python3 -u /home/galbot/g1_tools/pose_track_and_release.py --arm left --live --speed 1.3\"",
        "pose_right": f"{ssh_r} \"python3 -u /home/galbot/g1_tools/pose_track_and_release.py --arm right --live --speed 1.3\"",
        "sam3_viewer": f"bash /home/user/sam3-deploy/ensure_sam3_server.sh && {ssh_r} \"curl -sf http://127.0.0.1:8890/api/health >/dev/null || (nohup python3 -u /home/galbot/g1_tools/sam3_live_viewer.py --port 8890 >/tmp/sam3_live_viewer.log 2>&1 </dev/null & sleep 2); echo 'SAM3 Viewer Ready: http://192.168.31.167:8890'\"",
        "pose_readonly": f"{ssh_r} \"python3 -u /home/galbot/g1_tools/pose_track_and_release.py --arm left --dry-run\"",
        "voice_console": f"bash {bundle}/linux/start_all_37.sh && echo 'Voice Console Ready: http://192.168.31.37:8788/'",
        "reception_start": f"{ssh_r} \"setsid -f bash /home/galbot/g1_tools/start_xiaogai_reception.sh </dev/null >/tmp/g1_upper_body_reception.log 2>&1; sleep 2; curl -s --max-time 3 http://127.0.0.1:8799/status || true\"",
        "reception_stop": f"{ssh_r} \"pkill -f '[g]1_upper_body_reception' 2>/dev/null || true; pkill -f '[g]albot_reception' 2>/dev/null || true; sleep 0.5; echo RECEPTION_STOPPED\"",
    }
    return mapping.get(sid, f"echo 'Unsupported Linux script_id: {sid}'")


def _launch_job(item: dict[str, Any]) -> _Job:
    fp = _resolve_path(item)
    if os.name == "nt" and not fp.is_file():
        raise HTTPException(404, f"脚本文件不存在: {fp}")
    job_id = uuid.uuid4().hex[:10]
    base_env = {
        **os.environ,
        "G1_BUNDLE_ROOT": str(_BUNDLE_ROOT),
        "G1_PY": sys.executable,
        "G1_SCRIPTS_DIR": str(SCRIPTS_DIR),
        "G1_VOICE_DIR": str(VOICE_DIR),
        "G1_SHOWCASE_DIR": str(_SHOWCASE_DIR),
    }

    if os.name == "nt" and item.get("terminal"):
        # Windows 交互菜单或需独立窗口的服务脚本
        c_new = getattr(subprocess, "CREATE_NEW_CONSOLE", 0x00000010)
        subprocess.Popen(
            ["cmd.exe", "/k", str(fp)],
            cwd=str(fp.parent),
            env=base_env,
            creationflags=c_new,
        )
        job = _Job(job_id, item["id"], item["name"], None)
        job.lines.append(f"[已在新终端窗口启动] {fp}")
        job.returncode = 0
        job.finished_at = time.time()
        job.done = True
        with _JOBS_LOCK:
            _JOBS[job_id] = job
        return job

    child_env = {**base_env, "G1_NO_PAUSE": "1"}
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        proc = subprocess.Popen(
            ["cmd.exe", "/c", str(fp)],
            cwd=str(fp.parent),
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
        start_label = str(fp)
    else:
        cmd_str = _linux_command_for(item)
        proc = subprocess.Popen(
            ["bash", "-lc", cmd_str],
            cwd=str(_BUNDLE_ROOT),
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        start_label = f"[Linux] {cmd_str}"
    job = _Job(job_id, item["id"], item["name"], proc)
    job.lines.append(f"[START] {start_label}")
    with _JOBS_LOCK:
        _JOBS[job_id] = job

    def _reader():
        assert proc.stdout is not None
        try:
            for raw in iter(proc.stdout.readline, b""):
                try:
                    line = raw.decode("utf-8")
                except UnicodeDecodeError:
                    line = raw.decode("gbk", errors="replace")
                line = line.rstrip("\r\n")
                if line:
                    job.lines.append(line)
        finally:
            rc = proc.wait()
            job.returncode = rc
            job.finished_at = time.time()
            job.done = True
            job.lines.append(f"[EXIT] code={rc} ({job.finished_at - job.started_at:.1f}s)")

    threading.Thread(target=_reader, daemon=True).start()
    return job


def _cors_json(content: dict[str, Any], status_code: int = 200) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=content,
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type",
        },
    )


def install_scripts_hub(api: APIRouter, app: FastAPI) -> None:
    @api.options("/scripts/{rest:path}")
    async def scripts_options(rest: str):
        return _cors_json({"ok": True})

    @api.get("/scripts/audit")
    async def scripts_audit():
        res = await asyncio.to_thread(_run_audit_sync)
        return _cors_json(res)

    @api.post("/scripts/run")
    async def scripts_run(req: RunReq):
        item = next((x for x in CATALOG if x["id"] == req.script_id), None)
        if item is None:
            return _cors_json({"ok": False, "detail": f"未知脚本 ID: {req.script_id}"}, 404)
        job = await asyncio.to_thread(_launch_job, item)
        return _cors_json({
            "ok": True,
            "job_id": job.job_id,
            "script_id": job.script_id,
            "name": job.name,
            "done": job.done,
            "lines": list(job.lines),
        })

    @api.get("/scripts/job/{job_id}")
    async def scripts_job(job_id: str):
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
        if job is None:
            return _cors_json({"ok": False, "detail": "任务不存在"}, 404)
        return _cors_json({
            "ok": True,
            "job_id": job.job_id,
            "script_id": job.script_id,
            "name": job.name,
            "done": job.done,
            "returncode": job.returncode,
            "elapsed": round((job.finished_at or time.time()) - job.started_at, 1),
            "lines": list(job.lines),
        })

    @api.post("/scripts/stop/{job_id}")
    async def scripts_stop(job_id: str):
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
        if job is None:
            return _cors_json({"ok": False, "detail": "任务不存在"}, 404)
        if job.proc and not job.done:
            try:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(job.proc.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                    )
                else:
                    os.killpg(os.getpgid(job.proc.pid), signal.SIGTERM)
                job.lines.append("[STOPPED] 已由操作员手动终止任务")
            except Exception as exc:
                job.lines.append(f"[STOP_WARN] {exc}")
        return _cors_json({"ok": True, "job_id": job_id})

    @app.get("/scripts")
    async def scripts_page():
        if HTML_FILE.is_file():
            return FileResponse(
                HTML_FILE,
                headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
            )
        raise HTTPException(404, f"未找到脚本总控台页面: {HTML_FILE}")
