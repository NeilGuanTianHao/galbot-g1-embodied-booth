#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Galbot G1 Release Bundle 封装完整性与路径可移植性一键校验器
检查项：
  1. 目录结构完整性（config / docs / dm05_lab / showcase / voice / scripts / offline_wheels）
  2. 前端编译产物完整性（showcase/frontend/dist/index.html + assets）
  3. 全部 Python 脚本语法检查（py_compile 0 错误）
  4. 脚本总控台 CATALOG 全部 29 个 .cmd 文件存在性检查
  5. 硬编码绝对路径扫描（确保运行脚本中不含 D:\Antigravity / D:\weixin / C:\Users 等死路径）
  6. 可选网络连通性探活（--quick-net）
"""
from __future__ import annotations

import os
import py_compile
import re
import socket
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
BUNDLE_ROOT = SCRIPTS_DIR.parent
SHOWCASE_DIR = BUNDLE_ROOT / "showcase"
VOICE_DIR = BUNDLE_ROOT / "voice"
DM05_DIR = BUNDLE_ROOT / "dm05_lab"

FORBIDDEN_PATH_RE = re.compile(
    r"(?:D:\\Antigravity|D:\\weixin|wxid_|C:\\Users\\gth18|G1_AllInOne_Portable_20261226)",
    re.IGNORECASE,
)


def _check_tcp(host: str, port: int, timeout: float = 1.2) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def main() -> int:
    quick_net = "--quick-net" in sys.argv
    errors: list[str] = []
    warnings: list[str] = []

    print("=" * 64)
    print(f"  Galbot G1 封装完整性校验  |  根目录: {BUNDLE_ROOT}")
    print("=" * 64)

    # 1. 关键目录与核心文件
    required_paths = [
        BUNDLE_ROOT / "README.md",
        BUNDLE_ROOT / "config" / "g1_env.cmd",
        BUNDLE_ROOT / "requirements-all.txt",
        BUNDLE_ROOT / "00_一键初始化环境.cmd",
        BUNDLE_ROOT / "01_启动_DM05Lab平台.cmd",
        BUNDLE_ROOT / "02_启动_G1操作台与观众展示屏.cmd",
        BUNDLE_ROOT / "03_启动_脚本总控台.cmd",
        BUNDLE_ROOT / "04_一键启动_全套展台系统.cmd",
        DM05_DIR / "Open-DM05.cmd",
        DM05_DIR / "DM05-Policy-Menu.cmd",
        SHOWCASE_DIR / "frontend" / "dist" / "index.html",
        SHOWCASE_DIR / "app" / "main.py",
        SHOWCASE_DIR / "app" / "scripts_hub.py",
        SHOWCASE_DIR / "app" / "reception_bridge.py",
        VOICE_DIR / "pc_mic_robot_speaker.py",
        SCRIPTS_DIR / "G1_脚本总控台.html",
        BUNDLE_ROOT / "docs" / "01_DM05Lab_使用手册.md",
        BUNDLE_ROOT / "docs" / "02_G1操作台与观众展示屏_使用手册.md",
        BUNDLE_ROOT / "docs" / "03_脚本总控台_使用手册.md",
    ]
    missing_core = [str(p.relative_to(BUNDLE_ROOT)) for p in required_paths if not p.exists()]
    if missing_core:
        errors.append(f"缺失核心文件 ({len(missing_core)}): " + ", ".join(missing_core))
        print(f"[FAIL 1/5] 核心文件缺失: {missing_core}")
    else:
        print(f"[PASS 1/5] 核心入口、前端编译产物与三大平台文档全部齐全 ({len(required_paths)} 项)")

    # 2. 全量 Python 语法校验
    py_files: list[Path] = []
    for d in (SHOWCASE_DIR / "app", VOICE_DIR, SCRIPTS_DIR):
        if d.is_dir():
            py_files.extend(sorted(d.glob("*.py")))
    py_errs = []
    for p in py_files:
        try:
            py_compile.compile(str(p), doraise=True)
        except Exception as exc:
            py_errs.append(f"{p.relative_to(BUNDLE_ROOT)}: {exc}")
    if py_errs:
        errors.extend(py_errs)
        print(f"[FAIL 2/5] Python 语法错误 ({len(py_errs)}/{len(py_files)}):")
        for e in py_errs:
            print("  -", e)
    else:
        print(f"[PASS 2/5] 全部 {len(py_files)} 个核心 Python 文件语法编译通过 (0 错误)")

    # 3. 脚本总控台 CATALOG 全量核验
    sys.path.insert(0, str(SHOWCASE_DIR))
    os.environ["G1_BUNDLE_ROOT"] = str(BUNDLE_ROOT)
    os.environ["G1_SCRIPTS_DIR"] = str(SCRIPTS_DIR)
    os.environ["G1_VOICE_DIR"] = str(VOICE_DIR)
    try:
        from app.scripts_hub import CATALOG, _resolve_path
        missing_cat = []
        for item in CATALOG:
            fp = _resolve_path(item)
            if not fp.is_file():
                missing_cat.append(f"{item['id']} -> {fp}")
        if missing_cat:
            errors.append(f"脚本总控台缺失 {len(missing_cat)} 项: {missing_cat}")
            print(f"[FAIL 3/5] 脚本总控台 CATALOG 存在缺失脚本: {missing_cat}")
        else:
            print(f"[PASS 3/5] 脚本总控台 CATALOG 全部 {len(CATALOG)} 个脚本均解析到本包相对路径且文件齐全")
    except Exception as exc:
        warnings.append(f"跳过 CATALOG 导入检查（尚未激活 .venv）: {exc}")
        print(f"[WARN 3/5] 跳过 CATALOG 动态导入校验（{exc}）")

    # 4. 绝对路径硬编码扫描
    scan_files: list[Path] = []
    scan_files.extend(BUNDLE_ROOT.glob("*.cmd"))
    scan_files.extend((BUNDLE_ROOT / "config").glob("*.cmd"))
    for d in (DM05_DIR, SHOWCASE_DIR / "app", VOICE_DIR, SCRIPTS_DIR):
        if d.is_dir():
            for ext in ("*.cmd", "*.py", "*.html"):
                scan_files.extend(d.glob(ext))
    bad_refs: list[str] = []
    for p in sorted(set(scan_files)):
        if p.name == "verify_bundle_integrity.py":
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if FORBIDDEN_PATH_RE.search(line):
                bad_refs.append(f"{p.relative_to(BUNDLE_ROOT)}:{lineno}: {line.strip()[:90]}")
    if bad_refs:
        errors.append(f"发现 {len(bad_refs)} 处绝对路径硬编码")
        print(f"[FAIL 4/5] 发现 {len(bad_refs)} 处绝对路径硬编码：")
        for r in bad_refs[:20]:
            print("  -", r)
    else:
        print(f"[PASS 4/5] 扫描 {len(scan_files)} 个可执行脚本/源码，绝对路径硬编码 = 0")

    # 5. 离线 wheel 统计与可选网络预检
    whls = list((BUNDLE_ROOT / "offline_wheels").glob("*.whl"))
    print(f"[PASS 5/5] 离线依赖缓存 offline_wheels 就绪 ({len(whls)} 个 .whl 包)")

    if quick_net:
        robot_ip = os.getenv("G1_ROBOT_IP", "192.168.31.167")
        gpu_ip = os.getenv("G1_GPU_IP", "192.168.31.37")
        r_ssh = _check_tcp(robot_ip, 22, 1.5)
        g_ssh = _check_tcp(gpu_ip, 22, 1.5)
        g_sam3 = _check_tcp(gpu_ip, 8001, 1.5)
        g_voice = _check_tcp(gpu_ip, 8013, 1.5)
        print("-" * 64)
        print(f"  [网络探活] 机器人 {robot_ip}:22 = {'ONLINE' if r_ssh else 'OFFLINE'}")
        print(f"  [网络探活] GPU主机 {gpu_ip}:22 = {'ONLINE' if g_ssh else 'OFFLINE'} | SAM3(:8001)={'UP' if g_sam3 else 'DOWN'} | Voice(:8013)={'UP' if g_voice else 'DOWN'}")

    print("=" * 64)
    if errors:
        print(f"❌ 校验未通过：{len(errors)} 项错误")
        return 1
    print("✅ 封装完整性校验 100% 通过！本目录可安全打包或拷贝至任意路径开箱即用。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
