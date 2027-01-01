"""Run from the Windows project folder. No credentials are stored.

Default: check the target, start a missing Qwen4 as a separate transient
systemd service if the preflight passes, then test dialogue and voice.
--chat starts a text-only desk session with an in-memory order preview.
--check only inspects the deployment. --test tests already running services.
"""
import argparse
import base64
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import re
import shutil
import shlex
import socket
import subprocess
import sys
import time
import wave

B = Path("/mnt/new_data/g1-voice")
Q = B.parent / "g1-voice-stage/root/qwen4"
MODEL = Q / "models/Qwen4-35B-A3B-FP8"
PY = Q / "venv/bin/python"
UNIT = "g1-voice-qwen4-8011"
LOG = B / ("logs/qwen4-8011-disk-" + time.strftime("%Y%m%d-%H%M%S") + ".log")
GIB = 1024 ** 3
BASE = "http://127.0.0.1:8011/v1"
MODEL_CODE = {
    "encoding_qwen4.py": "eb8360a87317b04d53d219b6fdad84424c97af352f7787ede0148855c4cb439b",
    "processing_qwen4.py": "8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8",
    "tokenization_qwen4.py": "90acaf772ae289794cd66414b96daf338ec5620443393ff81db9bd74d7da799f",
    "qwen4_detector.py": "c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05",
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def command(*argv, timeout=30, env=None):
    result = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=timeout, text=True, env=env, errors="replace")
    require(result.returncode == 0, result.stdout[-1200:] or str(argv[0]) + " failed")
    return result.stdout.strip()


def api(port, path, payload=None, timeout=6, audio=False):
    con = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    started = time.monotonic()
    try:
        con.request("POST" if payload is not None else "GET", path,
                    json.dumps(payload).encode() if payload is not None else None,
                    {"Content-Type": "application/json"})
        r = con.getresponse()
        if r.status != 200:
            raise RuntimeError(f"{port}{path} HTTP {r.status} {r.read(350).decode(errors='replace')}")
        data = r.read(16 * 1024 * 1024 + 1)
        require(len(data) <= 16 * 1024 * 1024, "response too large")
        if audio and data.startswith(b"RIFF"):
            return data
        return json.loads(data)
    finally:
        con.close()
        if payload is not None:
            print(time.strftime("%F %T"), port, path, round(time.monotonic()-started, 3), "s")


def listening():
    try:
        with socket.create_connection(("127.0.0.1", 8011), 2):
            return True
    except ConnectionRefusedError:
        return False


def check_model():
    models = [item["id"] for item in api(8011, "/v1/models")["data"]]
    require("qwen4" in models, "8011 未提供 qwen4，不覆盖端口，不切换模型")
    print("8011  qwen4")


def size_of_weights():
    require({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in MODEL.glob("*.py")}
            == MODEL_CODE, "千问本地代码与验收版本不一致，未运行")
    config = json.loads((MODEL / "config.json").read_text())
    require(config.get("model_type") == "qwen4_moe" and config.get("vision_config"),
            "模型类型或视觉配置与现场记录不符")
    files = list(MODEL.glob("*.safetensors"))
    require(len(files) == 33, "与迁移清单的 33 个分片不符")
    index = MODEL / "model.safetensors.index.json"
    if index.is_file():
        names = set(json.loads(index.read_text())["weight_map"].values())
        require(names and names <= {p.name for p in files}, "分片索引引用了缺失文件")
        files = [MODEL / name for name in sorted(names)]
    sizes = {}
    ple_bytes = 0
    groups = {}
    for path in files:
        with path.open("rb") as stream:
            raw_length = stream.read(8)
            require(len(raw_length) == 8, "分片头截断 " + path.name)
            n = int.from_bytes(raw_length, "little")
            require(0 < n < 100_000_000, "分片头异常 " + path.name)
            header_bytes = stream.read(n)
            require(len(header_bytes) == n, "分片头长度异常 " + path.name)
            header = json.loads(header_bytes)
        total = 0
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            a, b = tensor["data_offsets"]
            require(0 <= a <= b, "分片偏移异常")
            total += b - a
            group = "ple" if ("ngram_embedding" in name or ".ple_embedding." in name or
                              (".ple." in name and b - a > GIB)) else (
                "experts" if ".experts." in name else "other")
            groups[group] = groups.get(group, 0) + b - a
            if group == "ple":
                ple_bytes += b - a
            dtype = tensor["dtype"]
            sizes[dtype] = sizes.get(dtype, 0) + b - a
        require(total + n + 8 == path.stat().st_size, "分片长度异常 " + path.name)
    print("张量大小 GiB", {k: round(v/GIB, 3) for k, v in sizes.items()})
    print("按模块划分 GiB", {k: round(v/GIB, 3) for k, v in groups.items()})
    return sum(sizes.values()) / GIB, ple_bytes / GIB


def resources(weight_gib, ple_gib):
    total, free = map(int, command("nvidia-smi", "-i", "0",
        "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits").split(","))
    mem = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) / 1024**2
    # Keep PLE file-backed. Only expert weights are eligible for UVA.
    fraction, offload, limit = .68, 27, 46
    require(abs(weight_gib - 56.026) < .02 and abs(ple_gib - 19.074) < .02,
            "权重布局已变化，未启动")
    print(f"GPU 0 空闲 {free}/{total} MiB，主机可用 {mem:.1f} GiB，"
          f"试运行显存比例 {fraction:.2f}，卸载上限 {offload} GiB，服务内存上限 {limit} GiB")
    require(total == 24564 and free > 19000 and mem > limit + 7, "剩余资源不足，未启动。现有服务保留")
    return fraction, offload, limit


def journal():
    if not shutil.which("journalctl"):
        return ""
    tail = subprocess.run(["journalctl", "-u", UNIT + ".service", "-b", "-n", "22",
                           "--no-pager", "-o", "cat"], capture_output=True, text=True,
                          errors="replace", timeout=15).stdout
    summary = [s[:240] for s in tail.splitlines() if re.search(
        r"oom|out of memory|killed|peak|exited|failed|result|consumed", s, re.I)]
    print("systemd 近期记录（含历史试验）", *summary[-7:], sep="\n")
    return tail


def progress(offset, verbose=False):
    group = command("systemctl", "show", UNIT, "-p", "ControlGroup", "--value")
    cg = Path("/sys/fs/cgroup") / group.lstrip("/") if group else None
    metrics = [time.strftime("%F %T")]
    if cg:
        try:
            for line in (cg / "memory.stat").read_text().splitlines():
                k, v = line.split()
                if k in ("anon", "file", "shmem", "unevictable", "kernel"):
                    metrics.append(f"{k}={int(v)/GIB:.3f}GiB")
            for pid in (cg / "cgroup.procs").read_text().split():
                proc = Path("/proc") / pid
                if "Engine" in (proc / "comm").read_text():
                    metrics.append("EngineCore=" + pid)
                    metrics.extend(line.strip() for line in (proc / "status").read_text().splitlines()
                                   if line.startswith(("VmRSS:", "VmLck:", "VmPin:", "RssShmem:")))
        except OSError:
            pass
    metrics.append("GPU used/free MiB=" + command("nvidia-smi", "-i", "0",
                    "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"))
    metrics.append("PID/GPU MiB=" + command("nvidia-smi", "-i", "0",
                    "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits").replace("\n", " "))
    for k in ("memory.current", "memory.peak", "memory.events"):
        if not cg:
            break
        try:
            value = (cg / k).read_text().strip()
            metrics.append(k + "=" + (str(round(int(value)/GIB, 2)) + "GiB"
                           if k != "memory.events" else value.replace("\n", " ")))
        except (ValueError, OSError):
            pass
    if metrics:
        print(*metrics)
    if LOG.is_file():
        with LOG.open("rb") as f:
            f.seek(max(offset, LOG.stat().st_size - 64000))
            lines = f.read(64000).decode(errors="replace").splitlines()
        errors = [s[:500] for s in lines if re.search("Error:|Exception:|out of memory|failed to|OOM", s, re.I)]
        if verbose:
            print(*errors[:10], sep="\n")
        print(*(s[:350] for s in lines[-(8 if verbose else 1):]), sep="\n")


def plan():
    require(os.geteuid() == 0 and B.is_dir() and socket.gethostname()=="test-KVL-XRP", "目标机或账号不符")
    require(command("findmnt", "-T", str(B), "-n", "-o", "UUID") ==
            "3a03f1e1-97b4-41e0-a8d8-6ca7d86eb481", "挂载点与原启动器不符")
    require("memory" in Path("/sys/fs/cgroup/cgroup.controllers").read_text().split(),
            "未检测到 cgroup v2 内存控制器")
    require(PY.is_file() and (B / "qenv").is_file(), "缺少迁移后的 Python 或 qenv")
    journal()
    weights, ple = size_of_weights()
    require(0 < ple < weights, "无法从权重名确定 PLE 占用，暂不重复试跑")
    prefix = ["/bin/bash", "-c",
              'set -e; . /mnt/new_data/g1-voice/qenv; exec "$@"', "g1-qwen4", str(PY)]
    print(command(*prefix, "-c",
          "import importlib.metadata as m;print({k:m.version(k) for k in ['torch','vllm','transformers']})"))
    cli = prefix + ["-c", "from vllm.entrypoints.cli.main import main; main()", "serve"]
    help_text = command(*cli, "--help=all", timeout=150)
    required = ["--trust-remote-code", "--engram-config", "--cpu-offload-params", "--safetensors-load-strategy",
                "--disable-flashinfer-autotune", "--max-num-batched-tokens", "--reasoning-parser",
                "--limit-mm-per-prompt", "--cpu-offload-gb", "--enforce-eager", "--max-model-len",
                "--max-num-seqs", "--gpu-memory-utilization", "--served-model-name"]
    require(all(x in help_text for x in required), "迁移版 vLLM 缺少所需参数，未启动")
    fraction, offload, limit = resources(weights, ple)
    args = cli + [str(MODEL), "--trust-remote-code", "--served-model-name", "qwen4", "--host", "127.0.0.1",
                  "--port", "8011", "--tensor-parallel-size", "1",
                  "--gpu-memory-utilization", str(fraction), "--cpu-offload-gb", str(offload),
                  "--cpu-offload-params", "experts", "--engram-config",
                  '{"disk_offload":true,"cpu_offload":false}', "--safetensors-load-strategy", "lazy",
                  "--max-model-len", "2048", "--max-num-seqs", "1", "--enforce-eager",
                  "--disable-flashinfer-autotune", "--max-num-batched-tokens", "2048",
                  "--reasoning-parser", "qwen4", "--limit-mm-per-prompt", '{"image":1,"video":0}']
    return ["systemd-run", "--unit=" + UNIT, "--collect", "--property=WorkingDirectory=" + str(B),
            "--property=UMask=0077", "--property=TimeoutStopSec=35",
            "--property=MemoryMax=" + str(limit) + "G", "--property=MemorySwapMax=0",
            "--property=StandardOutput=append:" + str(LOG), "--property=StandardError=inherit",
            "--setenv=HF_HUB_OFFLINE=1", "--setenv=TRANSFORMERS_OFFLINE=1",
            "--setenv=PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:8",
            *args]


def release_loader_cache(invocation):
    """Reclaim inactive checkpoint pages only in the unit we just started."""
    cg = Path("/sys/fs/cgroup/system.slice") / (UNIT + ".service")
    try:
        if not invocation or command("systemctl", "show", UNIT, "-p", "InvocationID",
                                     "--value") != invocation:
            return
        stat = dict(line.split() for line in (cg / "memory.stat").read_text().splitlines())
        if int(stat.get("inactive_file", 0)) >= 10 * GIB:
            (cg / "memory.reclaim").write_text("8G swappiness=0\n")
            print("已向本次千问单元请求回收 8 GiB 文件缓存")
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as e:
        print("未完成可选的文件缓存回收", e)


def start(args):
    require(not listening(), "启动前发现端口被占用，请重新检查")
    require(LOG.parent.is_dir() and not LOG.is_symlink(), "日志路径异常")
    offset = LOG.stat().st_size if LOG.exists() else 0
    print(time.strftime("%F %T"), shlex.join(args))
    print(command(*args))
    invocation = command("systemctl", "show", UNIT, "-p", "InvocationID", "--value")
    print("仅新服务的停止命令为 systemctl stop " + UNIT)
    for i in range(240):
        try:
            check_model()
            release_loader_cache(invocation)
            return
        except (OSError, http.client.HTTPException):
            pass
        except RuntimeError as e:
            if "HTTP 503" not in str(e):
                raise
        active = subprocess.run(["systemctl", "is-active", "--quiet", UNIT], timeout=8)
        if active.returncode:
            progress(offset, verbose=True)
            journal()
            raise RuntimeError("千问进程已退出，请检查 " + str(LOG))
        if i % 2 == 0:
            print("正在等候 8011，已轮询", i + 1, "次")
            progress(offset)
        time.sleep(5)
    raise RuntimeError("就绪等待超时，未强制停止服务，请查看 " + str(LOG))


def tts(text):
    spec = api(18103, "/openapi.json")
    schema = spec["paths"]["/synthesize"]["post"]["requestBody"]["content"]["application/json"]["schema"]
    if "$ref" in schema:
        schema = spec["components"]["schemas"][schema["$ref"].split("/")[-1]]
    field = "input" if "input" in schema.get("properties", {}) and "text" not in schema["properties"] else "text"
    require(set(schema.get("required", [])) <= {field}, "TTS 还需要字段 " + str(schema.get("required")))
    data = api(18103, "/synthesize", {field: text}, 180, audio=True)
    if isinstance(data, dict):
        key = next((k for k in ("audio_base64", "wav_base64", "audio", "wav", "audio_b64", "wav_b64") if k in data), None)
        require(key is not None, "TTS 返回字段 " + str(list(data)))
        data = base64.b64decode(data[key].split(",")[-1], validate=True)
    with wave.open(io.BytesIO(data), "rb") as f:
        frames = f.readframes(f.getnframes())
        require(f.getnframes() > f.getframerate() // 5 and len(frames) ==
                f.getnframes()*f.getnchannels()*f.getsampwidth() and len(set(frames)) > 8,
                "TTS WAV 截断、过短或无有效采样")
        print("WAV", f.getframerate(), "Hz", round(f.getnframes()/f.getframerate(), 2), "s")
    return data


def expected_transcript(text):
    return isinstance(text, str) and bool(re.fullmatch(
        r"我(?:想)?要[两二2]只蓝色(?:的)?小牛", re.sub(r"[\s。！!，,.]", "", text)))


def transcribe(original):
    import audioop
    with wave.open(io.BytesIO(original), "rb") as src:
        raw = src.readframes(src.getnframes())
        width, channels, rate = src.getsampwidth(), src.getnchannels(), src.getframerate()
    require(channels in (1, 2) and width in (2, 3, 4), "不支持的采样格式")
    if channels == 2:
        raw = audioop.tomono(raw, width, 0.5, 0.5)
    raw = audioop.lin2lin(raw, width, 2)
    raw = audioop.ratecv(raw, 2, 1, rate, 16000, None)[0]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as dst:
        dst.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        dst.writeframes(raw)
    item = {"type": "input_audio", "input_audio": {"format": "wav",
            "data": base64.b64encode(buf.getvalue()).decode()}}
    payload = {"model": "minicpm-o", "modalities": ["text"],
               "messages": [{"role": "user", "content": [item]}]}
    heard = api(8012, "/v1/chat/completions", payload, 240)["choices"][0]["message"]["content"]
    print("MiniCPM", str(heard)[:160])
    return heard, buf.getvalue()


def preview(orders):
    print(json.dumps({"preview_only": True, "events": orders.events}, ensure_ascii=False))


def voice():
    original = tts("我要两只蓝色小牛。")
    heard, audio16 = transcribe(original)
    require(expected_transcript(heard), "转写与测试句意图、款式或数量不符，停止本轮复述")
    desk = Desk(api)
    action, reply = desk.receive(heard)
    print("整单复述", reply)
    require(action == "update" and desk.orders.items == [{"toy_tag":"蓝色小牛","quantity":2}]
            and "篮子" in reply and "自取" in reply, "复述清单错误")
    output = tts(reply)
    # Simulation only. A real speaker must report playback completion separately.
    prompt = desk.prompt
    print("模拟播完回执，仅预览事件")
    require(desk.presented(prompt), "复述编号不匹配")
    confirm = tts("是的，我确认。")
    answer, _ = transcribe(confirm)
    action, _ = desk.receive(answer, prompt_id=prompt)
    preview(desk.orders)
    require(action == "submit" and desk.orders.events[-1]["event_type"] == "order.submit_requested",
            "没有得到本轮明确确认，未提交")
    import tempfile
    folder = Path(tempfile.mkdtemp(prefix="qwen4-desk-", dir=B / "run"))
    (folder / "input.wav").write_bytes(original)
    (folder / "input16.wav").write_bytes(audio16)
    (folder / "reply.wav").write_bytes(output)
    (folder / "confirm.wav").write_bytes(confirm)
    print("回环音频", folder)
    return True


def dialogue_test():
    cases = [
        [("你好，你们有哪些玩偶？", "chat", {}),
         ("我要两只小牛，再来一只小鸡。", "update", {"蓝色小牛":2, "黄色小鸡":1}),
         ("小牛减一只，其他不变", "update", {"蓝色小牛":1, "黄色小鸡":1}),
         ("对，等等，把小鸡换成一只小老虎", "update", {"蓝色小牛":1, "红色小老虎":1}),
         ("对", "submit", {"蓝色小牛":1, "红色小老虎":1})],
        [("我要红色的小牛", "clarify", {}), ("那就一只蓝色小牛", "update", {"蓝色小牛":1}),
         ("不要了，取消吧", "discard", {}), ("对", "clarify", {})],
        [("我要两只", "clarify", {}), ("要小鸡", "update", {"黄色小鸡":2}),
         ("对", "submit", {"黄色小鸡":2})],
        [("我要中间那个", "clarify", {}), ("我有两只蓝色小牛", "chat", {})],
    ]
    for case in cases:
        desk = Desk(api)
        last = None
        for text, expected_action, expected_items in case:
            action, reply = desk.receive(text, prompt_id=last)
            actual = {i["toy_tag"]:i["quantity"] for i in desk.orders.items}
            print(text, action, reply, actual)
            require(action == expected_action and actual == expected_items, "语义或清单不一致")
            if action == "update":
                require(desk.presented(desk.prompt), "确认提示编号错误")
                if last:
                    require(desk.receive("对", prompt_id=last)[0]=="ignored", "旧确认未被拒绝")
                last = desk.orders.presented[4]
            else:
                last = None
            if action == "submit":
                require(desk.receive("对")[0]=="ignored", "重复确认未被拒绝")
        preview(desk.orders)
        submissions = [e for e in desk.orders.events if e["event_type"]=="order.submit_requested"]
        require(len(submissions)==int(case[-1][1]=="submit"), "提交数量错误")
    return True


def chat_loop():
    print("交互桌文字联调。只预览指令，不锁单。输入 /new 换会话，/exit 退出。")
    desk = Desk(api)
    while True:
        print("__G1_CUSTOMER__", flush=True)
        line = sys.stdin.readline()
        if not line:
            return 0
        text = json.loads(line)
        if text == "/exit":
            return 0
        if text == "/new":
            desk = Desk(api)
            print("已开始新测试会话")
            continue
        last = desk.prompt
        if last:
            desk.presented(last)
        action, reply = desk.receive(text, prompt_id=last)
        if action == "submit":
            print("已生成提交请求预览，未派单。输入 /new 开始下一轮。")
            preview(desk.orders)
        elif action == "ignored":
            print("等待回执，输入 /new 开始新测试会话。")
        else:
            print("店员", reply)


def run_case(stage, fn):
    t = time.monotonic()
    try:
        ok = fn()
    except (RuntimeError, ValueError, KeyError, TypeError, IndexError, OSError,
            http.client.HTTPException) as exc:
        print(type(exc).__name__, str(exc)[:350])
        ok = False
    print(json.dumps(dict(stage=stage, ok=ok, ms=round(1000*(time.monotonic()-t)))))
    return ok


def server(mode):
    os.umask(0o077)
    require(socket.gethostname() == "test-KVL-XRP", "主机名不符")
    if mode == "chat":
        check_model()
        return chat_loop()
    for port in (8012, 18103):
        result = api(port, "/health")
        print(port, result.get("status"), result.get("device", ""))
        require(result.get("status") == "ready", f"{port} 未就绪")
    if listening():
        check_model()
    elif mode == "test":
        raise RuntimeError("8011 无监听，测试模式未启动服务")
    else:
        args = plan()
        if mode == "start":
            start(args)
    if mode == "check":
        print("只读检查完成，未发起推理")
        return 0
    progress(0)
    print(time.strftime("%F %T"), "开始桌前多轮对话和指令预览")
    orders = run_case("dialogue", dialogue_test)
    print("开始合成语音回环与确认测试")
    result = run_case("voice", voice)
    status = {port: api(port, "/health").get("status") for port in (8012, 18103)}
    healthy = all(v == "ready" for v in status.values())
    check_model()
    progress(0)
    print("多轮对话", orders, "语音与确认", result, "语音服务健康", status)
    return 0 if orders and result and healthy else 1


def local():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--test", action="store_true")
    mode.add_argument("--chat", action="store_true")
    args = parser.parse_args()
    selected = "chat" if args.chat else "check" if args.check else "test" if args.test else "start"
    folder = Path(__file__).resolve().parent
    src = (folder / "g1_dialogue.py").read_text(encoding="utf-8")
    program = Path(__file__).read_text(encoding="utf-8").split("\ndef local():")[0]
    program += "\n" + src + "\n"
    program += "try:\n    sys.exit(server(" + repr(selected) + "))\n"
    program += "except Exception as e:\n    print(type(e).__name__,str(e)[:2000]);sys.exit(1)\n"
    exe = shutil.which("ssh")
    if os.name == "nt":
        for sysdir in ("Sysnative", "System32"):
            path = Path(os.environ["WINDIR"]) / sysdir / "OpenSSH/ssh.exe"
            if path.is_file():
                exe = str(path)
                break
    require(exe, "找不到 SSH")
    print("连接 192.168.31.237，模式", selected, "。密码只在 SSH 提示时输入。", flush=True)
    remote = "python3 -u -B -"
    if args.chat:
        remote = "python3 -u -B -c 'import sys,base64;exec(base64.b64decode(sys.stdin.readline()))'"
    with subprocess.Popen([exe, "-T", "-o", "StrictHostKeyChecking=yes",
                           "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=8",
                           "root@192.168.31.237", remote],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            if args.chat:
                proc.stdin.write(base64.b64encode(program.encode()) + b"\n")
                proc.stdin.flush()
            else:
                proc.stdin.write(program.encode())
                proc.stdin.close()
        except BrokenPipeError:
            print("SSH 连接已关闭，请查看终端提示")
            return proc.wait() or 1
        with (folder / "G1_Qwen4_last.log").open("a", encoding="utf-8") as log:
            log.write("\n--- " + time.strftime("%Y-%m-%d %H:%M:%S") + " " + selected + " ---\n")
            log.flush()
            for line in proc.stdout:
                value = line.decode("utf-8", errors="replace")
                if args.chat and value.strip() == "__G1_CUSTOMER__":
                    try:
                        utterance = input("顾客 > ").strip()
                    except (EOFError, KeyboardInterrupt):
                        utterance = "/exit"
                    proc.stdin.write((json.dumps(utterance) + "\n").encode())
                    proc.stdin.flush()
                    continue
                print(value, end="", flush=True)
                if not args.chat:
                    log.write(value)
                    log.flush()
        return proc.wait()


from g1_dialogue import Desk

if __name__ == "__main__":
    sys.exit(local())
