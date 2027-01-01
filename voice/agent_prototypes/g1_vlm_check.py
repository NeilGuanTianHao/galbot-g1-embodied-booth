"""G1 迁移检查及只读模型联调。Python 3.8+，仅用标准库。"""

import argparse
import base64
import http.client
import json
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import struct
import subprocess
import sys
import time
from urllib.parse import urlsplit
import zlib


ROOT = "/mnt/new_data/G1-Voice-Migration-20261220-1603"
TAGS = ("蓝色小牛", "红色小老虎", "黄色小鸡")
SKIP = {".git", "__pycache__", "site-packages", "node_modules", "blobs", "lib64"}


def emit(stage, **fields):
    print(json.dumps({"stage": stage, **fields}, ensure_ascii=False), flush=True)


def model_listeners():
    """Report candidate listening ports, without contacting any service."""
    if not shutil.which("ss"):
        return
    try:
        result = subprocess.run(["ss", "-Hlntp"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        emit("listeners", status="unavailable")
        return
    ports = {}
    for line in result.stdout.splitlines():
        fields = line.split(None, 5)
        if len(fields) != 6:
            continue
        proc = re.search(r'"((?:python|vllm|ollama|llama|uvicorn|gunicorn|sglang)[^"]*)"', fields[5], re.I)
        port = fields[3].rsplit(":", 1)[-1]
        if proc and port.isdecimal():
            ports[port] = proc.group(1)
    emit("listeners", status=result.returncode, candidates=ports)


def inventory(root):
    """Only read names, whitelisted config fields and model shard references."""
    if not root.is_dir():
        raise ValueError("找不到迁移目录，请用 --root 指定实际目录")
    emit("root", path=str(root), entries=sorted(p.name for p in root.iterdir())[:60],
         python=sys.version.split()[0])
    if shutil.which("nvidia-smi"):
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.free,memory.total",
                                  "--format=csv,noheader"], capture_output=True, text=True, timeout=8)
            emit("gpu", status=gpu.returncode, devices=gpu.stdout.strip().splitlines())
        except (OSError, subprocess.TimeoutExpired):
            emit("gpu", status="unavailable")
    else:
        emit("gpu", status="nvidia-smi missing")
    model_listeners()
    entries, broken, errors = [], [], []
    for folder, dirs, names in os.walk(root, onerror=lambda e: errors.append(e.filename)):
        here = Path(folder)
        rel = here.relative_to(root)
        dirs[:] = sorted(d for d in dirs if d not in SKIP)
        for name in names + dirs:
            path = here / name
            if path.is_symlink() and not path.exists():
                broken.append(str(rel / name))
        for name in sorted(names):
            path = here / name
            if (name.endswith((".sh", ".service", ".gguf")) or
                    re.search(r"^(readme|compose|docker-compose|requirements|environment)", name, re.I) or
                    re.search(r"(vlm|voice|api|start|run|main|demo|server|client|webui|test|asr|tts).*\.py$", name, re.I)
                    or (name == "python" and here.name == "bin")):
                entries.append(str(rel / name))
            if name not in {"config.json", "model.safetensors.index.json", "pytorch_model.bin.index.json"}:
                continue
            try:
                if path.stat().st_size > 16 * 1024 * 1024:
                    errors.append(str(rel / name))
                    continue
                obj = json.loads(path.read_text(encoding="utf-8-sig"))
                if not isinstance(obj, dict):
                    continue
                if name == "config.json" and ("model_type" in obj or "architectures" in obj):
                    emit("model", path=str(rel), model_type=obj.get("model_type"),
                         architectures=obj.get("architectures"), vision_config="vision_config" in obj)
                elif name.endswith(".index.json"):
                    files = set(obj["weight_map"].values())
                    if not files or not all(isinstance(p, str) and Path(p).name == p for p in files):
                        raise ValueError("invalid index")
                    missing = sorted(p for p in files if not (here / p).is_file() or not (here / p).stat().st_size)
                    emit("shards", path=str(rel), count=len(files), missing_or_empty=missing[:10])
                    if missing:
                        errors.append(str(rel / name))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                errors.append(str(rel / name))
    emit("inventory", candidates=sorted(entries, key=lambda p: (len(Path(p).parts), p))[:60],
         total_candidates=len(entries), broken_links=len(broken), examples=broken[:8],
         errors=len(errors), error_paths=errors[:8])
    return not errors and not broken


def request(base, suffix, timeout, body=None):
    url = urlsplit(base)
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.query or url.fragment):
        raise ValueError("请传入不含凭据或查询参数的 API 根地址，如 http://127.0.0.1:端口/v1")
    conn_type = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    conn = conn_type(url.hostname, url.port, timeout=timeout)
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("G1_VLM_API_KEY")
    if key:
        headers["Authorization"] = "Bearer " + key
    try:
        conn.request("POST" if body else "GET", url.path.rstrip("/") + suffix,
                     json.dumps(body).encode() if body else None, headers)
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"{suffix} HTTP {response.status}")
        raw = response.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError("response too large")
        return json.loads(raw)
    finally:
        conn.close()


def image_url(rgb):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    header = struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0)
    pixels = (b"\0" + bytes(rgb) * 256) * 256
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
           + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def chat(args, content, schema=None):
    body = {"model": args.model, "messages": [{"role": "user", "content": content}],
            "temperature": 0, "stream": False, "max_tokens": args.max_tokens}
    if args.model == "qwen4":
        body["chat_template_kwargs"] = {"enable_thinking": False}
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "order_draft", "strict": True, "schema": schema}}
    response = request(args.base_url, "/chat/completions", args.timeout, body)
    choice = response["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("输出截断，可调高 --max-tokens 或在服务端关闭思考模式")
    answer = choice["message"]["content"]
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("empty model content")
    answer = re.sub(r"^<think>.*?</think>\s*", "", answer.strip(), count=1, flags=re.S).strip()
    if not answer or "<think>" in answer:
        raise ValueError("缺少最终回复")
    emit("reply", model=args.model, answer=answer[:300])
    return answer


def visual(args, label, rgb):
    result = chat(args, [{"type": "image_url", "image_url": {"url": image_url(rgb)}},
                         {"type": "text", "text": "看图判断整幅图的颜色。只答一个字，红、绿、蓝或黄。"}])
    return result.rstrip("色。！. ") == label


def showroom(args, photo):
    prompt = ("只看照片，玻璃柜内并排装玩偶的浅色托盘有几个？柜外桌上的编织篮在画面哪侧？"
              "只输出 JSON，字段 trays 为整数，basket_side 为左或右。")
    reply = chat(args, [{"type": "image_url", "image_url": {"url": photo}},
                        {"type": "text", "text": prompt}])
    obj = json.loads(re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$", "", reply))
    return obj == {"trays": 3, "basket_side": "右"}


def order(args, utterance, expected):
    prompt = ('你是玩偶店点单员。在售款式为蓝色小牛、红色小老虎、黄色小鸡。仅输出 JSON 对象，'
              '字段 items 为数组，每项仅含 toy_tag（标准全称）和 quantity（正整数）。'
              '另一个字段 clarification 为字符串。颜色和动物冲突时 items 为空数组，'
              '用 clarification 向顾客追问具体款式，禁止代选或下单。无冲突时该字段为空字符串。'
              '不要用 Markdown。顾客说：' + utterance)
    item = {"type": "object", "properties": {
        "toy_tag": {"type": "string", "enum": list(TAGS)}, "quantity": {"type": "integer"}},
        "required": ["toy_tag", "quantity"], "additionalProperties": False}
    schema = {"type": "object", "properties": {
        "items": {"type": "array", "items": item}, "clarification": {"type": "string"}},
        "required": ["items", "clarification"], "additionalProperties": False}
    reply = chat(args, prompt, schema)
    result = json.loads(re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$", "", reply))
    if (not isinstance(result, dict) or set(result) != {"items", "clarification"}
            or not isinstance(result["items"], list)):
        return False
    question = result["clarification"]
    if not isinstance(question, str):
        return False
    if expected and question.strip():
        return False
    if not expected and (not re.search("吗|呢|哪|还是|[？?]", question)
                         or not re.search("牛|老虎|颜色|款式", question)
                         or re.search("已下单|已确认|已为|已帮|已锁", question)):
        return False
    actual = {}
    for item in result["items"]:
        if not isinstance(item, dict) or set(item) != {"toy_tag", "quantity"}:
            return False
        tag, qty = item["toy_tag"], item["quantity"]
        if tag not in TAGS or tag in actual or type(qty) is not int or qty <= 0:
            return False
        actual[tag] = qty
    return actual == expected


def check(stage, fn, *params):
    start = time.monotonic()
    error = None
    try:
        ok = fn(*params)
    except (OSError, http.client.HTTPException, RuntimeError, ValueError, TypeError, KeyError, IndexError) as exc:
        ok = False
        error = type(exc).__name__
        if type(exc) is ValueError or isinstance(exc, (RuntimeError, OSError)):
            error += " " + str(exc)[:160]
        key = os.environ.get("G1_VLM_API_KEY")
        if key:
            error = error.replace(key, "[redacted]")
    emit(stage, ok=ok, ms=round(1000 * (time.monotonic() - start)), error=error)
    return ok


def run(args):
    if not args.base_url:
        return check("inventory_check", inventory, Path(args.root))
    if not args.model:
        def discover():
            data = request(args.base_url, "/models", args.timeout)
            ids = [x["id"] for x in data["data"]
                   if isinstance(x, dict) and isinstance(x.get("id"), str) and x["id"]]
            emit("models", ids=ids)
            if len(ids) != 1:
                raise ValueError("请通过 --model 指定实际服务模型名")
            args.model = ids[0]
            return True
        if not check("discovery", discover):
            return False
    emit("testing", model=args.model, mode=args.mode)
    results = []
    if args.mode in ("vision", "both"):
        colors = [("红", (255, 0, 0)), ("绿", (0, 255, 0)), ("蓝", (0, 0, 255)), ("黄", (255, 255, 0))]
        for label, rgb in random.SystemRandom().sample(colors, 2):
            results.append(check("image_" + label, visual, args, label, rgb))
    if args.mode in ("order", "both"):
        results.append(check("order_multi", order, args, "两只小牛，再来一只小鸡。",
                             {TAGS[0]: 2, TAGS[2]: 1}))
        results.append(check("order_conflict", order, args, "给我一只红色的小牛。", {}))
    return all(results)


def via_ssh():
    """Send the program on stdin. No file installation or shell profile changes."""
    exe = shutil.which("ssh")
    if os.name == "nt":
        for system in ("Sysnative", "System32"):
            candidate = Path(os.environ["WINDIR"]) / system / "OpenSSH" / "ssh.exe"
            if candidate.is_file():
                exe = str(candidate)
                break
    if not exe:
        raise SystemExit("没有找到 OpenSSH 客户端")
    forwarded = [item for item in sys.argv[1:] if item != "--ssh"]
    command = shlex.join(["python3", "-B", "-", *forwarded])
    return subprocess.run([exe, "-T", "-o", "ConnectTimeout=8", "root@192.168.31.237", command],
                          input=Path(__file__).read_bytes()).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh", action="store_true",
                        help="从本机通过 SSH 在 192.168.31.237 运行，不在服务器保存脚本")
    parser.add_argument("--root", default=ROOT)
    parser.add_argument("--base-url", help="指定后改为测试 OpenAI 兼容服务，地址包含 /v1")
    parser.add_argument("--model", help="服务公开的模型名，省略时查询 /models")
    parser.add_argument("--mode", choices=["both", "vision", "order"], default="both")
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()
    if args.timeout <= 0 or args.max_tokens <= 0 or (args.model and not args.base_url):
        parser.error("超时和 token 上限须为正整数，--model 须与 --base-url 一起使用")
    if args.ssh:
        return via_ssh()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return 0 if run(args) else 1


if __name__ == "__main__":
    sys.exit(main())
