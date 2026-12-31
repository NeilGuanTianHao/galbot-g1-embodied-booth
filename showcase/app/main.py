import asyncio
import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from PIL import Image, ImageOps

from .__main__ import create_robot
from .conversation import ASR, TTS, SpeechFeed, VoiceStatus
from .mock_conversation import Playback
from .trace import Showcase
from .engine import DemoEngine, ROOT
from .language_io import LanguageUpdate
from .models import Camera, Demo, Product, Scenario

DIST = ROOT / "frontend/dist"
MAX_IMAGE = 3 * 1024 * 1024
ALLOWED = {f"http://{host}:{port}" for port in (5173, 8765, 8766) for host in ("127.0.0.1", "localhost")}


def _origin_allowed(origin: str | None) -> bool:
    if not origin or origin in ALLOWED:
        return True
    if os.getenv("SHOWCASE_ALLOW_LAN", "1").strip().lower() in ("1", "true", "yes"):
        # Allow LAN / private IPv4 browser origins for multi-screen display & server deployment
        import re
        if re.match(r"^https?://(127\.0\.0\.1|localhost|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+)(:\d+)?$", origin):
            return True
    return False


def mode_guard():
    if os.getenv("ROBOT_MODE", "mock") != "mock":
        raise HTTPException(403, "Mock only")


def create_app(directory=None, *, speech_feed: SpeechFeed | None = None):
    robot = create_robot()
    directory = Path(directory or os.getenv("SHOWCASE_DATA", ROOT / "data"))
    uploads = directory / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)

    async def consume_speech(feed):
        # The adapter supplies only typed public observations. No audio or model internals.
        try:
            async for event in feed.events:
                if not isinstance(event, (ASR, TTS, VoiceStatus)):
                    engine.observe(VoiceStatus(status="ERROR"), mock=feed.mock)
                    continue
                try:
                    engine.observe(event, mock=feed.mock)
                except ValueError:
                    engine.observe(VoiceStatus(status="ERROR"), mock=feed.mock)
        except (OSError, EOFError, asyncio.TimeoutError, ValueError):
            engine.observe(VoiceStatus(status="ERROR"), mock=feed.mock)
        else:
            if engine.conversation.state["status"] != "IDLE":
                engine.observe(VoiceStatus(status="ERROR"), mock=feed.mock)

    @asynccontextmanager
    async def lifespan(app):
        nonlocal engine
        engine = DemoEngine(directory, robot, external_speech=speech_feed is not None)
        reader = asyncio.create_task(consume_speech(speech_feed)) if speech_feed is not None else None
        try:
            yield
        finally:
            if reader:
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
            engine.close()

    engine: DemoEngine | None = None
    app = FastAPI(lifespan=lifespan, redoc_url=None, docs_url=None)
    allow_lan = os.getenv("SHOWCASE_ALLOW_LAN", "1").strip().lower() in ("1", "true", "yes")
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["*"] if allow_lan else ["127.0.0.1", "localhost", "testserver"],
    )
    api = APIRouter(prefix="/api/v1")
    demo = APIRouter(prefix="/demo", dependencies=[Depends(mode_guard)])

    @app.middleware("http")
    async def local_only(request, call_next):
        if not _origin_allowed(request.headers.get("origin")):
            return JSONResponse({"detail": "Local or LAN origin required"}, 403)
        if request.method in ("POST", "PUT"):
            length = request.headers.get("content-length", "")
            if not length.isdigit() or int(length) > MAX_IMAGE + 65536:
                return JSONResponse({"detail": "Request too large"}, 413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.url.path == "/scripts":
            response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self' http: ws: wss:; frame-ancestors 'none'"
        else:
            response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self' ws: wss: http://127.0.0.1:* http://localhost:*; media-src 'self' blob:; frame-ancestors 'none'"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"detail": "Invalid input · 请检查商品、数量与字段格式"}, 422)

    @api.get("/health")
    async def health():
        return dict(service="galbot-showcase", status="ok", **robot.status())

    @api.get("/state/snapshot")
    async def snapshot():
        return engine.snapshot()

    @api.get("/orders/current")
    async def current():
        return engine.m["order"]

    @api.get("/orders/history")
    async def history():
        return [json.loads(r[0]) for r in engine.db.execute("SELECT data FROM orders ORDER BY rowid DESC")]

    @api.get("/events")
    async def events(limit: int = Query(200, ge=1), before: int = Query(2**63-1, le=2**63-1)):
        rows = engine.db.execute("SELECT data FROM events WHERE seq < ? ORDER BY seq DESC LIMIT ?", (before, limit))
        return [json.loads(r[0]) for r in rows]

    def find(key, cameras=False):
        if cameras:
            obj = next((c for c in engine.data["cameras"] if c["id"] == key), None)
        else:
            obj = engine.catalog.get(key)
        if not obj:
            raise HTTPException(404, "Unknown ID")
        return obj

    @api.get("/config/items")
    async def items():
        return engine.data["items"]

    @api.put("/config/items/{item_id}")
    async def edit_item(item_id: str, product: Product):
        item = find(item_id)
        item.update(product.model_dump())
        engine.emit("ITEM_UPDATED", "Item updated", "商品已更新")
        return item

    @api.post("/config/items/{item_id}/image")
    async def upload(item_id: str, file: UploadFile):
        item = find(item_id)
        raw = await file.read(MAX_IMAGE+1)
        if len(raw) > MAX_IMAGE:
            raise HTTPException(413, "Max 3 MiB")
        name = uuid4().hex + ".png"
        try:
            with Image.open(io.BytesIO(raw), formats=["PNG", "JPEG", "WEBP"]) as image:
                if image.width*image.height > 12000000 or image.get_format_mimetype() != file.content_type:
                    raise ValueError()
                image.thumbnail((1024, 1024))
                clean = ImageOps.exif_transpose(image).convert("RGBA")
                clean.info.clear()
                clean.save(uploads / name)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            raise HTTPException(422, "Invalid image · JPEG / PNG / WebP only")
        item["image"] = "/uploads/" + name
        engine.emit("IMAGE_UPDATED", "Image updated", "图片已更新")
        return item

    @api.get("/config/cameras")
    async def cameras():
        return engine.snapshot()["cameras"]

    @api.put("/config/cameras/{camera_id}")
    async def edit_camera(camera_id: str, settings: Camera):
        cam = find(camera_id, True)
        cam.update(settings.model_dump(exclude={"clear", "endpoint"}))
        if settings.clear or settings.endpoint:
            cam["endpoint"] = "" if settings.clear else settings.endpoint
        engine.emit("CAMERA_UPDATED", "Camera settings saved", "配置已保存")
        return await cameras()

    @api.post("/config/cameras/{camera_id}/select")
    async def select(camera_id: str):
        if not find(camera_id, True)["enabled"]:
            raise HTTPException(409, "Camera disabled")
        engine.data["camera"] = camera_id
        engine.emit("CAMERA_SELECTED", "Camera selected", "已切换摄像头")
        return engine.snapshot()

    @api.post("/live/sync")
    async def live_sync(body: dict):
        return engine.sync_live(body)

    bms_cache: dict = {"ts": 0.0, "data": {"ok": False, "online": False, "battery_level": None, "charging": None}}

    @api.get("/robot/bms")
    async def robot_bms():
        import time as _time
        import urllib.request as _ureq
        now_t = _time.monotonic()
        if now_t - bms_cache["ts"] < 3.5:
            return bms_cache["data"]
        robot_ip = os.getenv("G1_ROBOT_IP", "192.168.31.167").strip()
        bridge_url = f"http://{robot_ip}:8799/status"

        def _fetch():
            with _ureq.urlopen(bridge_url, timeout=1.5) as r:
                return json.loads(r.read().decode("utf-8", "ignore"))

        try:
            st = await asyncio.to_thread(_fetch)
            lvl = st.get("battery_level")
            chg = st.get("charging_status")
            data = {
                "ok": True,
                "online": True,
                "battery_level": round(float(lvl), 1) if lvl is not None else None,
                "charging": chg,
            }
        except Exception:
            data = {"ok": False, "online": False, "battery_level": None, "charging": None}
        bms_cache["ts"] = now_t
        bms_cache["data"] = data
        return data

    def require_demo_voice():
        if speech_feed is not None:
            raise HTTPException(409, "Speech feed owns the conversation")

    @demo.post("/conversation/events")
    async def conversation_event(observation: ASR | TTS | VoiceStatus):
        """Local mock injection. Only explicit transcript or submitted TTS text is accepted."""
        require_demo_voice()
        try:
            engine.observe(observation)
        except ValueError as exc:
            raise HTTPException(409, str(exc))
        return engine.snapshot()["conversation"]

    @demo.post("/conversation/play")
    async def play_conversation(options: Playback):
        require_demo_voice()
        if engine.m["status"] == "RUNNING":
            raise HTTPException(409, "Stop or resume the current demo first")
        engine.play(options)
        return {"scenario": options.scenario, "source": "mock"}

    @demo.post("/conversation/stop")
    async def stop_conversation():
        require_demo_voice()
        engine.stop_playback()
        engine.observe(VoiceStatus(status="IDLE"))
        return engine.snapshot()["conversation"]

    @demo.post("/language-io")
    async def mock_language_event(update: LanguageUpdate):
        """Inject an explicit mock ASR/TTS observation without touching the mission."""
        require_demo_voice()
        engine.update_language(update)
        return engine.snapshot()

    @demo.post("/orders")
    async def start(order: Demo):
        if engine.active:
            raise HTTPException(409, "Stop or resume the current demo first")
        try:
            engine.start(order)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        return engine.snapshot()

    @demo.post("/intelligence")
    async def intelligence(options: Showcase):
        require_demo_voice()
        if engine.active:
            raise HTTPException(409, "Stop or resume the current demo first")
        try:
            engine.start(options.demo(), scenario=options.scenario)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        return engine.snapshot()

    @demo.post("/scenarios/single")
    async def single(options: Scenario = Scenario()):
        return await start(Demo(items=[dict(item_id="ITEM_01", quantity=1)], **options.model_dump()))

    @demo.post("/scenarios/multi")
    async def multi(options: Scenario = Scenario()):
        return await start(Demo(items=[dict(item_id="ITEM_01", quantity=2),
                                       dict(item_id="ITEM_02", quantity=1)], **options.model_dump()))

    @demo.post("/stop")
    async def stop():
        engine.stop()
        return engine.snapshot()

    @demo.post("/reset")
    async def reset():
        engine.stop(reset=True)
        return engine.snapshot()

    @demo.post("/resume")
    async def resume():
        if not engine.m["fault"]:
            raise HTTPException(409, "No fault to recover")
        engine.resume()
        return engine.snapshot()

    @app.websocket("/ws/v1/events")
    async def subscribe(ws: WebSocket, role: str = "operator"):
        if not _origin_allowed(ws.headers.get("origin")):
            return await ws.close(code=1008)
        await ws.accept()
        queue = asyncio.Queue(64)
        engine.clients[queue] = role
        if role == "display":
            engine.emit("DISPLAY_CONNECTED", "Display connected", "展示屏已连接")

        async def send():
            while True:
                data = await queue.get()
                if data is None:
                    return await ws.close(code=1012)
                await ws.send_text(data)

        async def receive():
            while (await ws.receive())["type"] != "websocket.disconnect":
                pass

        tasks = [asyncio.create_task(send()), asyncio.create_task(receive())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            engine.clients.pop(queue, None)
            for task in tasks:
                task.cancel()
            if role == "display":
                engine.emit("DISPLAY_DISCONNECTED", "Display disconnected", "展示屏已断开")
            await asyncio.gather(*tasks, return_exceptions=True)

    @app.websocket("/ws/v1/g1video")
    async def g1_video_relay(ws: WebSocket):
        if not _origin_allowed(ws.headers.get("origin")):
            return await ws.close(code=1008)
        await ws.accept()
        import websockets
        upstream_url = os.getenv("G1_VIDEO_WS_URL", f"ws://127.0.0.1:{os.getenv('G1_VIDEO_PORT', '18104')}/g1")
        try:
            async with websockets.connect(upstream_url, max_size=8 * 1024 * 1024, open_timeout=3.0, close_timeout=1.0) as up:
                async def c2u():
                    while True:
                        msg = await ws.receive()
                        if msg.get("type") == "websocket.disconnect":
                            break
                        if msg.get("text") is not None:
                            await up.send(msg["text"])
                        elif msg.get("bytes") is not None:
                            await up.send(msg["bytes"])

                async def u2c():
                    async for payload in up:
                        if isinstance(payload, bytes):
                            await ws.send_bytes(payload)
                        else:
                            await ws.send_text(payload)

                tasks = [asyncio.create_task(c2u()), asyncio.create_task(u2c())]
                try:
                    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for t in tasks:
                        t.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        except (WebSocketDisconnect, OSError, Exception):
            try:
                await ws.close()
            except Exception:
                pass

    from .halo import install
    install(api, directory)
    from .reception_bridge import install_reception
    install_reception(api)
    from .scripts_hub import install_scripts_hub
    install_scripts_hub(api, app)
    api.include_router(demo)
    app.include_router(api)
    app.mount("/uploads", StaticFiles(directory=uploads))
    app.mount("/brand", StaticFiles(directory=DIST / "brand", check_dir=False))
    app.mount("/assets", StaticFiles(directory=DIST / "assets", check_dir=False))

    @app.get("/")
    @app.get("/display")
    @app.get("/operator")
    async def frontend():
        return FileResponse(
            DIST / "index.html",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    return app


