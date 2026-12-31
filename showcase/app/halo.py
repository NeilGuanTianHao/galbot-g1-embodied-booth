"""HALO only submits read-only observation requests. No robot adapter dependency."""
import asyncio
import json
import re
import sqlite3
from typing import Literal
from uuid import UUID, uuid4

import httpx
from fastapi import HTTPException, Request, Response
from pydantic import BaseModel, Field

TOYS = {"蓝色小牛": "blue cow", "蓝牛": "blue cow", "红色小老虎": "red tiger", "红色老虎": "red tiger",
        "红老虎": "red tiger", "黄色小鸡": "yellow chick", "黄小鸡": "yellow chick",
        "blue cow": "blue cow", "yellow chick": "yellow chick", "red tiger": "red tiger"}
NUM = dict(zip("一二两三四五12345", [1,2,2,3,4,5,1,2,3,4,5]))
NUM.update({"one":1,"two":2,"three":3,"four":4,"five":5,"a":1})
ITEM = re.compile(r"("+"|".join(NUM)+r")\s*(?:只|个)?\s*("+"|".join(TOYS)+r")(?:s\b)?")

def parse(text):
    text = re.sub(r"(?<![a-zA-Z])SIL(?![a-zA-Z])"," ",text)
    s = re.sub(r"[，,。.!！]+", " ", text.lower()).strip()
    s = re.sub(r"^(?:小盖\s*)?(?:请)?(?:帮我拿|给我|我要|来|拿)|^(?:please )?(?:bring me |give me |i want )", "", s).strip()
    items=[]
    for part in re.split(r"\s*(?:和|还有|、|\band\b)\s*",s):
        m=ITEM.fullmatch(part)
        if not m:return []
        items.extend([TOYS[m[2]]] * NUM[m[1]])
    return items if len(items)<=5 else []

class Turn(BaseModel):
    id: UUID
    text: str = Field(min_length=1,max_length=500)
    source: Literal["replay","live","mock"]="replay"

async def remote(path, **kw):
    async with httpx.AsyncClient(timeout=430, trust_env=False) as client:
        try:
            r=await client.post("http://127.0.0.1:18101/"+path,**kw)
            r.raise_for_status()
            return r
        except httpx.HTTPError as exc:
            raise HTTPException(503,"小盖服务不可用或只读检查未通过") from exc

def install(api,directory):
    path=directory/"halo.sqlite3"
    def db():
        return sqlite3.connect(path)
    with db() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS turns(id TEXT PRIMARY KEY,doc TEXT)")
        for key,raw in conn.execute("select * from turns").fetchall():
            d=json.loads(raw)
            if d["status"]=="running":
                d["status"]="interrupted"
                conn.execute("update turns set doc=? where id=?",(json.dumps(d),key))
    mode=False
    presenting=False
    camera="all"
    voice=""
    @api.post("/halo/voice")
    async def voice_state(value:Literal["ASR","TTS",""]):
        nonlocal voice
        voice=value
        return {"voice":voice}

    @api.post("/halo/display")
    async def present(predictions:bool=None,view:Literal["all","stereo","left_arm","right_arm"]=None):
        nonlocal presenting,camera
        if predictions is not None:presenting=predictions
        if view is not None:camera=view
        return await snapshot()

    lock=asyncio.Lock()

    def get(key=None):
        with db() as con:
            r=con.execute("select doc from turns where id=?",(str(key),)) if key else con.execute("select doc from turns order by rowid desc limit 1")
            row=r.fetchone()
            return json.loads(row[0]) if row else None

    def save(d):
        with db() as con:
            con.execute("insert into turns values(?,?) on conflict(id) do update set doc=excluded.doc",(d["id"],json.dumps(d)))
        return d

    @api.get("/halo")
    async def snapshot():
        return dict(auto=mode,turn=get(),presenting=presenting,camera=camera,voice=voice)

    @api.get("/halo/history")
    async def history():
        with db() as con:
            return [json.loads(r[0]) for r in con.execute("select doc from turns order by rowid desc limit 50")]

    @api.post("/halo/mode")
    async def switch(auto:bool):
        nonlocal mode
        mode=auto
        return await snapshot()

    @api.post("/halo/asr")
    async def asr(request:Request):
        return (await remote("api/transcribe",content=await request.body())).json()

    @api.post("/halo/speak")
    async def speak(body:Turn):
        r=await remote("api/realtime-speech",json={"text":body.text[:240]})
        return Response(r.content,media_type="audio/wav")

    async def execute(d):
        for item in d["items"]:
            for skill in ("GRASP","PUT"):
                if get(d["id"])["status"]!="running":return get(d["id"])
                check=dict(id=str(uuid4()),toy=item,skill=skill,source=d["source"])
                d["active"]=check
                save(d)
                try:
                    if d["source"]=="mock":
                        await asyncio.sleep(.6)
                        result=check
                    else:
                        result=(await remote("halo/check",json=check)).json()
                        if not all(result.get(k)==v for k,v in check.items()) or result.get("shape")!=[50,8] or result.get("frames",0)<1:
                            raise ValueError
                except (HTTPException,ValueError):
                    if get(d["id"])["status"]!="running":return get(d["id"])
                    d.update(status="failed",reply="只读测试失败，检查服务与输入。")
                    return save(d)
                if get(d["id"])["status"]!="running":return get(d["id"])
                d["results"].append(result)
                d["active"]=None
                save(d)
        d.update(status="complete",reply="模拟流程结束，未执行动作。" if d["source"]=="mock" else "预测结束，未执行动作。")
        return save(d)

    @api.post("/halo/turn")
    async def turn(body:Turn):
        nonlocal presenting
        async with lock:
            if old:=get(body.id):return old
            if (get() or {}).get("status") in ("pending","running"):raise HTTPException(409,"请先处理当前任务")
            presenting=True
            items=parse(body.text)
            d=dict(created=__import__("time").time(),id=str(body.id),task=str(uuid4()),text=body.text,source=body.source,items=items,results=[],active=None)
            if not items:
                d.update(status="clarify",reply="请明确商品与数量，例如一个蓝色小牛。")
                if not re.search(r"牛|虎|鸡|拿|换|取消|不要|cow|tiger|chick|bring|order",body.text,re.I):
                    try:
                        chat=(await remote("api/chat",json={"text":body.text})).json()
                        d.update(reply=chat["text"],sources=chat["sources"],status="chat")
                    except HTTPException:d.update(status="failed",reply="对话服务离线，未提交。")
                return save(d)
            d.update(status="pending",reply="请确认订单，当前仅供演示。")
            if mode and body.source in ("mock","replay"):
                d.update(status="running",reply="自动确认，仅供演示。")
            save(d)
        return await execute(d) if d["status"]=="running" else d

    @api.post("/halo/{key}/{action}")
    async def change(key:UUID,action:Literal["confirm","cancel"]):
        d=get(key)
        if not d:raise HTTPException(404)
        if action=="cancel" and d["status"] in ("running","pending"):
            d.update(status="cancelled",reply="任务已取消。")
            save(d)
            if d["active"] and d["source"]!="mock":
                await remote("halo/cancel/"+d["active"]["id"])
            return d
        if action=="confirm" and d["status"]=="pending":
            d.update(status="running",reply="已确认，仅供演示。")
            save(d)
            return await execute(d)
        return d

    async def sync_desk_locked_order(receipt: dict):
        """将桌前权威锁单同步写入 HALO 双屏 turns 表（mock 模拟状态，不执行物理动作）。"""
        nonlocal presenting
        async with lock:
            presenting = True
            flat_items = []
            for line in receipt["mapped_items"]:
                flat_items.extend([line["halo_toy"]] * int(line["quantity"]))
            desc = "、".join(f"{x['quantity']}只{x['toy_tag']}" for x in receipt["items"])
            d = dict(
                created=__import__("time").time(),
                id=str(uuid4()),
                task=receipt["order_id"],
                submission_id=receipt["submission_id"],
                draft_id=receipt["draft_id"],
                revision=receipt["revision"],
                text=f"[桌前确认] {desc}",
                source="mock",
                items=flat_items,
                results=[],
                active=None,
                status="pending",
                reply=f"桌前订单已锁单（{receipt['order_id']}，模拟模式待执行）。",
            )
            return save(d)

    from .desk_orders import install_desk_orders
    install_desk_orders(api, directory, on_order_locked=sync_desk_locked_order)


