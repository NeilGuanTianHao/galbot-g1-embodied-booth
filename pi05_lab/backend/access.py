"""Single trusted SSH operator until the first administrator enables accounts."""
import hashlib,hmac,secrets
from fastapi import APIRouter,Request,Response,HTTPException
from pydantic import BaseModel,Field
from typing import Literal
from backend.core import *
router=APIRouter(prefix="/access")
COOKIE="lab_session"

def ident(token): return hashlib.sha256(token.encode()).hexdigest()
def derive(password,salt):
    return hashlib.scrypt(password.encode(),salt=bytes.fromhex(salt),n=2**15,r=8,p=1,maxmem=64*2**20).hex()
def public(m): return {k:m[k] for k in ("id","role","enabled")}
def identity(c,request):
    if not c.execute("select 1 from members limit 1").fetchone():
        return dict(id="local",role="admin",local=True)
    s=get(c,"sessions",ident(request.cookies.get(COOKIE,"")),True)
    if s and s["expires"]>now():
        m=get(c,"members",s["member"],True)
        if m and m["enabled"] and m["salt"]==s["version"]: return public(m)
    return dict(id=None,role="guest")

def allowed(request):
    with db() as c: user=identity(c,request)
    request.state.user=user
    path=request.url.path
    if path in ("/api/v1/access/me","/api/v1/access/login","/api/v1/access/logout"): return True
    role=user["role"]
    if role=="admin": return True
    if role=="guest" or path.startswith("/api/v1/access/"): return False
    if path.startswith("/api/v1/runtime"):return role=="trainer"
    if request.method in ("GET","HEAD"):
        return role=="trainer" or not (path.endswith("/download") or "/uploads" in path)
    if path.startswith("/api/v1/studio/"):
        if path.endswith("/builds"): return role=="trainer"
        return role=="reviewer" and path.endswith(("/reviews","/tags"))
    return role=="trainer" and path.startswith(("/api/v1/jobs","/api/v1/models","/api/v1/autoconfig"))

class Login(BaseModel):
    name:str=Field(pattern=r"^[\w.-]{2,40}$")
    password:str=Field(min_length=12,max_length=128)
class Member(BaseModel):
    name:str=Field(pattern=r"^[\w.-]{2,40}$")
    password:str=Field(default="",max_length=128)
    role:Literal["admin","reviewer","viewer","trainer"]
    enabled:bool=True

@router.get("/me")
def me(request:Request): return request.state.user

def session(c,response,m):
    token=secrets.token_urlsafe(40)
    c.execute("delete from sessions where json_extract(doc,'$.expires')<?",(now(),))
    put(c,"sessions",dict(id=ident(token),member=m["id"],expires=now()+43200,version=m["salt"]))
    response.set_cookie(COOKIE,token,httponly=True,samesite="strict",max_age=43200,path="/")
    return public(m)

@router.post("/login")
def login(b:Login,response:Response):
    with db(True) as c:
        m=get(c,"members",b.name,True)
        if m and m.get("until",0)>now(): raise HTTPException(429,"请稍后重试")
        key=derive(b.password,m["salt"] if m else "00"*16)
        if m and m["enabled"] and hmac.compare_digest(key,m["hash"]):
            m.update(fails=0,until=0)
            put(c,"members",m)
            return session(c,response,m)
        if m:
            fails=m.get("fails",0)+1
            put(c,"members",dict(m,fails=fails,until=now()+min(300,2**min(fails,9)) if fails>=5 else 0))
    raise HTTPException(401,"账号或口令错误")

@router.post("/logout")
def logout(request:Request,response:Response):
    with db(True) as c:
        c.execute("delete from sessions where id=?",(ident(request.cookies.get(COOKIE,"")),))
    response.delete_cookie(COOKIE)
    return True

@router.get("/members")
def members():
    with db() as c: return [public(m) for m in rows(c,"members")]

@router.post("/members")
def member(b:Member,request:Request,response:Response):
    with db(True) as c:
        actor=identity(c,request)
        need(actor["role"]=="admin","仅管理员")
        first=actor.get("local")
        old=get(c,"members",b.name,True)
        need(b.name!="local" and (not first or b.role=="admin" and b.enabled),"请先创建管理员，不可使用 local")
        need(b.name!=actor["id"] or (b.enabled and b.role=="admin"),"不可停用自己")
        m=dict(old or {},id=b.name,role=b.role,enabled=b.enabled)
        if not old or b.password:
            need(len(b.password)>=12,"口令至少 12 位")
            salt=secrets.token_hex(16)
            m.update(salt=salt,hash=derive(b.password,salt),fails=0,until=0)
        put(c,"members",m)
        c.execute("delete from sessions where json_extract(doc,'$.member')=?",(b.name,))
        event(c,f'{actor["id"]} · member {b.name} {b.role} enabled={b.enabled}')
        return session(c,response,m) if first or b.name==actor["id"] else public(m)
