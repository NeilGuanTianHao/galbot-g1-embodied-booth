"""Idempotent vocabulary migration. Historical revisions keep literal names and masks."""
from backend.core import db,rows,get,put,event

PRESETS=[
    ("Left Hand · Blue Cow","left","Grasp the blue cow with the left hand."),
    ("Right Hand · Red Tiger","right","Grasp the red tiger with the right hand."),
    ("Right Hand · Plush Toy","right","Grasp the plush toy with the right hand."),
    ("Right Hand · Place Doll","right","Place the doll with the right hand."),
    ("Left Hand · Place Doll","left","Place the doll with the left hand."),
]

def initialize():
    with db(True) as c:
        if get(c,"tags","preset-1",True): return
        for t in rows(c,"tags",-1):
            put(c,"tags",dict(t,enabled=False))
        for index,(name,side,task) in enumerate(PRESETS,1):
            mask=[side+"_arm",side+"_gripper"]
            put(c,"tags",dict(id=f"preset-{index}",name=name,task=task,category="G1",enabled=True,
                              state=mask,actions=mask,rev=1,position=index))
        event(c,"Data Studio · five G1 tag presets initialized")

def active(c):
    return sorted([t for t in rows(c,"tags",-1) if t["enabled"]],key=lambda t:(t.get("position",100),t["created"]))
