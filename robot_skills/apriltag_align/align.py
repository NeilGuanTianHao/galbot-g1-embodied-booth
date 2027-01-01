"""AprilTag visual docking. Default mode is an offline camera/base simulation."""
import argparse
import getpass
import http.client
import json
import math
import os
import queue
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np


def require(test, message):
    if not test:
        raise ValueError(message)


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def vector(value, size):
    a = np.asarray(value, dtype=float)
    require(a.shape == (size,) and np.isfinite(a).all(), f"Expected finite vector of length {size}")
    return a


class Vision:
    def __init__(self, cfg):
        camera, tag = cfg["camera"], cfg["tag"]
        self.size = tuple(camera["size"])
        self.K = np.asarray(camera["K"], dtype=float)
        self.D = np.asarray(camera["D"], dtype=float).reshape(-1)
        self.T = np.asarray(camera["T_base_camera"], dtype=float)
        require(len(self.size) == 2 and all(type(i) is int and i > 0 for i in self.size), "camera.size")
        require(self.K.shape == (3, 3) and np.isfinite(self.K).all() and
                min(self.K[0, 0], self.K[1, 1]) > 0 and np.allclose(self.K[2], [0,0,1]), "camera.K")
        require(len(self.D) in (4,5,8,12,14) and np.isfinite(self.D).all(), "camera.D")
        require(self.T.shape == (4,4) and np.isfinite(self.T).all() and
                np.allclose(self.T[3], [0,0,0,1]), "camera.T_base_camera")
        R = self.T[:3,:3]
        require(np.allclose(R.T @ R, np.eye(3), atol=1e-5) and abs(np.linalg.det(R)-1)<1e-5, "Invalid rotation")
        self.dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, tag["dictionary"]))
        self.id = tag["id"]
        require(type(self.id) is int and 0 <= self.id < len(self.dictionary.bytesList), "tag.id")
        require(positive(tag["edge_m"]), "tag.edge_m")
        h = tag["edge_m"]/2
        self.obj = np.float64([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]])
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(self.dictionary, params)

    def measure(self, frame, ctl):
        require(frame.shape[:2][::-1] == self.size, "Frame size differs from calibration")
        corners, ids, _ = self.det.detectMarkers(frame)
        hits = [] if ids is None else np.flatnonzero(ids.ravel() == self.id)
        require(len(hits) == 1, "Target missing or duplicated")
        uv = np.float64(corners[hits[0]].reshape(4,2))
        ok, r, t = cv2.solvePnP(self.obj, uv, self.K, self.D, flags=cv2.SOLVEPNP_ITERATIVE)
        require(ok, "PnP failed")
        R = cv2.Rodrigues(r)[0]
        require(np.min((self.obj @ R.T + t.ravel())[:,2]) > 0 and R[:,2] @ t.ravel() < 0, "Invalid tag face")
        pixels = cv2.projectPoints(self.obj, r, t, self.K, self.D)[0].reshape(4,2)
        rms = np.sqrt(np.mean(np.sum((pixels-uv)**2, axis=1)))
        require(rms <= ctl["max_rms_px"], "High reprojection error")
        center = self.T[:3,:3] @ t.ravel() + self.T[:3,3]
        normal = self.T[:3,:3] @ R[:,2]
        require(abs(normal[2]) <= math.sin(math.radians(ctl["max_normal_tilt_deg"])), "Tag not vertical")
        n = normal[:2] / np.linalg.norm(normal[:2])
        goal = center[:2] + ctl["standoff_m"] * n
        err = vector([*goal, math.atan2(-n[1], -n[0])], 3)
        require(np.linalg.norm(goal) <= ctl["max_approach_m"], "Outside local alignment region")
        return err, {"center_px": uv.mean(axis=0).tolist(), "corners_px": uv.tolist(),
                     "rvec": r.ravel().tolist(), "tvec_m": t.ravel().tolist(), "rms_px": float(rms)}


class Camera:
    def __init__(self, url):
        self.frames = queue.Queue(maxsize=1)
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.read, args=(url,), daemon=True)
        self.thread.start()

    def read(self, url):
        cap = None
        try:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000,
                                                        cv2.CAP_PROP_READ_TIMEOUT_MSEC, 1500])
            while not self.done.is_set():
                ok, img = cap.read()
                if not ok:
                    break
                sample = time.monotonic(), img
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    pass
                self.frames.put_nowait(sample)
        finally:
            if cap is not None:
                cap.release()
            self.done.set()

    def next(self, timeout):
        sample = self.frames.get(timeout=timeout)
        require(not self.done.is_set(), "Stream closed")
        return sample

    def close(self):
        self.done.set()
        self.thread.join(timeout=2)


def lookup(data, path):
    for key in path:
        data = data[key]
    return data


def render_template(data, values):
    if isinstance(data, dict):
        return {k: render_template(v, values) for k,v in data.items()}
    if isinstance(data, list):
        return [render_template(v, values) for v in data]
    if isinstance(data, str) and data.startswith("$"):
        return values[data[1:]]
    return data


class Bridge:
    def __init__(self, cfg):
        self.cfg = cfg
        self.url = urlsplit(cfg["url"])
        require(self.url.scheme in ("http","https") and self.url.hostname and not self.url.username
                and self.url.path in ("","/") and not self.url.query and not self.url.fragment, "bridge.url")
        require(positive(cfg["timeout_s"]) and positive(cfg["deadman_s"]), "Set transport timeout and verified bridge deadman")
        self.jog = None
        require(isinstance(cfg["jog_path"], list) and cfg["jog_path"], "Set jog_path")
        self.axes = np.asarray(cfg["wire_axes"], dtype=float)
        require(self.axes.shape == (3,3) and np.isfinite(self.axes).all()
                and np.all((self.axes != 0).sum(axis=0)==1) and np.all((self.axes != 0).sum(axis=1)==1), "wire_axes")
        for name in ("begin","velocity","stop","estop"):
            op = cfg["operations"][name]
            require(op["method"] in ("POST","PUT","PATCH","DELETE","GET") and
                    op["path"].startswith("/") and not op["path"].startswith("//"), name+" method/path")
            require(isinstance(op["ack"], dict) and isinstance(op["ack"].get("path"),list)
                    and "equals" in op["ack"], name+" needs response predicate")
            allowed = {} if name in ("begin","estop") else {"jog":1}
            if name == "velocity":
                allowed.update(x=0,y=0,w=0)
                body = json.dumps(op["body"])
                require(all(json.dumps("$"+k) in body for k in allowed), "velocity requires all four placeholders")
            render_template(op["body"], allowed)
        self.key = os.getenv("G1_BRIDGE_KEY") or getpass.getpass("Bridge key: ")
        require(bool(self.key), "Missing credential")

    def request(self, name, **values):
        op = self.cfg["operations"][name]
        body = render_template(op["body"], values)
        kind = http.client.HTTPSConnection if self.url.scheme=="https" else http.client.HTTPConnection
        conn = kind(self.url.hostname, self.url.port, timeout=self.cfg["timeout_s"])
        try:
            conn.request(op["method"],op["path"],body=None if body is None else json.dumps(body,allow_nan=False),
                         headers={"X-Bridge-Key":self.key,"Content-Type":"application/json"})
            res = conn.getresponse()
            require(200 <= res.status < 300, f"{name}: HTTP {res.status}")
            raw = res.read(65537)
            require(len(raw)<=65536, "Response too large")
            data = json.loads(raw) if raw else None
            ack = op["ack"]
            value = lookup(data,ack["path"])
            require(type(value) is type(ack["equals"]) and value==ack["equals"], name+" not acknowledged")
            return data
        finally:
            conn.close()

    def begin(self):
        data = self.request("begin")
        self.jog = lookup(data,self.cfg["jog_path"])
        require(type(self.jog) in (int,str) and self.jog != "", "Invalid jog ID")

    def velocity(self, v):
        x,y,w = self.axes @ v
        self.request("velocity",jog=self.jog,x=x,y=y,w=w)

    def stop(self):
        self.request("stop",jog=self.jog)

    def estop(self):
        self.request("estop")


def run(cfg, camera, bridge, observe=False):
    ctl = cfg["control"]
    vision = Vision(cfg)
    gain,limit,tol = [vector(ctl[k],3) for k in ("gain","limit","tolerance")]
    require(all((a>0).all() for a in (gain,limit,tol)), "Control vectors must be positive")
    for k in ("standoff_m","max_seconds","max_frame_age_s","min_period_s","max_rms_px","max_approach_m","max_normal_tilt_deg"):
        require(positive(ctl[k]),k)
    require(ctl["max_normal_tilt_deg"] < 90, "Require a vertical target")
    for k in ("max_steps","stable_frames"):
        require(type(ctl[k]) is int and ctl[k]>0,k)
    deadline = time.monotonic()+ctl["max_seconds"]
    active = False
    stable = 0
    acquired = 0
    try:
        for step in range(ctl["max_steps"]):
            stamp, frame = camera.next(ctl["max_frame_age_s"])
            err, obs = vision.measure(frame,ctl)
            if step==0 or observe:
                print(json.dumps(dict(obs,error=err.tolist()),ensure_ascii=False))
            if observe:
                return
            now = time.monotonic()
            require(now-stamp <= ctl["max_frame_age_s"] and now < deadline,"Stale frame or timeout")
            if not active:
                acquired += 1
                if acquired < ctl["stable_frames"]:
                    continue
                active = True  # begin may succeed even if its response is lost
                bridge.begin()
                continue  # obtain another measurement before the first command
            inside = np.abs(err)<=tol
            stable = stable+1 if inside.all() else 0
            if stable >= ctl["stable_frames"]:
                bridge.stop()
                active = False
                print("ALIGNED",step,err.tolist())
                return
            command = np.clip(err*gain,-limit,limit)
            command[inside] = 0
            bridge.velocity(command)
            if not isinstance(camera,Simulation):
                time.sleep(ctl["min_period_s"])
        raise TimeoutError("Step limit")
    except BaseException:
        if active:
            try:
                bridge.estop()
            except Exception as exc:
                raise RuntimeError("Emergency stop not acknowledged. Use physical E-stop.") from exc
        raise


class Simulation:
    """Synthetic pinhole camera and planar omnidirectional base; no I/O."""
    def __init__(self,cfg):
        self.vision = Vision(cfg)
        self.marker = cv2.aruco.generateImageMarker(self.vision.dictionary,self.vision.id,240)
        self.pose = np.array([0.,0.,0.])
        self.dt = cfg["control"]["min_period_s"]
        self.stopped = False

    def next(self,timeout):
        x,y,yaw = self.pose
        cs,sn = math.cos(yaw),math.sin(yaw)
        points = self.vision.obj
        world = np.column_stack((np.full(4,1.25),0.10-points[:,0],points[:,1]))
        relative = (world-[x,y,0]) @ np.array([[cs,-sn,0],[sn,cs,0],[0,0,1]])
        camera = relative @ self.vision.T[:3,:3]
        pixels = camera @ self.vision.K.T
        dest = np.float32(pixels[:,:2]/pixels[:,2:])
        H = cv2.getPerspectiveTransform(np.float32([[0,0],[239,0],[239,239],[0,239]]),dest)
        return time.monotonic(), cv2.warpPerspective(self.marker,H,self.vision.size,borderValue=255)

    def begin(self):
        pass

    def velocity(self,v):
        cs,sn = math.cos(self.pose[2]),math.sin(self.pose[2])
        self.pose += self.dt*np.array([cs*v[0]-sn*v[1],sn*v[0]+cs*v[1],v[2]])

    def stop(self):
        self.stopped = True

    def estop(self):
        self.stopped = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["sim","observe","live"],default="sim",nargs="?")
    parser.add_argument("--config",type=Path)
    args = parser.parse_args()
    default = "simulation.json" if args.mode=="sim" else "site.json"
    path = args.config or Path(__file__).with_name(default)
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    if args.mode=="sim":
        sim = Simulation(cfg)
        run(cfg,sim,sim)
        return
    require(not cfg.get("simulation_only"), "Use field calibration")
    def missing(obj,path):
        if isinstance(obj,dict):
            for key,val in obj.items():
                if key=="body": continue
                missing(val,path+"."+key)
        elif obj is None:
            raise ValueError("TODO: "+path)
    for section in ("camera","tag","control"):
        missing(cfg[section],section)
    bridge = None
    if args.mode=="live":
        bridge = Bridge(cfg["bridge"])
        require(positive(cfg["control"]["min_period_s"]) and
                cfg["control"]["min_period_s"] + cfg["bridge"]["timeout_s"] < cfg["bridge"]["deadman_s"],
                "Command period and HTTP timeout must fit the measured watchdog interval")
        require(input("现场确认目标、净空、急停和控制权后输入 MOVE: ")=="MOVE","Cancelled")
    camera = Camera(cfg["camera"]["url"])
    try:
        run(cfg,camera,bridge,args.mode=="observe")
    finally:
        camera.close()


if __name__=="__main__":
    main()
