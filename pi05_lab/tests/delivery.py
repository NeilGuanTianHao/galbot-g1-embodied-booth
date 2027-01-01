"""Read live LAB state and, if requested, verify a reversible fixture archive operation."""
from pathlib import Path
import datetime as dt, json, sqlite3, subprocess, sys, time
import httpx

root=Path("/opt/pi05-g1")
store=Path("/data/pi05-g1")
url="http://127.0.0.1:7860/api/v1"
def check(*args):
    return subprocess.check_output(args,text=True).strip()

def snapshot(c):
    def read(path):
        return c.get(path).raise_for_status().json()
    state=read("/system")
    assert not state["error"] and len(state["gpu"])==2
    if state["isolation"]:
        assert not any(v["available"] for v in state["capability"].values())
    jobs=read("/jobs")
    assert not any(x["status"] in ("queued","starting","running","stopping") for x in jobs)
    models=read("/models")
    for m in models:
        assert Path(m["path"]).is_dir()
    ids=["ftcheck02","dual02"]
    comp=read("/compare?ids="+",".join(ids))
    assert [x["metrics"][-1]["step"] for x in comp]==[3,3]
    assert read("/datasets/history-2/quality")["frames"]==366
    assert read("/datasets/fixture1/quality")["frames"]==192
    pkg="e6b7ea540d3b412a8275a1e34fbcb8b0"
    with c.stream("GET",f"/exports/{pkg}/download",headers={"Range":"bytes=0-1023"}) as r:
        assert r.status_code==206 and r.headers["content-range"]=="bytes 0-1023/9400627200" and len(r.read())==1024
    with sqlite3.connect(f"file:{store}/database/lab.sqlite?mode=ro",uri=True) as db:
        assert db.execute("pragma integrity_check").fetchone()[0]=="ok"
        assert db.execute("pragma journal_mode").fetchone()[0]=="wal"
        tables=["datasets","uploads","versions","jobs","experiments","metrics","checkpoints","models","tasks","events","exports"]
        counts={t:db.execute("select count(*) from "+t).fetchone()[0] for t in tables}
        assert counts["jobs"]==len(jobs) and counts["models"]==len(models)
    units={}
    for unit in ("pi05-lab-web","pi05-lab-worker"):
        assert check("systemctl","is-enabled",unit)=="enabled"
        assert check("systemctl","is-active",unit)=="active"
        units[unit]=int(check("systemctl","show","-p","MainPID","--value",unit))
    sock=check("ss","-Hlnt","sport = :7860")
    assert len(sock.splitlines())==1 and sock.split()[3]=="127.0.0.1:7860"
    assert not check("ss","-Hlnt","sport = :7861")
    return dict(timestamp=dt.datetime.now().astimezone().isoformat(),units=units,listener=sock,system=state,counts=counts,
                jobs={j["id"]:j["status"] for j in jobs},models=sorted(m["id"] for m in models),
                compare="PASS",download_range="PASS",sqlite="PASS",policy_port_closed=True)
if __name__=="__main__":
    with httpx.Client(base_url=url,timeout=15,trust_env=False) as c:
        result=snapshot(c)
        target=root/"reports/delivery.json"
        if "--archive-test" in sys.argv:
            key="/models/ftcheck02-3"
            original=c.get(key).raise_for_status().json()
            assert original["fixture"] and not original["archived"]
            def archive(flag):
                c.post(key+"/archive",params={"archived":flag},headers={"X-PI05":"1"}).raise_for_status()
                assert c.get(key).raise_for_status().json()["archived"]==flag
            try: archive(True)
            finally: archive(False)
            result["archive_restore"]="PASS"
            target=root/"reports/before-restart.json"
        if "--after-restart" in sys.argv:
            prev=json.loads((root/"reports/before-restart.json").read_text())
            assert all(prev["units"][k]!=p for k,p in result["units"].items())
            assert all(result[k]==prev[k] for k in ("counts","jobs","models"))
            result["restart_persistence"]="PASS"
        print(result["timestamp"],result["counts"],result["system"]["isolation"])
        if len(sys.argv)>1: target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
