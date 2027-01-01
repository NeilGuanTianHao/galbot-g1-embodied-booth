"""Verify CSV/JSON/JSONL, MP4 and a real v2.1 round trip using test data only."""
import tempfile,json,subprocess,csv
from pathlib import Path
from adapters.convert import convert
from backend.core import P,PRO,D,write,read
with tempfile.TemporaryDirectory(dir=D/"tmp") as t:
    work=Path(t)
    src=work/"raw"
    src.mkdir()
    meta=dict(fps=30,action_names=["x","y"],state_names=["x","y"],episodes=[],fixture=True)
    subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","testsrc2=size=64x64:rate=30:duration=2","-c:v","libx264","-threads","2",str(src/"demo.mp4")],check=True)
    records=[dict(timestamp=i/30,state=[i/50,2.0],actions=[-i/60,1.0]) for i in range(60)]
    write(src/"episode.json",records)
    (src/"episode.jsonl").write_text("\n".join(map(json.dumps,records)))
    with (src/"episode.csv").open("w") as f:
        out=csv.DictWriter(f,fieldnames=records[0].keys());out.writeheader();out.writerows(records)
    for i,kind in enumerate(["csv","json","jsonl"]):
        meta["episodes"].append(dict(id=str(i),file="episode."+kind,videos={"head":"demo.mp4"},task="fixture only",success=None))
    write(src/"g1.json",meta)
    convert(src,work/"one")
    convert(work/"one/lerobot",work/"two")
    assert read(work/"two/quality.json")["frames"]==180
    write(P/"reports/formats.json",dict(status="PASS",frames=180,tests=["CSV","JSON","JSONL","MP4","LeRobot v2.1 reimport"]))
