"""Isolated two-directory import and safety checks using the G1 software fixture."""
import json,os,sys,shutil,tempfile,threading
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import studio_browser as b
import ebp_snapshot as snap

sample=Path(sys.argv[1])
with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    b.INBOX=root/"inbox"
    b.INBOX.mkdir()
    b.STATE=b.INBOX/"test.json"
    b.ROOT=snap.ROOT=root/"ebp"
    b.ROOT.mkdir()
    manual=root/"imports"
    manual.mkdir()
    b.ROOTS={"ebp":b.ROOT,"manual":manual}
    b.DB=sample/"fake.sqlite"
    for name in ("A","B"):
        shutil.copytree(sample/"ebp/fixture/plush",manual/name)
    (manual/"alias").symlink_to(manual/"A",target_is_directory=True)
    def listing():
        return {r["repo"]:r for r in b.handle({"op":"list"})["items"]}
    items=listing()
    assert set(items)=={"A","B"} and all(not r["reason"] for r in items.values()),items
    link=manual/"A/extra"
    link.symlink_to(b.DB)
    assert listing()["A"]["reason"]
    link.unlink()
    hard=root/"external"
    os.link(manual/"A/meta/info.json",hard)
    assert listing()["A"]["reason"]
    hard.unlink()
    ids=[r["id"] for r in items.values()]
    def submit(ids): return b.handle({"op":"import","ids":ids})
    assert "error" in submit(["../outside"]) and "error" in submit(ids*2)
    b.RESERVE=10**20
    assert "error" in submit(ids)
    b.RESERVE=0
    assert submit(ids)["accepted"]==ids and "error" in submit(ids)
    threading.Thread(target=b.consume,daemon=True).start()
    b.work.join()
    for k in ids:
        m=json.loads((b.INBOX/k/"snapshot.json").read_text())
        assert m["source"]=="manual" and m["purpose"]=="unverified"
        assert (b.INBOX/k/"meta/info.json").stat().st_ino!=(manual/m["repo"]/"meta/info.json").stat().st_ino
    assert "error" in submit(ids)
    print("PASS multiple snapshots, reserved space, external link/alias, duplicate rejection, review-only provenance")
