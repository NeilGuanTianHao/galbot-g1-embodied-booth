"""Run the editing checks in a disposable database with synthetic episodes."""
from pathlib import Path
import json,os,sys,tempfile,subprocess,socket,threading,time
import uvicorn

with tempfile.TemporaryDirectory() as tmp:
    os.environ.update(LAB_DATA=tmp,STUDIO_INBOX=str(Path(sys.argv[1]).resolve()))
    from backend.core import db,put,read,D
    from backend.api import app
    assert D==Path(tmp)
    if os.environ.get("STUDIO_TEST_DIST"):
        from fastapi.staticfiles import StaticFiles
        assert app.routes[-1].name=="ui"
        app.routes[-1].app=StaticFiles(directory=os.environ["STUDIO_TEST_DIST"],html=True)
    cap=read(Path(sys.argv[2]))
    assert cap["session"]=="fixture"
    with db(True) as c: put(c,"captures",cap)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        base="http://127.0.0.1:"+str(sock.getsockname()[1])
        server=uvicorn.Server(uvicorn.Config(app,log_level="error"))
        thread=threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
        thread.start()
        try:
            for _ in range(100):
                if server.started: break
                time.sleep(.05)
            assert server.started
            subprocess.run(["/usr/local/bin/node","tests/quick_review.cjs",base],check=True,timeout=90)
        finally:
            server.should_exit=True
            thread.join(5)
