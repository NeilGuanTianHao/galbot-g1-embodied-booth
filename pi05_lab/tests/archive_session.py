"""Isolated, CPU-only multi-chunk TAR.GZ and folder API integration test."""
import tempfile, io, json, os, hashlib, tarfile, time, subprocess
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient

def verify():
    with tempfile.TemporaryDirectory(dir="/data/pi05-g1/tmp") as temp:
        os.environ.update(LAB_DATA=temp,JAX_PLATFORMS="cpu",CUDA_VISIBLE_DEVICES="")
        from backend.core import D,P,RAW,PRO,init,read,write
        assert D.resolve()==Path(temp).resolve()
        from backend import api,worker
        worker.T=os.environ['T']  # only the storage root is temporary
        for name in ("logs","uploads","datasets/raw","datasets/processed"):
            (D/name).mkdir(parents=True,exist_ok=True)
        fixture=Path("/data/pi05-g1/datasets/fixtures/synthetic-v1")
        blobs={"g1.json":(fixture/"g1.json").read_bytes()}
        rng=np.random.default_rng(14)
        for i in range(3):
            name=f"e{i}.npz"
            with np.load(fixture/name,allow_pickle=False) as src:
                data=dict(src)
            data["head"]=rng.integers(0,256,size=(64,136,136,3),dtype=np.uint8)
            out=io.BytesIO()
            np.savez(out,**data)
            blobs[name]=out.getvalue()
        archive=io.BytesIO()
        with tarfile.open(fileobj=archive,mode="w:gz") as a:
            for name,data in blobs.items():
                header=tarfile.TarInfo("trial/"+name)
                header.size=len(data)
                a.addfile(header,io.BytesIO(data))
        assert archive.tell()>8*1024**2
        base="/api/v1"
        client=TestClient(api.app,headers={"X-PI05":"1"})
        def get(url): return client.get(base+url).raise_for_status().json()
        def post(url,data=None): return client.post(base+url,json=data).raise_for_status().json()
        def publish(files,version):
            spec={"name":"cpu-fixture","files":[{"name":k,"size":len(v),"sha256":hashlib.sha256(v).hexdigest()} for k,v in files.items()]}
            i=post("/uploads",spec)["id"]
            endpoint="/uploads/"+i
            for j,blob in enumerate(files.values()):
                for offset in range(0,len(blob),8388608):
                    session=post("/uploads",spec)
                    assert session["id"]==i and session["offsets"][j]==offset
                    client.put(base+endpoint+f"/{j}?offset={offset}",content=blob[offset:offset+8388608]).raise_for_status()
            worker.run(post(endpoint+"/complete"))
            assert get(endpoint)["status"]=="published"
            assert get("/datasets/"+i)["version"]==version
            assert client.delete(base+endpoint).status_code==422
            return i
        try:
            key=publish({"test.tar.gz":archive.getvalue()},1)
            path="/datasets/"+key
            worker.run(post(path+"/convert"))
            assert get(path+"/quality")["frames"]==192
            assert client.post(base+path+"/contract",json={"confirmed":True}).status_code==422
            second=publish({"folder/"+n:v for n,v in blobs.items()},2)
            assert key!=second and len(get("/datasets"))==2
            assert (RAW/key/"archives/test.tar.gz").read_bytes()==archive.getvalue()
            for k,v in blobs.items():
                assert (RAW/second/"content/folder"/k).read_bytes()==v
            write(P/"reports/archive-session.json",dict(status="PASS",bytes=archive.tell(),max_chunk=8388608,
                  transport="ASGI TestClient",modes=["tar.gz","folder"],versions=2,cpu_conversion=192,
                  published_delete_blocked=True,fixture_contract_blocked=True))
            print("PASS",archive.tell())
        finally:
            for directory in RAW.rglob("*"):
                if directory.is_dir(): directory.chmod(0o750)
if __name__=="__main__": verify()
