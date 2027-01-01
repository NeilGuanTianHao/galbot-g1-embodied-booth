import io,tarfile,zipfile,os
from pathlib import Path
import pytest
from backend.upload import valid,unpack,verify_file
from backend.core import get,put,db,rows
from backend.worker import capacity

@pytest.mark.parametrize("name",["../a.json","a/../x.json","/etc/a.json","a//x.json",r"a\b.csv","c:/data.json","x.py","x.sh",".hidden/file.exe","x.json\x00","bad.py.zip.exe"])
def test_names(name):
    with pytest.raises(ValueError): valid(name)
@pytest.mark.parametrize("name",["a.json","x.jsonl","data/a.parquet","a.tar.gz","a.zip","demo.mp4","demo.npz","demo.csv"])
def test_supported(name):
    assert valid(name)==name
def test_tar(tmp_path):
    p=tmp_path/"a.tar.gz"
    with tarfile.open(p,"w:gz") as ar:
        f=tarfile.TarInfo("./data/demo.json"); f.size=2
        ar.addfile(f,io.BytesIO(b"{}"))
    unpack(p,tmp_path,[1000])
    assert (tmp_path/"data/demo.json").read_bytes()==b"{}"
    with pytest.raises(FileExistsError): unpack(p,tmp_path,[1000])
def test_tar_link(tmp_path):
    p=tmp_path/"a.tar.gz"
    with tarfile.open(p,"w:gz") as ar:
        f=tarfile.TarInfo("data.json");f.type=tarfile.SYMTYPE;f.linkname="/etc/hosts"
        ar.addfile(f)
    with pytest.raises(ValueError): unpack(p,tmp_path,[1000])
def test_zip_limit(tmp_path):
    p=tmp_path/"a.zip"
    with zipfile.ZipFile(p,"w",compression=zipfile.ZIP_DEFLATED) as z: z.writestr("large.csv",b"A"*8192)
    with pytest.raises(ValueError): unpack(p,tmp_path,[512])
def test_zip_link(tmp_path):
    p=tmp_path/"a.zip"
    with zipfile.ZipFile(p,"w") as z:
        i=zipfile.ZipInfo("bad.json")
        i.external_attr=0o120777 << 16
        z.writestr(i,"/etc/hosts")
    with pytest.raises(ValueError): unpack(p,tmp_path,[512])
def test_nested(tmp_path):
    p=tmp_path/"a.zip"
    with zipfile.ZipFile(p,"w") as z: z.writestr("second.zip",b"1234")
    with pytest.raises(ValueError): unpack(p,tmp_path,[512])
def test_bad_video(tmp_path):
    p=tmp_path/"fake.mp4";p.write_bytes(b"fake")
    with pytest.raises(ValueError): verify_file(p,p.name)
def test_dataset():
    with db() as c:
        v=get(c,"versions","fixture1")
        q=v["quality"]
        assert q["frames"]==192
        assert [e["split"] for e in q["episodes"]].count("validation")==1
        assert not get(c,"versions","history-2").get("contract")
def test_durable():
    with db() as c:
        assert c.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
        assert get(c,"jobs","dual02")["last"]["step"]==3
        assert get(c,"models","ftcheck02-3")["fixture"]
        assert len(rows(c,"metrics"))>=6
