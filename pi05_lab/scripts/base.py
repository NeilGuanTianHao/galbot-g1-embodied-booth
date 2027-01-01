"""Download immutable generation-pinned GCS objects. Restart the script to resume."""
import base64, concurrent.futures as futures, hashlib, json, os, pathlib, subprocess as sp, time, shutil
D=pathlib.Path(os.getenv("LAB_DATA","/data/pi05-g1"))
P=pathlib.Path(__file__).resolve().parents[1]
root=D/"models/pi05_base"
prefix="checkpoints/pi05_base/"
url="https://storage.googleapis.com/"
def curl(u,*opts):
 return sp.check_output(["curl","-fsSL","--retry","6","--retry-all-errors","--connect-timeout","15","--speed-limit","1024","--speed-time","60",*opts,u])
manifest=D/"models/base-manifest.json"
if not manifest.exists():
 data=json.loads(curl(url+"storage/v1/b/openpi-assets/o?prefix=checkpoints%2Fpi05_base%2F&fields=nextPageToken,items(name,size,crc32c,generation)"))
 if "nextPageToken" in data or len(data["items"])!=29 or sum(int(x["size"]) for x in data["items"])!=12441749581: raise RuntimeError("Unreviewed manifest")
 data["items"].append(json.loads(curl(url+"storage/v1/b/big_vision/o/paligemma_tokenizer.model?fields=name,size,crc32c,generation")))
 manifest.write_text(json.dumps(data,indent=2))
items=json.loads(manifest.read_text())["items"]
def target(i):
 if i["name"]=="paligemma_tokenizer.model":
  return D/"cache/openpi/big_vision"/i["name"],"big_vision/"
 assert i["name"].startswith(prefix) and ".." not in i["name"]
 return root/i["name"][len(prefix):],"openpi-assets/"
def download(i):
 path,b=target(i)
 path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+".part")
 if not path.exists():
  if not tmp.exists() or tmp.stat().st_size<int(i["size"]):
   curl(url+b+i["name"]+"?generation="+i["generation"],"--continue-at","-","-o",str(tmp))
  if tmp.stat().st_size!=int(i["size"]): raise ValueError(str(tmp))
  print("received",path,tmp.stat().st_size,flush=True)
def verify(i):
 import google_crc32c
 path,_=target(i)
 tmp=path.with_name(path.name+".part")
 src=path if path.exists() else tmp
 crc=google_crc32c.Checksum()
 h=hashlib.sha256()
 with src.open("rb") as f:
  for buf in iter(lambda:f.read(4*1024*1024),b""):
   crc.update(buf)
   h.update(buf)
 if src.stat().st_size!=int(i["size"]) or crc.digest()!=base64.b64decode(i["crc32c"]): raise ValueError(f"Integrity error {src}")
 if src==tmp: tmp.rename(path)
 path.chmod(0o440)
 return {**i,"sha256":h.hexdigest()}
if shutil.disk_usage(D).free<20*2**30: raise RuntimeError("Insufficient free space")
with futures.ThreadPoolExecutor(6) as ex:
 list(ex.map(download,sorted(items,key=lambda i:-int(i["size"]))))
 verified=list(ex.map(verify,items))
(P/"reports/base-verified.json").write_text(json.dumps(verified,indent=2))
print("PASS",len(verified),"objects including tokenizer")
