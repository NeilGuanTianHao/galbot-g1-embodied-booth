"""Build a signed-by-digest frozen dataset in the training environment."""
import hashlib,json,sys
from pathlib import Path
from adapters.convert import convert

def publish(inbox,manifest,out):
    plan=json.loads(manifest.read_text())
    convert(inbox,out,review=plan)
    (out/"review.json").write_bytes(manifest.read_bytes())
    sums=[]
    for p in sorted(out.rglob("*")):
        if p.is_file():
            with p.open("rb") as f: sums.append(hashlib.file_digest(f,"sha256").hexdigest()+"  "+str(p.relative_to(out)))
    (out/"SHA256SUMS").write_text("\n".join(sums)+"\n")
    for p in out.rglob("*"): p.chmod(0o550 if p.is_dir() else 0o440)
    out.chmod(0o550)

if __name__=="__main__": publish(*map(Path,sys.argv[1:]))
