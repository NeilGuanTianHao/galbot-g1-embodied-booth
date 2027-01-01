"""One pass of the CPU-only quality inspector."""
from backend.core import *
from adapters.studio import inspect
INBOX=Path(os.environ.get("STUDIO_INBOX","/data2/pi05-g1/data-studio/inbox"))

def scan():
    init()
    for root in sorted(INBOX.iterdir()):
        if not re.fullmatch("[0-9a-f]{64}",root.name) or root.is_symlink(): continue
        with db(True) as c:
            prior=get(c,"captures",root.name,True)
            if prior and prior["status"] not in ("checking","retry"): continue
            m=read(root/"snapshot.json")
            item=dict(id=root.name,repo=m["repo"],session=m["session"],created=m["started"],purpose=m.get("purpose","capture"),source=m.get("source","ebp"),status="checking",episodes=[])
            put(c,"captures",item)
        try: result=inspect(root)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            result=dict(item,status="failed",error=str(exc)[:300])
        with db(True) as c:
            result.update(purpose=item["purpose"],source=item["source"])
            put(c,"captures",result)
            event(c,"Data Studio "+item["repo"]+" "+result["status"])
        print(item["repo"],result["status"],len(result["episodes"]),flush=True)
if __name__=="__main__": scan()
