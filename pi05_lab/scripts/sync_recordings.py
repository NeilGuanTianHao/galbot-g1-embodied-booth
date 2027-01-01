"""One incremental scan of stable data1219 exports. Publish only to review."""
from pathlib import Path
import fcntl,os,subprocess,sys,time,traceback
from backend.core import D, P, read, write, db, rows
from inspect_recording_zips import ingest

source=D/'datasets/data1219'
base=D/'datasets/raw/data1219'
state=base/'.ingest.json'

def signature(p):
    s=p.lstat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]

def scan():
    with db() as c:
        if any(j['status'] in ('starting','running','queued','stopping') for j in rows(c,'jobs',-1)):
            print('Training active, deferring CPU conversion')
            return
    index=read(state,{})
    failed=[]
    for p in sorted(source.iterdir()):
        if p.suffix.lower()!='.zip' or p.is_symlink() or not p.is_file():continue
        try:
            sig=signature(p)
            old=index.get(p.name,{})
            if old.get('sig')!=sig:
                index[p.name]={'sig':sig,'observed':time.time()}
                print('Waiting for unchanged file',p.name)
                continue
            if time.time()-old['observed']<45:continue
            if old.get('sha') and (base/old['sha']/'source.json').is_file():continue
            h=ingest(p,base)
            if sig!=signature(p):raise ValueError('source changed')
            old['sha']=h
            write(state,index)
            print('Checked',p.name,h)
        except Exception:
            failed.append(p.name)
            traceback.print_exc()
    if index!=read(state,{}):write(state,index)
    subprocess.run([sys.executable,str(P/'scripts/recording_review.py')],check=True)
    if failed:sys.exit('Unprocessed packages: '+repr(failed))

if __name__=='__main__':
    os.umask(0o027)
    with (base/'.ingest.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        scan()
