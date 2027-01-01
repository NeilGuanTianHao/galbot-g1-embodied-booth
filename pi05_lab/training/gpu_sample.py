"""Process VRAM high-water sample for a dedicated single GPU without BFC stats."""
from contextlib import contextmanager
import os
import subprocess
import threading

@contextmanager
def sample_memory():
    peak=[0]
    if os.getenv("XLA_PYTHON_CLIENT_ALLOCATOR")!="platform":
        yield peak
        return
    proc=subprocess.Popen(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory",
                           "--format=csv,noheader,nounits","-lms","100"],
                          stdout=subprocess.PIPE,text=True)
    pid=str(os.getpid())
    def poll():
        for row in proc.stdout:
            parts=[s.strip() for s in row.split(",")]
            if len(parts)==2 and parts[0]==pid and parts[1].isdigit():
                peak[0]=max(peak[0],int(parts[1])*2**20)
    thread=threading.Thread(target=poll,daemon=True)
    thread.start()
    try:
        yield peak
    finally:
        proc.terminate()
        proc.wait()
        thread.join(timeout=3)
        proc.stdout.close()
