import subprocess as sp, datetime, json, pathlib
out = pathlib.Path(__file__).resolve().parents[1]/"reports"
out.mkdir(exist_ok=True)
checks = {
 "os":"cat /etc/os-release; uname -srmo",
 "cpu":"lscpu | grep -E 'CPU\\(s\\)|Architecture|Model name|Thread|Socket|Core\\(s\\)|NUMA'",
 "memory":"free -h; cat /proc/pressure/memory",
 "storage":"lsblk -e7 -o NAME,TYPE,SIZE,FSTYPE,MOUNTPOINTS; df -hT -x tmpfs -x devtmpfs -x squashfs -x overlay; df -i / /data",
 "gpu":"nvidia-smi; nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.used,memory.free,driver_version,compute_cap,utilization.gpu,temperature.gpu,power.draw,power.limit,pstate --format=csv; nvidia-smi topo -m; nvidia-smi topo -p2p r; nvidia-smi topo -p2p w",
 "processes":"for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -p $pid -o pid,user,comm,etime; readlink /proc/$pid/cwd; done",
 "cuda":"namei -l /usr/local/cuda/bin/nvcc; /usr/local/cuda/bin/nvcc --version",
 "tools":"python3 -V; uv --version; git --version; docker --version; node -v; ffmpeg -version | head -1",
 "network":"ip -4 route show default; for h in github.com pypi.org storage.googleapis.com huggingface.co registry.npmjs.org; do getent ahostsv4 $h | head -1; done",
 "ports":"ss -H -lntu | awk '{print $1, $5}' | sort -u",
 "history":"ls -ld /root/deploy/server/openpi /root/work/deploy/server/openpi /data/ebp/models/pi05_base* /opt/vla*; du -sh /data/ebp/models/pi05_base*; cat /root/deploy/server/openpi-xpu-env/deps/OPENPI_COMMIT; find /data/ebp/datasets -path '*/meta/info.json' | wc -l"
}
report={"time":datetime.datetime.now().astimezone().isoformat(),"ssh":"PASS","host":"192.168.31.37","decision":"Use /data/pi05-g1. Preserve existing workloads, CUDA and EBP. Recheck capacity per operation. PyPI intermittent, HF timeout. GPU occupancy limits Full FT."}
for name,cmd in checks.items():
 result=sp.run(cmd,shell=True,capture_output=True,text=True,timeout=60)
 report[name]=dict(command=cmd,output=result.stdout,error=result.stderr,exit=result.returncode)
stem="server_audit" if not (out/"server_audit.json").exists() else "audit_"+report["time"].replace(":","")
(out/(stem+".json")).write_text(json.dumps(report,indent=2))
(out/(stem+".md")).write_text("# E0 · Server audit\n\n"+"\n".join("## "+k+"\n\n"+("~~~\n"+v["output"]+v["error"]+"~~~\n" if isinstance(v,dict) else str(v)+"\n") for k,v in report.items()))
print(stem, {k:v['exit'] for k,v in report.items() if isinstance(v,dict)})
