#!/bin/bash
# Standalone PUT inference. Never sends or publishes commands.
set -eo pipefail
if (( EUID == 0 )); then exec runuser -u pi05 -- /bin/bash "$0" "$@"; fi
umask 077
mode=${1:-live}
step=${2:-12788}
device=${3:-auto}
[[ $mode =~ ^(live|replay)$ && $step =~ ^(4263|8526|12788)$ && $device =~ ^(cpu|auto)$ && $# -le 3 ]] || { echo 'usage: put_shadow.sh [live|replay] [4263|8526|12788] [auto|cpu]'; exit 2; }
cd /opt/pi05-g1
unset PYTHONOPTIMIZE
exec 9>/data/pi05-g1/logs/put-shadow.lock
flock -n 9 || { echo 'Already running'; exit 1; }
out=$(mktemp -d /data/pi05-g1/logs/put-shadow-XXXXXXXX)
exec > >(tee "$out/run.log") 2>&1
echo "READ ONLY | $mode | step $step | $out"
echo 'G1 SDK width in metres, dataset position in millimetres. Offline only.'
cat >"$out/infer.py" <<'PYINFER'
"""Offline scoring only. No robot SDK, publisher, controller, network service or executable action output."""
import sys,time,json,hashlib
from pathlib import Path
import jax
import numpy as np
import av
from openpi.models import tokenizer,model
from openpi import transforms
from openpi.shared import normalize
from openpi.shared.nnx_utils import module_jit
from training.runner import make
from adapters.sources import rgb
from backend.core import read,write,EX,PRO
from backend.mcap_rules import CAMERAS,JOINTS
here=Path(__file__).resolve().parent
job=EX/'42c9ff15997c499e9a80217079a06d55'
cp=(job/"checkpoints"/sys.argv[1]).resolve()
cfg=read(job/'config.json')
assert cfg['contract']['views']==CAMERAS and cfg['contract']['axes']==dict(state=list(range(8)),actions=list(range(8)))
assert cfg['mode']=='full' and not cfg['fixture']
assert read(cp/'assets/g1/norm_stats.json')==read(PRO/cfg['dataset']/'assets/g1/norm_stats.json')
prompt='Put into basket with the left hand'
assert all(x['task']==prompt for x in read(PRO/cfg['dataset']/'quality.json')['episodes'])
norm=normalize.load(cp/'assets/g1')
token=transforms.TokenizePrompt(tokenizer.PaligemmaTokenizer(200),discrete_state_input=True)
print("LOADING",jax.default_backend(),cp)
net=make(cfg).model.load(model.restore_params(cp/'params'),remove_extra_params=False)
net.eval()
sample=module_jit(net.sample_actions)
def score(index,meta):
    fields=meta['names']
    assert fields==JOINTS and meta['skew_camera']<=20 and meta['skew_joint']<=12
    width=float(meta['width_m'])
    if not 0 <= width <= .12 or abs(width*1000-float(meta['position'][7]))>1e-5:
        raise ValueError('Unexpected gripper unit or value')
    state=np.asarray(meta['position'],dtype=np.float32)
    assert state.shape==(8,) and np.isfinite(state).all()
    images={}; hashes={}
    for key,role in zip(model.IMAGE_KEYS,['base','left','right']):
        src=meta['cameras'][role]
        w,h=src['width'],src['height']
        raw=(here/f'{index}-{role}.nv12').read_bytes()
        assert len(raw)==w*h*3//2 and 0<w<=4096 and 0<h<=2160
        frame=av.VideoFrame.from_ndarray(np.frombuffer(raw,np.uint8).reshape(h*3//2,w),format='nv12')
        ratio=min(224/w,224/h)
        x=rgb(frame.reformat(width=round(w*ratio),height=round(h*ratio),format='rgb24').to_ndarray())
        assert x.shape==(224,224,3) and np.std(x)>1
        images[key]=x
        hashes[role]=hashlib.sha256(raw).hexdigest()
    obs=dict(image=images,image_mask={k:np.bool_(True) for k in images},state=state,prompt=prompt)
    data=transforms.PadStatesAndActions(32)(token(transforms.Normalize(norm,use_quantiles=True)(obs)))
    observation=model.Observation.from_dict(jax.tree.map(lambda x:jax.device_put(np.expand_dims(x,0)),data))
    start=time.monotonic()
    y=np.asarray(sample(jax.random.key(173),observation))
    elapsed=time.monotonic()-start
    assert y.shape==(1,50,32) and not y[...,8:].any() and np.isfinite(y).all()
    s=norm['actions']
    pred=(y[0,:,:8]+1)/2*(s.q99-s.q01+1e-6)+s.q01
    assert np.isfinite(pred).all()
    stats=dict(index=index,checkpoint=int(sys.argv[1]),mode='shadow only',actual_shape=list(pred.shape),timestamps=meta['cameras'],joint_ns=meta['joint_ns'],time_s=elapsed,hashes=hashes,finite=True,controller=False,
               out_of_training_quantiles=np.flatnonzero((state<norm['state'].q01)|(state>norm['state'].q99)).tolist(),grip_min=float(pred[:,7].min()),grip_max=float(pred[:,7].max()),arm_first_max_abs_change_rad=float(np.abs(pred[0,:7]-state[:7]).max()))
    grip=pred[:,7]
    invalid=int(((grip<0)|(grip>100)).sum())
    stats.update(state_width_m=width,state_width_mm=width*1000,grip_outside_training_range=invalid,physical_calibration=False,execution_allowed=False)
    # Offline diagnostic only. Preserve the model prediction.
    q=np.degrees(np.asarray(state[:7],dtype=float))
    y=np.degrees(np.asarray(pred[:,:7],dtype=float))
    t=np.minimum(np.arange(len(y))/10,1)[:,None]
    preview=y+(1-t**3*(10-15*t+6*t*t))*(q-y[0])
    def continuity(seq):
        a=np.vstack([q,seq])
        return dict(first_deg=float(abs(seq[0]-q).max()),peak_step_deg=float(abs(np.diff(a,axis=0)).max()),peak_second_difference_deg=float(abs(np.diff(a,n=2,axis=0)).max()))
    stats['arm_diagnostic']=dict(joint=int(np.argmax(abs(y[0]-q)))+1,delta_deg=(y[0]-q).tolist(),raw=continuity(y),offline_offset_10=continuity(preview))
    print('ARM DIAGNOSTIC',stats['arm_diagnostic'])
    print('INPUT width m/mm',width,width*1000,'outside trained [0,100] mm',invalid,'of 50')
    stats.update(gripper_mapping='G1 SDK 1.10.0 m to MCAP mm; software conversion only',source=sys.argv[2],state=state.tolist(),prediction=pred.tolist(),camera_ms=meta['skew_camera'],joint_ms=meta['skew_joint'])
    print('sample',index,'gripper range',round(stats['grip_min'],2),round(stats['grip_max'],2),'initial arm jump rad',round(stats['arm_first_max_abs_change_rad'],4))
    write(here/f'result-{index}.json',stats)
    print("PASS",index,elapsed,stats['actual_shape'],stats['out_of_training_quantiles'])
print("READY")
for i in range(3):
    score(i,read(here/f'input-{i}.json'))
print("DONE: offline only")
PYINFER
if [[ $mode == live ]]; then
echo "3457a048f0988478d73480f03bfab250b4191948757accb35939217ae3a9bf49  /opt/galbot/galbot_sdk/linux-x86_64-gcc940/lib/libgalbot_sdk.so" | sha256sum --check --status || { echo 'SDK changed; recheck width units'; exit 1; }
cat >"$out/capture.py" <<'PYREAD'
from galbot_sdk.g1 import GalbotRobot,SensorType
from pathlib import Path
import json,time,math,urllib.request,os,sys
dest=Path(__file__).resolve().parent
for kind in ('teleoperation','recordings','inference'):
    v=json.load(urllib.request.urlopen("http://127.0.0.1:8000/api/"+kind+"/sessions",timeout=5))
    assert not any(i.get('status') in ('starting','running') for i in (v if type(v)==list else v['items']))
sensors=dict(base=SensorType.HEAD_LEFT_CAMERA,left=SensorType.LEFT_ARM_CAMERA,right=SensorType.RIGHT_ARM_CAMERA)
names=[f'left_arm_joint{i}' for i in range(1,8)]+['left_gripper_joint1']
r=GalbotRobot()
print("READ initializing observation only")
ok=r.init(set(sensors.values()),False)
print("READ init",ok)
if not ok:sys.exit(2)
try:
    time.sleep(2)
    info=r.get_device_information()
    print('READ identity',str(info.get('model'))[:42],str(info.get('firmware_version'))[:36])
    import collections,av,numpy as np
    assert info['model']=='G1'
    packets={k:collections.deque(maxlen=240) for k in sensors}
    def rec(k,x):
        if x['format']=='H264':
            packets[k].append((int(x['header']['timestamp_ns']),bytes(x['data'])))
    for k,s in sensors.items():print('SUB',k,r.subscribe_video_data(s,lambda img,n=k:rec(n,img)))
    states={}
    deadline=time.monotonic()+6
    while time.monotonic()<deadline:
        vec={x.joint_name:x for x in r.get_joint_states(['left_arm','left_gripper'],[])}
        if all(n in vec for n in names):
            ts=[vec[n].timestamp_ns for n in names]
            if max(ts)-min(ts)<=1000000:
                states[ts[0]]=[float(vec[n].position) for n in names]
        time.sleep(.004)
    for k,s in sensors.items():r.unsubscribe_video_data(s)
finally:
    r.request_shutdown()
    r.wait_for_shutdown()
    r.destroy()
    print('READ session closed')
print('COUNTS',{k:len(p) for k,p in packets.items()},len(states))
print('RANGE',[(k,v[0][0],v[-1][0]) for k,v in packets.items()],min(states),max(states))
frames={}
for k,seq in packets.items():
    codec=av.CodecContext.create('h264','r')
    codec.thread_count=1
    frames[k]={}
    for t,b in seq:
        packet=av.Packet(b);packet.pts=t
        try: decoded=codec.decode(packet)
        except av.error.InvalidDataError:continue
        for f in decoded:
            if f.pts is not None:frames[k][f.pts]=f
    print('DECODED',k,len(frames[k]))
    assert frames[k]
grid=[]
for t in sorted(frames['base']):
    ts={k:min(clock,key=lambda n:abs(n-t)) for k,clock in frames.items()}
    jt=min(states,key=lambda n:abs(n-t))
    dc=max(abs(x-t) for x in ts.values())/1e6
    dj=abs(jt-t)/1e6
    if dc<=20 and dj<=12:grid.append((ts,jt,dc,dj))
print('ALIGNED',len(grid))
assert len(grid)>12
for idx,g in enumerate([grid[len(grid)//5],grid[len(grid)//2],grid[len(grid)*4//5]]):
    ts,jt,dc,dj=g
    pos=states[jt][:]
    assert np.isfinite(pos).all() and 0<=pos[-1]<=.12
    meta=dict(names=names,position=pos,skew_camera=dc,skew_joint=dj,joint_ns=jt,cameras={},width_m=pos[-1])
    pos[-1]*=1000
    for k,t in ts.items():
        f=frames[k][t]
        meta['cameras'][k]=dict(width=f.width,height=f.height,ns=t)
        buf=f.to_ndarray(format='nv12')
        assert buf.size==f.width*f.height*3//2
        with (dest/f'{idx}-{k}.nv12').open('xb') as out:out.write(buf.tobytes())
    (dest/f'input-{idx}.json').write_text(json.dumps(meta,allow_nan=False))
    print("CANDIDATE",idx,dc,dj,pos[-1])
PYREAD
(
 cd "$out"
 export HOME="$out" PYTHONDONTWRITEBYTECODE=1
 source /opt/galbot/galbot_sdk/linux-x86_64-gcc940/setup.sh
 timeout -k 6 65 /opt/ebp-server/.venv/bin/python -u capture.py
)
else
old=/opt/pi05-g1/reports/put-full-haiIIOJJ/shadow-K5o6aALr
cp "$old"/input-[012].json "$old"/[012]-*.nv12 "$out/"
fi
source scripts/env.sh
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
if [[ $device == auto ]] && busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [[ -z $busy ]]; then
 export JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=.45
fi
exec "$T" "$out/infer.py" "$step" "$mode"
