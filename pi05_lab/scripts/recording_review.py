"""CPU-only, read-only MCAP -> time-indexed review proxies. Never produces a training dataset."""
import os, sys, re, tempfile, shutil, hashlib, concurrent.futures
from fractions import Fraction
from pathlib import Path
import numpy as np
import av
from adapters.mcap_schema import VIEWS, TOPICS, FPS, model
from mcap.reader import make_reader
from backend.core import db, get, put, write, read, need, event, D

RAW=D/'datasets/raw/data1219'
OUT=Path('/data2/pi05-g1/data-studio/mcap-review')
def encode(path,frames,indices):
    with av.open(str(path),'w',format='mp4',options={'movflags':'+faststart'}) as out:
        stream=out.add_stream('libvpx-vp9',rate=FPS)
        stream.width,stream.height=frames[0].width,frames[0].height
        stream.pix_fmt='yuv420p'
        stream.thread_count=1
        stream.gop_size=30
        stream.options={'deadline':'realtime','cpu-used':'8','lag-in-frames':'0','crf':'30'}
        stream.bit_rate=1000000
        for i,j in enumerate(indices):
            f=frames[j]
            f.pts=i
            f.time_base=Fraction(1,FPS)
            for p in stream.encode(f):out.mux(p)
        for p in stream.encode():out.mux(p)
    with av.open(str(path)) as movie:
        need(movie.streams.video[0].frames==len(indices),'proxy length')

def review_limits(e,groups):
    """Keep acquisition QA distinct from the human decision. No edits to reviews."""
    e['target_groups']=sorted(set(groups))
    for side in ('left','right'):
        for part in ('arm','gripper'):
            part=side+'_'+part
            if part not in groups and part not in e['locked']:e['locked'].append(part)
    if e['locked']:
        msg='未见对应控制目标，禁止动作监督 · '+', '.join(e['locked'])
        if msg not in e['warnings']:e['warnings'].append(msg)
    gap=e['stats']['singorix/wbcs/target'].get('max_gap_ms')
    if gap is None or gap>100:
        msg=f'优先复核 · 控制目标最大间隔 {gap} ms，禁止跨缺口补动作'
        if msg not in e['warnings']:e['warnings'].insert(0,msg)
    if e['source_segment'].get('review_status')!='ok':
        msg='采集端尚未确认该片段'
        if msg in e['warnings']:e['warnings'].remove(msg)
        e['warnings'].insert(0,msg)
    return e

def segment(args):
    root,out,i,s,sha=args
    name=Path(s['file']).name
    path=root/name
    need(re.fullmatch(r'seg_\d+\.mcap',name) and path.stat().st_size<512*2**20,'segment size/name')
    with path.open('rb') as f:need(hashlib.file_digest(f,'sha256').hexdigest()==sha,'segment checksum')
    key=f'{i:04d}'
    result=out/key/'episode.json'
    if result.is_file() and read(result)['mcap_sha256']==sha:return read(result)
    ts={k:[] for k in TOPICS}
    frames={};ctx={};classes={};groups=set()
    def decode(k,p):
        try:
            for frame in ctx[k].decode(p):
                need(frame.pts is not None and frame.width<=4096 and frame.height<=2160,'bad video')
                h=round(240*frame.height/frame.width)*2
                frames[k].append((frame.pts,frame.reformat(width=480,height=h,format='yuv420p',interpolation='FAST_BILINEAR')))
        except av.error.InvalidDataError: pass
    with path.open('rb') as f:
        for schema,c,m in make_reader(f,validate_crcs=True).iter_messages(topics=TOPICS):
            k=c.topic
            if schema.id not in classes:classes[schema.id]=model(schema)
            x=classes[schema.id].FromString(m.data)
            if k=='singorix/wbcs/target':groups.update(x.target_group_trajectory_map.keys())
            t=x.header.timestamp
            ts[k].append(t.sec*10**9+t.nanosec)
            if k in VIEWS.values():
                need(x.format=='H264' and len(ts[k])<2400,'format/length')
                if k not in ctx:
                    ctx[k]=av.CodecContext.create('h264','r')
                    ctx[k].thread_count=1
                    frames[k]=[]
                p=av.Packet(x.data)
                p.pts=len(ts[k])-1
                decode(k,p)
    for k in ctx:decode(k,None)
    stats={};times={}
    for k,v in ts.items():
        if len(v)<2:
            stats[k]={'count':len(v)}
            continue
        dt=np.diff(v)
        stats[k]=dict(count=len(v),non_increasing=int((dt<=0).sum()),max_gap_ms=round(dt.max().item()/1e6,3))
        if k in VIEWS.values():
            times[k]=np.array([v[j] for j,_ in frames[k]],dtype=np.int64)
            stats[k]['decoded']=len(times[k])
            need(len(times[k])>1 and np.all(np.diff(times[k])>0),'video time '+k)
    need(len(times)==3,'missing view')
    start=max([s['start_ns']]+[int(v[0]) for v in times.values()])
    end=min([s['end_ns']]+[int(v[-1]) for v in times.values()])
    grid=start+(np.arange((end-start)*FPS//10**9+1,dtype=np.int64)*10**9+FPS//2)//FPS
    need(len(grid)>1,'empty overlap')
    videos={};mapping={}
    with tempfile.TemporaryDirectory(dir=out) as temp:
        tmp=Path(temp)
        for cam,k in VIEWS.items():
            v=times[k]
            right=np.searchsorted(v,grid).clip(1,len(v)-1)
            ids=np.where(v[right]-grid<grid-v[right-1],right,right-1)
            stats[k].update(max_offset_ms=round(int(abs(grid-v[ids]).max())/1e6,3),repeated=int((np.diff(ids)==0).sum()))
            mapping[k]=[frames[k][j][0] for j in ids]
            fn=cam+'.mp4'
            encode(tmp/fn,[f for _,f in frames[k]],ids)
            videos[cam]={'file':key+'/'+fn,'start':0.0}
        peak=max(stats[k]['max_offset_ms'] for k in VIEWS.values())
        warnings=[f'仅审核 · 相机消息时间戳对齐，最大选帧偏差 {peak} ms。动作映射未核实']
        check=read(root/'meta.json').get('precheck_report') or {}
        if check.get('is_passed') is not True:warnings.append('采集端时间预检未通过或未知 · '+str(check.get('error_code','')))
        if s.get('review_status')!='ok':warnings.append('采集端尚未确认该片段')
        if peak>20:warnings.append('存在视频间隙，复查同步')
        e=dict(index=i,length=len(grid),task=root.name+' · '+path.stem,errors=[],warnings=warnings,locked=[],videos=videos,
               mcap_sha256=sha,source_segment=s,stats=stats,preview_start_ns=start,preview_end_ns=int(grid[-1]))
        review_limits(e,groups)
        write(tmp/'mapping.json',dict(topic_ns=ts,indices=mapping,preview_ns=grid.tolist()))
        write(tmp/'episode.json',e)
        tmp.rename(out/key)
    return e

def batch(root,executor):
    manifest=read(root/'segment_manifest.json')
    sums=read(root/'sha256.json')
    session=manifest['source']['episode_id']
    need(manifest['source']['status']=='FIN','unfinished recording')
    uid=hashlib.sha256(('mcap-review-v1:'+session+':'+sums['segment_manifest.json']).encode()).hexdigest()
    with db() as c:
        if get(c,'captures',uid,True):return
    out=OUT/uid
    out.mkdir(exist_ok=True)
    args=[(root,out,i,s,sums[Path(s['file']).name]) for i,s in enumerate(manifest['segments'])]
    episodes=[]
    for e in executor.map(segment,args):
        episodes.append(e)
        if len(episodes)%5==0:print(root.name,len(episodes),flush=True)
    cap=dict(id=uid,repo='data1219/'+root.name,session=session,created=manifest['segments'][0]['start_ns']/1e9,
        reset='MCAP · 消息时间戳预览',fps=FPS,bytes=sum(p.stat().st_size for p in root.glob('*.mcap')),
        frames=sum(e['length'] for e in episodes),cameras=list(VIEWS),source='mcap',purpose='unverified',
        status='ready',episodes=episodes,raw_sha256=root.parent.name)
    write(out/'capture.json',cap)
    with db(True) as c:
        if not get(c,'captures',uid,True):
            put(c,'captures',cap)
            event(c,'导入仅审核批次 '+cap['repo']+' · '+str(len(episodes)))
    print('READY',root.name,uid,cap['frames'],flush=True)

if __name__=='__main__':
    os.umask(0o027)
    roots=sorted(x.parent for x in RAW.glob('*/*/segment_manifest.json') if re.fullmatch('[a-f0-9]{64}',x.parent.parent.name))
    if '--sample' in sys.argv:
        root=roots[0]
        s=read(root/'segment_manifest.json')['segments'][0]
        print(segment((root,Path(sys.argv[2]),0,s,read(root/'sha256.json')[Path(s['file']).name])))
    else:
        failures=[]
        with concurrent.futures.ProcessPoolExecutor(max_workers=12) as executor:
            for root in sorted(roots,key=lambda p:len(list(p.glob('*.mcap')))):
                try:
                    need(shutil.disk_usage(OUT).free>20*2**30,'no space')
                    batch(root,executor)
                except Exception:
                    import traceback
                    traceback.print_exc()
                    failures.append(root.name)
        if failures:sys.exit('incomplete: '+str(failures))
