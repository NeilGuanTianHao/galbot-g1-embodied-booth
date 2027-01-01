"""Read the actual platform loader and pinned OpenPI defaults in the isolated train environment."""
import hashlib,json,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
import jax, jaxlib
from openpi.training import optimizer
from training.runner import make
from training.data import Batches
from backend.core import PRO,P,read,write,need

def distribution(a):
    return dict(mean=a.mean(0).tolist(),std=a.std(0).tolist(),minimum=a.min(0).tolist(),maximum=a.max(0).tolist())

def scan(v):
    root=PRO/v['id']
    q=read(root/'quality.json')
    contract=v.get('contract') or dict(views={})
    official=optimizer.CosineDecaySchedule()
    cfg=make(dict(mode='full',contract=contract,name='scan',steps=official.decay_steps,save=official.decay_steps,seed=42,fsdp=1,batch=1,
                  warmup=official.warmup_steps,lr=official.peak_lr))
    h=cfg.model.action_horizon
    meta=read(root/'lerobot/meta/info.json')
    views={cam:meta['features'][cam]['shape'] for cam in q['cameras']}
    need(v['kind']=='history' or (contract['views'].get('base') and set(contract['views'].values())<=set(views)),'相机映射不完整')
    data=Batches(root,contract,h)
    groups={}
    counts=Counter()
    lengths=[]
    arrays={'state':[],'actions':[]}
    all_arrays={'state':[],'actions':[]}
    max_delta=0.
    sample_bytes=0
    elapsed=0.
    timings=[]
    offset=0
    for idx,row in enumerate(q['episodes']):
        split=row['split']
        origin=str(row.get('origin',row['id']))
        need(groups.setdefault(origin,split)==split,'同一来源 Episode 横跨训练/验证集')
        path=root/f'ep{idx}.npz'
        with path.open('rb') as f:
            t=time.perf_counter()
            block=f.read(2**20)
            sample_bytes+=len(block)
            elapsed+=time.perf_counter()-t
        n=row['length']
        lengths.append(n)
        if split=='train':counts[row["task"]]+=max(0,n-h+1)
        with np.load(path,allow_pickle=False) as ep:
            times=ep['timestamp'].reshape(-1)
            need(len(times)==n and np.isfinite(times).all() and (np.diff(times)>0).all(),'时间戳错误')
            if n>1:max_delta=max(max_delta,float(abs(np.diff(times)-1/q['fps']).max()))
            for name,dim in [('state',q['state_dim']),('actions',q['action_dim'])]:
                a=ep[name]
                need(a.shape==(n,dim) and dim<=cfg.model.action_dim and np.isfinite(a).all(),name+' 缺失、越界或非有限值')
                all_arrays[name].append(a)
                if split=='train':arrays[name].append(a)
        for j in {0,n-1}:
            start=time.perf_counter()
            item=data.reader[offset+j]
            need(int(item['episode_index'])==idx and item['task'].strip(),'读取器 Episode 或任务缺失')
            for key in views:need(tuple(item[key].shape)==(3,224,224),'图像尺寸异常')
            timings.append(time.perf_counter()-start)
        offset+=n
    need(offset==len(data.reader)==q['frames'],'帧数不一致')
    norm=read(root/'assets/g1/norm_stats.json')['norm_stats']
    for k,parts in arrays.items():
        a=np.concatenate(parts)
        if data.axes:
            mask=np.zeros(a.shape[1],bool)
            mask[data.axes[k]]=True
            a[:,~mask]=0
        for key,value in dict(mean=a.mean(0),std=a.std(0),q01=np.quantile(a,.01,axis=0),q99=np.quantile(a,.99,axis=0)).items():
            need(np.allclose(value,norm[k][key],atol=1e-5,rtol=1e-4),'归一化与训练集不匹配 '+k+'/'+key)
    train=len(data.indices['train'])
    need(train==sum(counts.values()),'加载器样本数不一致')
    return dict(dataset=v['id'],kind=v['kind'],episodes=len(lengths),frames=offset,horizon=h,
        lengths=dict(mean=float(np.mean(lengths)),percentiles=np.percentile(lengths,[0,25,50,75,100]).tolist()),
        windows={k:len(a) for k,a in data.indices.items()},split=Counter(e['split'] for e in q['episodes']),
        valid_episodes=sum(len(real) for real,_ in data.valid(1)),fps=q['fps'],tasks=counts,
        largest_share=max(counts.values())/train,cameras=views,views=data.views,state_dim=q['state_dim'],action_dim=q['action_dim'],
        distribution={k:distribution(np.concatenate(a)) for k,a in all_arrays.items()},normalization=norm,train_only_norm=True,
        missing_success=q.get('missing_success'),outliers=sum(e.get('outlier_candidates',0) for e in q['episodes']),
        max_interval_error_ms=max_delta*1e3,clock_checks=[e.get("max_clock_error_s") for e in q['episodes'] if e.get("max_clock_error_s")],
        sample_mib_s=sample_bytes/2**20/max(elapsed,1e-9),reader_median_ms=float(np.median(timings))*1e3,
        model=dict(commit=(P/'reports/openpi-version.txt').read_text().splitlines()[0],jax=jax.__version__,jaxlib=jaxlib.__version__,
            dtype=cfg.model.dtype,channels=cfg.model.action_dim,clip=cfg.optimizer.clip_gradient_norm,ema=cfg.ema_decay,
            peak=official.peak_lr,warmup=official.warmup_steps,decay_steps=official.decay_steps,end_lr=official.decay_lr))
if __name__=='__main__':
    folder=Path(sys.argv[1])
    write(folder/'analysis.json',scan(read(folder/'input.json')))
