"""Explainable recommendations based on loader counts, resource gates and recorded measurements."""
import math, os, subprocess, shutil, statistics
from backend.core import D,P,PRO,EX,read,write,db,get,rows,need,system,psutil,now
from backend.autoprobe import limits,update,process,signature,eligible
from backend.worker import capacity,T,STUDIO_DISK,guard_dataset

def hardware():
    snap=system()
    need(snap['gpu'],snap['error'] or 'GPU 查询失败')
    def run(*cmd):
        try:return subprocess.check_output(cmd,text=True,timeout=8,stderr=subprocess.STDOUT).strip()
        except (OSError,subprocess.SubprocessError):return None
    snap.update(topology=run('nvidia-smi','topo','-m'),physical_cores=psutil.cpu_count(logical=False),
                driver=run('nvidia-smi','--query-gpu=index,driver_version,compute_cap','--format=csv'),
                cuda=run('/usr/local/cuda/bin/nvcc','--version'),disks={str(p):shutil.disk_usage(p).free for p in [D,STUDIO_DISK] if p.exists()},
                profiles=read(P/'reports/capabilities.json'),studio_gates=read(P/'reports/studio-gates.json'))
    for g in snap['gpu']:
        for a in g['processes']:
            try:a['name']=psutil.Process(a['pid']).name()
            except psutil.Error:a['name']=None
    return snap

def latest_probe(records, dataset, mode, n, devices):
    """A newer unsuccessful run supersedes older batch approvals on the same devices."""
    cutoff = now() - 7 * 86400
    commit = (P / "reports/openpi-version.txt").read_text().splitlines()[0]
    for item in records:  # rows() is newest first
        if item["kind"] != "probe" or item["status"] not in ("completed", "failed"):
            continue
        request = item["request"]
        if (request["dataset"], request["mode"], request["fsdp"]) != (dataset, mode, n):
            continue
        if item.get("devices") != devices or item.get("ended", 0) <= cutoff:
            continue
        if item.get("commit", commit) != commit or not item.get("trials"):
            continue
        return item
    return None


def verified_batch(c, v, mode, n, batch, cards):
    probe = latest_probe(rows(c, "autoconfig", 200), v["id"], mode, n, signature(cards))
    if not probe or probe["status"] != "completed" or probe["result"]["synthetic"]:
        return False
    available = {int(card["index"]): card["free"] for card in cards}
    for trial in probe["trials"]:
        if trial["batch"] != batch or trial["status"] != "pass" or not trial.get("safe"):
            continue
        peaks = trial["peak_mib"]
        return len(peaks) == n and all(available.get(j, 0) >= peak + 4096 for j, peak in enumerate(peaks))
    return False

def evidence(v,mode,n,cards,p,records,jobs):
    devices=signature(cards)
    runs=[]
    comparable=[]
    commit=(P/"reports/openpi-version.txt").read_text().splitlines()[0]
    q=v.get('quality',{})
    tasks=sorted(set(e['task'] for e in q.get('episodes',[])))
    for j in jobs:
        cfg=j['config']
        m=j.get('feedback')
        if (j['status']=='completed' and not cfg.get('fixture') and cfg['mode']==mode and cfg['fsdp']==n
                and m and m.get('commit')==commit and m['steps']>=5 and m['validation'] and m['save'] and signature(j['hardware']['gpu'])==devices):
            if cfg['dataset']==v['id']:runs.append(j)
            elif (tasks and tasks==m.get('tasks') and cfg['contract'].get('axes')==(v.get('contract') or {}).get('axes')
                  and m.get('frames') and .8<=q['frames']/m['frames']<=1.25 and cfg['batch']==p['batch']):
                comparable.append(j)
    exact = latest_probe(records, v["id"], mode, n, devices)
    if exact:
        need(exact["status"] == "completed", "同版本最近一次压测未通过，请核查报告后复测")
        if exact["result"]["synthetic"]:
            exact = None
    baseline=p['batch']
    if exact:
        peak = exact["result"]["best"]["peak_mib"]
        free = {int(card["index"]):card["free"] for card in cards}
        need(len(peak) == n and all(free.get(j, 0) >= mib + 4096 for j, mib in enumerate(peak)),
             "当前显存不足以复用同版本压测结果，请释放资源后重新计算")
    batch=exact['result']['best']['batch'] if exact else baseline
    recent=[j for j in runs if j['config']['batch']==batch][:5]
    if recent:
        med={k:statistics.median(j['feedback'][k] for j in recent) for k in ('wall','init','validation','save','throughput')}
        return batch,dict(med,peak_mib=recent[0]['feedback']['peak_mib']),"同版本正式训练中位数",recent[0]['id']
    if exact:return batch,exact['result']['best'],"同版本压力测试",exact['id']
    if comparable:
        j=comparable[0]
        m=dict(j['feedback'])
        current=sum(1 for e in q['episodes'] if e['split']=='validation' and e['length']>=50)
        m['validation']*=max(1,current/max(1,m.get('valid_episodes',0)))
        return baseline,m,"同任务、同硬件近似规模历史训练",j['id']
    synthetic = latest_probe(records, "fixture1", mode, n, devices)
    if synthetic:
        need(synthetic["status"] == "completed", "最近一次合成集基准未通过，请检查显存和运行记录")
        for trial in synthetic["trials"]:
            if trial.get("safe") and trial["batch"] == baseline:
                return baseline, trial, "合成集基准，非真机数据测速", synthetic["id"]
    # Earlier qualification runs provide real step timings, but no separate validation budget.
    for key in p.get('jobs',[]):
        f=EX/key/'metrics.jsonl'
        if not f.is_file():continue
        import json
        a=[json.loads(s) for s in f.read_text().splitlines()]
        if len(a)<2:continue
        wall=statistics.median(x['seconds'] for x in a[1:])
        saved=read(EX/key/f"saved-{a[-1]['step']}.json")
        if not saved:continue
        return baseline,dict(wall=wall,init=a[0]['seconds'],throughput=baseline/wall,validation=0,
                save=max(0,saved['time']-a[-1]['time']),peak_mib=[b/2**20 for b in p['peak_bytes']]),"旧验收数据，验证与保存未拆分，时间下限",key
    return baseline,None,"未实测",None

def budget_plan(a,strategy,minutes,batch,n,mode,timing,space,synthetic=False):
    samples=a['windows']['train']
    need(samples>=1 and a['valid_episodes']>=1,'没有完整训练或验证动作窗口')
    # These coverage targets are heuristics, not claims about optimal accuracy.
    passes={'fast':.25,'balanced':3,'quality':8}[strategy]
    target=max(2,min(10_000_000,math.ceil(samples*passes/batch)))
    # Allow for an improvement at every check. Align periodic saves to checks.
    wanted={'fast':1,'balanced':6,'quality':8}[strategy]
    size=54 if mode=='full' else 13
    slots=max(0,math.ceil((space/2**30-16)/size)-2)
    need(slots>=1,'保存空间不足')
    wanted=min(wanted,slots)
    requested_saves=wanted
    if timing:
        factor=math.ceil(a['valid_episodes']/n) if synthetic else 1
        val=timing['validation']*factor
        def estimate(s):
            return (timing['init']+s*timing['wall']+min(wanted,s)*(val+timing['save']))*1.10
    risks=[]
    steps=target
    if minutes and not timing:risks.append('缺少吞吐数据，无法判断预算，保留目标步数')
    if minutes and timing and estimate(target)>minutes*60:
        # Keep the target first. Sacrifice intermediate snapshots before training steps.
        while wanted>1 and estimate(target)>minutes*60:
            wanted-=1
        if wanted<requested_saves:
            risks.append(f'为保留训练量，计划保存数从 {requested_saves} 调整为 {wanted}，始终保留最终快照')
    if minutes and timing and estimate(target)>minutes*60:
        lo,hi=1,target
        while hi-lo>1:
            mid=(lo+hi)//2
            if estimate(mid)<=minutes*60:lo=mid
            else:hi=mid
        steps=max(2,lo)
        risks.append(f'预算不足以完成目标 {target} 步，缩短后仅供对照，需手动确认')
    feasible=not minutes or bool(timing and estimate(steps)<=minutes*60)
    if not feasible:risks.append('预算不足或无可靠测量，不能应用，请增加预算或先压测')
    validation=math.ceil(steps/wanted)
    save=min(steps,validation*2)
    count=math.ceil(steps/validation)
    risks.append('按每次验证均产生最佳快照估算保存开销，手动修改间隔后需重新检查')
    if count<=4:risks.append('默认早停需在最后一步前完成至少 4 次验证，本计划验证次数不足')
    eta=None
    if timing:
        eta=(timing['init']+steps*timing['wall']+math.ceil(steps/validation)*val+count*timing['save'])*1.10
    warmup=min(a['model']['warmup'],max(1,math.ceil(steps*.05)),steps-1)
    return dict(steps=steps,target=target,save=save,validation=validation,warmup=warmup,feasible=feasible,
                epochs=steps*batch/samples,seconds=eta,target_seconds=estimate(target) if timing else None,
                count=count,storage_gib=count*size,reserve_gib=(count+1)*size+16,risks=risks)

def build(v,a,hw,req,records,jobs):
    options=[]
    blocked={}
    strategy=req['strategy']
    for mode in (['lora','full'] if req['mode']=='auto' else [req['mode']]):
        for n in ([1,2] if not req['fsdp'] else [req['fsdp']]):
            key=mode+str(n)
            try:
                studio=v["kind"] in ("studio","history")
                p=limits(mode,n,v['kind']=='studio')
                batch,timing,source,eid=evidence(v,mode,n,hw['gpu'],p,records,jobs)
                need(batch>=n and batch%n==0,'无效分片')
                disk=STUDIO_DISK if studio else D
                need(str(disk) in hw['disks'],'训练盘未挂载')
                plan=budget_plan(a,strategy,req.get('minutes'),batch,n,mode,timing,hw['disks'][str(disk)],source.startswith('合成'))
                m=a['model']
                cfg=dict(mode=mode,gpus=list(range(n)),fsdp=n,batch=batch,lr=m['peak'],warmup=plan['warmup'],steps=plan['steps'],
                         save=plan['save'],validation=plan['validation'],seed=42,decay_steps=plan['steps'],decay_lr=m['end_lr'],clip=m['clip'])
                capacity(dict(cfg,studio=studio,save_best=True),cards=hw['gpu'])
                peak=(timing or {}).get('peak_mib') or [b/2**20 for b in p.get('peak_bytes',[])]
                headroom=[next(g['free'] for g in hw['gpu'] if g['index']==j)-b for j,b in enumerate(peak)]
                if headroom and min(headroom)<4096:plan['risks'].append("显存余量不足 4 GiB，建议先复测")

                if source.startswith('旧'):plan['risks'].append('仅有旧基准，缺少分项开销，时间预算需复测')
                if a['max_interval_error_ms']>500/a['fps']:plan['risks'].append('采样间隔偏差超过半帧，请复核')
                if len(a['tasks'])>1 and a['largest_share']>.8:plan['risks'].append('最大任务超过有效窗口的 80%')
                if plan['epochs']>5:plan['risks'].append('重复抽样较多，请跟踪验证集误差和过拟合')
                if a['missing_success']:plan['risks'].append('部分轨迹缺少结果标签，无法据此统计抓取成功率')
                if not eligible(v):plan['risks'].append('只读分析，按工作台训练盘估算，禁止提交正式任务')
                # Prefer measured on-version runs, adequate budget and headroom. Never infer success from loss.
                risk=bool(headroom and min(headroom)<4096)
                score=(not plan['feasible'],risk,source.startswith('旧') or not timing,
                       not source.startswith('同版本'),plan['steps']<plan['target'],
                       mode!='lora' if strategy!='quality' else False,
                       plan['seconds'] or float('inf'),n)
                options.append((score,dict(config=cfg,plan=plan,source=source,evidence=eid,timing=timing,peak_mib=peak,
                    headroom=headroom,per_gpu=batch//n,ema=None if mode=='lora' else m['ema'],workers=0,
                    can_apply=plan['feasible'] and not risk and not (req.get('minutes') and source.startswith('旧')))))
            except (ValueError,TypeError,KeyError) as exc:blocked[key]=str(exc)
    options.sort(key=lambda x:x[0])
    return dict(options=[o for _,o in options],blocked=blocked,rule_version=2)

def recommend(i,root,req):
    with db() as c:
        v=get(c,'versions',req['dataset'])
        need(v['status']=='ready' and (eligible(v) or v['kind']=='history'),'请选择已发布版本或只读历史样本')
        records=rows(c,'autoconfig',200)
        jobs=rows(c,'jobs',300)
        physical=[dict(job=x['job'],step=x['step'],record=x['physical']) for x in rows(c,'models',1000)
                  if x.get('physical') and x.get('dataset')==v['id'] and not x.get('fixture')]
    hw=hardware()
    update(i,stage="只读检查加载器、分集与归一化")
    guard_dataset(dict(dataset=v['id'],studio=v['kind']=='studio',manifest_sha256=v.get('manifest_sha256')))
    write(root/'input.json',dict(id=v['id'],contract=v.get('contract'),kind=v['kind']))
    process(i,[T,'-m','training.autoscan',str(root)],dict(os.environ,JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES=''),root/'scan.log',1200)
    a=read(root/'analysis.json')
    update(i,stage="匹配历史记录和实测资源")
    result=build(v,a,hw,req,records,jobs)
    result.update(hardware=hw,analysis=a,readonly=not eligible(v),physical=physical)
    for option in result['options']:
        if option['timing'] and option['timing'].get('precision'):
            hw['tested_precision']=option['timing']['precision']
    write(root/'report.json',result)
    return result
