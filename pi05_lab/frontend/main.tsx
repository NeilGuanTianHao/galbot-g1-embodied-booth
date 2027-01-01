import {Evaluation,Gap} from './evaluation'
import React,{useState,useEffect} from 'react'
import {createRoot} from 'react-dom/client'
import {LayoutDashboard,Database,SlidersHorizontal,Activity,ChartNoAxesCombined,Box,Plus,ArrowRight,ArrowUpRight,Cpu,MemoryStick,HardDrive,Network,Server,Clock,Download,Archive,RotateCcw,Layers,ChevronRight,Square,CheckCircle2,FlaskConical,Radio} from 'lucide-react'
import {api,req,post,notify,useQuery,refresh,elapsed,stamp,size,fixed,active,Meter,Chart,Badge,line,JobsTable} from './shared'
import Datasets from './datasets'
import {AutoConfig} from './autoconfig'
import {ModelCatalog} from './model-catalog'
import './styles.css'
import Studio from './studio'
import {Gate,roles} from './access'
import './studio.css'
import Runtime from './runtime'
import {defaults,Protection,Validation} from './validation'
const pages=['Overview','Dataset Manager','Training Center','Training Monitor','Experiments','Model Manager','Data Studio','G1 Runtime']
const titles=['训练总览','数据集管理','训练中心','训练监控','实验与评估','模型管理','数据工作台','真机测试']
const icons=[LayoutDashboard,Database,SlidersHorizontal,Activity,ChartNoAxesCombined,Box,Layers,Radio]
function Overview({sys,jobs,open,go}){
 const current=jobs.find(active),last=current||jobs.find(j=>j.last),m=useQuery(last?'experiments/'+last.id+'/metrics?chart=true':'',[],3500)
 const stats=sys.ram?[[Cpu,'CPU 使用率',fixed(sys.cpu,1)+'%',sys.cores+' 逻辑核心'],[MemoryStick,'系统内存',size(sys.ram[0]),'共 '+size(sys.ram[1])],[HardDrive,'数据盘可用',size(sys.disk[2]),'/data · '+size(sys.disk[1])],[Network,'网络接收总量',size(sys.network[0]),sys.links.length+' 个活动接口']]:[]
 const models=useQuery('models')
 return <>
 <div className="sectionhead hero"><div><h2>GPU 资源</h2><p>物理设备独立计量 · 每 3 秒更新</p></div><button className="primary" onClick={()=>go(2)} disabled={!!sys.isolation}><Plus/>新建训练</button></div>
 {sys.error&&<div className="hint">{sys.error}</div>}
 {!current&&sys.capability?.lora1?.blocked_by&&<div className="hint">暂缓启动 · {sys.capability.lora1.blocked_by}</div>}
 <div className="grid">{sys.gpu?.map(g=><section className="gpu" key={g.index}><div className="sectionhead"><div className="row"><b className="chip">GPU {g.index}</b><b>{g.name.replace('NVIDIA ','')}</b></div><span className="live">{g.temp} °C</span></div>
 <div className="gauge"><div><small>计算利用率</small><strong>{g.util}<em> %</em></strong></div><div><small>已用显存 / 总显存</small><strong>{fixed(g.used/1024,1)}<em> / {fixed(g.total/1024,1)} GiB</em></strong></div><div><small>实时功耗</small><strong>{fixed(g.power,1)}<em> W</em></strong></div></div>
 <Meter n={g.used/g.total*100}/><div className="sectionhead bottom"><span>显存占用 {fixed(g.used/g.total*100,1)}%</span><span>可用 {fixed(g.free/1024,1)} GiB · {g.processes.length} 个计算进程</span></div></section>)}</div>
 <div className="stats sys">{stats.map(([Icon,label,val,note]:any)=><div key={label}><Icon/><span>{label}</span><b>{val}</b><small>{note}</small></div>)}</div>
 <div className="overview"><section><div className="sectionhead"><h3>{current?'当前训练':'最近训练'} · Loss</h3>{last&&<button className="link" onClick={()=>open(last.id)}>查看监控 <ArrowUpRight/></button>}</div>
 {last&&<div className="row"><b>{last.config.name}</b><Badge value={last.status}/>{last.config.fixture&&<small>Fixture · 仅验证</small>}</div>}
 <Chart height={215} series={[line(m,'loss','Training'),line(m,'validation_loss','Validation')]}/></section>
 <section className="summary"><div className="sectionhead"><h3>实验记录</h3><FlaskConical/></div><strong>{jobs.length}<em> 次实验</em></strong>
 {[[current?'当前进度':'最近进度',last?(last.last?.step||0)+' / '+last.config.steps:'—'],['训练 Loss',fixed(last?.last?.loss)],['Val Loss',fixed(last?.guard?.loss,6)],['训练耗时',last?.started?elapsed((last.ended||sys.time)-last.started):'—'],['最近 Checkpoint',models.find(x=>x.step)?.step?'Step '+models.find(x=>x.step).step:'—']].map(([s,v])=><div className="sectionhead" key={s}><span>{s}</span><b>{v}</b></div>)}<button className="link" onClick={()=>go(4)}>比较实验 <ArrowRight/></button></section></div>
 <section><h3>近期实验</h3><JobsTable jobs={jobs.slice(0,6)} open={open}/></section></>
}

function Center({sys,jobs,open}){
 const ds=useQuery('datasets'),[cfg,set]=useState<any>({...defaults,name:'G1 Plush Toy Grasping',mode:'lora',batch:1,steps:30,save:30,lr:.000025,warmup:2,decay_steps:30000,decay_lr:.0000025,clip:1,validation:10,seed:42,fsdp:1,dataset:''})
 const [confirm,setConfirm]=useState(false),[busy,setBusy]=useState(false)
 const change=(key,val)=>{set({...cfg,[key]:val});setConfirm(false)}
 const dataset=ds.find(v=>v.id===cfg.dataset)
 const readOnly=!dataset?.contract||dataset?.kind==='history'
 const check=async()=>{setBusy(true);try{await post('jobs/check',{...cfg,gpus:cfg.fsdp===2?[0,1]:[0]});setConfirm(true)}finally{setBusy(false)}}
 const apply=values=>{const {gpus,...params}=values;set({...cfg,...params});setConfirm(false);notify(readOnly?'已填入表单 · 历史样本仅供预览':'已填入表单，请检查训练配置')}
 const gate=dataset?.kind==='studio'&&sys.studio_gates?.[cfg.mode+cfg.fsdp]?.status!=='PASS'
 const cap=gate?{status:'BLOCKED',blocked_by:'该组合的 Body Mask 训练尚未通过实测'}:(dataset?.kind==='studio'?sys.studio_profiles:sys.capability)?.[cfg.mode+cfg.fsdp]
 const start=async()=>{setBusy(true);try{const j=await post('jobs',{...cfg,gpus:cfg.fsdp===2?[0,1]:[0]});if(confirm)await post('jobs/'+j.id+'/start');refresh();open(j.id)}finally{setBusy(false)}}
 return <><section><h3>数据版本</h3><label className="ac-version">选择数据版本<select aria-label="选择数据版本" value={cfg.dataset} onChange={e=>change('dataset',e.target.value)}><option value="">选择版本以分析或训练</option>{ds.map(d=><option key={d.id} disabled={(!d.contract&&d.kind!=='history')||d.status!=='ready'} value={d.id}>{d.name} · v{d.version} {d.kind==='history'?' · 仅分析':!d.contract?' · 未开放':''}</option>)}</select></label></section>
 <AutoConfig cfg={cfg} dataset={dataset} apply={apply}/>
 <div className="overview"><section><h3>实验配置</h3><div className="form">
 <label>实验名称<input value={cfg.name} onChange={e=>change('name',e.target.value)}/></label>

 <label>基础模型<input readOnly value="π0.5 Base · JAX"/></label>
 <label>训练模式<select value={cfg.mode} onChange={e=>change('mode',e.target.value)}><option value="lora">LoRA</option><option disabled={sys.capability?.['full'+cfg.fsdp]?.status!=='PASS'} value="full">Full Fine-tuning {sys.capability?.['full'+cfg.fsdp]?.status==='PASS'?'':'· 待验收'}</option></select></label>
 <label>GPU 分配<select value={cfg.fsdp} onChange={e=>{setConfirm(false);set({...cfg,fsdp:+e.target.value,batch:+e.target.value})}}><option value={1}>GPU 0 · 单卡</option><option value={2}>GPU 0 + GPU 1 · FSDP ×2</option></select></label>
 {Object.entries({batch:'Batch Size',lr:'峰值学习率',steps:'训练步数',save:'保存间隔',validation:'验证间隔',warmup:'Warmup Steps',seed:'随机种子',decay_steps:'余弦衰减步数',decay_lr:'结束学习率',clip:'梯度裁剪'}).map(([k,v])=><label key={k}>{v}<input type="number" step="any" value={cfg[k]} onChange={e=>change(k,Number(e.target.value))}/></label>)}</div>
 <Protection cfg={cfg} change={change}/>
 <p>初始步数用于接口短测。正式超参数需按数据规模设置。仅允许已验证的 Batch Size。</p>
 {dataset?.contract?.axes&&<div className="hint">Body Mask · 动作监督与 Loss 共 {dataset.contract.axes.actions.length} 维<p>{dataset.contract.axes.actions.map(i=>dataset.contract.action_names[i]).join(' · ')}</p></div>}
 {dataset?.kind==='fixture'&&<div className="hint">测试 Fixture · 仅用于验证软件，不代表抓取效果。</div>}
 {confirm&&<div className="review"><h4>启动前确认</h4>{cfg.name} · {dataset.name} · {cfg.mode} · {cfg.fsdp} GPU · Batch {cfg.batch} · {cfg.steps} steps<p>保存间隔 {cfg.save} · 验证间隔 {cfg.validation} · LR {cfg.lr} · Warmup {cfg.warmup} · Seed {cfg.seed} · 衰减 {cfg.decay_steps} → {cfg.decay_lr} · 裁剪 {cfg.clip}</p><p>最佳快照 {cfg.save_best?'开启':'关闭'} · 预警 {cfg.warn_patience} 次 · 早停 {cfg.early_stopping?cfg.patience+' 次':'关闭'} · 最小改善量 {cfg.min_delta}</p></div>}
 {cap?.blocked_by&&<div className="hint">暂不能启动 · {cap.blocked_by}。{sys.isolation?'训练配置仅供查看。':'仍可保存配置。'}</div>}
 <div className="row"><button disabled={!!sys.isolation||readOnly||busy||cap?.status!=='PASS'||(confirm&&!cap?.available)} className="primary" onClick={()=>confirm?start():check()}>{confirm?'确认并启动':'检查训练配置'}<ArrowRight/></button>
 <button disabled={gate||!!sys.isolation||readOnly||busy} onClick={()=>confirm?setConfirm(false):start()}>{confirm?'返回修改':'保存草稿'}</button></div></section>
 <div><section><h3>能力验收</h3>{Object.entries(sys.capability||{}).map(([k,v]:any)=><div className="entry" key={k}><b>{k.slice(0,-1).toUpperCase()} · {k.slice(-1)} GPU</b><Badge value={v.status}/></div>)}<p>{sys.capability?.['full'+cfg.fsdp]?.reason||'Full 配置已加载，请核对验收状态。'}</p></section>
 <section><h3>可用显存</h3>{sys.gpu?.map(g=><div className="entry" key={g.index}>GPU {g.index}<b>{fixed(g.free/1024,1)} GiB</b></div>)}<p>超出基准 Batch 需同版本、同硬件通过压测。恢复入口位于模型管理。</p></section></div></div>
 <section><h3>已保存的配置</h3><JobsTable open={open} jobs={jobs.filter(j=>j.status==='draft')}/></section></>
}

function Monitor({jobs,id,open,sys}){
 const j=jobs.find(j=>j.id===id)||jobs.find(active)||jobs.find(j=>j.last)||jobs[0]
 const m=useQuery(j?'experiments/'+j.id+'/metrics?chart=true':'',[],1500),log=useQuery(j?'jobs/'+j.id+'/logs':'',null,3500),models=useQuery('models',null)
 if(!j)return <section>暂无训练记录</section>
 const key='jobs/'+j.id, cur=j.last?.step||j.config.resume?.step||0
 const saved=models?.filter(x=>x.job===j.id).map(x=>'Step '+x.step).join(' / ')
 const profile=(j.config.studio?sys.studio_profiles:sys.capability)?.[j.config.mode+j.config.fsdp]
 const waiting=active(j)&&!j.last
 const left=j.config.steps-cur
 const recent=m.slice(-5)
 const interval=m.length>=6&&(recent[4].time-recent[0].time)/(recent[4].step-recent[0].step)
 const estimating=typeof interval==='number'&&Number.isFinite(interval)&&interval>0
 const eta=j.stop_reason==='early_stop'?'已早停':j.status==='completed'?'已完成':j.status==='stopping'?'停止中':!active(j)?'—':left<=0?'收尾中':
   waiting?'等待首步':estimating?elapsed(Math.ceil(left*Number(interval))):'采集中'
 const stage=active(j)&&j.storage?.paused?'训练已暂停。':j.validating?'正在计算验证损失。':j.guard?.improved&&j.config.save_best&&j.best?.step!==j.guard.best_step&&active(j)?'正在保存最佳快照。':j.status==='queued'?'等待分配训练资源。':j.status==='stopping'?'等待训练进程安全停止。':
   waiting?(/(^|\n)JIT \d+/.test(log?.log??'')?'已进入 JAX 编译与首步计算，完成后显示 Loss。':
     '等待本次训练的首条指标。模型加载和初始化期间，步数保持不变。'):
   active(j)&&left<=0?'优化步数已达目标，等待训练进程完成保存和退出。':
   active(j)&&!estimating?'收集至少 6 条训练指标后，按近期步速估算剩余时间。':''
 const act=async(method)=>{if(window.confirm(method==='stop'?(j.config.retention?'停止训练并保留现有快照？未到保存点的更新不会另存。':'请求正常停止，保存当前进度？'):'启动此草稿？')){await post(key+'/'+method);refresh();notify('已提交')}} 
 return <><section><div className="sectionhead"><div className="row"><select value={j.id} onChange={e=>open(e.target.value)}>{jobs.map(x=><option value={x.id} key={x.id}>{x.config.name} · {x.id.slice(0,6)}</option>)}</select><Badge value={j.status}/>{j.config.fixture&&<small>Fixture</small>}</div>
 {active(j)&&<button disabled={j.status==='stopping'} onClick={()=>act('stop')}><Square/>正常停止</button>}{j.status==='draft'&&<button disabled={!profile?.available} onClick={()=>act('start')}>启动草稿</button>}</div>
 {j.status==='draft'&&profile?.blocked_by&&<div className="hint">{profile.blocked_by}</div>}
 <div className="stats"><div>Step<b>{cur} / {j.config.steps}</b></div><div>Loss<b>{waiting?'等待首步':fixed(j.last?.loss)}</b></div><div>训练耗时<b>{j.started?elapsed((j.ended||Date.now()/1000)-j.started):'—'}</b></div><div>预计剩余<b>{eta}</b></div></div>
 <Meter n={100*cur/j.config.steps}/>{stage&&<p role="status">{stage}</p>}<p>{j.config.mode} · GPU {j.config.gpus.join(' + ')} · Checkpoint {models===null?'查询中':saved||'暂无快照'}</p>{j.error&&<div className="hint">{j.error}</div>}</section>
 <Validation job={j} metrics={m}/>
 <Gap job={j.id}/>
 <section><h3>Loss 训练曲线</h3><Chart series={[line(m,'loss','Training Loss'),line(m,'validation_loss','Validation Loss')]}/></section>
 <div className="grid">{[['lr','学习率'],['seconds','Step Time · 秒']].map(([k,s])=><section key={k}><h3>{s}</h3><Chart height={190} series={[line(m,k,s)]}/></section>)}
 {[1,2].map(k=><section key={k}><h3>{k===1?'GPU 利用率 · %':'GPU 显存 · MiB'}</h3><Chart height={190} series={[0,1].map(i=>({name:'GPU '+i,data:m.filter(v=>v.gpus?.[i]).map(v=>[v.step,v.gpus[i][k]])}))}/></section>)}</div>
 <section><h3>训练日志</h3><pre>{log?.log||'暂无日志'}</pre><details><summary>配置快照</summary><pre>{JSON.stringify(j.config,null,2)}</pre></details></section></>
}

function Experiments({jobs,open,me}){
 const [chosen,set]=useState<string[]>([]),models=useQuery('models')
 const score=(j)=>{const v=models.find(x=>x.job===j.id&&x.step===j.last?.step)?.physical;return v?fixed(100*v.success/v.count,1)+'% ('+v.success+'/'+v.count+')':'无实测记录'}
 const ids=chosen.length?chosen:jobs.filter(j=>j.last).slice(0,3).map(j=>j.id)
 const compared=useQuery(ids.length?'compare?ids='+ids.join(','):'',[])
 return <><Evaluation models={models} jobs={jobs} me={me}/><section><h3>离线对比</h3><div className="row">{jobs.filter(j=>j.last).map(j=><button key={j.id} className={ids.includes(j.id)?'chosen':''} onClick={()=>set(ids.includes(j.id)?ids.filter(x=>x!==j.id):[...ids,j.id].slice(-12))}>{j.config.name}</button>)}</div>
 <Chart series={compared.map(({job,metrics})=>line(metrics,'loss',job.config.name))}/>
 <div className="scroll"><table><thead><tr>{['实验','数据版本','训练模式','Batch','峰值 LR','Step','Validation Loss','固定训练集 Loss','实机成功率'].map(x=><th key={x}>{x}</th>)}</tr></thead><tbody>
 {compared.map(({job:j,metrics:m})=>{let e=m.filter(x=>x.validation_loss!=null).at(-1);return <tr key={j.id}><td><button className="link" onClick={()=>open(j.id)}>{j.config.name}</button></td><td>{j.config.dataset.slice(0,9)}</td><td>{j.config.mode} ×{j.config.fsdp}</td><td>{j.config.batch}</td><td>{j.config.lr}</td><td>{e?.step||'—'}</td><td>{fixed(e?.validation_loss)}</td><td>{fixed(e?.train_eval_loss)}</td><td>{score(j)}</td></tr>})}
 </tbody></table></div><p>此处是实验末次验证记录。训练验证采样按各实验配置执行，跨快照请使用上方固定复评。</p>
 {compared.map(({job:j})=><details key={j.id}><summary>{j.config.name} · Episode 评估与参数</summary><pre>{JSON.stringify({config:j.config,evaluation:j.evaluations},null,2)}</pre></details>)}</section>
 <section><h3>全部实验</h3><JobsTable jobs={jobs} open={open}/></section></>
}
function Models({jobs,open,sys}){
 const models=useQuery('models'),exports=useQuery('exports',[],3000),[show,set]=useState(false)
 const act=async(path)=>{await post(path);refresh();notify('操作已提交')}
 return <><section><div className="sectionhead"><h3>模型与 Checkpoints</h3><button onClick={()=>set(!show)}><Archive/>{show?'隐藏归档':'显示归档'}</button></div>
 <ModelCatalog models={models.filter(v=>show||!v.archived)} jobs={jobs} actions={{
   open,isolation:sys.isolation,
   archive:v=>act('models/'+v.id+'/archive?archived='+!v.archived),
   exportModel:v=>act('models/'+v.id+'/export'),
   attach:(i,version)=>act('models/'+i+'/trials?version='+encodeURIComponent(version)),
   resume:async(v,steps)=>{
    const j=await post('jobs/'+v.job+'/resume?step='+v.step+'&steps='+steps)
    refresh();open(j.id)
   }
 }}/>
 </section>
 <section><h3>交付包</h3>{exports.map(v=><div key={v.id} className="entry"><b>{v.model}</b><Badge value={v.status}/>{v.size&&<a href={api+'exports/'+v.id+'/download'}><Download/>下载 · {size(v.size)}</a>}{v.error&&<small>{v.error}</small>}</div>)}<p>Fixture 仅供软件验证。训练包包含完整参数、配置、归一化资产、数据版本、IO 约定、评估记录与校验清单。</p></section></>
}
const routes=['overview','datasets','center','monitor','experiments','models','studio','runtime']
function currentRoute(){
 const [name,job]=window.location.hash.slice(1).split('/')
 const page=Math.max(0,routes.indexOf(name))
 return {page,id:page===3 && /^[a-z0-9]+$/.test(job||'') ? job : ''}
}
function App({me}){
 const [sys,set]=useState<any>({}),[online,connect]=useState(false),[toast,message]=useState('')
 const [{page,id},setRoute]=useState(currentRoute)
 const go=(index:number,job='')=>{
   window.location.hash=routes[index]+(index===3&&job?'/'+job:'')
 }
 useEffect(()=>{
   const sync=()=>setRoute(currentRoute())
   window.addEventListener('hashchange',sync)
   sync()
   return ()=>{window.removeEventListener('hashchange',sync)}
 },[])
 const jobs=useQuery('jobs',[],1500)
 useEffect(()=>{
 const source=new EventSource(api+'events')
 source.onmessage=(e)=>{connect(true);set(JSON.parse(e.data))}
 source.onerror=()=>connect(false)
 const error=(e)=>{e.preventDefault();message(String(e.reason?.message||e.reason))}
 const note=(e)=>message(e.detail)
 window.addEventListener('unhandledrejection',error);window.addEventListener('notice',note)
 return()=>{source.close();window.removeEventListener('unhandledrejection',error);window.removeEventListener('notice',note)}},[])
 useEffect(()=>{if(toast){const t=setTimeout(()=>message(''),5500);return()=>clearTimeout(t)}},[toast])
 // Do not return scrollTo's result as a React effect cleanup.
 useEffect(()=>{
   document.title=titles[page]+' · PI0.5 LAB'
   window.scrollTo(0,0)
 },[page,id])
 const open=(i:string)=>go(3,i)
 const props={id,sys,jobs,open,go}
 return <><aside><div className="brand"><div className="mark"><Layers size={24}/></div>PI0.5 <b>LAB</b></div>
 <p className="eyebrow">WORKSPACE</p><nav>{pages.map((name,i)=>{const Icon=icons[i];return <button key={name} aria-current={page===i?'page':undefined} className={page===i?'selected':''} onClick={()=>go(i)}><Icon/>{titles[i]}</button>})}</nav>
 <div className="host"><div className="row"><Server/> Training node</div><b>192.168.31.37</b><small>JAX 0.5.3 · OpenPI 215abfb</small></div></aside>
 <main><header><div className="row"><span>G1 Training</span><ChevronRight/><b>{pages[page]}</b></div><div className="row"><button className="link" onClick={()=>go(6)}>{me.local?'单人模式':me.id+' · '+roles[me.role]}</button>{!me.local&&<button onClick={async()=>{await post('access/logout');location.reload()}}>退出</button>}<span className={online?'live':'offline'}>{online?'实时连接':'连接中'}</span><small>{sys.time?new Date(sys.time*1000).toLocaleTimeString('zh-CN',{hour12:false}):''}</small></div></header>
 <article><div className="title"><h1>{titles[page]}</h1><small>{pages[page].toUpperCase()}</small></div>
 {[<Overview {...props}/>,<Datasets/>,<Center {...props}/>,<Monitor {...props}/>,<Experiments {...props} me={me}/>,<Models {...props}/>,<Studio me={me}/>,<Runtime me={me} sys={sys}/>][page]}
 </article></main>{toast&&<button className="toast" onClick={()=>message('')}>{toast}</button>}</>
}
createRoot(document.getElementById('root')!).render(<Gate>{me=><App me={me}/>}</Gate>)
