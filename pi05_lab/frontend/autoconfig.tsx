import React,{useState,useEffect} from 'react'
import {SlidersHorizontal,FlaskConical,Check,RefreshCw} from 'lucide-react'
import {post,req,elapsed,fixed,notify,size,stamp,useQuery,refresh} from './shared'
import './autoconfig.css'

const labels={mode:'模式',fsdp:'FSDP 设备',batch:'全局 Batch',lr:'峰值学习率',steps:'训练步数',warmup:'Warmup',save:'保存间隔',validation:'验证间隔',seed:'随机种子',clip:'梯度裁剪',decay_steps:'衰减步数',decay_lr:'结束学习率'}
const durations=[[0,'不限制'],[15,'15 分钟'],[60,'1 小时'],[180,'3 小时'],[360,'6 小时'],[720,'12 小时'],[1440,'24 小时'],[-1,'自定义']]
const running=(s)=>['queued','running','cancelling'].includes(s)
const status={queued:'排队中',running:'运行中',cancelling:'取消中',cancelled:'已取消',failed:'失败',completed:'已完成',interrupted:'已中断'}
const duration=s=>s==null?'未测量':elapsed(Math.ceil(s))
const mem=a=>a?.length?a.map(v=>fixed(v/1024,1)).join(' / ')+' GiB':'—'
const method=m=>m==='lora'?'LoRA':'Full'
function Facts({items}){
 return <div className="ac-facts">{Object.entries(items).map(([k,v])=><div key={k}><small>{k}</small><b>{String(v)}</b></div>)}</div>
}
function ProbeReport({job}){
 const t=job.trials||[],best=job.result?.best
 return <><p>{job.request.dataset==='fixture1'?'隔离合成集':'所选数据版本'} · {method(job.request.mode)} · {job.request.fsdp} GPU · 每档 2 步预热及 5 步计时</p>
 {!!t.length&&<div className="scroll"><table><thead><tr>{['Batch','实测样本/s','单步含加载','峰值 / 卡','余量 / 卡','状态'].map(h=><th key={h}>{h}</th>)}</tr></thead><tbody>
 {t.map(x=><tr key={x.batch}><td>{x.batch}</td><td>{fixed(x.throughput,2)}</td><td>{fixed(x.wall,3)} s</td><td>{mem(x.peak_mib)}</td><td>{mem(x.free_mib)}</td><td>{x.error||(x.safe?'通过':'余量或稳定性不足')}</td></tr>)}</tbody></table></div>}
 {best&&<div className="ac-note">本次建议 Batch {best.batch} · {fixed(best.throughput,2)} 样本/s。吞吐相近时优先稳定性和显存余量。合成结果不会扩大正式数据的 Batch 上限。</div>}</>
}
function Plan({job,cfg,apply}){
 const [index,pick]=useState(0)
 const r=job.result,a=r.analysis,h=r.hardware,o=r.options[index]
 return <>
 <Facts items={{'有效训练窗口':a.windows.train,'验证窗口':a.windows.validation,'完整轨迹 · 训练 / 验证':a.split.train+' / '+a.split.validation,'总帧数 / Hz':a.frames+' / '+a.fps}}/>
 <details><summary>查看数据质量与硬件扫描</summary>
 <p>每个动作窗口 {a.horizon} 帧 · 轨迹长度均值 {fixed(a.lengths.mean,1)} · 最短 / P25 / 中位 / P75 / 最长 {a.lengths.percentiles.join(' / ')}。按整条来源轨迹检查分集，训练集归一化已复算。</p>
 <p>State {a.state_dim} 维 · Action {a.action_dim} 维 · {Object.keys(a.cameras).length} 路图像 · {Object.keys(a.tasks).length} 类任务 · 最大类 {fixed(a.largest_share*100,1)}%。缺失结果标签 {a.missing_success??'未知'}，动作异常候选 {a.outliers}，最大间隔偏差 {fixed(a.max_interval_error_ms,3)} ms。{!a.clock_checks.length&&'缺少相机独立时钟证据。'}</p>
 <p>{h.physical_cores} 核 / {h.cores} 线程 · RAM {size(h.ram[1])} · 数据盘可用 {size(h.disk[2])} · 读取抽样 {fixed(a.sample_mib_s,1)} MiB/s（可能命中缓存）· 单帧加载中位 {fixed(a.reader_median_ms,1)} ms</p>
 {h.gpu.map(g=><p key={g.index}>GPU {g.index} · {g.name} · {g.util}% · 空闲 {fixed(g.free/1024,1)} / {fixed(g.total/1024,1)} GiB · {g.processes.length} 个进程</p>)}
 <p>JAX {a.model.jax} · {a.model.dtype} · OpenPI {a.model.commit.slice(0,10)} · 精度实测 {h.tested_precision?.types?.join(' / ')||'缺少同卡测试'}</p>
 {r.physical?.map(p=><p key={p.job+p.step}>实机记录 · {p.job.slice(0,8)} Step {p.step} · {p.record.success} / {p.record.count} · 来源 {p.record.source}</p>)}
 <pre>{h.driver+'\n'+h.cuda+'\n'+h.topology}</pre>
 <details><summary>逐维统计、任务分布与扫描明细</summary><pre>{JSON.stringify({analysis:a,hardware:h},null,2)}</pre></details></details>
 {Object.entries(r.blocked).map(([k,v])=><p key={k}>{k.toUpperCase()} · {String(v)}</p>)}
 {!o?<div className="hint">当前没有通过资源检查的配置。</div>:<>
 <div className="row ac-options">{r.options.map((x,j)=><button key={j} aria-pressed={index===j} onClick={()=>pick(j)}>{j===0?'推荐 · ':''}{method(x.config.mode)} · {x.config.fsdp} GPU</button>)}</div>
 <Facts items={{'建议步数 / 目标':o.plan.steps+' / '+o.plan.target,'预计训练时长':duration(o.plan.seconds),'预计等效遍历':fixed(o.plan.epochs,2)+' 次','实测样本 / 秒':fixed(o.timing?.throughput,2),'全局 / 每卡 Batch':o.config.batch+' / '+o.per_gpu,'峰值参考 / 卡':mem(o.peak_mib),'预计余量 / 卡':mem(o.headroom),'保存数 / 磁盘预算':o.plan.count+' / '+o.plan.reserve_gib+' GiB'}}/>
 <p><b>实测依据</b>　{o.source} · {o.evidence?.slice(0,10)}。训练量按 {({fast:'0.25',balanced:'3',quality:'8'})[job.request.strategy]} 次等效抽样估算。按预算、实测覆盖、显存余量和耗时排序。{job.request.strategy!=='quality'&&'同条件优先 LoRA。'}</p>
 {o.timing&&<p>初始开销 {duration(o.timing.init)} · 单步 {fixed(o.timing.wall,3)} s · 基准验证 {duration(o.timing.validation)} · 基准保存 {duration(o.timing.save)}</p>}
 <p>预估包含初始化、编译、加载、验证、保存和 10% 余量。完整目标预计 {duration(o.plan.target_seconds)}。参数由规则推算，实际效果需另行评估。</p>
 {o.plan.risks.map(s=><div className="ac-warning" key={s}>{s}</div>)}
 <div className="ac-compare"><h4>当前设置与推荐值</h4>{Object.entries(labels).map(([k,label])=><div key={k}><span>{label}</span><small>{cfg[k]!==o.config[k]?String(cfg[k])+' → ':''}</small><b>{o.config[k]}</b></div>)}</div>
 <p>余弦衰减 · EMA {o.ema??'关闭'} · 同步加载（0 个子进程）· 无梯度累积。分集和相机映射沿用数据版本。</p>
 <button className="primary" disabled={!o.can_apply||job.request.dataset!==cfg.dataset} onClick={()=>apply(o.config)}><Check size={16}/>应用推荐配置</button>
 </>}</>
}
function RawStatus(){
 const intake=useQuery('autoconfig/intake',null,30000)
 if(!intake)return null
 const {episodes,counts,issues,tasks}=intake
 return <details className="ac-intake">
  <summary>待发布 RAW · {intake.batches} 批 {episodes} 条　通过 {counts.approved||0} · 不通过 {counts.rejected||0} · 待核对 {issues.length}</summary>
  <p>审核通过的 MCAP 轨迹需完成动作映射和版本发布，随后由训练加载器计算有效样本数。</p>
  <p>{Object.entries(tasks).map(([tag,count])=>tag+' × '+count).join('　')}</p>
  {issues.length>0&&<><p>以下已通过轨迹包含时间间隔告警、采集端未判定或批次内少见标签。点击轨迹可打开原审核记录。</p>
   {issues.map(issue=><div key={issue.key} className="entry">
    <a href={'#studio/'+issue.key} target="_blank" rel="noopener noreferrer">{issue.repo} · EP {issue.index}</a>
    <small>{issue.tag} · {issue.reasons.join('，')}</small>
   </div>)}</>}
 </details>
}
export function AutoConfig({cfg,dataset,apply}){
 const [strategy,setStrategy]=useState('balanced'),[minutes,budget]=useState(0),[custom,setCustom]=useState(90)
 const [mode,prefer]=useState('auto'),[fsdp,device]=useState(0),[selected,select]=useState(''),[job,setJob]=useState<any>(null)
 const [busy,wait]=useState(false),[confirm,ask]=useState(false),[synthetic,fixture]=useState(true),[rounds,count]=useState(3)
 const history=useQuery('autoconfig',[],4500)
 const currentHistory=history.map(x=>x.id===job?.id?job:x)
 const active=currentHistory.find(x=>running(x.status))
 const readOnly=dataset?.kind==='history'
 const changed=job?.kind==='plan'&&job.request.dataset!==cfg.dataset
 useEffect(()=>{select('');setJob(null);ask(false);fixture(true)},[cfg.dataset])
 useEffect(()=>{
  if(!selected)return
  let alive=true,t
  const poll=async()=>{try{
   const x=await req('autoconfig/'+selected)
   if(!alive)return
   setJob(x)
   if(running(x.status))t=setTimeout(poll,1800)
  }catch(e){if(alive)notify(String(e))}}
  poll();return()=>{alive=false;clearTimeout(t)}
 },[selected])
 const go=async(kind)=>{
  wait(true)
  try{
   const request=kind==='probe'?{dataset:cfg.dataset,mode:mode==='auto'?cfg.mode:mode,fsdp:fsdp||cfg.fsdp,rounds,synthetic,confirmed:true}:{dataset:cfg.dataset,mode,fsdp,strategy,minutes:(minutes<0?custom:minutes)||null}
   const r=await post('autoconfig/'+kind,request)
   select(r.id);setJob(r);ask(false);refresh()
  }catch(e){notify(String(e))}finally{wait(false)}
 }
 const disabled=busy||!dataset||!!active||running(job?.status)
 return <section className="ac">
 <div className="sectionhead"><h3>智能配置 <small>AutoConfig</small></h3>
 <select aria-label="推荐与压测记录" value={selected} onChange={e=>{select(e.target.value);setJob(null)}}><option value="">推荐与压测记录</option>{currentHistory.map(r=><option key={r.id} value={r.id}>{r.kind==='plan'?'推荐':'压测'} · {r.request.mode} · {status[r.status]} · {stamp(r.created)}</option>)}</select></div>
 <RawStatus/>
 <div className="ac-grid">
 <label>训练策略<select value={strategy} onChange={e=>setStrategy(e.target.value)}><option value="fast">Fast · 快速验证</option><option value="balanced">Balanced · 均衡训练</option><option value="quality">Quality · 质量优先</option></select></label>
 <label>时间预算<select value={minutes} onChange={e=>budget(+e.target.value)}>{durations.map(([v,s])=><option key={v} value={v}>{s}</option>)}</select></label>
 {minutes<0&&<label>分钟<input type="number" min="1" max="525600" value={custom} onChange={e=>setCustom(+e.target.value)}/></label>}
 <label>模式偏好<select value={mode} onChange={e=>prefer(e.target.value)}><option value="auto">自动比较</option><option value="lora">LoRA</option><option value="full">Full</option></select></label>
 <label>GPU 偏好<select value={fsdp} onChange={e=>device(+e.target.value)}><option value="0">自动分配</option><option value="1">GPU 0</option><option value="2">GPU 0 + 1</option></select></label>
 </div>
 <div className="row ac-options"><button className="primary" disabled={disabled||(minutes<0&&(!Number.isInteger(custom)||custom<1))} onClick={()=>go('recommend')}><SlidersHorizontal size={16}/>智能配置 AutoConfig</button>
 <button disabled={disabled} onClick={()=>ask(!confirm)}><FlaskConical size={16}/>Batch 压力测试</button>
 {!dataset?<small>请先选择数据版本</small>:readOnly?<small>历史版本仅供分析，禁止正式训练</small>:<small>应用后仍需确认启动</small>}</div>
 {confirm&&<div className="review"><h4>确认独立压力测试</h4>
 <p>{method(mode==='auto'?cfg.mode:mode)} · {fsdp||cfg.fsdp} GPU。自动偏好下使用下方表单的模式和卡数。测试占用所选 GPU，临时权重结束后清理。</p>
 <div className="row"><select aria-label="测试数据" value={synthetic?'test':'version'} onChange={e=>fixture(e.target.value==='test')}><option value="test">仅用隔离合成集</option>{!readOnly&&<option value="version">使用已发布版本</option>}</select>
 <select aria-label="测试档数" value={rounds} onChange={e=>count(+e.target.value)}>{[2,3,4,5].map(n=><option key={n} value={n}>最多 {n} 档</option>)}</select>
 <button disabled={disabled} onClick={()=>go('probe')}>确认开始压测</button></div></div>}
 {active&&active.id!==selected&&<button onClick={()=>select(active.id)}>查看进行中的任务</button>}
 {job&&<div className="ac-result">
 <div className="sectionhead"><b>{job.kind==='plan'?'推荐报告 · '+job.request.strategy+' · '+(job.request.minutes?job.request.minutes+' 分钟':'不限时'):'Batch 压测'} · {status[job.status]}</b><small>{stamp(job.created)}</small></div>
 {running(job.status)&&<div className="row"><RefreshCw size={14}/>{job.stage||'等待 Worker'}<button disabled={job.status==='cancelling'} onClick={async()=>{await post('autoconfig/'+job.id+'/cancel');refresh()}}>取消任务</button></div>}
 {job.error&&<p className="ac-warning">{job.error}</p>}
 {job.kind==='probe'?<ProbeReport job={job}/>:changed?<p>请选择该报告对应的数据版本。</p>:job.result&&<Plan key={job.id} job={job} cfg={cfg} apply={apply}/>}
 </div>}
 </section>
}
