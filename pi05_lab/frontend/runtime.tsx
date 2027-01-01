import React,{useEffect,useState} from 'react'
import {ShieldCheck,Video,Square,History} from 'lucide-react'
import {api,post,refresh,notify,stamp,fixed,Chart,useQuery} from './shared'
import './runtime.css'

const status={queued:'等待资源',loading:'模型预热',connecting:'连接相机',running:'只读推理中',stopping:'正在结束',completed:'已结束',cancelled:'已手动结束',failed:'测试失败',interrupted:'已中断'}
const reviews={review:'待复查',reject:'预测异常',consistent:'符合预期'}
const axes=['J1','J2','J3','J4','J5','J6','J7','夹爪']
const labels=['头部 · 左目','左腕','右腕']

function Skeleton({sim}){
 const [k,pick]=useState(1)
 const links=sim.links
 return <div className="rt-plot">
 <div className="sectionhead"><b>左臂轨迹预览</b><small>当前 → 第 {k} / 50 步</small></div>
 <div className="rt-views">{[0,1].map(d=>{
   const all=links.flat()
   const cx=all.reduce((a,v)=>a+v[d],0)/all.length
   const cz=all.reduce((a,v)=>a+v[2],0)/all.length
   const scale=70/Math.max(.25,...all.map(v=>Math.max(Math.abs(v[d]-cx),Math.abs(v[2]-cz))))
   const x=v=>110+(v[d]-cx)*scale,y=v=>88-(v[2]-cz)*scale
   const points=a=>a.map(v=>x(v)+','+y(v)).join(' ')
   return <svg viewBox="0 0 220 178" key={d} role="img" aria-label={d?'YZ 侧投影':'XZ 侧投影'}>
     <text x="8" y="17" fill="#96b7b3" fontSize="11">{d?'Y':'X'} · Z</text>
     <polyline points={points(links.map(a=>a[7]))} fill="none" stroke="#ecaa61" strokeWidth="2"/>
     <polyline points={points(links[0])} fill="none" stroke="#81aaa5" strokeWidth="4" strokeDasharray="4 3"/>
     <polyline points={points(links[k])} fill="none" stroke="#50dbc0" strokeWidth="3"/>
     {links[k].map((v,i)=><circle key={i} cx={x(v)} cy={y(v)} r="3.2" fill={i===7?'#ecaa61':'white'}/>)}
   </svg>
 })}</div>
 <input type="range" aria-label="轨迹步" value={k} min={1} max={50} onChange={e=>pick(+e.target.value)}/>
 <small>虚线为实测姿态，绿色为预测，橙色为腕端路径。固定其他关节，仅检查采样姿态。未建模末端工具、桌面与篮筐。</small>
 </div>
}

function Review({r}){
 const [verdict,set]=useState('review'),[text,write]=useState(''),[source,origin]=useState(''),[csv,load]=useState('')
 async function save(){
   await post('runtime/'+r.id+'/review',{text,verdict});write('');refresh();notify('已保存影子测试记录')
 }
 async function mapping(){
   await post('runtime/'+r.id+'/mapping',{source,csv});refresh();notify('已保存映射分析，未应用到模型')
 }
 return <section>
   <h3>影子测试记录</h3>
   <div className="row"><select aria-label="记录结论" value={verdict} onChange={e=>set(e.target.value)}>{Object.keys(reviews).map(x=><option key={x} value={x}>{reviews[x]}</option>)}</select>
    <input className="rt-note" maxLength={500} placeholder="记录场景、预测或异常，不计入实机成功率" value={text} onChange={e=>write(e.target.value)}/>
    <button disabled={!text.trim()} onClick={save}>保存记录</button></div>
   {r.notes?.map((n,i)=><p key={i}>{stamp(n.time)} · {reviews[n.verdict]} · {n.text}</p>)}
   <details><summary>夹爪反馈映射核对</summary>
    <p>仅使用同一设备、同一时段的原生反馈，上传两列 CSV（timestamp_ns,position）。按 ±12 ms 配对，线性拟合只用于核对。静态数据无法标定，结果不会写入策略。</p>
    <div className="row"><input value={source} maxLength={150} placeholder="参考数据来源" onChange={e=>origin(e.target.value)}/><input type="file" accept=".csv" onChange={async e=>{load('');const f=e.target.files?.[0];if(f&&f.size<=500000)load(await f.text());else notify('文件上限 500 KB')}}/><button disabled={!csv||source.trim().length<3} onClick={mapping}>核对映射</button></div>
    {r.mappings?.map(v=><p key={v.id}>{v.source} · {v.count} 对 · 原生反馈 ≈ {fixed(v.slope)} × 宽度 mm + {fixed(v.bias)} · 范围 {v.support_mm.map(x=>fixed(x,2)).join('–')} mm · 最大残差 {fixed(v.max_residual)} · {v.consistent?'拟合待人工复核':'拟合不一致'}</p>)}
   </details>
 </section>
}

function Detail({id,busy}){
 const [idx,index]=useState(0),[axis,choose]=useState(0)
 const [filtered,toggle]=useState(true)
 const data=useQuery('runtime/'+id+'?index='+idx,null,busy?320:30000)
 const [snapshot,set]=useState<any>(null),[lost,timeout]=useState(false)
 useEffect(()=>{
  if(data){set(data);timeout(false)}
  if(!busy)return
  const timer=window.setTimeout(()=>timeout(true),2300)
  return ()=>window.clearTimeout(timer)
 },[data,busy])
 const v=data||snapshot
 if(!v)return <section>加载记录…</section>
 const {session:r,frame:f,pred:q,ready,history}=v
 const guard=q?.guard
 const display=filtered&&guard ? guard.values : q?.action
 const gs=r.guard_summary
 const s=r.summary
 const active=busy&&r.status==='running'
 const n=q?.frame||f?.frame
 const stale=active&&(lost||!q||v.time-q.time>1)
 return <>
 <section>
  <div className="sectionhead"><h3>PUT · {r.step} <span className="chip">{status[r.status]}</span></h3><small>{stamp(r.created)} · GPU {r.gpu} · {r.duration} 秒</small></div>
  {lost&&<p className="rt-alert">画面更新中断，正在显示上一帧。请核实服务器状态。</p>}
  {r.error&&<p className="rt-alert">{r.error}</p>}
  {busy&&<p>{active?'已观测 '+Math.floor(v.time-r.observing)+' 秒':v.stage?.message||'等待进程启动'}</p>}
  {n?<><div className="rt-cam"><div>{labels.map(a=><span key={a}>{a}</span>)}</div>
   <img src={api+'runtime/'+id+'/frames/'+n} alt="G1 头部、左腕、右腕同步画面"/>
   <div><span>{active?!stale?'实时观测':'画面待更新':'历史画面'} · #{n}</span><span>{f.device} · {f.firmware}</span><span>{ready?.device}</span></div></div>
   {!busy&&s?.predictions>0&&<div className="row rt-replay"><History/>预测回放 {idx||s.predictions} / {s.predictions}<input aria-label="预测回放" type="range" min="1" max={s.predictions} value={idx||s.predictions} onChange={e=>index(+e.target.value)}/></div>}
   <div className="rt-values">{[
    ['推理耗时',q?fixed(q.inference_ms,1)+' ms':'—'],['接收至预览',q?fixed(q.age_ms,1)+' ms':'—'],
    ['相机对头部偏差',fixed(f.skew,2)+' ms'],['关节对头部偏差',fixed(f.joint_skew,2)+' ms'],['夹爪实测宽度',fixed(f.state[7]*1000,2)+' mm']
   ].map(([l,val])=><div key={l}><small>{l}</small><b>{val}</b></div>)}</div>
   <small>同步指标来自观测 #{f.frame} · 相机 ≤ 20 ms · 关节 ≤ 12 ms。{q&&'画面与预测绑定在 #'+q.frame+'。'}</small>
   </>:<div className="rt-empty"><Video/> 尚无同步画面</div>}
  {s&&<p>同步观测 {s.frames} 组 · 预测 {s.predictions} 次 {s.flags&&' · 推理中位数 '+fixed(s.median_ms,1)+' ms · 接收至预览 P95 '+fixed(s.p95_age_ms,1)+' ms'}</p>}
  {s?.flags&&<p className="rt-alert">原始预测风险次数　角度 {s.flags.angles}　速度 {s.flags.speed}　接触 {s.flags.contacts}　夹爪越界 {s.flags.grip_out}　状态超出训练分位区间 {s.flags.ood}</p>}
  {gs&&<p>离线复核 {gs.count} 次 · 限速后仍超限 {gs.speed} 次 · 峰值 {fixed(gs.raw_peak,2)} → {fixed(gs.peak,2)} rad/s · 夹爪显示修正 {gs.clipped} 个点</p>}
  <details><summary>测试日志与原始记录</summary><p>{r.id} · {ready?.prompt}</p><pre>{v.log||'暂无日志'}</pre>
  {!busy&&s?.frames>0&&<div className="row"><a href={api+'runtime/'+id+'/records/frames'}>下载观测 JSONL</a>{s.predictions>0&&<a href={api+'runtime/'+id+'/records/predictions'}>下载预测 JSONL</a>}</div>}</details>
 </section>
 {guard&&<section>
  <div className="sectionhead"><h3>动作复核 · #{n}</h3><span className="chip">执行锁定</span></div>
  <div className="row">
   <button className={filtered?'primary':''} aria-pressed={filtered} onClick={()=>toggle(true)}>限速预览</button>
   <button className={!filtered?'primary':''} aria-pressed={!filtered} onClick={()=>toggle(false)}>原始预测</button>
   <small>切换关节曲线、夹爪目标和轨迹投影。仅供对照，不向机器人发令。</small>
  </div>
  <p>关节峰值 {fixed(q.sim.peak_rad_s,2)} → {fixed(guard.sim.peak_rad_s,2)} rad/s · 限速后超限 {guard.sim.speed} 步 · 终点最大偏差 {fixed(guard.end_error,4)} rad</p>
  <p>夹爪按 0–100 显示，修正 {guard.clipped} / 50 个点，最大改变量 {fixed(guard.max_grip_change,3)}。未验证闭合速度、力度或释放时机。</p>
  <div className="rt-alert">与最近训练起点的最大关节差 {fixed(guard.start_distance,3)} rad · 训练起点间最近距离 P95 {fixed(guard.start_p95,3)} rad
   {guard.flags.includes('outside_start')&&' · 偏离示教起点'}
   {guard.flags.includes('grip_transition')&&' · 首步夹爪跨过开合分界'}
   <br/>预览从当前反馈静止起算。限速后角度超限 {guard.sim.angles} 帧 · 自碰撞候选 {guard.sim.contacts.join('、')||'未检出'}。未检查真实场景。</div>
 </section>}
 {q&&<div className="grid">
  <section>
   <div className="sectionhead"><h3>反馈与预测</h3><select aria-label="选择关节" value={axis} onChange={e=>choose(+e.target.value)}>{axes.map((a,i)=><option key={a} value={i}>{a}</option>)}</select></div>
   {axis<7?<Chart height={225} series={[{name:'实测 rad',data:history.map(a=>[a[0],a[axis+1]])},{name:filtered&&guard?'限速预览 rad':'原始预测 rad',data:display.map((a,j)=>[Math.round(j*1000/30),a[axis]])}]}/>:
   <><Chart height={165} series={[{name:'实测开度 mm',data:history.map(a=>[a[0],a[8]*1000])}]}/><Chart height={165} series={[{name:filtered&&guard?'显示限幅':'原始目标',data:display.map((a,j)=>[Math.round(j*1000/30),a[7]])}]}/></>}
   <p>横轴为相对观测时刻的毫秒数，50 步预测按 30 Hz 展开。机器人未跟随预测运动。</p>
   <div className="rt-joints">{axes.slice(0,7).map((k,j)=><button key={k} onClick={()=>choose(j)}><small>{k}</small><b>{fixed(q.state[j],3)}</b><span>{fixed(display[0][j],3)}</span></button>)}</div>
   <small>上行为当前反馈，下行为{filtered&&guard?'限速预览':'原始预测'}首步，单位 rad。</small>
  </section>
  <section><Skeleton sim={filtered&&guard?guard.sim:q.sim}/>
   <div className="rt-alert">原始预测 · 首步最大偏差 {fixed(q.first_rad,3)} rad · 峰值 {fixed(q.sim.peak_rad_s,2)} rad/s<br/>
   {q.transitions&&<>首步速度超限 {q.transitions.initial.map(j=>'J'+j).join('、')||'无'} · 后续超限 {q.transitions.later} 步<br/></>}
   角度超限 {q.sim.angles} 帧 · 夹爪越界 {q.grip_out} 步<br/>
   夹爪预测 {fixed(Math.min(...q.action.map(a=>a[7])),3)} 至 {fixed(Math.max(...q.action.map(a=>a[7])),3)} · 原生目标 0–100<br/>
   自碰撞候选 {q.sim.contacts.join('、')||'未检出'} · 超出训练分位区间 {q.ood.map(a=>axes[a]).join('、')||'无'}</div>
  </section>
 </div>}
 {!busy&&<Review r={r}/>}
 </>
}

function Panel({sys}){
 const cat=useQuery('runtime',null,1800)
 const [step,pick]=useState(12788),[gpu,card]=useState(0),[duration,limit]=useState(30),[ok,confirm]=useState(false),[sel,select]=useState(''),[pending,wait]=useState(false)
 if(!cat)return <section>正在读取测试记录…</section>
 const current=cat.sessions.find(r=>cat.live.includes(r.status))
 const id=current?.id||sel||cat.sessions[0]?.id
 const opts=sys.gpu||[]
 const dev=opts.find(v=>v.index===gpu)
 const available=dev&&!dev.processes.length&&dev.free>=30000&&dev.util<10
 async function start(){
  wait(true)
  try{const r=await post('runtime',{step,gpu,duration,readonly:ok});select(r.id);confirm(false);refresh()}finally{wait(false)}
 }
 return <div className="runtime">
  <section>
   <div className="sectionhead"><h3 className="row"><ShieldCheck/> G1 · 左手放置</h3><span className="chip">只读影子模式 · 无运动输出</span></div>
   <div className="rt-options">
   <label>PUT · Full EMA<select value={step} disabled={!!current} onChange={e=>pick(+e.target.value)}>{cat.steps.map(n=><option value={n} key={n}>Step {n}</option>)}</select></label>
   <label>计算设备<select value={gpu} disabled={!!current} onChange={e=>card(+e.target.value)}>{opts.map(v=><option key={v.index} value={v.index}>GPU {v.index} · 空闲 {fixed(v.free/1024,1)} GiB</option>)}</select></label>
   <label>观测时长<select value={duration} disabled={!!current} onChange={e=>limit(+e.target.value)}>{[10,30,60,120,180].map(n=><option key={n} value={n}>{n} 秒</option>)}</select></label>
   {current?<button className="rt-stop" onClick={async()=>{await post('runtime/'+current.id+'/stop');refresh()}}><Square/>结束只读测试</button>:
   <button className="primary" disabled={pending||!ok||!available||!cat.steps.includes(step)} onClick={start}><Video/>开始只读测试</button>}
   </div>
   {!current&&<label className="row rt-check"><input type="checkbox" checked={ok} onChange={e=>confirm(e.target.checked)}/>我确认仅采集三路画面与关节反馈，保存到服务器并做离线分析。{!available&&' 所选 GPU 暂不可用。'}</label>}
   <div className="rt-alert">仅接收反馈，未申请运动控制权。SDK 宽度由米换算为毫米输入模型，全行程标定待验证。历史预测存在提前松爪风险。结束测试只会停止采集与推理。</div>
  </section>
  <div className="sectionhead rt-history"><h3>测试会话</h3><select aria-label="测试会话" disabled={!!current} value={id||''} onChange={e=>select(e.target.value)}>{cat.sessions.map(r=><option key={r.id} value={r.id}>{stamp(r.created)} · {r.step} · {status[r.status]}</option>)}</select></div>
  {id?<Detail key={id} id={id} busy={!!current}/>:<section className="rt-empty"><Video/>暂无记录 · 测试开始后显示同步画面和关节轨迹</section>}
 </div>
}
export default function Runtime({me,sys}){
 return ['admin','trainer'].includes(me.role)?<Panel sys={sys}/>:<section>仅管理员和训练员可以查看真机数据。</section>
}
