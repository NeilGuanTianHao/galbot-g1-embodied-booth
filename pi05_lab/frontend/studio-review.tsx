import React,{useEffect,useState,useRef} from 'react'
import {api,stamp,post,useQuery,refresh,notify} from './shared'
import {ChevronLeft,ChevronRight,Maximize2,Play,Pause,Check} from 'lucide-react'

export const body={left_arm:'左臂',right_arm:'右臂',left_gripper:'左夹爪',right_gripper:'右夹爪'}
export const states={pending:'待审核',reviewing:'审核中',approved:'已通过',repair:'待修复',rejected:'不通过',uncertain:'待复审'}
export const results={unknown:'未判定',success:'成功',partial:'部分成功',failure:'失败'}
export const options=(dict)=>Object.entries(dict).map(([k,v])=><option key={k} value={k}>{String(v)}</option>)
export const split=(s:string)=>Array.from(new Set(s.split(/[,，]/).map(x=>x.trim()).filter(Boolean)))
const toggle=(list,x)=>list.includes(x)?list.filter(i=>i!==x):[...list,x]
export const profiles={left:['left_arm','left_gripper'],right:['right_arm','right_gripper'],both:Object.keys(body),mixed:['left_arm','left_gripper','right_gripper']}
export const labels={left:'左臂 + 左夹爪',right:'右臂 + 右夹爪',both:'双臂协同',mixed:'左臂 + 双夹爪'}
export function Mask({doc,change,locked}){
 return <div><div className="entry"><b>Body Mask</b><select aria-label="动作模板" value="" onChange={e=>change({actions:profiles[e.target.value]})}><option value="" disabled>动作模板</option>{Object.keys(labels).map(k=><option value={k} key={k} disabled={profiles[k].some(x=>locked.includes(x))}>{labels[k]}</option>)}</select></div>
 <div className="st-mask"><small>末端与夹爪</small><small>State</small><small>动作 / Loss</small>{Object.entries(body).map(([k,name])=><React.Fragment key={k}><span>{name} {locked.includes(k)&&<small>锁定</small>}</span>{['state','actions'].map(field=><input aria-label={name+field} type="checkbox" key={field} disabled={field==='actions'&&locked.includes(k)} checked={doc[field].includes(k)} onChange={()=>change({[field]:toggle(doc[field],k)})}/>)}</React.Fragment>)}</div></div>
}
function Plot({series,n,frame,fields,seek}){
 const [axis,set]=useState(0)
 if(!series?.action?.length||!series?.['observation.state']?.length)return <p>无可用曲线</p>
 const a=series.action.map(x=>x[axis]),s=series['observation.state'].map(x=>x[axis])
 const all=a.concat(s).filter(x=>Number.isFinite(x))
 const low=all.reduce((a,b)=>Math.min(a,b),Infinity),high=all.reduce((a,b)=>Math.max(a,b),-Infinity)
 const line=x=>x.map((v,i)=>Number.isFinite(v)?(i&&Number.isFinite(x[i-1])?'L':'M')+i*1000/(n-1)+' '+(100-(v-low)*90/(high-low||1)):'').join('')
 return <div className="st-plot"><div className="row"><select aria-label="曲线维度" value={axis} onChange={e=>set(+e.target.value)}>{fields.map((f,i)=><option key={f} value={i}>{f}</option>)}</select>
 <b style={{color:'#00836e'}}>State {s[frame]?.toFixed(4)}</b><b style={{color:'#c06b23'}}>Action {a[frame]?.toFixed(4)}</b></div>
 <svg viewBox="0 0 1000 110" preserveAspectRatio="none" onClick={e=>{let b=e.currentTarget.getBoundingClientRect();seek(Math.round((e.clientX-b.left)*(n-1)/b.width))}}>
 <path d={line(s)} stroke="#00836e"/><path d={line(a)} stroke="#d98332"/><path stroke="#173d4b" d={'M'+(frame*1000/(n-1))+' 0v110'}/></svg></div>
}
function shiftAt(points:number[][]|undefined,frame:number){
 if(!points?.length)return 0
 if(frame<=points[0][0])return points[0][1]
 for(let j=1;j<points.length;j++){
  const [a,x]=points[j-1], [b,y]=points[j]
  if(frame<=b)return Math.round(x+(y-x)*(frame-a)/(b-a))
 }
 return points[points.length-1][1]
}
function Playback({ep,frame,set,playing,play,series,fields,synced}){
 const refs=useRef<Record<string,HTMLCanvasElement|null>>({}),[rate,speed]=useState(1)
 const [error,fail]=useState(''),[loading,buffer]=useState(true),[attempt,retry]=useState(0)
 const engine=useRef<Promise<import('./frame-sync').FrameSync|null>|null>(null)
 const cap=ep.cap,n=ep.length,fps=cap.fps
 const cameras=Object.keys(ep.videos).sort((a,b)=>Number(b.includes('head'))-Number(a.includes('head'))||a.localeCompare(b))
 const complete=cameras.length===cap.cameras.length&&!!cameras.length
 const [auto,align]=useState(!!ep.timing?.apply)
 const [offsets,adjust]=useState<Record<string,number>>({})
 const [halted,halt]=useState(false)
 const delta=(k:string,i:number)=>shiftAt(auto?ep.timing?.views[k]:null,i)+(offsets[k]||0)
 const map=(k:string,i:number)=>i+delta(k,i)
 const adjusted=auto||Object.values(offsets).some(Boolean)
 const [lo,hi]=React.useMemo(()=>{
  if(!adjusted||!complete)return [0,n-1]
  let a=0,b=n-1
  for(const k of cameras){
   while(a<n&&map(k,a)<0)a++
   while(b>=0&&map(k,b)>=n)b--
  }
  return [a,b]
 },[auto,offsets,ep.id])
 const changeMode=mode=>{play(false);align(mode);adjust({})}
 useEffect(()=>{
  if(!complete)return
  let closed=false
  const views=cameras.map(k=>({key:k,canvas:refs.current[k]!,start:ep.videos[k].start,url:api+'studio/media/'+ep.id+'/'+cap.cameras.indexOf(k)}))
  const pending=import('./frame-sync').then(({FrameSync})=>closed?null:new FrameSync(views,fps,n))
  engine.current=pending
  return()=>{closed=true;engine.current=null;pending.then(e=>e?.close(),()=>{})}
 },[ep.id,attempt])
 useEffect(()=>{
  if(!complete||!engine.current||halted)return
  const ctrl=new AbortController()
  const {signal}=ctrl
  const timer=window.setTimeout(()=>buffer(true),140)
  synced(false)
  let stall=0
  engine.current.then(async player=>{
   if(!player||signal.aborted)return
   if(playing&&hi<lo){play(false);clearTimeout(timer);buffer(false);return}
   const first=playing&&(frame<lo||frame>=hi)?lo:frame
   await player.run({map,first,last:playing?hi:frame,playing,rate,signal,onFrame:i=>{
    clearTimeout(timer);clearTimeout(stall);fail('');buffer(false);set(i);synced(true)
    if(playing)stall=window.setTimeout(()=>{buffer(true);synced(false)},500)
   }})
   if(playing&&!signal.aborted)play(false)
  }).catch(e=>{
   if(signal.aborted)return
   clearTimeout(timer);clearTimeout(stall);buffer(false);synced(false);halt(true);play(false)
   fail(e instanceof Error?e.message:String(e))
  })
  return()=>{ctrl.abort();clearTimeout(timer);clearTimeout(stall)}
 },[ep.id,attempt,playing,playing?null:frame,rate,auto,offsets,halted])
 const seek=i=>{play(false);set(Math.min(n-1,Math.max(0,i)))}
 const togglePlay=()=>{if(!complete||error)return;if(frame>=n-1)set(0);play(!playing)}
 return <>{complete?<div className="st-cams" aria-busy={loading}>{cameras.map(k=><figure key={k}>
 <canvas ref={v=>{refs.current[k]=v}} aria-label={k} data-camera={k} onClick={togglePlay}/>
 <figcaption>{k.split('.').pop()}{adjusted?' · '+(delta(k,frame)>=0?'+':'')+delta(k,frame)+' 帧':''}</figcaption>
 {(map(k,frame)<0||map(k,frame)>=n)&&<span className="st-no-frame">超出本条视频范围</span>}<button title="全屏" onClick={()=>refs.current[k]?.requestFullscreen()}><Maximize2/></button></figure>)}</div>:<p className="st-danger">相机映射不完整，已停止联播。请核查右侧质检结果。</p>}
 {error&&<div className="st-danger" role="alert">同步播放暂停 · {error}<button onClick={()=>{fail('');halt(false);retry(attempt+1)}}>重新加载</button></div>}
 <div className="st-tools row"><button title="上一帧" onClick={()=>seek(frame-1)}><ChevronLeft/></button><button className="primary" disabled={!complete||!!error||lo>hi} title="播放 / 暂停" onClick={togglePlay}>{playing?<Pause/>:<Play/>}</button><button title="下一帧" onClick={()=>seek(frame+1)}><ChevronRight/></button>
 <select aria-label="倍速" value={rate} onChange={e=>speed(+e.target.value)}>{[.25,.5,1,1.5,2].map(x=><option key={x} value={x}>{x}×</option>)}</select>
 <b>{frame} / {n-1}</b><small>{(frame/fps).toFixed(2)} s · {fps} Hz · {!complete||error?'不可同步':loading?'正在同步…':adjusted?'预览校正':cameras.length+' 路同帧'}</small></div>
 <input className="st-range" aria-label="帧位置" type="range" min={0} max={n-1} value={frame} onChange={e=>seek(+e.target.value)}/>
 {complete&&<div className="timing-box">
 <div className="row"><button aria-pressed={!adjusted} onClick={()=>changeMode(false)}>原始时间轴</button>
 {ep.timing?.apply&&<button aria-pressed={auto} onClick={()=>changeMode(true)}>运动估算对齐</button>}
 <small>{ep.timing?.apply?'头部相对 State 估计偏移 '+(ep.timing.lag/fps).toFixed(2)+' s':cameras.length===3?'无可靠校正值 · 可手动微调':'按各路文件时间戳播放'}</small></div>
 {adjusted&&<p>{hi>=lo?'联播区间 '+lo+' – '+hi+' 帧':'无共同区间，请减小偏移'} · 仅校正预览。剪辑、训练仍用原始帧，越界画面留空。</p>}
 <details><summary>相机时间核对与微调</summary>
 <p>以当前 State 帧为基准，正值取更晚的源画面。微调仅本次查看有效。</p>
 {cameras.map(k=><div className="row timing-line" key={k}><b>{k.split('.').pop()}</b><small>起点 {ep.videos[k].start.toFixed(3)} s · 源帧 {map(k,frame)>=0&&map(k,frame)<n?map(k,frame):'—'}</small>
 <input type="number" aria-label={'微调 '+k} min={-n+1} max={n-1} value={offsets[k]??0} onChange={e=>{play(false);adjust({...offsets,[k]:Math.max(1-n,Math.min(n-1,Math.trunc(+e.target.value)))})}}/>帧</div>)}
 <button onClick={()=>changeMode(!!ep.timing?.apply)}>恢复默认预览</button>
 </details></div>}
 <Plot series={series} n={n} frame={frame} fields={fields} seek={seek}/>
 {!!ep.spikes?.length&&<details><summary>动作突变候选帧 · 定位</summary><div className="row">{ep.spikes.map(i=><button key={i} onClick={()=>seek(i)}>{i}</button>)}</div></details>}
 </>
}
function CommaInput({tags,change,placeholder}){
 const [text,set]=useState(tags.join('，'))
 useEffect(()=>{if(JSON.stringify(split(text))!==JSON.stringify(tags))set(tags.join('，'))},[JSON.stringify(tags)])
 return <input placeholder={placeholder} value={text} onChange={e=>{set(e.target.value);change(split(e.target.value))}}/>
}
export function Review({ep,all,select,can,cat,back}){
 const [base,reset]=useState({rev:ep.rev,review:ep.review})
 const [doc,update]=useState(ep.review),[frame,set]=useState(0),[playing,play]=useState(false),[span,choose]=useState(0),[busy,wait]=useState(false)
 const [ready,synced]=useState(false)
 const data=useQuery('studio/episodes/'+ep.id,null,120000)
 const dirty=JSON.stringify(doc)!==JSON.stringify(base.review)
 const change=x=>update({...doc,...x})
 const tag=cat.tags.find(t=>t.name===doc.tags[0])
 const conflict=tag?.actions.some(x=>ep.locked.includes(x))
 const [error,fail]=useState(''),[manual,override]=useState(false)
 const chooseTag=t=>{
  fail('')
  change({tags:[t.name],task:manual?doc.task:t.task,state:t.state,actions:t.actions.filter(x=>!ep.locked.includes(x))})
 }
 const canPass=ready&&!!tag&&!conflict&&!ep.errors.length&&doc.grade!=='C'
 const i=all.findIndex(x=>x.id===ep.id)
 const nextEp=all.slice(i+1).find(x=>['pending','reviewing'].includes(x.review.status))

 const jump=(id?)=>{if(!dirty||window.confirm('离开将丢弃未保存修改，确定？'))id?select(id):back()}
 useEffect(()=>{const guard=(e)=>{if(dirty){e.preventDefault();e.returnValue=''}};window.addEventListener('beforeunload',guard);return()=>window.removeEventListener('beforeunload',guard)},[dirty])
 const patch=(j,x)=>change({segments:doc.segments.map((s,i)=>i===j?{...s,...x}:s)})
 const cut=(field)=>patch(span,{[field]:frame+Number(field==='end')})
 const save=async(status,next=false)=>{
  if(busy||!can)return
  fail('')
  if(next&&!tag){fail('请先选择标签');return}
  if(status==='approved'&&!canPass)return
  if(['uncertain','rejected'].includes(status)&&!doc.note.trim()){fail('请先简述原因，或选择一个常用原因');return}
  play(false);wait(true)
  try{
   const review={...doc,status}
   if(status==='approved'&&ep.warnings.length&&!review.note.trim())review.note='点击通过时确认已核查告警'
   const [saved]=await post('studio/reviews',{reason:review.note?.slice(0,180)||states[status],items:[{id:ep.id,rev:base.rev,tag_id:tag?.id,tag_rev:tag?.rev,review}]})
   reset(saved);update(saved.review);notify('已保存 · '+states[status]);refresh()
   if(next){if(nextEp)select(nextEp.id);else back()}
  }catch(e){fail((e as Error).message)}finally{wait(false)}
 }
 useEffect(()=>{
  const key=(e:KeyboardEvent)=>{
   if(/INPUT|TEXTAREA|SELECT/.test((e.target as HTMLElement).tagName))return
   if(e.code==='Space'){e.preventDefault();if(frame===ep.length-1)set(0);play(!playing)}
   if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();play(false);set(Math.max(0,Math.min(ep.length-1,frame+(e.key==='ArrowLeft'?-1:1))))}
   if(!can||busy)return
   if(!e.ctrlKey&&!e.metaKey&&/^[1-9]$/.test(e.key)&&cat.tags[+e.key-1])chooseTag(cat.tags[+e.key-1])
   if(e.code==='KeyI')cut('start')
   if(e.code==='KeyO')cut('end')
   if(e.ctrlKey&&e.key==='Enter'){e.preventDefault();save('approved',true)}
  }
  window.addEventListener('keydown',key);return()=>window.removeEventListener('keydown',key)
 })
 return <><div className="sectionhead st-heading"><button onClick={()=>jump()}>← 返回列表</button><b>{ep.cap.repo} · EP {ep.index} · r{ep.rev}</b><div className="row">
 <button disabled={!i} onClick={()=>jump(all[i-1].id)}>上一条</button><select aria-label="轨迹" value={ep.id} onChange={e=>jump(e.target.value)}>{all.map(x=><option key={x.id} value={x.id}>EP {x.index} · {states[x.review.status]} {x.errors.length?' · 异常':''}</option>)}</select><button disabled={!all[i+1]} onClick={()=>jump(all[i+1].id)}>下一条</button></div></div>
 {ep.rev>base.rev&&<div className="st-warning">此轨迹已有新修订，当前未保存内容仍保留。<button onClick={()=>{if(!dirty||window.confirm('放弃本地修改，载入最新修订？')){reset({rev:ep.rev,review:ep.review});update(ep.review);choose(0)}}}>载入最新修订</button></div>}
 <div className="st-edit"><div><section><Playback {...{ep,frame,set,playing,play,synced,series:data?.series,fields:cat.fields}}/>
 <p>1–5 选标签 · 空格 播放 · ← → 逐帧 · I / O 标记入点和出点 · Ctrl + Enter 通过并下一条</p></section>
 <section><details><summary>有效片段 · 精细剪辑</summary><p>从第 0 帧计数，含起始帧，不含结束帧。中间空隙自动排除，每段至少 50 帧。</p>
 <fieldset disabled={!can}>{doc.segments.map((s,j)=><div className={'st-span '+(span===j?'selected':'')} key={j} onFocus={()=>choose(j)} onClick={()=>choose(j)}>
 <div className="row"><b>#{j+1}</b>{['start','end'].map(field=><div className="row" key={field}><button onClick={()=>patch(j,{[field]:frame+Number(field==='end')})}>{field==='start'?'设入点':'设出点'}</button><input aria-label={field} type="number" min="0" max={ep.length} value={s[field]} onChange={e=>patch(j,{[field]:+e.target.value})}/></div>)}<small>{s.end-s.start} 帧</small>
 <button disabled={doc.segments.length===1} onClick={e=>{e.stopPropagation();choose(0);change({segments:doc.segments.filter((_,i)=>i!==j)})}}>移除</button></div>
 <div className="st-two"><input placeholder="沿用整条指令" value={s.task} onChange={e=>patch(j,{task:e.target.value})}/><CommaInput tags={s.tags} placeholder="片段标签，逗号分隔" change={tags=>patch(j,{tags})}/></div></div>)}
 <button onClick={()=>{choose(doc.segments.length);change({segments:[...doc.segments,{start:frame,end:ep.length,tags:[],task:''}]})}}>＋ 从当前帧增加片段</button></fieldset></details></section></div>
 <div><section><div className="sectionhead"><h3>人工审核</h3><span className="badge">{dirty?'未保存':states[doc.status]}</span></div>
 {!!ep.errors.length&&<div className="st-danger">{ep.errors.map(x=><p key={x}>{x}</p>)}</div>}
 <fieldset disabled={!can||busy} className="st-form">
 <b>1　打标签</b>
 <div className="quick-tags">{cat.tags.map((t,i)=><button key={t.id} aria-pressed={t.name===tag?.name} onClick={()=>chooseTag(t)}><span>{i+1}</span>{t.name}{t.name===tag?.name&&<Check/>}</button>)}</div>
 {!cat.tags.length&&<p>请先在标签管理里新建标签。</p>}
 {tag&&<small>Body Mask · {tag.actions.map(k=>body[k]).join('、')}<br/>{doc.task}</small>}
 {conflict&&<p className="st-danger">标签与锁臂冲突。可标为待复审或不通过。</p>}
 <b>2　审核决定</b>
 <input aria-label="简述原因" placeholder="不通过或待复审请简述原因" value={doc.note} maxLength={500} onChange={e=>change({note:e.target.value})}/>
 <div className="quick-notes">{['动作异常','画面异常','任务未完成','需核实'].map(note=><button key={note} onClick={()=>change({note})}>{note}</button>)}</div>
 {!!ep.warnings.length&&<div className="st-warning">{ep.warnings.map(x=><div key={x}>{x}</div>)}<b>点击通过即确认已核查以上告警。</b></div>}
 {error&&<p role="alert" className="st-danger">{error}</p>}
 <div className="quick-actions"><button className="primary" disabled={!canPass} onClick={()=>save('approved',true)}><Check/>通过</button><button disabled={!tag} onClick={()=>save('rejected',true)}>不通过</button><button disabled={!tag} onClick={()=>save('uncertain',true)}>待复审</button></div>
 <small>通过时任务结果为「{results[doc.result==='unknown'?'success':doc.result]}」。保存后{nextEp?'进入下一条待审核轨迹':'返回列表'}。</small>
 <details><summary>更多选项 · 指令、结果、质量与草稿</summary><div className="st-form">
 <label>语言指令 · 原始 {ep.task}<textarea rows={2} value={doc.task} onChange={e=>{override(true);change({task:e.target.value})}}/></label>
 <button onClick={()=>{override(true);change({task:ep.task})}}>恢复原始指令</button>
 <div className="st-two"><label>任务结果<select value={doc.result} onChange={e=>change({result:e.target.value})}>{options(results)}</select></label>
 <label>质量<select value={doc.grade} onChange={e=>change({grade:e.target.value})}>{options({A:'A · 优秀',B:'B · 合格',C:'C · 隔离'})}</select></label></div>
 <div className="row"><button onClick={()=>save('reviewing')}>存草稿</button><button onClick={()=>save('repair')}>待修复</button></div></div></details>
 </fieldset></section>
 <section><h3>修改历史</h3>{data?.history.map(h=><details key={h.id}><summary>r{h.rev} · {h.author} · {stamp(h.modified)}</summary><p>{h.reason}</p><pre>{JSON.stringify(h.review,null,2)}</pre><button disabled={!can} onClick={()=>{update({...h.review,status:'reviewing'});choose(0)}}>载入为草稿</button></details>)}</section></div></div></>
}
