import React,{useState} from 'react'
import {post,refresh,notify,useQuery,stamp,size,Badge} from './shared'
import {ServerImport} from './server-import'
import {Members} from './access'
import {Review,Mask,states,results,body,profiles,labels,options} from './studio-review'
import {CheckCircle2,TriangleAlert,RefreshCw,ArrowRight} from 'lucide-react'
const batchName=e=>e.cap.repo.split('/')[0].toLowerCase()
const blocked=e=>!!(e.cap.purpose&&e.cap.purpose!=="capture")||['test','fixture','calibration'].includes(batchName(e))
const parts=r=>r.actions.map(x=>body[x]).join('、')
const fields={control:'动作语义 · 绝对 / 增量 / 速度',frame:'参考坐标系与旋转约定',units:'位置与旋转单位',gripper:'夹爪触发含义与范围',sync:'时间同步依据与偏差核查',source:'采集批次、确认人和依据'}
const pendingSource=e=>e.cap.source==='mcap'&&e.publish_check
const available=e=>e.cap.source==='mcap'?e.publish_block==='':!blocked(e)
const refName=e=>e.cap.repo+' · EP '+e.index
const jointLabels={...fields,control:'左臂目标定义（绝对 / 增量等）',frame:'关节顺序、零位与正方向约定',units:'关节反馈与目标的单位',gripper:'夹爪反馈与目标范围、开合方向',source:'采集端定义的确认人及依据'}
function Builder({list,cat,can}){
 const [format,changeFormat]=useState(()=>cat.mcap&&list.some(e=>e.cap.source==='mcap')?'mcap':'ebp')
 const recording=format==='mcap'
 const mc=cat.mcap
 const init=m=>({name:'G1 Plush Toy Grasping',views:m?{...mc.views}:{},sync:m?mc.sync:''})
 const [spec,set]=useState<any>(()=>init(recording)),[busy,wait]=useState(false),[error,fail]=useState('')
 const [proof,confirmFields]=useState(''),[extra,include]=useState<string[]>([])
 const [tag,filter]=useState(''),[result,choose]=useState('success'),[grade,rank]=useState(''),[group,scope]=useState(''),[part,profile]=useState('')
 const [omit,skip]=useState<string[]>([])
 const sameSource=c=>(c.source||'ebp')===format
 const matches=list.filter(e=>sameSource(e.cap)&&e.review.status==='approved'&&(!tag||e.review.tags.includes(tag))&&(!result||e.review.result===result)&&(!grade||grade===e.review.grade)&&(!group||e.cap.id===group)&&(!part||[...profiles[part]].sort().join()===[...e.review.actions].sort().join()))
 const rejected=matches.filter(e=>!available(e))
 const eligible=matches.filter(available)
 const manual=eligible.filter(pendingSource)
 const included=e=>extra.includes(e.id+':'+e.rev)
 const items=eligible.filter(e=>pendingSource(e)?included(e):!omit.includes(e.id))
 const cams=items[0]?.cap.cameras.filter(k=>items.every(e=>e.cap.cameras.includes(k)))||[]
 const groups=new Set(items.map(e=>e.cap.session)).size
 const compatible=new Set(items.map(e=>JSON.stringify([e.cap.fps,...[e.review.state,e.review.actions].map(a=>[...a].sort())]))).size<=1
 const names=recording?jointLabels:fields
 const required=Object.keys(names).filter(k=>{
  const v=(spec[k]||'').trim().toLowerCase()
  return v.length<2||recording&&['未知','待确认','未确认','不确定','待核实','unknown','tbd','n/a','暂无'].includes(v)
 })
 const active=cat.builds.some(b=>['queued','running'].includes(b.status))
 const payload={...spec,format:recording?mc.format:'ebp',items:items.map(({id,rev})=>({id,rev})),source_review_confirmed:manual.some(included)}
 const signature=JSON.stringify(payload)
 const confirmed=signature===proof
 const problem=!can?'仅管理员或训练员可以发布。':active?'已有版本正在转换，请等待发布记录更新。':items.length<2?'至少选择两条独立、审核通过的轨迹。':!compatible?'请统一采样频率、状态输入与动作监督部位。':!spec.name.trim()?'请填写版本名称。':!spec.views.base?'请选择主视角。':required.length?'请核实并填写（每项至少两个字符）'+required.map(k=>names[k]).join('、'):!confirmed?'请核对所选轨迹、字段和控制定义后勾选人工确认。':''
 const send=async()=>{
  if(problem||busy||!window.confirm('发布 '+items.length+' 条审核轨迹？将冻结版本并加入 CPU 转换队列，不会启动训练。'))return
  wait(true);fail('')
  try{const v=await post('studio/builds',{...payload,confirmed});notify('v'+v.version+' 已提交');confirmFields('');refresh()}
  catch(e){fail((e as Error).message);refresh()}finally{wait(false)}
 }
 return <><section><div className="sectionhead"><h3>构建训练数据集</h3><select aria-label="数据来源" value={format} onChange={e=>{
   changeFormat(e.target.value);set(init(e.target.value==='mcap'));scope('');filter('');profile('');rank('');choose('success');include([]);skip([]);confirmFields('');fail('')
 }}>
 {mc&&<option value="mcap">MCAP · 左臂与左夹爪</option>}<option value="ebp">EBP · 双臂末端位姿</option></select></div>
 <p>{recording?'保留原始 position 数值，按审核时间轴从原始视频取帧。发布前须人工核实控制定义，不推断单位或开合方向。':'历史、来源待核、测试与标定批次不可发布。'} 默认仅筛选审核通过的成功示教。</p>
 <div className="row"><select value={group} onChange={e=>scope(e.target.value)}><option value="">全部批次</option>{cat.captures.filter(sameSource).map(c=><option key={c.id} value={c.id}>{c.repo}</option>)}</select>
 <select value={tag} onChange={e=>filter(e.target.value)}><option value="">所有标签</option>{cat.tags.map(t=><option key={t.name}>{t.name}</option>)}</select>
 <select value={result} onChange={e=>choose(e.target.value)}><option value="">全部结果</option>{options(results)}</select>
 <select value={grade} onChange={e=>rank(e.target.value)}><option value="">所有合格等级</option><option>A</option><option>B</option></select>
 <select value={part} onChange={e=>profile(e.target.value)}><option value="">全部部位</option>{options(labels)}</select></div>
 
 <div className="row"><strong>已选 {items.length} 条 · {groups} 个批次</strong><span>符合筛选 {matches.length} 条 · 待单独确认 {manual.length} 条 · 已拦截 {rejected.length} 条</span>
 <button onClick={()=>skip([])}>全选常规轨迹</button><button onClick={()=>{skip(eligible.map(e=>e.id));include([])}}>清空选择</button></div>
 {rejected.length>0&&<details className="st-warning" open={rejected.length<=4}><summary>以下轨迹不能发布</summary>{rejected.map(e=><div key={e.id}>{refName(e)} · {e.publish_block||'历史、测试或来源未核实'}</div>)}</details>}
 {manual.length>0&&<div className="st-warning">采集端缺少审核标记，默认排除。请逐条复核任务与片段，勾选后纳入。
 {manual.map(e=><label className="row" key={e.id}><input type="checkbox" checked={included(e)} onChange={()=>{const key=e.id+':'+e.rev;include(included(e)?extra.filter(x=>x!==key):[...extra,key])}}/>已复核 {refName(e)} · {e.review.task} <a target="_blank" rel="noreferrer" href={'#studio/'+e.id}>查看片段 ↗</a></label>)}</div>}
 <div className="st-list" style={{maxHeight:240}}>{eligible.filter(e=>!pendingSource(e)).map(e=><label className="entry" key={e.id}><input type="checkbox" checked={!omit.includes(e.id)} onChange={()=>skip(omit.includes(e.id)?omit.filter(x=>x!==e.id):[...omit,e.id])}/>{refName(e)} · r{e.rev}<span>{e.review.task}</span><small>{parts(e.review)}</small></label>)}</div>
 <p>按采集批次划分验证集，单批次按原始轨迹划分 · 目标 10% · Seed 42</p>
 <fieldset disabled={!can||busy} className="st-form"><label>版本名称<input maxLength={96} value={spec.name} onChange={e=>set({...spec,name:e.target.value})}/></label>
 <div className="form">{Object.entries(names).filter(([k])=>k!=='sync'||!recording).map(([k,v])=><label key={k}>{v}<input name={k} maxLength={['frame','units'].includes(k)?120:240} value={spec[k]||''} onChange={e=>set({...spec,[k]:e.target.value})}/></label>)}
 {Object.entries({base:'主视角（必选）',left:'左腕',right:'右腕'}).map(([k,v])=><label key={k}>{v}<select value={spec.views[k]||''} onChange={e=>{const views={...spec.views};if(e.target.value)views[k]=e.target.value;else delete views[k];set({...spec,views})}}><option value="">未映射</option>{cams.filter(x=>!recording||mc.views[k]===x).map(x=><option key={x}>{x}</option>)}</select></label>)}</div>

 {recording&&<small>{mc.sync}</small>}
 <details><summary>核对 State / Action 字段顺序 · {recording?mc.fields.length:cat.fields.length} 维</summary>{(recording?mc.fields:cat.fields).map((f,i)=><div key={f}>{i} · {f}</div>)}</details>
 <label className="row"><input type="checkbox" disabled={!!required.length||items.length<2||!compatible||!spec.views.base||!spec.name.trim()} checked={confirmed} onChange={e=>confirmFields(e.target.checked?signature:'')}/>已人工核实新采集数据、相机顺序、控制语义、部位与同步方式</label>
 {problem&&<p className="st-warning">{problem}</p>}
 {error&&<p className="st-danger" role="alert">{error}</p>}
 <div className="row"><button className="primary" disabled={!!problem||busy} onClick={send}>{busy?'正在提交':'发布训练数据集'} <ArrowRight/></button></div></fieldset></section>
 <section><div className="sectionhead"><h3>发布记录</h3><a href="#center">进入训练中心 →</a></div>{!cat.builds.length&&<p>尚未发布正式版本</p>}{cat.builds.map(b=><div key={b.id} className="entry"><span>{b.name} · v{b.version} · {b.publisher}<p>{b.error||stamp(b.created)}</p></span><a href={'/api/v1/studio/builds/'+b.id} target="_blank" rel="noreferrer">版本清单</a>{b.status==='running'?<span className="badge running">转换中</span>:<Badge value={b.status}/>}</div>)}</section></>
}
function Tags({cat,can}){
 const [edit,set]=useState<any>(null),[busy,wait]=useState(false),[error,fail]=useState('')
 function start(t){set(t?{id:t.id,rev:t.rev,name:t.name,task:t.task,state:t.state,actions:t.actions}:{name:'',task:'',state:[],actions:[]});fail('')}
 async function save(t,enabled=true){
  if(!enabled&&!window.confirm('删除标签「'+t.name+'」？历史审核与已发布版本继续保留。'))return
  wait(true);fail('')
  try{
   const {id,rev,name,task,state,actions}=t
   await post('studio/tags',{id,rev,name,task,state,actions,enabled})
   set(null);refresh();notify(enabled?'标签已保存':'已删除标签，保留历史记录')
  }catch(e){fail((e as Error).message)}finally{wait(false)}
 }
 return <section><div className="sectionhead"><h3>标签管理 · {cat.tags.length}</h3>{can&&<button className="primary" disabled={busy} onClick={()=>start(null)}>＋ 新建标签</button>}</div>
 <p>每个标签保存一套 Body Mask。修改后用于后续审核，已保存的记录保持原样。</p>
 {error&&<p role="alert" className="st-danger">{error}</p>}
 {edit&&<fieldset disabled={busy} className="st-form tag-editor"><h3>{edit.id?'修改标签':'新建标签'}</h3>
 <div className="st-two"><label>标签名称<input autoFocus maxLength={40} value={edit.name} onChange={e=>set({...edit,name:e.target.value})}/></label>
 <label>默认英文指令<input maxLength={300} value={edit.task} onChange={e=>set({...edit,task:e.target.value})}/></label></div>
 <Mask doc={edit} change={patch=>set({...edit,...patch})} locked={[]}/>
 <div className="row"><button className="primary" disabled={!edit.name.trim()||!edit.task.trim()||!edit.state.length||!edit.actions.length} onClick={()=>save(edit)}>保存标签</button><button onClick={()=>set(null)}>取消</button></div></fieldset>}
 {cat.tags.map(t=><div className="entry tag-line" key={t.id}><span><b>{t.name}</b><p>{t.task}</p><small>State · {t.state.map(k=>body[k]).join('、')}　动作 · {parts(t)}</small></span>
 {can&&<div className="row"><button disabled={busy} onClick={()=>start(t)}>修改</button><button disabled={busy} onClick={()=>save(t,false)}>删除</button></div>}</div>)}</section>
}
function Queue({cat,list,select,can,admin}){
 const [group,scope]=useState(''),[q,search]=useState(''),[status,filter]=useState(''),[marked,mark]=useState<string[]>([])
 const [tag,t]=useState(''),[task,language]=useState(''),[state,s]=useState('reviewing'),[outcome,o]=useState(''),[reason,r]=useState('')
 const [changing,setChanging]=useState(false)
 React.useEffect(()=>{
  if(group&&!cat.captures.some(c=>c.id===group))scope('')
  mark(ids=>ids.filter(id=>cat.captures.some(c=>id.startsWith(c.id+':'))))
 },[cat.captures.map(c=>c.id).join(',')])
 async function changeMembership(c,removed){
  if(changing)return
  const count=removed?c.episodes.length:c.count
  const action=removed?'移出审核':'恢复审核'
  const detail=removed?'该批次将从审核队列和新发布选项中移出。保留 RAW 快照、审核记录和已发布版本，随时可恢复。':'恢复原来的审核进度，保留原有质检和发布限制。'
  if(!window.confirm(action+'「'+c.repo+'」？\n'+stamp(c.created)+' · '+count+' 条轨迹 · '+c.id.slice(0,8)+'\n'+detail))return
  setChanging(true)
  try{
   await post('studio/captures/'+c.id+'/membership',{removed,revision:c.queue_rev})
   notify(c.repo+' 已'+action)
  }catch(e){notify((e as Error).message)}finally{refresh();setChanging(false)}
 }
 const removeButton=c=>admin&&<button className="st-remove" disabled={changing} onClick={()=>changeMembership(c,true)}>移出审核</button>
 const shown=list.filter(e=>(!group||e.cap.id===group)&&(!status||(status==='blocked'?e.errors.length:e.review.status===status))&&[e.cap.repo,e.review.task,e.author,...e.review.tags].join(' ').toLowerCase().includes(q.toLowerCase()))
 const picked=shown.filter(e=>marked.includes(e.id))
 async function bulk(){
  if(!window.confirm('将更新 '+picked.length+' 条轨迹，审核状态设为「'+states[state]+'」。确定？'))return
  const items=picked.map(e=>{
   const t=cat.tags.find(t=>t.name===(tag||e.review.tags[0]))
   return {id:e.id,rev:e.rev,tag_id:t?.id,tag_rev:t?.rev,review:{...e.review,task:task||(tag?t?.task:e.review.task),result:outcome||e.review.result,status:state,note:reason,tags:t?[t.name]:e.review.tags}}
  })
  await post('studio/reviews',{items,reason});mark([]);refresh();notify('批量审核已保存')
 }
 const firstPending=c=>c.episodes.find(e=>['pending','reviewing'].includes(e.review.status))
 const reviewed=list.filter(e=>['approved','rejected'].includes(e.review.status)).length
 const pass=list.filter(e=>e.review.status==='approved').length
 const errors=list.filter(e=>e.errors.length).length
 const total=list.reduce((a,e)=>a+e.length,0)
 return <><div className="st-cards">{[['采集轨迹',list.length,total.toLocaleString()+' 帧'],['已审核',reviewed,list.length?Math.round(reviewed/list.length*100)+'% 完成':'暂无记录'],['审核通过',pass,list.filter(e=>available(e)&&!pendingSource(e)&&e.review.status==='approved').length+' 条可供发布'],['质检阻断',errors,list.filter(e=>e.warnings.length&&!e.errors.length).length+' 条含告警']].map(([label,num,hint],i)=><section key={label}><span>{label}</span><strong className={i===3&&errors?'warn':''}>{num}</strong><small>{hint}</small></section>)}</div>
 <section><div className="sectionhead"><div><h3>采集批次</h3><small>EBP 自动同步 · 最近扫描 {stamp(cat.scan?.time)}</small></div>{admin&&<ServerImport cat={cat}/>}</div>
 <div className="scroll"><table><thead><tr><th>来源目录</th><th>采集时间</th><th>轨迹 / 帧数</th><th>相机 / 频率</th><th>大小</th><th>已审</th><th>阻断</th><th></th></tr></thead>
 <tbody>{cat.captures.map(c=><tr key={c.id}><td><b>{c.repo}</b><p>{c.source==='manual'?'手动目录':c.reset} {c.purpose==='history'?'· 历史仅审核':c.source==='mcap'&&c.repo.startsWith('data1219/')?'· 发布前核实控制定义':c.purpose==='unverified'?'· 来源待核仅审核':blocked({cap:c})?'· 仅测试':''}</p></td><td>{stamp(c.created)}</td>{c.status==='ready'?<><td>{c.episodes.length} / {c.frames}</td><td>{c.cameras.length} 路 · {c.fps} Hz</td><td>{size(c.bytes)}</td><td>{c.episodes.filter(e=>['approved','rejected'].includes(e.review.status)).length}</td><td>{c.episodes.filter(e=>e.errors.length).length}</td><td><div className="row batch-start">{can&&firstPending(c)&&<button className="primary" onClick={()=>select(firstPending(c).id)}>开始审核</button>}<button onClick={()=>{scope(c.id);filter('');search('');mark([]);document.getElementById('st-queue')?.scrollIntoView()}}>筛选批次</button>{removeButton(c)}</div></td></>:<td colSpan={6}><div className="row">{c.error||'逐帧质检中…'}{removeButton(c)}</div></td>}</tr>)}</tbody></table></div>
 {admin&&!!cat.removed?.length&&<details className="st-removed"><summary>已移出批次 · {cat.removed.length}</summary>
 <p>已移出的批次不参与审核和新发布。恢复后可继续原来的进度。</p>
 {cat.removed.map(c=><div key={c.id} className="entry"><div><b>{c.repo}</b> · {c.count} 条 <small>快照 {c.id.slice(0,8)}</small><p>{stamp(c.created)} 采集 · {c.actor} 于 {stamp(c.changed)} 移出</p></div>
 <button disabled={changing} onClick={()=>changeMembership(c,false)}>恢复审核</button></div>)}</details>}
 <details><summary>接入诊断 · 空录、源目录与状态</summary>{cat.scan?.items.map(x=><div key={x.session} className="entry"><span>{x.repo}</span><small>{({indexed:'已索引',copied:'已建立快照',empty:'空录 · 0 帧',settling:'等待写入结束',capacity:'容量不足','missing or indirect path':'目录不存在或间接路径'})[x.status]||x.status}</small></div>)}</details></section>
 <section id="st-queue"><div className="sectionhead"><h3>审核队列 · {shown.length}</h3><button onClick={refresh}><RefreshCw/>刷新</button></div>
 <div className="row st-search"><select aria-label="采集批次" value={group} onChange={e=>{scope(e.target.value);mark([])}}><option value="">全部批次</option>{cat.captures.map(c=><option key={c.id} value={c.id}>{c.repo}</option>)}</select>
 <select aria-label="审核状态" value={status} onChange={e=>filter(e.target.value)}><option value="">全部状态</option>{options({...states,blocked:'质检阻断'})}</select><input value={q} onChange={e=>search(e.target.value)} placeholder="搜索指令、标签或审核人"/>
 {can&&<button disabled={!shown.length} onClick={()=>mark(picked.length===shown.length?[]:shown.map(e=>e.id))}>{picked.length&&picked.length===shown.length?'取消全选':'全选当前结果'}</button>}</div>
 {!!picked.length&&can&&<div className="row st-bulk"><b>批量修改 {picked.length} 条</b><select aria-label="批量设置标签" value={tag} onChange={e=>t(e.target.value)}><option value="">保留标签</option>{cat.tags.map(x=><option key={x.id}>{x.name}</option>)}</select><input placeholder="替换整条指令" value={task} onChange={e=>language(e.target.value)}/><select value={outcome} onChange={e=>o(e.target.value)}><option value="">保留原结果</option>{options(results)}</select><select value={state} onChange={e=>s(e.target.value)}>{options(states)}</select><input placeholder="必填 · 批量核查说明" maxLength={200} value={reason} onChange={e=>r(e.target.value)}/><button disabled={!reason.trim()} className="primary" onClick={bulk}>提交修改</button></div>}
 <div className="scroll st-list"><table><thead><tr><th></th><th>批次 / EP</th><th>时长</th><th>指令与标签</th><th>质检</th><th>结果</th><th>审核状态</th><th></th></tr></thead><tbody>
 {shown.map(e=><tr key={e.id}><td>{can&&<input type="checkbox" aria-label={'勾选 '+e.cap.repo+' '+e.index} checked={marked.includes(e.id)} onChange={()=>mark(marked.includes(e.id)?marked.filter(x=>x!==e.id):[...marked,e.id])}/>}</td><td><b>{e.cap.repo}</b><p>EP {e.index} · r{e.rev}</p></td><td>{(e.length/e.cap.fps).toFixed(1)} s</td><td className="st-task">{e.review.task}<p>{e.review.tags.join(' · ')}</p></td><td><span title={[...e.errors,...e.warnings].join('\n')} className={'row '+(e.errors.length?'st-red':e.warnings.length?'warn':'')} >{e.errors.length||e.warnings.length?<TriangleAlert/>:<CheckCircle2/>}{e.errors.length?'阻断':e.warnings.length?'告警 '+e.warnings.length:'通过'}</span></td><td>{results[e.review.result]}</td><td>{states[e.review.status]}<p>{e.author}</p></td><td><button onClick={()=>select(e.id)}>{can?'审核':'查看'}<ArrowRight/></button></td></tr>)}</tbody></table></div>
 {!shown.length&&<p>当前没有匹配的轨迹</p>}</section>
 <section><h3>质量分布</h3><div className="st-stats">{Object.entries(states).map(([k,v])=><div key={k}>{v}<b>{list.filter(e=>e.review.status===k).length}</b></div>)}</div>
 {Array.from(new Set<string>(list.map(e=>e.author).filter(Boolean))).map(name=><div key={name} className="entry">{name}<b>最近经手 {list.filter(e=>e.author===name).length} 条</b></div>)}</section></>
}
export default function Studio({me}){
 const [page,go]=useState(()=>window.location.hash==='#studio/publish'?2:0),[id,select]=useState(()=>window.location.hash.match(/^#studio\/([0-9a-f]{64}:\d+)$/)?.[1]||'')
 React.useEffect(()=>{
   if(page===2||window.location.hash.startsWith('#studio/')){
     window.history.replaceState(window.history.state,'',id?'#studio/'+id:page===2?'#studio/publish':'#studio')
   }
 },[id,page])
 React.useEffect(()=>{if(id)window.scrollTo(0,0)},[id])
 const cat=useQuery('studio/catalog',null,page===2?7000:15000)
 const openBatch=React.useRef<any[]>([])
 if(!cat)return <section>读取服务器快照…</section>
 const list=cat.captures.flatMap(c=>c.episodes.map(e=>({...e,cap:c})))
 const current=list.find(e=>e.id===id)
 if(current)openBatch.current=list.filter(e=>e.cap.id===current.cap.id)
 else if(!id)openBatch.current=[]
 const ep=current||openBatch.current.find(e=>e.id===id)
 const can=['admin','reviewer'].includes(me.role)
 if(ep)return <div className="studio">{!current&&<div className="st-warning" role="alert">此批次已移出审核，当前编辑内容暂留在本页。请在另一标签页恢复该批次，再点此处继续。<button onClick={refresh}>刷新状态</button></div>}<Review key={id} {...{ep,all:openBatch.current,select,can:can&&!!current,cat,back:()=>select('')}}/></div>
 return <div className="studio"><div className="row st-tabs">{['RAW 与审核','标签管理','数据集发布',...(me.role==='admin'?['成员与权限']:[])].map((p,i)=><button key={p} className={i===page?'current':''} onClick={()=>go(i)}>{p}</button>)}</div>
 {[<Queue admin={me.role==='admin'} {...{cat,list,select,can}}/>,<Tags {...{cat,can}}/>,<Builder {...{list,cat,can:['trainer','admin'].includes(me.role)}}/>,<Members me={me}/>][page]}</div>
}
