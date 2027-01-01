import React,{useState,useEffect,useRef} from 'react'
import {FolderOpen,RefreshCw,X,Folder,CheckCircle2} from 'lucide-react'
import {post,req,refresh,size,stamp,useQuery} from './shared'
const purpose={history:'历史 · 仅审核',test:'测试 · 仅审核',unverified:'来源待核 · 仅审核',capture:'新采集'}
export function ServerImport({cat}){
 const [open,show]=useState(false),[data,set]=useState<any>(null),[busy,wait]=useState(false)
 const [error,fail]=useState(''),[q,search]=useState(''),[only,filter]=useState(false)
 const [selected,pick]=useState<string[]>([]),[root,choose]=useState('ebp'),[folder,scope]=useState('')
 const [message,say]=useState(''),ref=useRef<HTMLDialogElement>(null)
 const updates=useQuery('studio/imports',null,open?4000:15000)
 const jobs={...data?.jobs,...updates?.jobs}
 const captures=new Map<string,any>(cat.captures.map(c=>[c.id,c]))
 const removed=new Set((cat.removed||[]).map(c=>c.id))
 const status=k=>removed.has(k)?'已移出 · 请在 RAW 恢复':({ready:'已在 RAW',checking:'正在质检',failed:'质检失败'})[captures.get(k)?.status]||jobs[k]?.status||''
 const pending=k=>['排队中','建立快照中','已建立快照'].includes(status(k))
 const recent=Object.keys(jobs).filter(k=>!captures.has(k)&&!removed.has(k)).sort((a,b)=>jobs[b].time-jobs[a].time)
 async function load(){
  wait(true);fail('');say('')
  try{const next=await req('studio/directories');set(next);pick([])}
  catch(e){fail((e as Error).message)}finally{wait(false)}
 }
 useEffect(()=>{if(open){ref.current?.showModal();load()}else ref.current?.close()},[open])
 const all=(data?.items||[]).filter(r=>r.source===root)
 const groups=Array.from(new Set<string>(all.map(r=>r.repo.split('/').slice(0,-1).join('/')).filter(Boolean)))
 const enabled=r=>!removed.has(r.id)&&!r.reason&&!captures.has(r.id)&&!pending(r.id)
 const rows=all.filter(r=>(!folder||r.repo.startsWith(folder+'/'))&&(!only||enabled(r))&&(data.roots[root]+'/'+r.repo).toLowerCase().includes(q.trim().replace(/\/+$/,'').toLowerCase()))
 const chosen=all.filter(r=>selected.includes(r.id)&&enabled(r))
 const bytes=chosen.reduce((sum,r)=>sum+r.bytes,0)
 const submit=async()=>{
  wait(true);fail('');say('')
  try{
   const response=await post('studio/imports',{ids:chosen.map(r=>r.id)})
   const jobs={...data.jobs}
   for(const r of chosen)jobs[r.id]={status:'排队中',repo:r.repo,time:Date.now()/1000}
   set({...data,jobs});pick([]);say('已提交 '+response.accepted.length+' 个批次，关闭窗口后仍会继续复制和质检。');refresh()
  }catch(e){fail((e as Error).message)}finally{wait(false)}
 }
 return <><button className="primary" onClick={()=>show(true)}><FolderOpen/>从服务器导入</button>
 {!!recent.length&&<small className="si-recent">{recent.length} 个导入记录 · {jobs[recent[0]].repo} · {status(recent[0])}</small>}
 <dialog className="si" ref={ref} aria-label="从服务器导入" onClose={()=>show(false)}>
 <div className="si-grid">
 <div className="sectionhead"><div><h3>从服务器导入</h3><p>复制只读快照至 RAW，保留原文件。自动跳过已导入的版本。</p></div>
 <button aria-label="关闭目录" onClick={()=>show(false)}><X/></button></div>
 <div className="row">{['ebp','manual'].map(k=><button key={k} className={root===k?'si-on':''} disabled={busy} onClick={()=>{choose(k);scope('');pick([]);search('')}}><Folder/>{k==='ebp'?'EBP 采集目录':'手动存放目录'}</button>)}
 <button onClick={load} disabled={busy}><RefreshCw/>刷新目录</button></div>
 {data&&<><div className="si-path">{data.roots[root]}/{folder} <small>· {rows.length} 个批次</small></div>
 <div className="row"><select aria-label="子目录" value={folder} onChange={e=>scope(e.target.value)}><option value="">全部子目录</option>{groups.map(g=><option key={g}>{g}</option>)}</select>
 <input placeholder="搜索批次或粘贴服务器路径" value={q} onChange={e=>search(e.target.value)}/><label className="row"><input type="checkbox" checked={only} onChange={e=>filter(e.target.checked)}/>仅可导入</label></div></>}
 {busy&&<p role="status">正在核对服务器目录…</p>}{error&&<p className="st-danger" role="alert">{error}</p>}{message&&<p className="si-ok">{message}</p>}
 {!!recent.length&&<div className="si-jobs">{recent.map(k=><div key={k}>{jobs[k].repo} · {status(k)}</div>)}</div>}
 <div className="si-list">{rows.map(r=><label key={r.id} className={'si-item '+(selected.includes(r.id)?'si-active':'')}>
 <input aria-label={'选择 '+r.repo} type="checkbox" disabled={busy||!enabled(r)||(!selected.includes(r.id)&&chosen.length>=20)} checked={selected.includes(r.id)} onChange={()=>pick(selected.includes(r.id)?selected.filter(k=>k!==r.id):[...selected,r.id])}/>
 <span><b>{r.repo}</b><small>{r.version} · {r.episodes??'—'} 条 / {r.frames??'—'} 帧 · {r.cameras??'—'} 路 · {r.fps??'—'} Hz · {size(r.bytes)}</small></span>
 <span>{purpose[r.purpose]}<small>{stamp(r.modified)}</small></span>
 <strong className={enabled(r)?'si-ok':''}>{captures.has(r.id)&&<CheckCircle2/>}{status(r.id)||r.reason||'可导入'}</strong></label>)}
 {!busy&&data&&!rows.length&&<div className="empty">没有匹配的批次。请检查筛选条件和目录中的 meta/info.json。</div>}</div>
 <div className="sectionhead si-bottom"><span>已选 {chosen.length} / 20 · {size(bytes)}<small>可用 {data?size(data.free):'—'} · 已预留 64 GiB</small></span>
 <button className="primary" disabled={busy||!chosen.length||bytes>data?.free} onClick={submit}>{bytes>data?.free?'空间不足':'添加到 RAW'}</button></div></div>
 </dialog></>
}
