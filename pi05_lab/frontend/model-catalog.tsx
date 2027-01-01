import React,{useEffect,useRef,useState} from 'react'
import {Box,RotateCcw,X} from 'lucide-react'
import './model-catalog.css'

type ModelRecord={
 id:string,mode:string,job?:string,step?:number,best?:boolean,best_rank?:number,deployment_candidate?:boolean,validation_loss?:number,created?:number,time?:number,
 path:string,fixture?:boolean,archived?:boolean,dataset?:string,
 physical?:{success:number,count:number,source:string}
}
type Actions={
 open:(job:string)=>void, archive:(v:ModelRecord)=>Promise<void>,
 exportModel:(v:ModelRecord)=>Promise<void>, attach:(id:string,version:string)=>Promise<void>,
 resume:(v:ModelRecord,steps:number)=>Promise<void>, isolation?:string
}
type CatalogProps={models:ModelRecord[],jobs:any[],actions?:Actions}
const label=(v:ModelRecord)=>v.mode==='base'?'π0.5 Base':v.mode==='lora'?'LoRA':v.mode==='full'?'Full FT':v.mode
const stamp=(t?:number)=>t?new Date(t*1000).toLocaleString('zh-CN',{hour12:false}):'未记录'
const kind=(v:ModelRecord)=>v.fixture?'Fixture':v.mode==='base'?'Base':'离线'
function ModelDialog({v,job,actions,dismiss}:{v:ModelRecord,job:any,actions?:Actions,dismiss:()=>void}){
 const ref=useRef<HTMLDialogElement>(null)
 const step=v.step??0
 const [total,setTotal]=useState(String(job?.config?.retention?job.config.steps:step+1))
 const [busy,setBusy]=useState(false)
 const [error,setError]=useState('')
 const cfg=job?.config
 const invalid=!Number.isSafeInteger(Number(total))||Number(total)<=step||Number(total)>10000000
 useEffect(()=>{
   const el=ref.current!
   const overflow=document.body.style.overflow
   el.showModal()
   document.body.style.overflow='hidden'
   return ()=>{el.close();document.body.style.overflow=overflow}
 },[])
 async function action(run:()=>Promise<void>){
   if(busy)return
   setBusy(true);setError('')
   try{await run();dismiss()}catch(e){setError(e instanceof Error?e.message:String(e))}
   finally{setBusy(false)}
 }
 const details=[
   ['模型 ID',v.id],['类型',kind(v)+(v.archived?' · 已归档':'')],
   ['来源实验',v.job?(cfg?.name||v.job):'Physical Intelligence'],
   [v.job?'快照时间':'登记时间',stamp(v.time??v.created)],
   ...(v.job?[['实验 ID',v.job],['数据版本',v.dataset||cfg?.dataset||'未记录'],
     ['设备',cfg?.gpus?.length?'GPU '+cfg.gpus.join(' + '):'未记录'],
     ['Batch / FSDP',cfg?cfg.batch+' / '+cfg.fsdp:'未记录']]:[]),
 ]
 return <dialog ref={ref} className="model-dialog" aria-labelledby="model-heading"
   onCancel={e=>{e.preventDefault();dismiss()}}
   onClick={e=>{if(e.target===e.currentTarget)dismiss()}}>
   <div className="model-inner">
    <div className="model-head">
     <div className="row"><Box aria-hidden="true"/><h2 id="model-heading">模型详情</h2></div>
     <button type="button" onClick={dismiss} aria-label="关闭模型详情"><X aria-hidden="true"/>关闭</button>
    </div>
    <div className="model-body">
     <div className="row"><h3>{label(v)}</h3>{v.job&&<b className="chip">Step {step}</b>}{v.deployment_candidate&&<b className="best-flag">默认部署候选</b>}{v.best&&<b className="best-flag">Best Checkpoint · Val Loss {v.validation_loss?.toFixed(6)}</b>}{v.fixture&&<span className="badge BLOCKED">Fixture · 仅验证</span>}</div>
     <dl>{details.map(([key,value])=><div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>
     <div className="model-path"><small>{actions?'服务器路径':'报告记录的原路径 · 文件可用性未确认'}</small><code>{v.path}</code></div>
     {!v.job&&<p>官方基础权重只读。训练后的快照可从各自的 Step 创建恢复任务。</p>}
     {v.job&&(cfg?<details><summary>配置与输入输出约定</summary><pre>{JSON.stringify(cfg,null,2)}</pre></details>:<p>尚未取得此实验的配置。</p>)}
     {v.physical&&<p>实测成功 {v.physical.success} / {v.physical.count} · {v.physical.source}</p>}
     {actions&&v.job&&<>
      {!v.fixture&&!v.physical&&<button disabled={busy} onClick={()=>{
       const version=prompt('请输入已上传且经核实的 real_trials.json 版本 ID')?.trim()
       if(version)void action(()=>actions.attach(v.id,version))
      }}>绑定实机测试记录</button>}
      <div className="model-restore">
       <h3>从 Step {step} 恢复</h3>
       <p>{cfg?.retention?'恢复原步数上限、优化器、学习率与早停计数。已满足早停的快照不可继续。':'恢复后创建独立实验，重新统计最佳值和早停次数。旧版实验默认开启最佳保存及早停。'}</p>
       <p>保留原实验。创建新草稿后，仍需手动启动训练。</p>
       <div className="row">
        <label>目标总步数<input type="number" min={step+1} max={10000000} step={1} readOnly={!!cfg?.retention} value={total} onChange={e=>setTotal(e.target.value)}/></label>
        <button className="primary" disabled={busy||!!actions.isolation||invalid} onClick={()=>void action(()=>actions.resume(v,Number(total)))}><RotateCcw/>创建恢复任务</button>
       </div>
       {invalid&&<p role="alert">请输入大于 {step} 且不超过 10000000 的整数。</p>}
       {actions.isolation&&<p>{actions.isolation}</p>}
      </div>
     </>}
     {!actions&&<p className="hint">仅显示已保存的报告。这里无法恢复训练、下载权重或修改模型。</p>}
     {error&&<p className="hint" role="alert">{error}</p>}
    </div>
   </div>
 </dialog>
}
export function ModelCatalog({models,jobs,actions}:CatalogProps){
 const [selected,setSelected]=useState<ModelRecord|null>(null)
 const selectedModel=models.find(v=>v.id===selected?.id)??selected
 const jobFor=(v:ModelRecord)=>jobs.find(j=>j.id===v.job)
 return <>
  <div className="scroll model-scroll"><table>
   <thead><tr>{['模型','来源实验','Step','类型','创建时间','操作'].map(k=><th key={k}>{k}</th>)}</tr></thead>
   <tbody>{models.map(v=>{
    const name=jobFor(v)?.config?.name||v.job
    return <tr key={v.id} data-model={v.id}>
     <td><b>{label(v)}</b>{v.archived&&' · 归档'}</td>
     <td>{v.job?(actions?<button className="link" onClick={()=>actions.open(v.job!)}>{name}</button>:name):'Physical Intelligence'}</td>
     <td>{v.step??'—'} {(v.best||v.best_rank)&&<b className="best-flag">{v.deployment_candidate?"默认部署候选":v.best_rank?"Best #"+v.best_rank:"Best"}</b>}</td><td>{kind(v)}</td><td>{stamp(v.time??v.created)}</td>
     <td><div className="row">
       <button className="link model-show" type="button" aria-haspopup="dialog" title={'查看 '+v.id} onClick={()=>setSelected(v)}>详情</button>
       {actions&&v.job&&<button className="link" onClick={()=>actions.archive(v)}>{v.archived?'取消归档':'归档'}</button>}
       {actions&&<button className="link" onClick={()=>{if(confirm('创建独立模型包？将占用额外磁盘空间。'))void actions.exportModel(v)}}>导出</button>}
     </div></td>
    </tr>
   })}</tbody>
  </table></div>
  {selectedModel&&<ModelDialog key={selectedModel.id} v={selectedModel} job={jobFor(selectedModel)} actions={actions} dismiss={()=>setSelected(null)}/>}
 </>
}
