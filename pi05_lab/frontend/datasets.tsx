import React,{useState,useRef} from 'react'
import {createSHA256} from 'hash-wasm'
import {UploadCloud,FolderUp,Play,FileCheck2} from 'lucide-react'
import {req,post,useQuery,refresh,notify,size,Badge,Chart,api,Meter} from './shared'

function Import(){
 const [name,setName]=useState(''),[busy,setBusy]=useState(false),[progress,setProgress]=useState(''),[pct,setPct]=useState(0)
 const input=useRef<HTMLInputElement>(null),folder=useRef<HTMLInputElement>(null)
 const uploads=useQuery('uploads',[],3000)
 const [files,setFiles]=useState<File[]>([])
 function select(e){let list=Array.from(e.target.files) as File[];setFiles(list);setName(list[0]?.webkitRelativePath?.split('/')[0]||list[0]?.name.split('.')[0]||'')}
 async function start(){
  setBusy(true);setPct(0)
  try{
   const chunk=8*1024**2,specs:any[]=[]
   for(let [i,f] of files.entries()){
    setProgress('SHA256 · '+(i+1)+' / '+files.length)
    const hash=await createSHA256();hash.init()
    for(let o=0;o<f.size;o+=chunk)hash.update(new Uint8Array(await f.slice(o,o+chunk).arrayBuffer()))
    specs.push({name:f.webkitRelativePath||f.name,size:f.size,sha256:hash.digest()})
   }
   let u=await post('uploads',{name,files:specs}),done=u.offsets.reduce((a,b)=>a+b,0)
   for(let [i,f] of files.entries()){
    for(let o=u.offsets[i];o<f.size;){
     const part=f.slice(o,o+chunk)
     let next=await req('uploads/'+u.id+'/'+i+'?offset='+o,'PUT',part)
     done+=part.size;o=next.offset;setProgress('上传 · '+size(done)+' / '+size(u.bytes));setPct(100*done/u.bytes)
    }
   }
   await post('uploads/'+u.id+'/complete');setProgress('已提交校验');setFiles([]);refresh()
  }catch(e){notify(String(e));setProgress('重新提交相同文件可续传')}
  finally{setBusy(false)}
 }
 return <section><div className="sectionhead"><h3>导入数据</h3><small>本机 SHA256 · 8 MiB 分片</small></div>
 <div className="row"><input ref={input} type="file" hidden multiple onChange={select}/><input ref={folder} type="file" hidden {...{webkitdirectory:''}} multiple onChange={select}/>
 <button disabled={busy} onClick={()=>input.current?.click()}><UploadCloud/>选择文件</button><button disabled={busy} onClick={()=>folder.current?.click()}><FolderUp/>LeRobot 文件夹</button>
 <input placeholder="数据集名称" value={name} onChange={e=>setName(e.target.value)} disabled={busy}/><button className="primary" onClick={start} disabled={busy||!files.length||!name}>上传{files.length?' · '+files.length+' 个文件':''}</button><span>{progress}</span></div>
 {busy&&<Meter n={pct}/>}<p>支持 ZIP、TAR.GZ、MP4、CSV、JSON、JSONL、NPZ 和 LeRobot。选择同名同内容文件可断点续传。</p>
 <details><summary>上传记录 · {uploads.length}</summary>{uploads.map(u=><div className="entry" key={u.id}><span>{u.name} · {size(u.bytes)}</span><Badge value={u.status}/><span>{u.error}</span>{['failed','uploading','interrupted'].includes(u.status)&&<button onClick={async()=>{if(confirm('删除该未发布上传？')){await req('uploads/'+u.id,'DELETE');refresh()}}}>取消上传</button>}</div>)}</details></section>
}

function Review({item}:{item:any}){
 const [ep,setEp]=useState(0),[media,setMedia]=useState(''),[axis,setAxis]=useState(0)
 const q=item.quality,base='datasets/'+item.id
 const data=useQuery(q?base+'/series/'+ep:'',null,60000)
 const url=(f:string)=>api+base+'/preview?file='+encodeURIComponent(f)
 const [contract,setContract]=useState('')
 const template=q?{confirmed:false,views:{base:'',left:'',right:''},control:'',units:'',frame:'',gripper:'',sync:'',source:'',state_names:q.source.state_names,action_names:q.source.action_names}:{}
 return <section><div className="sectionhead"><h3>{item.name} · v{item.version}</h3><Badge value={item.status}/></div>
 <p>版本 ID · {item.id}</p>{item.kind==='history'&&<div className="hint">历史 G1 抽检 · 限导入验证，禁止训练</div>}
 {item.error&&<pre>{item.error}</pre>}
 {item.status==='stored'&&<button className="primary" onClick={async()=>{await post(base+'/convert');refresh()}}><FileCheck2/>质检并转换为 LeRobot v2.1</button>}
 {q&&<>
 <div className="stats"><div>Episodes<b>{q.episodes.length}</b></div><div>帧数<b>{q.frames}</b></div><div>采样率<b>{q.fps} Hz</b></div><div>State / Action<b>{q.state_dim} / {q.action_dim}</b></div></div>
 <p>训练 {q.episodes.filter(e=>e.split==='train').length} · 验证 {q.episodes.filter(e=>e.split==='validation').length} · 成功 {q.episodes.filter(e=>e.success===true).length} · 失败 {q.episodes.filter(e=>e.success===false).length} · 缺失结果 {q.missing_success}</p>
 <div className="row"><select value={ep} onChange={e=>setEp(+e.target.value)}>{q.episodes.map((e,i)=><option key={i} value={i}>Episode {e.id} · {e.split} · {e.length} 帧</option>)}</select><span>{q.episodes[ep]?.task}</span></div>
 <div className="cameras">{q.cameras.map((c,i)=><figure key={c}><img src={url('ep'+ep+'-cam'+i+'.jpg')}/><figcaption>{c.replace('observation.images.','')}</figcaption></figure>)}</div>
 <div className="row"><h4>State / Action</h4><select value={axis} onChange={e=>setAxis(+e.target.value)}>{Array.from({length:Math.max(q.state_dim,q.action_dim)},(_,i)=><option value={i} key={i}>{i} · {q.source.action_names[i]||'字段 '+i}</option>)}</select></div>
 {data&&<Chart height={210} series={['state','actions'].map(k=>({name:k,data:data[k].map((x,i)=>[i,x[axis]])}))}/>}
 <details><summary>质量报告与字段顺序</summary><pre>{JSON.stringify(q,null,2)}</pre></details>
 {item.kind==='upload'&&!q.source.fixture&&!item.contract&&<details><summary>确认动作语义与相机映射</summary><p>请逐项核对原始记录。未使用的腕部键请移除，确认后将 confirmed 改为 true。已确认版本不可修改。</p><textarea rows={15} value={contract||JSON.stringify(template,null,2)} onChange={e=>setContract(e.target.value)}/><button onClick={async()=>{await post(base+'/contract',JSON.parse(contract));refresh()}}>确认并锁定</button></details>}
 </>}
 <details><summary>文件结构 · {item.files.length}</summary><div className="filelist">{item.files.map(f=>/\.(mp4|png|jpg|jpeg)$/i.test(f)?<button className="link" key={f} onClick={()=>setMedia(f)}><Play/>{f}</button>:<p key={f}>{f}</p>)}</div>
 {media&&(/mp4$/i.test(media)?<video controls src={url(media)}/>:<img className="preview" src={url(media)}/>)}</details></section>
}
export default function Datasets(){
 const versions=useQuery('datasets',[],3000),[id,setId]=useState('')
 const current=id||versions[0]?.id
 const item=useQuery(current?'datasets/'+current:'',null,5000)
 return <><Import/><div className="details"><section><h3>数据版本</h3>{versions.map(v=><button key={v.id} onClick={()=>setId(v.id)} className={'dataset '+(current===v.id?'picked':'')}><b>{v.name}</b><span>v{v.version} · {size(v.bytes)} · {v.kind}</span><Badge value={v.status}/></button>)}</section>{item&&<Review key={item.id} item={item}/>}</div></>
}
