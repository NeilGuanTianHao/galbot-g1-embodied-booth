// Produce a standalone, read-only viewer for genuine archived evidence.
// No live API, training operations, telemetry, local storage or model files.
const fs=require('node:fs')
const path=require('node:path')
const esbuild=require('esbuild')
const reports=path.resolve(__dirname,'../reports')
const load=rel=>JSON.parse(fs.readFileSync(path.join(reports,rel),'utf8'))
const stamp=load('nav-fix/validated.json').time
const evidence=new Set(load('delivery.json').models)
for(const [id,item] of Object.entries(load('nav-fix/validated.json').tests)){
 if(item.status==='PASS')evidence.add(id+'-'+item.step)
}
const jobs=[],models=[]
for(const parent of ['experiments','nav-fix']){
 for(const d of fs.readdirSync(path.join(reports,parent),{withFileTypes:true})){
   if(!d.isDirectory())continue
   const id=d.name,folder=parent+'/'+id
   for(const marker of fs.readdirSync(path.join(reports,folder)).filter(n=>/^saved-\d+\.json$/.test(n))){
     const saved=load(folder+'/'+marker)
     const key=id+'-'+saved.step
     if(!evidence.has(key)) continue
     const config=load(folder+'/config.json')
     if(!config.fixture||!saved.path.endsWith('/'+id+'/checkpoints/'+saved.step))throw Error('Unexpected source '+id)
     if(!jobs.some(j=>j.id===id))jobs.push({id,config})
     models.push({id:key,mode:config.mode,fixture:true,job:id,step:saved.step,time:saved.time,path:saved.path,dataset:config.dataset})
   }
 }
}
models.sort((a,b)=>b.time-a.time)
if(evidence.has('base')&&load('base-verified.json').some(o=>o.name.startsWith('checkpoints/pi05_base/params/'))){
 models.push({id:'base',mode:'base',path:'/data/pi05-g1/models/pi05_base'})
}
if(models.length!==evidence.size||new Set(models.map(m=>m.id)).size!==evidence.size)throw Error('Evidence mismatch')
const input=`
import React from "react"
import {createRoot} from "react-dom/client"
import "./styles.css"
import {ModelCatalog} from "./model-catalog"
const snapshot=JSON.parse(document.getElementById('records').textContent)
createRoot(document.getElementById("root")).render(<article>
  <div className="sectionhead"><div className="row"><b className="logo">PI0.5 LAB</b><span className="chip">离线只读</span></div><small>报告截至 {snapshot.stamp.slice(0,16).replace('T',' ')} · 上海时间</small></div>
  <h1>模型记录</h1>
  <p>来自交付报告的 {snapshot.models.length} 条记录。点击详情查看原路径、实验配置和输入输出约定。</p>
  <div className="hint">这里只保留元数据。未连接在线数据库，不含模型文件和本次报告之后的实验。表中路径为历史记录。</div>
  <section><h3>Base 与 Checkpoint</h3><ModelCatalog jobs={snapshot.jobs} models={snapshot.models}/></section>
</article>)
`
const out=esbuild.buildSync({stdin:{contents:input,resolveDir:__dirname,loader:'tsx'},bundle:true,write:false,minify:true,outdir:'unused',define:{'process.env.NODE_ENV':'"production"'}})
const css=out.outputFiles.find(f=>f.path.endsWith('.css')).text
const js=out.outputFiles.find(f=>f.path.endsWith('.js')).text.replace(/<\/script/ig,'<\\/script')
const data=JSON.stringify({models,jobs,stamp}).replace(/</g,'\\u003c')
const html=`<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"><title>模型记录 · PI0.5 LAB 离线只读</title><style>${css}body{margin:0}article{max-width:1260px}h1{margin-top:22px}.logo{font-size:19px;color:#006854}.model-scroll td:last-child{min-width:70px} .model-scroll td:last-child .row{justify-content:center}.model-scroll th:last-child{text-align:center}</style></head><body><div id="root"></div><script type="application/json" id="records">${data}</script><script>${js}</script></body></html>`
fs.writeFileSync(process.argv[2],html,{flag:'wx'})
console.log('Generated read-only catalog',models.length,'records,',jobs.length,'experiments')
