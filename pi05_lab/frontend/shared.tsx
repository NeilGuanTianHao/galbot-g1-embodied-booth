import React,{useEffect,useRef,useState} from 'react'
import * as echarts from 'echarts/core'
import {LineChart} from 'echarts/charts'
import {MarkAreaComponent,MarkPointComponent,GridComponent,TooltipComponent,LegendComponent} from 'echarts/components'
import {CanvasRenderer} from 'echarts/renderers'
echarts.use([LineChart,MarkAreaComponent,MarkPointComponent,GridComponent,TooltipComponent,LegendComponent,CanvasRenderer])
export const api='/api/v1/'
export const size=(v:number)=>v>=2**30?(v/2**30).toFixed(1)+' GiB':v>=2**20?(v/2**20).toFixed(1)+' MiB':(v/1024).toFixed(1)+' KiB'
export const fixed=(n?:number,p=4)=>n==null?'—':n.toFixed(p)
export const stamp=(n:number)=>n?new Date(n*1000).toLocaleString('zh-CN',{hour12:false}):'—'
export const active=(j:any)=>['running','starting','stopping','queued'].includes(j?.status)
export const elapsed=(n:number)=>n>=3600?Math.floor(n/3600)+'h '+Math.floor(n%3600/60)+'m':n>=60?Math.floor(n/60)+'m '+Math.floor(n%60)+'s':Math.round(n)+'s'
export async function req(path:string,method='GET',body?:any){
 const res=await fetch(api+path,{method,headers:{'X-PI05':'1','Content-Type':body instanceof Blob?'application/octet-stream':'application/json'},body:body instanceof Blob?body:JSON.stringify(body)})
 const data=await res.json().catch(()=>null)
 if(!res.ok)throw Error(typeof data?.detail==='string'?data.detail:JSON.stringify(data?.detail||res.status))
 return data
}
export const post=(path:string,body?:any)=>req(path,'POST',body)
export const notify=(msg:string)=>window.dispatchEvent(new CustomEvent('notice',{detail:msg}))
export function useQuery(path:string,initial:any=[],period=5000){
 const [data,set]=useState<any>(initial)
 useEffect(()=>{let live=true,running=false;set(initial)
 async function update(){if(!path||running)return;running=true;try{let v=await req(path);if(live)set(v)}catch(e){if(live)notify(String(e))}finally{running=false}}
 update();const t=setInterval(update,period);window.addEventListener('reload',update);return()=>{live=false;clearInterval(t);window.removeEventListener('reload',update)}},[path,period])
 return data
}
export function refresh(){window.dispatchEvent(new Event('reload'))}
export function Badge({value}:{value:string}){
 const dict={running:"训练中",completed:"已完成",draft:"草稿",queued:"排队中",stopping:"停止中",stopped:"已停止",ready:"就绪",failed:"失败",stored:"待转换",converting:"转换中",interrupted:"已中断",starting:"初始化",published:"已发布",uploading:"上传中",verifying:"校验中",cancelled:"已取消"}
 return <span className={'badge '+value}>{dict[value]||value}</span>
}
export function Meter({n}:{n:number}){return <div className="meter"><i style={{width:Math.min(n,100)+'%'}}/></div>}
export function Chart({series,height=245}:{series:any[],height?:number}){
 const ref=useRef<HTMLDivElement>(null),chart=useRef<echarts.ECharts|null>(null)
 const lines=series.filter(x=>x.data.length)
 useEffect(()=>{if(!ref.current)return;const c=echarts.init(ref.current);chart.current=c
 const ob=new ResizeObserver(()=>c.resize());ob.observe(ref.current);return()=>{ob.disconnect();c.dispose();chart.current=null}},[lines.length>0])
 useEffect(()=>{chart.current?.setOption({animation:false,color:['#008673','#e17c35','#4164bc','#b05ca1','#859738','#82532c','#08abc0'],grid:{top:50,left:14,right:20,bottom:10,containLabel:true},tooltip:{trigger:'axis',renderMode:'richText'},legend:{type:'scroll',left:6,top:6,icon:'circle',itemHeight:8,textStyle:{color:'#526062'}},xAxis:{type:'value',minInterval:1,splitLine:{show:false},axisLine:{lineStyle:{color:'#dae3e0'}},axisLabel:{color:'#718180'}},yAxis:{type:'value',scale:true,splitNumber:4,axisLabel:{color:'#718180',formatter:(n:number)=>Number(n.toPrecision(4))},splitLine:{lineStyle:{color:'#e6ece9'}}},series:lines.map((s,i)=>({...s,type:'line',symbolSize:6,showSymbol:s.data.length<40,lineStyle:{width:2.5},areaStyle:lines.length===1?{opacity:.06}:undefined}))},true)},[JSON.stringify(lines)])
 return lines.length?<div style={{height,width:'100%'}} ref={ref}/>:<div className="empty">暂无可用记录</div>
}
export const line=(data:any[],key:string,name:string)=>({name,data:data.filter(m=>m[key]!=null).map(m=>[m.step,m[key]])})
export function JobsTable({jobs,open}:{jobs:any[],open:(i:string)=>void}){
 return <div className="scroll"><table><thead><tr><th>实验名称</th><th>训练模式</th><th>状态</th><th>Step</th><th>训练 Loss</th><th>创建时间</th></tr></thead><tbody>{jobs.map(j=><tr key={j.id}><td><button className="link" onClick={()=>open(j.id)}>{j.config.name}</button> {j.config.fixture&&<small>Fixture</small>}</td><td>{j.config.mode==='full'?'Full FT':'LoRA'} · {j.config.fsdp===2?'FSDP ×2':'GPU 0'}</td><td><Badge value={j.status}/></td><td>{j.last?.step||j.config.resume?.step||0} / {j.config.steps}</td><td>{fixed(j.last?.loss)}</td><td>{stamp(j.created)}</td></tr>)}</tbody></table></div>
}
