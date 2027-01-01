"""Produce an offline, self-contained diagnostic report without camera imagery."""
import json
import sys
from pathlib import Path
from math import dist
from itertools import combinations


def load(p):
    return json.loads(p.read_text())


folder,output=map(Path,sys.argv[1:])
r=load(folder/"comparison.json")
assert r["execution"] is False and len(r["predictions"])==3
curves={}
for toy in r["predictions"]:
    row=load(folder/(toy.replace(" ","-")+".json"))
    assert row["input_sha256"]==r["input_sha256"] and row["clock"]==r["clock"]
    assert row["frame"]==r["frame"] and row["guard"]["execution_allowed"] is False
    wrist=[p[-1] for p in row["sim"]["links"]]
    assert len(wrist)==51 and len(row["action"])==50
    curves[toy]=dict(wrist=wrist[1:],arm=row["action"])
for pair in r["comparison"]:
    a,b=pair["pair"]
    lengths=[1000*dist(x,y) for x,y in zip(curves[a]["wrist"],curves[b]["wrist"],strict=True)]
    pair.update(end_mm=lengths[-1],max_mm=max(lengths))
    print(a,b,round(lengths[-1],2),round(max(lengths),2))
r["curves"]=curves
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GRASP V1 · 同帧指令对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eff4f3;color:#113b38;font:15px/1.7 system-ui,sans-serif}
main{max-width:1050px;padding:4vw 3vw;margin:auto}section{background:white;border:1px solid #d7e3df;border-radius:16px;margin:18px 0;padding:20px;overflow:auto}
h1,h2{margin:4px 0 12px}h2{font-size:19px}small,footer{color:#516f6a;overflow-wrap:anywhere}b{font-weight:650}
table{border-collapse:collapse;width:100%;white-space:nowrap}td,th{padding:10px 9px;text-align:right;border-bottom:1px solid #e6eeeb}td:first-child,th:first-child{text-align:left}
th{font-size:13px;color:#53716c}button{padding:7px 13px;margin:3px;border:1px solid #ccd9d6;background:white;color:inherit;border-radius:7px;cursor:pointer}
button[aria-pressed=true]{background:#114f47;color:white}svg{width:100%;display:block;margin-top:14px}#legend b{margin-right:20px}p{margin:8px 0}
.stop{background:#fff1db;padding:10px 14px;border-radius:10px;color:#7e4316}input{width:100%;accent-color:#15675f}
</style><main>
<small>PI0.5 LAB　/　G1 左手抓取　/　Full EMA · 59,211</small>
<h1>同一现场画面，三条抓取指令</h1><p id="meta"></p>
<div class="stop">仅作离线复核。没有发送运动指令。轨迹差异无法证明模型选对玩偶，也不能用于计算抓取成功率。</div>
<section><h2>原始预测 · 50 步</h2><table><thead><tr><th>目标</th><th>首步最大差 rad</th><th>峰值 rad/s</th><th>夹爪原始范围</th><th>越界点</th><th>首次低于 50</th></tr></thead><tbody id="rows"></tbody></table>
<small>夹爪列为模型输出的原始目标刻度。低于 50 仅用于比较闭合趋势。速度由相邻关节位置按 30 Hz 估算。</small></section>
<section><h2>预测曲线对照</h2><div id="tabs"></div><svg viewBox="0 0 880 260" id="chart"></svg>
<input aria-label="预测步" id="step" type="range" min="1" max="50" value="50"><div id="legend"></div></section>
<section><h2>两两差异</h2><table><thead><tr><th>指令组合</th><th>关节平均绝对差 rad</th><th>夹爪平均绝对差</th><th>腕端最大距离 mm</th><th>腕端终点距离 mm</th></tr></thead><tbody id="pairs"></tbody></table>
<small>腕端为机身模型中左腕安装点的正运动学估算，不包含实际工具、物体和桌面。三个推理使用相同的随机种子 173。</small></section>
<footer id="hash"></footer></main><script>
const d=REPORT, $=x=>document.getElementById(x), toys=Object.keys(d.predictions), names={'blue cow':'蓝牛','yellow chick':'黄小鸡','red tiger':'红老虎'},color=['#1764b7','#bc343e','#ab7100'],fmt=(v,n=3)=>v.toFixed(n)
$('meta').textContent='G1 实机采集 · 帧 #'+d.frame+' · 相机最大偏差 '+fmt(d.skew,2)+' ms · 关节偏差 '+fmt(d.joint_skew,2)+' ms · 夹爪反馈 '+fmt(d.width_mm,2)+' mm'
$('hash').textContent='输入 SHA256　'+d.input_sha256+'　/　CPU 离线推理　/　相机时钟 '+d.clock+' ns'
const tr=arr=>'<tr>'+arr.map(x=>'<td>'+x+'</td>').join('')+'</tr>'
for(const k of toys){const p=d.predictions[k];$('rows').innerHTML+=tr([names[k],fmt(p.first_max),fmt(p.peak,2),p.grip_range.map(x=>fmt(x,2)).join(' – '),p.grip_out,p.below50??'未达到'])}
for(const p of d.comparison)$('pairs').innerHTML+=tr([p.pair.map(k=>names[k]).join(' / '),fmt(p.arm_mae,4),fmt(p.gripper_mae),fmt(p.max_mm,1),fmt(p.end_mm,1)])
let axis=7
const keys=['J1','J2','J3','J4','J5','J6','J7','夹爪','腕 X','腕 Y','腕 Z']
keys.forEach((k,i)=>{let b=document.createElement('button');b.textContent=k;b.onclick=()=>{axis=i;render()};$('tabs').append(b)})
function render(){
 Array.from($('tabs').children).forEach((b,i)=>b.setAttribute('aria-pressed',String(i===axis)))
 const a=toys.map(k=>axis<8?d.curves[k].arm.map(x=>x[axis]):d.curves[k].wrist.map(x=>x[axis-8]*1000))
 const lo=Math.min(...a.flat()),hi=Math.max(...a.flat()),x=i=>78+775*i/49,y=v=>220-190*(v-lo)/(hi-lo||1),j=+$('step').value-1
 let svg=''
 for(let i=0;i<=4;i++){const v=lo+i*(hi-lo)/4;svg+='<path stroke="#e0eae6" d="M78 '+y(v)+'h775"/><text x="2" y="'+(y(v)+5)+'" fill="#57736e">'+fmt(v,axis<7?3:1)+'</text>'}
 svg+='<path stroke="#829c97" d="M'+x(j)+' 20v210"/><text x="78" y="251">1</text><text x="835" y="251">50</text>'
 a.forEach((v,i)=>{svg+='<polyline fill="none" stroke="'+color[i]+'" stroke-width="2.7" points="'+v.map((n,k)=>x(k)+','+y(n)).join(' ')+'"/><circle fill="'+color[i]+'" cx="'+x(j)+'" cy="'+y(v[j])+'" r="5"/>'})
 $('chart').innerHTML=svg
 $('legend').innerHTML='第 '+(j+1)+' 步　'+a.map((v,i)=>'<b style="color:'+color[i]+'">'+names[toys[i]]+' '+fmt(v[j])+(axis<7?' rad':axis===7?'':' mm')+'</b>').join('')
}
$('step').oninput=render;render()
</script></html>"""
(output/"GRASP.html").write_text(html.replace("REPORT",json.dumps(r,allow_nan=False).replace("<","&lt;")))
(output/"summary.json").write_text(json.dumps({k:v for k,v in r.items() if k!="curves"},indent=2,allow_nan=False))
