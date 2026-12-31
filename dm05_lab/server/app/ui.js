const $=s=>document.querySelector(s), view=$('#view'), fmt=x=>x==null?'—':x.toLocaleString('en-US',{maximumFractionDigits:5}), esc=x=>String(x??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;').replaceAll("'","&#39;")
const pages={overview:'训练总览',datasets:'数据集管理',studio:'轨迹与评分',center:'训练中心',monitor:'训练监控',experiments:'实验与评估',models:'模型管理'}
const paths=['M3 3h7v8H3z M14 3h7v5h-7z M3 15h7v6H3z M14 12h7v9h-7z','M3 6c0-5 18-5 18 0s-18 5-18 0v12c0 5 18 5 18 0V6M3 12c0 5 18 5 18 0','M3 5h18v14H3z M10 9l5 3-5 3z','M3 6h5m4 0h9M3 12h12m4 0h2M3 18h6m4 0h8M8 4v4m7 2v4m-6 2v4','M2 12h5l3-8 4 16 3-8h5','M3 3v18h18M8 16v-4m5 4V5m5 11V9','M12 2l9 5v10l-9 5-9-5V7z M3 7l9 5 9-5M12 12v10']
const states={draft:'草稿',running:'训练中',stopped:'已停止',failed:'失败',interrupted:'中断',completed:'已完成',early_stopped:'已早停',stopping:'停止中'}
let sys,ds=[],jobs=[],page,key,item,epoch=0,timer,play,dskey
const box=s=>'<div class="box">'+s+'</div>', tag=s=>'<span class="tag">'+esc(s)+'</span>', btn=(href,s,primary='')=>`<a href="#${href}" class="btn ${primary}">${s}</a>`,table=(titles,rows)=>`<div class="scroll"><table><thead><tr>${titles.split('|').map(x=>'<th>'+x+'</th>').join('')}</tr></thead><tbody>${rows.map(a=>'<tr>'+a.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')}</tbody></table></div>`
const title=(s,r='')=>`<div class="line"><h2>${s}</h2>${r}</div>`, stats=arr=>'<div class="grid stats">'+arr.map(([s,v,t])=>box(`<small>${s}</small><strong>${v}</strong><small>${t}</small>`)).join('')+'</div>'
const human=d=>esc(d.name)+' · v'+d.version, opts=(arr,v)=>arr.map(([k,s])=>`<option value="${esc(k)}" ${String(k)===String(v)?'selected':''}>${esc(s)}</option>`).join(''), versions=v=>opts(ds.filter(d=>!d.error).map(d=>[d.id,d.name+' · v'+d.version]),v)
const empty=s=>'<div class="empty">'+s+'</div>', active=j=>['running','stopping'].includes(j.status)
async function api(path,method='GET',body){
 const r=await fetch('/api/v1/'+path,{method,headers:{'Content-Type':'application/json','X-DM05':'1'},body:body?JSON.stringify(body):undefined})
 if(!r.ok){let d=await r.json().catch(()=>({detail:r.statusText}));throw Error(Array.isArray(d.detail)?d.detail.map(x=>x.loc.at(-1)+' '+x.msg).join(' · '):d.detail)}
 return r.json()
}
function toast(s){clearTimeout(timer);$('#toast').hidden=false;$('#toast').textContent=s;timer=setTimeout(()=>$('#toast').hidden=true,5000)}
window.onunhandledrejection=e=>toast(e.reason.message)
function cams(id,i,j){return `<div class="cams">${['头部左目','左腕','右腕'].map((x,c)=>`<figure><img alt="${x}" src="/api/v1/datasets/${id}/preview?ep=${i}&frame=${j}&cam=${c}"><figcaption>${x}</figcaption></figure>`).join('')}</div>`}
function cards(){return '<div class="grid">'+sys.gpu.map(g=>box(title('GPU '+g.id+'　'+esc(g.name.replace('NVIDIA ','').replace(' Blackwell','')),tag(g.busy?'占用中':'空闲'))+`<div class="bar ${g.busy?'busy':''}"><i style="width:${100*g.used/g.total}%"></i></div><div class="line muted"><span>显存 ${(g.used/1024).toFixed(1)} / ${(g.total/1024).toFixed(1)} GiB</span><span>利用率 ${g.util}%　 ${g.temp} °C</span></div>`)).join('')+'</div>'}
function jobtable(list){return list.length?table('实验|训练方式|进度|状态|最近验证损失|操作',list.map(j=>[`<a href="#monitor/${j.id}">${esc(j.config.name)}</a><small>${esc(j.dataset_name)} · v${j.version}</small>`,method(j),fmt(j.last.step||0)+' / '+fmt(j.config.steps),tag(states[j.status]),fmt(j.evaluation?.val),btn('monitor/'+j.id,j.status==='draft'?'查看草稿':'查看详情')])):empty('暂无 DM0.5 实验　'+btn('center','创建训练草稿'))}
function method(j){let c=j.config;if(c.profile==='dm05_original')return 'DM05 Full - FSDP1 x 2 <small>Muon AdamW - Batch 16 x 2</small>';return (c.base==='mem'?'MEM · ':'')+(c.mode==='lora'?'LoRA':'Full')+' · K='+c.flow+'<small>'+({off:'标准采样',manual:'人工评分',return:'折扣回报',advantage:'价值优势'})[c.reward]+'</small>'}
function overview(){
 let d=ds.find(x=>!x.error)
 view.innerHTML=stats([['可训练版本',ds.filter(x=>!x.error).length,'来自 π0.5 数据工作台'],['训练任务',jobs.filter(active).length,'共 '+jobs.length+' 个实验'],['模型快照',jobs.reduce((a,b)=>a+b.checkpoints.length,0),'保留最佳和最新快照'],['快照盘可用',sys.freeGB+' GiB','/data2 · 独立存储']])+cards()+(d?box(title('最新数据　'+human(d),btn('studio/'+d.id,'查看轨迹 →'))+`<p class="muted">${d.train} 条训练　 ${d.validation} 条验证　 ${fmt(d.train_windows)} 个动作窗口　·　30 Hz / 8 轴</p>`+cams(d.id,0,49)):'')+box(title('最近实验',btn('experiments','全部实验'))+jobtable(jobs.slice(0,5)))
}
function datasets(){
 view.innerHTML=box(title('已发布的 G1 数据版本',tag('只读同步'))+'<p class="muted">按原始来源隔离划分。相同版本系列可能包含重复轨迹，训练时一次选择一个版本。</p>'+table('数据集|训练 / 验证 / 测试|总帧数|训练窗口|已评分|操作',ds.map(d=>[human(d)+'<small>'+d.id.slice(0,12)+'</small>',d.error?esc(d.error):[d.train,d.validation,d.test].join(' / '),fmt(d.frames),fmt(d.train_windows),fmt(d.scored),d.error?'不可用':btn('studio/'+d.id,'预览')+' '+btn('center/'+d.id,'训练','primary')])))+box(title('数据契约')+ds.filter(d=>!d.error).map(d=>`<details><summary>${human(d)}</summary><p>${esc(d.tasks.join(' ｜ '))}</p><p>${esc(d.contract.control)} ${esc(d.contract.units)} ${esc(d.contract.gripper)}</p><p>${esc(d.contract.sync)}</p><pre>${esc(JSON.stringify(d.contract,null,2))}</pre></details>`).join(''))
}
function plot(lines){
 const vals=lines.flatMap(l=>l[1]).filter(Number.isFinite)
 if(!vals.length)return empty('等待指标')
 let lo=Infinity,hi=-Infinity;for(let v of vals){lo=Math.min(v,lo);hi=Math.max(v,hi)}if(lo===hi){hi+=.1;lo-=.1}
 const colors=['#008974','#c57a36','#457fc3']
 return `<div class="row gap">${lines.map(([name],i)=>`<span style="color:${colors[i]}">● ${esc(name)}</span>`).join('')}</div><svg viewBox="0 0 800 190" class="plot">${[0,.5,1].map(y=>`<path stroke="#e0e9e6" d="M70 ${14+y*150}H790"/><text x="0" y="${18+y*150}">${fmt(hi-y*(hi-lo))}</text>`).join('')}${lines.map(([_,a],k)=>{let pts=[];for(let i=0;i<a.length;i++)if(Number.isFinite(a[i]))pts.push((70+720*i/Math.max(a.length-1,1)).toFixed(2)+','+(14+(hi-a[i])/(hi-lo)*150).toFixed(2));return `<polyline fill="none" stroke="${colors[k]}" stroke-width="1.75" points="${pts.join(' ')}"/>`+(pts.length<30?pts.map(p=>`<circle fill="${colors[k]}" cx="${p.split(',')[0]}" cy="${p.split(',')[1]}" r="3"/>`).join(''):'')}).join('')}<text x="70" y="185">1</text><text text-anchor="end" x="790" y="185">${lines[0][1].length}</text></svg>`
}
async function studio(gen){
 const d=await api('datasets/'+(key||ds.find(x=>!x.error).id))
 if(gen!==epoch)return
 const eps=d.episodes
 view.innerHTML=box(`<div class="row"><select class="grow" id="ver">${versions(d.id)}</select><select id="split">${opts([['all','全部划分'],['train','训练集'],['validation','验证集'],['test','测试集']])}</select>${btn('center/'+d.id,'用此版本训练','primary')}</div><div class="row gap"><button id="prev">上一条</button><select id="ep" class="grow"></select><button id="next">下一条</button></div><div id="episode"></div>`)
 $('#ver').onchange=e=>location.hash='studio/'+e.target.value
 let count=0
 async function load(){
  clearTimeout(play);const i=+$('#ep').value,e=eps[i],seq=++count
  $('#prev').disabled=$('#ep').selectedIndex<=0;$('#next').disabled=$('#ep').selectedIndex>=$('#ep').length-1
  if(!$('#ep').length){$('#episode').innerHTML=empty('该划分暂无轨迹');return}
  $('#episode').innerHTML=`<p class="prompt">${esc(e.task)}　${tag(e.split)}　${tag(e.success===true?'成功':e.success===false?'失败':'未知')}</p><small>${esc(e.id)}　·　${e.length} 帧　·　${(e.length/30).toFixed(1)} 秒</small><div class="review" id="photos">${cams(d.id,i,0)}</div><div class="row gap"><button id="play">播放</button><input class="grow" type="range" id="frame" min="0" max="${e.length-1}" value="0"><span id="time">0 / ${e.length-1}</span></div><div class="row gap"><b>轨迹奖励</b>${e.split==='train'?`<input type="number" min="0" max="1" step="0.05" id="score" placeholder="0 到 1" value="${d.scores[i]??''}"><button id="saveScore">保存评分</button><small>留空可清除。仅影响之后创建的人工评分实验。</small>`:'验证集与测试集仅供查看'}</div><div class="row gap"><h2>关节曲线</h2><select id="axis">${opts(d.contract.state_names.map((x,j)=>[j,x]))}</select></div><div id="chart"></div>`
  let playing=false,rev=0
  const f=$('#frame')
  async function draw(){
   const v=+f.value,idx=++rev
   const el=document.createElement('div');el.innerHTML=cams(d.id,i,v)
   try{await Promise.all([...el.querySelectorAll('img')].map(img=>img.decode()))}catch{playing=false;toast('图像解码失败');return}
   if(gen!==epoch||seq!==count||idx!==rev)return
   $('#photos').replaceChildren(el.firstChild);$('#time').textContent=v+' / '+(e.length-1)+'　'+(v/30).toFixed(2)+' s'
   if(playing&&v<e.length-1)play=setTimeout(()=>{f.value=Math.min(e.length-1,v+3);draw()},95)
   else{playing=false;$('#play').textContent='播放'}
  }
  f.oninput=()=>{clearTimeout(play);playing=false;draw()}
  $('#play').onclick=()=>{clearTimeout(play);playing=!playing;$('#play').textContent=playing?'暂停':'播放';if(playing){if(+f.value===e.length-1)f.value=0;draw()}}
  if($('#saveScore'))$('#saveScore').onclick=async()=>{let v=$('#score');if(!v.reportValidity())return;d.scores=await api('datasets/'+d.id+'/scores/'+i,'PUT',{score:v.value===''?null:+v.value});toast('评分已更新')}
  const a=await api('datasets/'+d.id+'/series/'+i)
  if(gen!==epoch||seq!==count)return
  $('#axis').onchange=()=>{let j=+$('#axis').value;$('#chart').innerHTML=plot([['状态反馈',a.state.map(x=>x[j])],['控制目标',a.actions.map(x=>x[j])]])}
  $('#axis').onchange()
 }
 $('#split').onchange=()=>{let k=$('#split').value;$('#ep').innerHTML=opts(eps.flatMap((e,i)=>k==='all'||e.split===k?[[i,'EP '+i+' · '+e.split+' · '+e.task]]:[]));load()}
 $('#ep').onchange=load;$('#prev').onclick=()=>{$('#ep').selectedIndex--;load()};$('#next').onclick=()=>{$('#ep').selectedIndex++;load()};$('#split').onchange()
}
function center(){
 const orig=jobs.find(x=>x.id===key)?.config||{}
 const dual=orig.profile==='dm05_original'||key==='dual'
 const toggle=dual?btn('center','\u8fd4\u56de\u5355\u5361'):btn('center/dual','DM05 Full - GPU 0 + 1 - FSDP1','primary')
 if(dual){
 view.innerHTML=box(title('DM05 Full - FSDP1',toggle)+`<form><label>\u6570\u636e\u7248\u672c<select name="dataset" required>${versions(orig.dataset||ds.find(v=>!v.error)?.id)}</select></label><label>\u5b9e\u9a8c\u540d\u79f0<input name="name" required maxlength="80" value="${esc(orig.name||'G1 DM05 Full FSDP1')}"></label><p>GPU 0 + 1 - BF16 - Muon AdamW - LR 0.00004 - Warmup 1000 - 20000 steps</p><p>Batch 16 x 2 = 32 - \u68af\u5ea6\u7d2f\u79ef 1 - \u6bcf 2000 \u6b65\u4fdd\u5b58\u6a21\u578b - \u4e0d\u542f\u7528\u65e9\u505c - \u4e0d\u652f\u6301\u65ad\u70b9\u7eed\u8bad</p><details><summary>\u539f\u59cb JSON</summary><pre id="rawdm"></pre></details><div id="check"></div><button id="pre" type="button">\u68c0\u67e5\u914d\u7f6e</button> <button class="primary">\u4fdd\u5b58\u8349\u7a3f</button></form>`)
 $('#rawdm').textContent=JSON.stringify({
  "data_config": {
    "aug_policy": "dm05",
    "embodiment_spec_prob": 1,
    "episode_split_prob": 0,
    "fps": 30,
    "grounding_prob": 0,
    "n_bins": 256,
    "pad_ndim": 32,
    "prompt_add_prob": 0,
    "robot_flip_prob": 0,
    "state_text_prob": 0,
    "text_grounding_prob": 0,
    "trajectory_length": 50,
    "use_action_dim_mask": true
  },
  "model_config": {
    "action_attn_implementation": "sdpa",
    "action_dim": 32,
    "ar_loss_weight": 0,
    "bf16": true,
    "chunk_size": 50,
    "freeze_vlm": false,
    "freeze_vlm_embedding": true,
    "gradient_checkpointing": true,
    "knowledge_insulation": false,
    "liger_kernel": true,
    "llm_attn_implementation": "sdpa",
    "vision_attn_implementation": "flash_attention_2"
  },
  "norm_config": {
    "batch_size": 128,
    "max_compute_iters": 500,
    "num_workers": 64
  },
  "optimizer_config": {
    "adam_beta2": 0.95,
    "base_lr": 0.00004,
    "optim": "muon_adamw",
    "warmup_steps": 1000,
    "weight_decay": 1e-10
  },
  "trainer_config": {
    "bf16": true,
    "dataloader_num_workers": 4,
    "dataloader_persistent_workers": true,
    "dataloader_prefetch_factor": 2,
    "fsdp1": true,
    "gc_collect_interval": 1000,
    "gradient_accumulation_steps": 1,
    "gradient_checkpointing": false,
    "logging_steps": 1,
    "model_max_length": 1400,
    "num_train_steps": 20000,
    "per_device_train_batch_size": 16,
    "save_only_model": true,
    "save_steps": 2000,
    "save_total_limit": 100,
    "vis_interval": 10000,
    "wandb_project": "dm05_sft"
  }
},null,2)
 const form=$('form'), payload=()=>({...Object.fromEntries(new FormData(form)),profile:'dm05_original'})
 $('#pre').onclick=async()=>{let r=await api('jobs/check','POST',payload());$('#check').textContent=r.windows+' windows '+r.blocked.join(' / ')}
 form.onsubmit=async e=>{e.preventDefault();let r=await api('jobs','POST',payload());location.hash='monitor/'+r.id}
 return
 }
 const id=orig.dataset||ds.find(x=>x.id===key)?.id||ds.find(x=>!x.error)?.id
 const field=(name,label,val,min=0,max=200000)=>`<label>${label}<input name="${name}" type="number" required min="${min}" max="${max}" step="any" value="${orig[name]??val}"></label>`
 const sel=(name,label,a,v)=>`<label>${label}<select name="${name}">${opts(a,orig[name]??v)}</select></label>`
 const pick=a=>a.map(x=>[x,x])
 view.innerHTML=box(toggle)+'<form>'+box(title('数据与基础模型','<button type="button" id="rec">推荐参数</button>')+`<div class="grid fields gap"><label class="wide">已发布版本<select name="dataset">${versions(id)}</select></label>${sel('base','基础权重',[['base','DM05 · 基础模型'],['mem','DM05-MEM · RoboDojo Sim（实验）']])}${sel('mode','微调范围',[['lora','LoRA · AdamW'],['full','Full · Adafactor（实验）']])}${sel('gpu','训练设备',sys.gpu.map(g=>[g.id,'GPU '+g.id+(g.busy?' · 占用中':' · 空闲')]))}</div><div id="summary" class="gap"></div>`)+box(title('训练参数',tag('BF16 混合精度'))+`<div class="grid fields gap"><label class="wide">实验名称<input name="name" required maxlength="80" value="${esc(orig.name?orig.name+' · 副本':'G1 · DM05 LoRA')}"></label>${field('steps','训练步数',1000,1)}${field('lr','学习率',.0001,.000000001,.005)}${field('batch','梯度累积步数',1,1,64)}${sel('flow','MultiFlow · 每次观测的采样数',pick([1,2,4,8]),1)}${sel('rank','LoRA 秩',pick([8,16,32,64]),16)}${field('warmup','预热步数',50,0,50000)}${field('validation','验证间隔',100,1,100000)}${field('save','保存间隔',200,1,100000)}${field('patience','早停耐心值（0 关闭）',5,0,200)}${field('seed','随机种子',42,0,999999)}</div><p class="muted">单卡每次读取一个 50 步窗口。MultiFlow 复用同一次观测，为独立的噪声和时间样本计算平均损失。</p>`)+box(title('价值与奖励采样')+`<div class="grid fields gap">${sel('reward','采样策略',[['off','标准 · 均匀采样'],['return','折扣回报'],['advantage','价值优势 · 实验'],['manual','人工评分']])}${field('gamma','每秒折扣 γ',.92,.5,1)}${field('beta','加权强度 β',3,0,8)}</div><p class="muted" id="why"></p>`)+`<div id="check"></div><div class="row"><button type="button" id="pre">检查配置</button><button class="primary" type="submit">保存训练草稿</button><small>保存后在训练监控页单独启动。</small></div></form>`
 const form=$('form'),f=form.elements
 function explain(){
 let d=ds.find(x=>x.id===f.dataset.value);if(!d)return
 $('#summary').innerHTML=`<div class="note">${d.train} 条训练　 ${d.validation} 条验证　 ${fmt(d.train_windows)} 个训练窗口　·　${d.scored} 条已评分　 ${btn('studio/'+d.id,'查看并评分')}</div>`+(f.base.value==='mem'?'<div class="warn">该权重来自 ARX X5 双臂仿真。每 15 帧取一张同轨迹头部历史图像，最多 32 张。G1 迁移效果尚待验证。</div>':'')
 $('#why').textContent=({off:'所有训练窗口等概率抽取，建议作为对照组。',return:'以成功为终端奖励，根据距最后一个可用窗口的秒数折扣。全成功数据会偏向轨迹末段。',advantage:'按轨迹来源三折交叉拟合状态价值，以实际折扣回报减去预测价值加权。仅用于离线采样，不代表成功概率。',manual:'仅采样已评分的训练轨迹。需要至少两条不同分数，评分随草稿冻结。'})[f.reward.value]
 f.rank.disabled=f.mode.value==='full';$('#check').innerHTML=''
 }
 form.oninput=explain;explain()
 $('#rec').onclick=()=>{const d=ds.find(x=>x.id===f.dataset.value);if(!d)return
 f.base.value='base';f.mode.value='lora';f.rank.value=16;f.flow.value=2;f.batch.value=8;f.lr.value=.0001;f.steps.value=3000;f.warmup.value=150;f.validation.value=200;f.save.value=400;f.patience.value=6;f.reward.value='off';if(!f.name.value||f.name.value==='G1 · DM05 LoRA')f.name.value='G1 · DM05 LoRA 防过拟合强指令对齐';explain();toast('已填入防过拟合·强指令对齐推荐参数（LoRA r=16 + MultiFlow K=2 + Cosine LR + 保色增强 + 早停）')}
 function data(){return Object.fromEntries([...new FormData(form)].map(([k,v])=>[k,['name','dataset','mode','base','reward'].includes(k)?v:+v]))}
 $('#pre').onclick=async()=>{if(!form.reportValidity())return;let x=await api('jobs/check','POST',data());$('#check').innerHTML='<div class="note">配置有效，'+fmt(x.windows)+' 个训练窗口。'+esc(x.blocked.join(' / ')||'当前资源可用')+'</div>'}
 form.onsubmit=async ev=>{ev.preventDefault();let j=await api('jobs','POST',data());location.hash='monitor/'+j.id}
}
async function monitor(gen){
 const j=jobs.find(x=>x.id===key)||jobs.find(active)||jobs[0]
 if(!j){view.innerHTML=box(jobtable([]));return}
 const [m,log]=await Promise.all([api('experiments/'+j.id+'/metrics'),api('jobs/'+j.id+'/logs')])
 if(epoch!==gen)return
 const c=j.config,step=j.last.step||0,ev=j.evaluation||{}
 let op=j.status==='draft'?'start':active(j)?'stop':c.profile!=='dm05_original'&&j.checkpoints.length&&['failed','interrupted','stopped'].includes(j.status)&&j.checkpoints.at(-1)<c.steps?'resume':''
 let name={start:'启动训练',stop:'停止并保存',resume:'恢复训练'}[op]
 view.innerHTML=box(`<div class="row"><select class="grow" id="choose">${opts(jobs.map(x=>[x.id,x.config.name+' · '+x.id.slice(0,7)]),j.id)}</select>${tag(states[j.status])}${btn('center/'+j.id,'复制配置')}${op?`<button class="primary" id="op">${name}</button>`:''}</div><p class="muted">${esc(j.dataset_name)} · v${j.version}　/　GPU ${c.profile==='dm05_original'?'0 + 1':c.gpu}　/　${method(j)}</p><div class="bar"><i style="width:${100*step/c.steps}%"></i></div>`)+stats([['训练进度',fmt(step),'/ '+fmt(c.steps)+' 步'],['训练损失',fmt(j.last.loss),'Flow matching'],['验证损失',fmt(ev.val),'最佳 '+fmt(j.best?.best)],['每步耗时',fmt(j.last.seconds),'秒 · 峰值 '+fmt(j.last.gpu_gb)+' GiB']])+box(title('训练与验证损失',tag('按优化步'))+(m.length?plot([['训练',m.map(x=>x.loss)],['验证',m.map(x=>x.val)]]):empty('尚无训练指标')))+box(title('运行日志')+'<pre>'+esc(log.slice(-6000)||'等待启动')+'</pre>')+box(title('实验配置',btn('models','模型管理'))+'<pre>'+esc(JSON.stringify({id:j.id,...c,original:j.original,有效采样窗口数:j.sampling,快照:j.checkpoints,验证:ev},null,2))+'</pre>')
 $('#choose').onchange=e=>location.hash='monitor/'+e.target.value
 if(op)$('#op').onclick=async()=>{if(!confirm(name+' 「'+c.name+'」？\nGPU '+(c.profile==='dm05_original'?'0 + 1':c.gpu)+' · '+c.steps+' 步 · '+c.mode+' · '+c.base))return;await api('jobs/'+j.id+'/'+op,'POST');render()}
}
function experiments(){
 view.innerHTML=box(title('实验记录')+jobtable(jobs))+box(title('离线评估')+'<p class="muted">同版本、同划分的每条验证轨迹取中间一个完整窗口。关节和夹爪分别计算平均绝对误差；多任务数据集自动报告指令命中率（prompt_acc）与区分度（margin）。</p>'+table('实验|数据版本|步数|窗口数|验证损失|左臂 rad|夹爪刻度|指令命中|区分度',jobs.filter(j=>j.evaluation).map(j=>[esc(j.config.name),j.config.dataset.slice(0,8),j.evaluation.step,j.evaluation.windows,...['val','arm','grip'].map(k=>fmt(j.evaluation[k])),j.evaluation.prompt_acc!=null?(j.evaluation.prompt_acc*100).toFixed(1)+'%':'—',j.evaluation.prompt_margin!=null?(j.evaluation.prompt_margin>=0?'+':'')+fmt(j.evaluation.prompt_margin):'—']))+(jobs.some(x=>x.evaluation)?'':empty('训练完成首次验证后自动显示结果')))
}
function models(){
 let rows=jobs.flatMap(j=>j.checkpoints.map(n=>[esc(j.config.name),method(j),j.config.dataset.slice(0,8),n,j.best?.step===n?tag('最佳'):'最新',active(j)?'任务结束后可导出':`<a href="/api/v1/models/${j.id}/${n}/download">下载 TAR ↓</a>`]))
 view.innerHTML=box(title('模型快照')+'<p class="muted">FSDP1 - model only every 2000 steps. 导出包含参数、处理器、归一化统计和数据契约。LoRA 需要配套基础权重。</p>'+(rows.length?table('实验|方式|版本 ID|步数|标记|操作',rows):empty('尚无已提交的训练快照')))+box(title('基础权重',tag('只读'))+table('名称|用途|验证范围',[['DM05','G1 监督微调','CPU · LoRA 单步与恢复'],['DM05-MEM-Robodojo-Sim','历史图像条件微调','CPU · LoRA 单步与恢复']]))
}
async function render(refresh=false){
 const gen=++epoch
 clearTimeout(play)
 let [p,k]=location.hash.slice(1).split('/')
 page=Object.hasOwn(pages,p)?p:'overview';key=k
 if(!refresh)view.innerHTML='正在读取…'
 $('h1').textContent=pages[page]
 $('nav').innerHTML=Object.entries(pages).map(([id,s],i)=>`<a class="${page===id?'on':''}" href="#${id}"><svg viewBox="0 0 24 24"><path d="${paths[i]}"/></svg>${s}</a>`).join('')
 $('#action').innerHTML=page==='center'?'':btn('center','＋ 新建训练','primary')
 try{
 const result=await Promise.all([api('system'),api('datasets'),api('jobs')])
 if(gen!==epoch)return
 ;[sys,ds,jobs]=result
 notice()
 await ({overview,datasets,studio,center,monitor,experiments,models})[page](gen)
 }catch(err){if(gen===epoch){$('#live').textContent='连接异常';view.innerHTML=box(esc(err.message)+'　<button onclick="render()">重试</button>')}}
}
function notice(){
 $('#live').textContent=sys.stale?'状态过期':'●　服务器在线'
 $('#notice').innerHTML=sys.stale?'<div class="warn">资源状态已过期，暂时无法启动训练。</div>':sys.busy.length?'<div class="warn">π0.5 平台正在执行任务或已启用队列。可检查数据、保存草稿，待资源释放后手动启动。</div>':''
}
window.onhashchange=()=>{scrollTo(0,0);render()};render()
setInterval(async()=>{
 if(document.hidden)return
 try{
 if(page==='overview'||page==='monitor'&&jobs.some(active)&&!$('select:focus'))await render(true)
 else{sys=await api('system');notice()}
 }catch{$('#live').textContent='连接中断'}
},6500)
