import React from 'react'
import {active,Chart,fixed,line,Meter} from './shared'
import './validation.css'

export const defaults={save_best:true,early_stopping:true,warn_patience:2,patience:3,min_delta:0}

export function Protection({cfg:c,change}){
 const checks=Math.ceil(c.steps/c.validation)
 return <div className="protection">
  <h3>验证与早停</h3>
  <div className="row">
   <label><input type="checkbox" checked={c.save_best} disabled={c.early_stopping}
     onChange={e=>change('save_best',e.target.checked)}/>自动保存 Best Checkpoint</label>
   <label><input type="checkbox" checked={c.early_stopping} disabled={!c.save_best}
     onChange={e=>change('early_stopping',e.target.checked)}/>Early Stopping</label>
  </div>
  <p>每次完整验证刷新最低 Val Loss 时保存，保留所有历史快照。早停依赖最佳快照。</p>
  <div className="form">
   {Object.entries({warn_patience:'预警次数',patience:'早停次数',min_delta:'最小改善量'}).map(([k,title])=>
    <label key={k}>{title}<input type="number" min={k==='min_delta'?0:1} step={k==='min_delta'?'any':1}
      disabled={k==='patience'&&!c.early_stopping} value={c[k]} onChange={e=>change(k,Number(e.target.value))}/></label>)}
  </div>
  <p>以验证次数计。损失累计下降超过最小改善量后重新计数，最佳快照始终按实际最低值保存。</p>
  {c.validation>0&&c.steps>0&&<p>每 {c.validation} 步验证，计划共 {checks} 次，含最后一步。</p>}
  {c.early_stopping&&c.warn_patience>c.patience&&<div className="hint">预警次数不能超过早停次数。</div>}
  {c.early_stopping&&checks<=c.patience+1&&<div className="hint">最后一步前的验证次数不足以触发早停。请缩短验证间隔或调整早停次数。</div>}
 </div>
}

export function Validation({job:j,metrics}){
 const c=j.config,g=j.guard,p=j.validating,best=j.best
 const current=j.last?.step||c.resume?.step||0
 const next= Math.min(c.steps,(Math.floor(current/c.validation)+1)*c.validation)
 const status=j.stop_reason==='early_stop'?'已早停':g?.historical?'历史回放':c.early_stopping?'早停已开启':'早停关闭'
 const saved=best?.step===g?.best_step&&!!best
 const points=metrics.filter(x=>x.job===j.id&&x.validation_loss!=null)
 return <section className="validation">
  <div className="sectionhead"><h3>验证监控</h3><span className="chip">{status}</span></div>
  <div className="val-grid" aria-live="polite">
   <div>最新 Val Loss<b>{fixed(g?.loss,6)}</b>{g?'Step '+g.step:'等待完整验证'}</div>
   <div>最低 Val Loss<b>{fixed(g?.best_loss,6)}</b>{g?'Step '+g.best_step:'暂无记录'}</div>
   <div>Best Checkpoint<b>{best?'Step '+best.step:'—'}</b>
    {saved?'最低值已保存':g?.historical?'旧实验未启用自动保存':active(j)&&c.save_best&&g?'等待保存确认':'暂无最佳标记'}</div>
   <div>连续未改善<b>{g?.stale??0}{c.early_stopping?' / '+c.patience:''}</b>
     {active(j)&&!p&&current<c.steps?'下次验证 Step '+next:'已验证 '+(g?.checks??0)+' 次'}</div>
  </div>
  {c.retention&&<>
   <div className="review">
    <b>GRASP V2 · 最多 {c.steps.toLocaleString('en-US')} 次优化器更新</b>
    <p>{c.resume?'恢复 Step '+c.resume.step:'π0.5 Base'} · Full · FSDP × {c.fsdp} · 全局 Batch {c.batch} · 梯度累积 {c.gradient_accumulation} · BF16 混合精度 · 梯度检查点开启</p>
    <p>AdamW · 权重衰减 {c.weight_decay} · 梯度裁剪 {c.clip} · EMA {c.ema_decay} · Seed {c.seed}</p>
    <p>预热 {c.warmup} 步 · 余弦衰减 {c.lr.toExponential()} → {c.decay_lr.toExponential()} · 每 {c.validation} 步验证</p>
    <p>Step {c.early_start} 建立早停基准 · Val Loss 相对下降至少 {c.relative_min_delta*100}% 重置计数 · 连续 {c.patience} 次未达标早停</p>
    <p>每 {c.save} 步保存 · 最近 {c.retention.periodic} 份定期快照 + 最佳 {c.retention.best_k} 份，重合去重 · 最多 {c.retention.maximum} 份</p>
    <p>每 {c.retention.interval_seconds} 秒检查磁盘 · 低于 {c.retention.warn_gib} GiB 预警 · 写入后至少保留 {c.retention.floor_gib} GiB</p>
    {j.storage?.free_gib!=null&&<p>上次检查剩余 {fixed(j.storage.free_gib,1)} GiB · 单次写入预算 {fixed(j.storage.write_gib,1)} GiB</p>}
    {j.retention?.top?.map((v,k)=><div key={v.step}>Best #{k+1} · Step {v.step} · Val Loss {fixed(v.validation_loss,6)}</div>)}
    {j.deployment_candidate&&<b>默认部署候选 · Step {j.deployment_candidate.step} · 未自动部署</b>}
   </div>
   {active(j)&&(j.storage?.warning||j.storage?.paused)&&<div className="hint" role="alert">
    {j.storage.paused?(j.storage.reason==='protected'?'已暂停，受保护快照占用保留名额。':'已暂停，等待磁盘空间恢复。'):'磁盘预警，剩余空间低于 150 GiB。'}
   </div>}
  </>}
  {p&&<div className="review" role="status">正在验证 Step {p.step} · {p.count} / {p.total} 个窗口 · 临时均值 {fixed(p.mean,6)}
    <Meter n={100*p.count/p.total}/>完整验证结束后才更新最低值与早停计数。</div>}
  {g?.warning&&<div className="hint" role="alert">
    {g.warning==='overfit'?<>疑似过拟合 · 连续 {g.diverging} 次验证损失高于最低值，同时{g.train_source==='fixed'?'固定训练样本损失':'最近 '+g.train_count+' 步训练均值'}低于当时水平。</>:
    <>验证停滞 · 连续 {g.stale} 次未达到改善要求。</>}
    {g.historical?' 按默认规则回放，未改变原实验。':c.early_stopping&&active(j)?' 达到 '+c.patience+(c.retention?' 次将停止并保留排名内的快照。':' 次将保存当前进度并停止。'):''}
  </div>}
  {j.stop_reason==='early_stop'&&<div className="review">已在 Step {current} 早停，{c.retention?'保留最近定期快照与最佳快照。':'保留停止点及最佳快照。'}可在模型管理中查看。</div>}
  {g?.historical&&<p>历史最低值仅指已记录的验证点。请在模型管理中核对实际保存的步数。</p>}
  {points.length>0&&<Chart height={196} series={[line(points,'validation_loss','Val Loss · 完整验证')]}/>}
 </section>
}
