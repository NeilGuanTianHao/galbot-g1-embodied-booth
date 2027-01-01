"""Create a self-contained held-out replay report from aligned GRASP and PUT outputs."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

from backend.core import PRO, EX, read, need

root = Path(sys.argv[1])
test = read(root / "test.json")
g = PRO / test["dataset"]
eps = read(g / "quality.json")["episodes"]
review = read(g / "review.json")["items"]
groups = {"yellow": "黄色小鸡", "red": "红色老虎", "blue": "蓝色牛"}
indices, ref, ids = [], [], {}
def partition(key, subset):
    return {e[key] for e in eps if e["split"] == subset}
need(not partition("origin", "train") & partition("origin", "validation"), "Episode leakage")
common_batches = len(partition("batch", "train") & partition("batch", "validation"))
cfg = read(EX / test["job"] / "config.json")
training = {k: cfg[k] for k in ["mode", "steps", "lr", "seed", "gpus", "batch", "fsdp", "warmup", "manifest_sha256"]}
offset = 0
for i, e in enumerate(eps):
    if e["split"] == "validation":
        toy, = [v for k, v in groups.items() if k in e["task"]]
        a = np.load(g / f"ep{i}.npz")["actions"]
        cross = np.flatnonzero(a[:, 7] < 50)
        need(len(a) == e["length"] and np.isfinite(a).all() and len(cross) and
             np.all(a[cross[0]:, 7] < 50) and 49 <= cross[0] < len(a)-49, "Bad reference")
        ids[i] = dict(index=i, batch=e["batch"], ep=review[i]["episode"]["index"], toy=toy, close=int(cross[0]))
        for j in range(len(a)-49):
            indices.append((i, j, offset+j))
            ref.append(a[j:j+50])
    offset += e["length"]
need(list(ids) == test["episodes"] and len(indices) == test["windows"] == len(set(indices)), "Window mismatch")
ref = np.stack(ref)
ix = np.array(indices)[:, 0]
truth = (ref[:, :, 7] < 50)
tc = np.where(truth.any(1), truth.argmax(1), 50)
need(sum((tc > 0) & (tc < 50)) == 49 * len(ids), "Transition count mismatch")


def summarize(step):
    with np.load(root / f"{step}.npz") as data:
        np.testing.assert_array_equal(indices, data["keys"])
        y = data["pred"]
    need(y.shape == ref.shape and np.isfinite(y).all(), "Prediction mismatch")
    error = np.abs(y-ref).astype(np.float64)
    close = y[:, :, 7] < 50
    pc = np.where(close.any(1), close.argmax(1), 50)
    transition = (tc > 0) & (tc < 50)

    def stats(mask):
        e = error[mask]
        events = mask & transition
        grip = y[mask, :, 7]
        out = dict(windows=int(mask.sum()), arm=float(e[:, :, :7].mean()), grip=float(e[:, :, 7].mean()),
                   arm0=float(e[:, 0, :7].mean()), grip0=float(e[:, 0, 7].mean()),
                   arm_p95=float(np.percentile(e[:, :, :7], 95)),
                   axis=e.mean((0, 1)).tolist(), low=float(grip.min()), high=float(grip.max()),
                   outside=int(((grip < 0) | (grip > 100)).sum()),
                   pre=int((mask & (tc == 50)).sum()), premature=int((mask & (tc == 50) & (pc < 50)).sum()),
                   transitions=int(events.sum()), ontime=int((events & (pc < 50) & (abs(pc-tc) <= 5)).sum()),
                   early=int((events & (pc < tc-5)).sum()), late=int((events & (pc < 50) & (pc > tc+5)).sum()),
                   missed=int((events & (pc == 50)).sum()), hold=int((mask & (tc == 0)).sum()),
                   not_held=int((mask & (tc == 0) & ~close.all(1)).sum()))
        need(out["ontime"]+out["early"]+out["late"]+out["missed"] == out["transitions"], "Categories overlap")
        return out

    detail = []
    for i, info in ids.items():
        # Teacher-forced first predicted action at every available starting frame.
        q = close[ix == i, 0].astype(int)
        stable = np.flatnonzero(np.convolve(q, np.ones(3), "valid") == 3)
        frame = int(stable[0]) if len(stable) else None
        delta = frame - info["close"] if frame is not None else None
        reopen = int((q[frame+3:] == 0).sum()) if frame is not None else None
        detail.append(dict(step=step, **info, predicted=frame, delta=delta, reopens=reopen, **stats(ix == i)))

    def rollup(toy):
        rows = [r for r in detail if toy == "全部" or r["toy"] == toy]
        offsets = [r["delta"] for r in rows if r["delta"] is not None]
        return dict(toy=toy, n=len(rows), matched=sum(abs(x) <= 5 for x in offsets),
                    delta_mae=float(np.abs(offsets).mean()) if offsets else None,
                    reopens=sum(r["reopens"] or 0 for r in rows),
                    **stats(np.isin(ix, [r["index"] for r in rows])))
    horizon = [dict(step=k+1, arm=float(error[:, k, :7].mean()), grip=float(error[:, k, 7].mean()),
                    wrong=int((truth[:, k] != close[:, k]).sum())) for k in (0, 2, 4, 9, 19, 29, 49)]
    return dict(step=step, horizon=horizon, rows=detail, groups=[rollup(t) for t in ["全部", *groups.values()]])


def csvfile(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


results = [summarize(step) for step in test["steps"] if (root / f"{step}.npz").exists()]
for r in results:
    s = r["groups"][0]
    print(r["step"], json.dumps({k: v if type(v) != float else round(v, 5) for k, v in s.items() if k != "axis"}))
if "--preview" in sys.argv:
    sys.exit(0)
need(len(results) == 3, "Incomplete run")
probe = read(root / "probe.json")
flags = []
for index, info in ids.items():
    flagged = [r for r in probe["rows"] if r["group"] == "grasp_end" and
               r["dataset_index"] == index and r["opens_at"] is not None and r["opens_at"] < 5]
    if flagged:
        z = np.load(g / f"ep{index}.npz")
        flags.append(dict(**info, feedback=float(z["state"][-1, 7]), target=float(z["actions"][-1, 7]),
                          first=[r["first_grip"] for r in flagged], frames=[r["opens_at"] for r in flagged]))
comparisons = []
for group, n in [("grasp_end", 18), ("put_start", 6)]:
    rows = [r for r in probe["rows"] if r["group"] == group]
    need(len(set((r["dataset_index"], r["seed"]) for r in rows)) == len(rows) == 3*n, "Bad probe size")
    samples = [r for r in rows if r["seed"] == 173]
    need(len(samples) == n, "Sample mismatch")
    if group == "grasp_end":
        need(sorted(r["dataset_index"] for r in samples) == list(ids), "Missing endpoint")
    near = [r["nearest_gap_rad"] for r in samples]
    diff = [r["first_gap_rad"] for r in rows]
    comparisons.append(dict(group=group, n=n, calls=len(rows), nearest=float(np.median(near)),
                            nearest_min=float(min(near)), nearest_max=float(max(near)),
                            first=float(np.median(diff)), worst=float(max(diff)),
                            gt=int(sum(x > 0.05 for x in diff)),
                            opens=sum(r["opens_at"] is not None for r in rows),
                            immediate=sum(r["opens_at"] is not None and r["opens_at"] < 5 for r in rows)))
print(comparisons)
out = root / "delivery"
out.mkdir(exist_ok=True)
csvfile(out / "episodes.csv", [x for y in results for x in y["rows"]])
csvfile(out / "handoff.csv", probe["rows"])
payload = dict(test=test, results=results, probe=comparisons, flags=flags, put_job=probe["job"], put_step=probe["step"],
               put_version=probe["version"], total_episodes=len(eps), frames=offset, common_batches=common_batches, config=training)
raw = json.dumps(payload, ensure_ascii=False, allow_nan=False)
(out / "metrics.json").write_text(raw, encoding="utf8")
html = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GRASP V1 · 离线验证 | PI0.5 LAB</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f7f7;color:#152f39;font:15px/1.65 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1140px,93%);margin:auto;padding:26px 0 44px}header{display:flex;align-items:center;justify-content:space-between;gap:8px}
header b,small,.label{letter-spacing:.09em;font-weight:650;font-size:12px;color:#437078}
header span{color:#9b4506;background:#ffead1;padding:4px 12px;border-radius:16px;font-size:13px}
h1{line-height:1.2;margin:22px 0 10px;font-size:clamp(26px,4.5vw,44px);letter-spacing:-.035em}
h2{font-size:20px;margin:0 0 6px}p{color:#446069;margin:6px 0 14px}section{padding:22px;background:white;border:1px solid #dbe4e4;border-radius:14px;margin:16px 0}
.banner{background:#103940;color:#fff;border:0}.banner p,.banner small{color:#c6e2e2}.banner p{margin-bottom:0}.banner strong{color:#7bf2cb}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:18px;margin-top:10px}.grid b{font-size:clamp(22px,3vw,33px);font-weight:600;display:block}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;text-align:right;white-space:nowrap;font-size:14px}
td,th{padding:10px 12px;border-bottom:1px solid #e3eaea}td:first-child,th:first-child{text-align:left}
th{font-size:13px;color:#50717a;background:#f2f7f7;font-weight:600}tr.active{background:#def7ef;color:#006350;font-weight:650}
tr:hover{background:#f1f9fa}td.warn{color:#aa4500;font-weight:700;background:#fff4dc}
.controls{display:flex;gap:10px;flex-wrap:wrap;margin:14px 0;align-items:center}
select{border:1px solid #91afaf;border-radius:7px;padding:8px;background:#fff;color:#173f46;font:inherit}
.mark{color:#00705b;font-weight:650}a{color:#006959;font-weight:600}footer,details{overflow-wrap:anywhere;color:#4b646a;font-size:14px}summary{cursor:pointer}
.plot{display:flex;gap:14px;border-bottom:1px solid #dee8e8;margin:16px 0;align-items:flex-end}
.bar{flex:1;text-align:center;font-size:13px}.bar i{display:block;background:#168876;margin:4px auto;width:60%;border-radius:5px 5px 0 0}
@media(max-width:640px){.grid{grid-template-columns:1fr 1fr;gap:12px}section{padding:14px}main{padding-top:18px}.plot{gap:4px}.bar{font-size:11px}td,th{padding:8px}header b{letter-spacing:0}header span{font-size:11px}}
</style><main><header><b>PI0.5 LAB　/　G1</b><span>录像回放 · 未执行真机动作</span></header>
<h1>GRASP V1　离线验证</h1><p id="subtitle"></p>
<section class="banner"><small id="chosen"></small><div class="grid" id="cards"></div>
<p>每个窗口都输入当时的示教图像和反馈。逐帧跟随能利用新观察，整段预测只能依靠窗口起点。<strong>两种结果均不能换算为真机抓取成功率。</strong></p></section>
<section><h2>三个权重在相同录像上的表现</h2>
<p>每个权重使用相同的 4,590 个窗口和配对随机种子。关节误差以弧度计算，夹爪误差使用设备原始刻度。两列误差分别对 50 步内的全部预测取平均绝对值。</p>
<div class="scroll" id="rank"></div>
<div class="controls"><label>查看权重　<select id="step"></select></label><label>轨迹筛选　<select id="toy"></select></label></div>
<p id="caution"></p></section>
<section><h2>预测越远，误差如何变化</h2><p>柱高表示该位置的七关节平均绝对误差，单位 rad。横轴从输出序列第 1 个动作开始计数，全部玩具合并计算。</p>
<div class="plot" id="plot"></div><div class="scroll" id="horizon"></div></section>
<section><h2>闭爪时机与保持</h2><p>夹爪目标低于 50 算作闭合。逐帧比较只取每个窗口的首个动作，连续 3 次闭合时回溯至第 1 帧。表中“命中”指与示教首次闭合相差不超过 5 帧，约 167 毫秒。</p>
<div class="scroll" id="toys"></div>
<p>整段预测逐个检查 50 步。提前闭合统计示教全程张开而预测出现闭合的窗口。未保持统计示教全程闭合而预测出现张开的窗口。相邻窗口有重叠。</p>
<div class="scroll" id="transitions"></div>
<p id="details"></p><div class="scroll" id="episodes"></div></section>
<section><h2>能否从 GRASP 直接切换到 PUT</h2>
<p>分别把抓取示教的最后一帧、放置示教的第一帧交给 PUT 12,788，使用 PUT 的任务指令和归一化。每个输入运行 3 个随机种子。输入来自示教，未使用 GRASP 预测生成的场景。</p>
<div class="scroll" id="probe"></div>
<p>最近示教差值取与 50 条 PUT 训练轨迹起点的最小七关节最大绝对差，再跨轨迹取中位数。首步差值为 PUT 第一个目标与输入反馈的最大关节差。0.05 rad 仅作离线比较，不能据此判定硬件安全或实际速度。</p>
<p class="mark" id="flags"></p><p id="switch"></p></section>
<section><h2>证据与边界</h2><p id="limits"></p>
<p>本次覆盖每条验证轨迹的全部完整 50 帧窗口，末尾 49 帧没有独立起点。数据未覆盖连续抓取、搬运、放置的完整过程，未验证接触、持物稳定性和入篮结果。</p>
<p><a href="episodes.csv">逐轨迹 CSV</a>　<a href="handoff.csv">衔接测试 CSV</a>　<a href="metrics.json">指标与运行配置</a></p>
<details><summary>模型和数据版本</summary><div id="source"></div></details></section>
<footer>PI0.5 LAB　/　GRASP V1　·　仅供离线模型评估</footer></main>
<script>
const d=__DATA__, $=id=>document.getElementById(id), f=(n,k=4)=>n===null?'—':n.toFixed(k), txt=(id,v)=>$(id).textContent=v;
function table(id,heads,rows,active=-1){
 $(id).innerHTML='<table><thead><tr>'+heads.split('|').map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map((r,i)=>'<tr class="'+(i===active?'active':'')+'">'+r.map(x=>'<td'+(String(x).startsWith('!')?' class="warn"':'')+'>'+String(x).replace(/^!/,'')+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
}
const options=(id,values)=>values.forEach(x=>$(id).add(new Option(x,x)));
options('step',d.results.map(x=>x.step));options('toy',d.results[0].groups.map(x=>x.toy));
txt('subtitle','左手抓取　·　双卡 Full　·　'+d.total_episodes+' 条示教，共 '+d.frames.toLocaleString()+' 帧　·　157 条训练 / 18 条验证　·　30 Hz');
const ratio=(a,b)=>a+' / '+b;
function render(){
 const i=$('step').selectedIndex, r=d.results[i], t=$('toy').value, s=r.groups[0];
 txt('chosen','STEP '+r.step.toLocaleString()+'　/　全部验证轨迹');
 $('cards').innerHTML=[['逐帧闭爪命中 · 轨迹',ratio(s.matched,s.n)],['整段时机命中 · 窗口',ratio(s.ontime,s.transitions)],['第 1 步关节 MAE',f(s.arm0)],['50 步关节 MAE',f(s.arm)]].map(x=>'<div><small>'+x[0]+'</small><b>'+x[1]+'</b></div>').join('');
 table('rank','训练步数|关节 MAE ↓|夹爪 MAE ↓|逐帧命中 ↑|时差 MAE 帧 ↓|整段命中 ↑|未保持 ↓',d.results.map(x=>{const a=x.groups[0];return [x.step.toLocaleString(),f(a.arm),f(a.grip,2),ratio(a.matched,a.n),f(a.delta_mae,2),ratio(a.ontime,a.transitions),ratio(a.not_held,a.hold)]}),i);
 txt('caution','当前权重的夹爪预测范围为 '+f(s.low,2)+' 至 '+f(s.high,2)+'。共 '+s.outside.toLocaleString()+' / '+(s.windows*50).toLocaleString()+' 个预测值超出示教目标区间 0–100，统计保留原值。');
 const max=Math.max(...d.results.flatMap(x=>x.horizon.map(y=>y.arm)));
 $('plot').innerHTML=r.horizon.map(x=>'<div class="bar">'+f(x.arm,3)+'<i style="height:'+Math.round(114*x.arm/max)+'px"></i>'+x.step+'</div>').join('');
 table('horizon','预测位置|关节 MAE|夹爪 MAE|开合判错 / 窗口',r.horizon.map(x=>[x.step,f(x.arm),f(x.grip,2),ratio(x.wrong,s.windows)]));
 table('toys','类别|轨迹数|关节 MAE|夹爪 MAE|逐帧命中|提前闭合|未保持',r.groups.map(a=>[a.toy,a.n,f(a.arm),f(a.grip,2),ratio(a.matched,a.n),ratio(a.premature,a.pre),ratio(a.not_held,a.hold)]),$('toy').selectedIndex);
 table('transitions','含闭爪变化|窗口数|早于 5 帧|±5 帧内|晚于 5 帧|未预测闭爪',r.groups.map(a=>[a.toy,a.transitions,a.early,a.ontime,a.late,a.missed]),$('toy').selectedIndex);
 txt('details',t+' · 帧号从 0 开始。正时差表示模型较晚闭爪。不同批次的原始 EP 可能同号，请用版本索引区分。');
 table('episodes','版本索引|类别|原始 EP|示教帧|预测帧|时差 / 帧|首步关节 MAE|整段命中',r.rows.filter(x=>t==='全部'||x.toy===t).map(x=>[x.index,x.toy,x.ep,x.close,x.predicted??'—',x.delta===null?'!未闭合':(Math.abs(x.delta)>5?'!':'')+(x.delta>0?'+':'')+x.delta,f(x.arm0),ratio(x.ontime,x.transitions)]));
}
$('step').onchange=render;$('toy').onchange=render;render();
table('probe','输入来源|轨迹|最近示教差值 rad|首步差值中位 rad|首步最大 rad|超 0.05 rad|前 5 步张开|50 步内张开',d.probe.map((a,i)=>[i?'PUT 起点':'GRASP 终点',a.n,f(a.nearest),f(a.first),f(a.worst),ratio(a.gt,a.calls),ratio(a.immediate,a.calls),ratio(a.opens,a.calls)]));
txt('flags',d.flags.map(x=>x.toy+' EP '+x.ep+'（索引 '+x.index+'）在 '+x.first.length+' 次测试中前 5 步出现张开侧目标。示教末帧夹爪目标 '+f(x.target,0)+'，反馈 '+f(x.feedback,2)+'，PUT 首个目标分别为 '+x.first.map(y=>f(y,2)).join('、')+'。').join(' '));
txt('switch','表中“张开”表示预测目标达到 50，不能据此判断夹爪实际张开或玩具掉落。当前缺少两项技能之间的真实过渡标签。建议复核物体是否仍被夹持、姿态是否接近放置起点，以及何时允许松爪，暂不自动串联。');
txt('limits','已检查训练与验证之间没有相同来源的 Episode，但两组共有 '+d.common_batches+' 个采集批次，尚不能证明对新场景的泛化能力。三个 GRASP 权重各使用一组固定随机数，窗口间的误差相关。');
txt('source','GRASP '+d.test.job+' / '+d.test.dataset+' · PUT '+d.put_job+' / '+d.put_version+' · '+d.test.device+' · 推理批量 '+d.test.batch+' · GRASP 种子 '+d.test.seed+' · PUT 种子 173、174、175');
</script></html>"""
(out / "GRASP-V1.html").write_text(html.replace("__DATA__", raw.replace("<", r"\u003c")), encoding="utf8")
