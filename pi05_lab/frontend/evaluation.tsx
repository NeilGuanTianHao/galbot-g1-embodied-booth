import React, { useState } from "react";
import {
  Chart,
  line,
  post,
  refresh,
  notify,
  useQuery,
  stamp,
  fixed,
  Badge,
} from "./shared";
import "./evaluation.css";
const root = "models/evaluation/";
const none = "NOT_EVALUATED";
const num = (n) => (n == null ? "—" : fixed(n, 5));
const pct = (n) => (n == null ? "—" : (100 * n).toFixed(1) + "%");
const stageNames = {
  reach: "Reach 接近",
  grasp: "Grasp 抓取",
  lift: "Lift 抬升",
  finish: "抬升后未完成",
  success: "整体成功",
};
const tests = {
  mask_base: "遮蔽头部",
  mask_left: "遮蔽左腕",
  mask_right: "遮蔽右腕",
  swap_base: "交换头部",
  swap_left: "交换左腕",
  swap_right: "交换右腕",
  swap_all: "交换全部",
};
const groupName = (g: string) =>
  g
    .replace("left_arm", "左臂")
    .replace("right_arm", "右臂")
    .replace("left_gripper", "左夹爪")
    .replace("right_gripper", "右夹爪")
    .replace("chassis", "底盘")
    .replace("base /", "底盘 /")
    .replace("raw", "原始刻度");
const active = ["running", "queued", "cancelling"];

export function Gap({ job }) {
  const rows = useQuery(job ? root + "history/" + job : "", [], 12000);
  if (!rows.length) return null;
  const best = rows.find((r) => r.best);
  const risks = rows.flatMap((r, i) =>
    r.rising
      ? [
          [
            {
              xAxis: rows[i - 2].step,
              itemStyle: { color: r.overfit ? "#ce48252b" : "#e6a11121" },
            },
            { xAxis: r.step },
          ],
        ]
      : [],
  );
  const paired = rows.filter((x) => x.gap != null);
  return (
    <section className="ev">
      <div className="sectionhead">
        <h3>Train-Val Gap</h3>
        <span className="chip">
          最低验证损失 {num(best?.validation_loss)} · Step {best?.step}
        </span>
      </div>
      <Chart
        series={[
          {
            ...line(rows, "validation_loss", "Validation"),
            markPoint: {
              symbol: "circle",
              symbolSize: 13,
              label: { show: false },
              data: best ? [{ coord: [best.step, best.validation_loss] }] : [],
            },
            markArea: { silent: true, data: risks },
          },
          line(paired, "train_eval_loss", "Train · 固定样本"),
          line(paired, "gap", "Gap · Val − Train"),
        ]}
      />
      <p>
        同一权重、评估态和损失函数。仅使用固定训练窗口，不减去优化过程中的 Batch
        Loss。
        {!paired.length
          ? "此历史实验没有配对训练损失，建议复评已有快照。"
          : "最新配对 Gap " +
            num(paired.at(-1).gap) +
            " · Step " +
            paired.at(-1).step}
      </p>
      <div className="evflags">
        {rows.map(
          (r, i) =>
            r.rising && (
              <span key={r.step} className={r.overfit ? "risk" : ""}>
                {r.overfit ? "潜在过拟合" : "持续上升"} · {rows[i - 2].step}–
                {r.step}
              </span>
            ),
        )}
      </div>
      <small>
        黄色区间为连续两次验证上升，若同期固定训练损失下降则标红。诊断提示不改变早停规则。
      </small>
    </section>
  );
}

function Rate({ v }) {
  if (!v?.total) return <small>{none}</small>;
  return (
    <div>
      <b>{pct(v.rate)}</b>　{v.total} 次 · 成 {v.success} / 败 {v.failure}
      <br />
      <small>
        95% CI　{pct(v.ci[0])} – {pct(v.ci[1])}
      </small>
    </div>
  );
}

function Entry({ models, admin, trials }) {
  const [target, targetSet] = useState(""),
    [env, envSet] = useState("simulation");
  const [busy, setBusy] = useState(false);
  async function submit(e) {
    e.preventDefault();
    const form = e.currentTarget;
    const data: any = Object.fromEntries(new FormData(form));
    if (!confirm("仅登记已有试验结果。确认快照、来源和失败阶段无误？")) return;
    setBusy(true);
    try {
      await post(root + "trials", {
        ...data,
        timestamp: new Date(data.timestamp).toISOString(),
      });
      form.reset();
      refresh();
      notify("已登记 · 待核验");
    } finally {
      setBusy(false);
    }
  }
  return (
    <details className="evform">
      <summary>人工登记与核验 · 不连接机器人</summary>
      <form onSubmit={submit}>
        <label>
          Checkpoint
          <select
            name="model"
            value={
              models.some((m) => m.model === target) ? target : models[0].model
            }
            onChange={(e) => targetSet(e.target.value)}
          >
            {models.map((m) => (
              <option key={m.model} value={m.model}>
                Step {m.step} · {m.name}
              </option>
            ))}
          </select>
        </label>
        <label>
          环境
          <select
            name="environment"
            value={env}
            onChange={(e) => envSet(e.target.value)}
          >
            <option value="simulation">仿真</option>
            <option value="physical">真机</option>
          </select>
        </label>
        <label>
          测试时间
          <input type="datetime-local" required name="timestamp" />
        </label>
        <label>
          试验编号
          <input
            name="trial_id"
            required
            maxLength={100}
            placeholder="唯一编号，如 RUN-001"
          />
        </label>
        <label>
          测试协议 / 场景
          <input
            name="protocol"
            required
            maxLength={100}
            placeholder="同任务、环境和成功标准使用相同编号"
          />
        </label>
        <label>
          结果
          <select name="outcome" required defaultValue="">
            <option disabled value="">
              请选择首个失败阶段或成功
            </option>
            {Object.entries(stageNames).map(([k, v]) => (
              <option key={k} value={k}>
                {k === "success" || k === "finish" ? v : v + "失败"}
              </option>
            ))}
          </select>
        </label>
        <label>
          证据来源
          <input
            name="source"
            required
            placeholder="录像编号或报告路径"
            maxLength={400}
          />
        </label>
        <label>
          备注
          <input name="note" maxLength={500} />
        </label>
        <button disabled={busy} className="primary">
          登记一次试验
        </button>
      </form>
      <p>
        只接受依次执行 Reach → Grasp → Lift →
        整体完成的试验。仅放置等不同流程不得套用。每个环境的试验编号唯一。人工登记后需管理员核实来源。
      </p>
      {trials.map((t) => (
        <div className="evtrial" key={t.id}>
          <div>
            <b>
              {t.environment} · {t.trial_id} · {t.model}
            </b>
            <br />
            {t.timestamp} · {stageNames[t.outcome]} · {t.source} · {t.note}
          </div>
          {t.reviewer ? (
            <small>已核验 · {t.reviewer}</small>
          ) : admin ? (
            <button
              onClick={async () => {
                if (confirm("已人工查看原始证据并核对模型、试验结果和协议？")) {
                  await post(
                    root + "trials/" + encodeURIComponent(t.id) + "/review",
                  );
                  refresh();
                }
              }}
            >
              核验证据
            </button>
          ) : (
            <small>待核验</small>
          )}
        </div>
      ))}
    </details>
  );
}
export function Evaluation({ models, jobs, me }) {
  const checkpoints = (models || []).filter(
    (m) => m.job && !m.fixture && jobs.some((j) => j.id === m.job),
  );
  const [selection, select] = useState<string[] | null>(null),
    [unit, setUnit] = useState(""),
    [dim, setDim] = useState(""),
    [protocol, setProtocol] = useState(""),
    [verified, verify] = useState(false);
  const selected = (
    selection ??
    checkpoints
      .filter((m) => m.job === checkpoints[0]?.job)
      .slice(0, 3)
      .map((m) => m.id)
  ).filter((i) => checkpoints.some((m) => m.id === i));
  const runs = useQuery(root + "runs", [], 4000);
  const path = selected.length
    ? root +
      "compare?ids=" +
      selected.join(",") +
      "&verified=" +
      verified +
      "&protocol=" +
      encodeURIComponent(protocol)
    : "";
  const response = useQuery(path, null, 10000);
  const modelsNow: any[] = response?.models || [];
  const groups = Array.from(
    new Set<string>(
      modelsNow.flatMap((m) => Object.keys(m.offline?.groups || {})),
    ),
  );
  const g = groups.includes(unit) ? unit : groups[0];
  const grp = (m) => m.offline?.groups[g];
  const names = Array.from(
    new Set<string>(
      modelsNow.flatMap((m) => grp(m)?.dimensions.map((x) => x.name) || []),
    ),
  );
  const can = me.role === "trainer" || me.role === "admin";
  const ready = selected.filter(
    (i) => !runs.some((x) => x.model === i && active.includes(x.status)),
  );
  const label = (m) => m.model.slice(0, 6) + " · " + m.step;
  const row = (title: string, fn) => (
    <tr key={title}>
      <th>{title}</th>
      {modelsNow.map((m) => (
        <td key={m.model}>{fn(m) ?? "—"}</td>
      ))}
    </tr>
  );
  const seq = (m) =>
    dim ? grp(m)?.dimensions.find((x) => x.name === dim)?.steps : grp(m)?.steps;
  const chart = (k) =>
    modelsNow.map((m) => ({
      name: label(m),
      data: (seq(m) || []).map((x, i) => [i + 1, x[k]]),
    }));
  const same =
    new Set(modelsNow.map((m) => m.offline?.fingerprint)).size === 1 &&
    modelsNow.every((m) => m.offline);
  const trainSame =
    new Set(modelsNow.map((m) => m.dataset + m.training.protocol)).size <= 1;
  const measured = modelsNow
    .filter((m) => m.offline)
    .sort((a, b) => a.step - b.step);
  const verifiedRanks =
    verified &&
    modelsNow.length > 1 &&
    modelsNow.every((m) => m.closed.physical.overall.total > 0) &&
    new Set(modelsNow.map((m) => m.dataset)).size === 1
      ? [...modelsNow].sort(
          (a, b) =>
            b.closed.physical.overall.rate - a.closed.physical.overall.rate ||
            b.closed.physical.lift.all.rate - a.closed.physical.lift.all.rate,
        )
      : [];
  return (
    <>
      <section className="ev">
        <div className="sectionhead">
          <h3>Checkpoint 评估</h3>
          <small>最多 6 个 · 不复制权重</small>
        </div>
        {!checkpoints.length ? (
          <p>尚无正式快照</p>
        ) : (
          <>
            <div className="evlist">
              {jobs
                .filter((j) => checkpoints.some((m) => m.job === j.id))
                .map((j) => (
                  <div key={j.id}>
                    <b>{j.config.name}</b>
                    <div className="row">
                      {checkpoints
                        .filter((m) => m.job === j.id)
                        .sort((a, b) => a.step - b.step)
                        .map((m) => (
                          <button
                            key={m.id}
                            aria-pressed={selected.includes(m.id)}
                            disabled={
                              selected.length >= 6 && !selected.includes(m.id)
                            }
                            onClick={() => {
                              setProtocol("");
                              setDim("");
                              select(
                                selected.includes(m.id)
                                  ? selected.filter((i) => i !== m.id)
                                  : [...selected, m.id],
                              );
                            }}
                          >
                            {m.step}
                            {runs.some(
                              (r) =>
                                r.model === m.id && r.status === "completed",
                            )
                              ? " ✓"
                              : ""}
                          </button>
                        ))}
                    </div>
                  </div>
                ))}
            </div>
            <div className="row">
              <button onClick={() => select([])}>清空</button>
              {can && (
                <button
                  className="primary"
                  disabled={!ready.length}
                  onClick={async () => {
                    await post(root + "runs", { models: ready });
                    refresh();
                    notify("已加入独立评估队列");
                  }}
                >
                  排队离线评估 · {ready.length}
                </button>
              )}
              <small>训练优先 · 每次只占用一张空闲卡 · 未执行真机动作</small>
            </div>
          </>
        )}
        {runs.length > 0 && (
          <details open={runs.some((x) => active.includes(x.status))}>
            <summary>队列与评估记录 · {runs.length}</summary>
            {runs.map((x) => (
              <div className="evtrial" key={x.id}>
                <span>
                  {stamp(x.created)} · {x.job.slice(0, 6)} / {x.step}　
                  {x.gpu != null ? "GPU " + x.gpu : ""}　
                  {x.progress &&
                    x.progress.completed + " / " + x.progress.total}{" "}
                  {x.error}
                </span>
                <Badge value={x.status} />
                {x.status === "completed" && (
                  <a
                    href={"/api/v1/" + root + "runs/" + x.id + "/report"}
                    download={x.model + "-report.json"}
                  >
                    评估报告 JSON
                  </a>
                )}
                {can && active.includes(x.status) && (
                  <button
                    onClick={async () => {
                      await post(root + "runs/" + x.id + "/cancel");
                      refresh();
                    }}
                  >
                    取消
                  </button>
                )}
              </div>
            ))}
          </details>
        )}
      </section>
      {modelsNow.length > 0 && (
        <section className="ev">
          <h3>横向对比</h3>
          <p>
            先看验证损失与 Gap，再检查动作误差和视觉敏感性，最后看 Lift
            和整体成功率。优先复核同协议的已核验真机记录。
          </p>
          {!trainSame && (
            <div className="hint">
              训练数据版本或验证采样不同，原训练指标不可直接排名。
            </div>
          )}
          {!same && (
            <div className="hint">
              离线结果缺失或固定样本清单不同。仅相同指纹的结果可直接对比。
            </div>
          )}
          <div className="row">
            <b>动作分组</b>
            <select
              value={g || ""}
              onChange={(e) => {
                setUnit(e.target.value);
                setDim("");
              }}
            >
              {!groups.length && <option value="">等待离线评估</option>}
              {groups.map((x) => (
                <option key={x} value={x}>
                  {groupName(x)}
                </option>
              ))}
            </select>
            <small>仅展示参与训练的轴。未启用部位无评分。</small>
          </div>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>指标</th>
                  {modelsNow.map((m) => (
                    <th key={m.model} title={m.name}>
                      {label(m)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {row("数据版本", (m) => m.dataset.slice(0, 12))}
                {row("训练验证协议", (m) => m.training.protocol)}
                {row(
                  "训练 · Batch Loss / LR",
                  (m) =>
                    num(m.training.loss) +
                    " / " +
                    (m.training.lr?.toExponential(3) ?? "—"),
                )}
                {row("训练 · Validation Loss", (m) =>
                  num(m.training.validation_loss),
                )}
                {row("训练 · Train Eval Loss", (m) =>
                  num(m.training.train_eval_loss),
                )}
                {row("训练 · Train-Val Gap", (m) => num(m.training.gap))}
                {row("固定复评 · 指纹 / 窗口", (m) =>
                  m.offline
                    ? m.offline.fingerprint.slice(0, 10) +
                      " / " +
                      m.offline.count
                    : none,
                )}
                {row(
                  "固定复评 · Validation / Train",
                  (m) =>
                    m.offline &&
                    num(m.offline.validation_loss) +
                      " / " +
                      num(m.offline.train_eval_loss),
                )}
                {row("固定复评 · Gap", (m) => num(m.offline?.gap))}
                {row("Action MAE", (m) => num(grp(m)?.mae))}
                {row("Action P95 Error", (m) => num(grp(m)?.p95))}
                {names.map((n) =>
                  row(n + " · MAE / P95", (m) => {
                    let x = grp(m)?.dimensions.find((v) => v.name === n);
                    return x && num(x.mae) + " / " + num(x.p95);
                  }),
                )}
              </tbody>
            </table>
          </div>
          <p>
            固定复评使用每条留出轨迹的首、中、尾完整窗口，50 步，种子
            173。训练集取固定子集，同样评估态。该协议与训练期验证分开展示。
          </p>
          {same &&
            measured.length > 1 &&
            new Set(measured.map((m) => m.run.job)).size === 1 && (
              <Chart
                height={205}
                series={["validation_loss", "train_eval_loss", "gap"].map(
                  (k) => ({
                    name: "复评 · " + k,
                    data: measured.map((m) => [m.step, m.offline[k]]),
                  }),
                )}
              />
            )}
          {g && (
            <>
              <div className="sectionhead">
                <h3>预测时域 · {groupName(g)}</h3>
                <select value={dim} onChange={(e) => setDim(e.target.value)}>
                  <option value="">全部同单位维度</option>
                  {names.map((n) => (
                    <option key={n}>{n}</option>
                  ))}
                </select>
              </div>
              <div className="grid">
                <div>
                  MAE / 预测步
                  <Chart height={205} series={chart("mae")} />
                </div>
                <div>
                  P95 / 预测步
                  <Chart height={205} series={chart("p95")} />
                </div>
              </div>
              <h3>Camera Ablation Sensitivity · {groupName(g)}</h3>
              <p>
                单元格依次显示预测变化 MAE / P95、专家误差变化 ΔMAE /
                ΔP95。正增量表示误差上升。只改图像和遮蔽位，交换来自另一条留出轨迹。
              </p>
              <div className="scroll">
                <table>
                  <thead>
                    <tr>
                      <th>输入变化</th>
                      {modelsNow.map((m) => (
                        <th key={m.model}>{label(m)}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(tests).map(([key, title]) =>
                      row(title, (m) => {
                        const a = grp(m)?.ablation[key];
                        return (
                          a && (
                            <>
                              {num(a.change.mae)} / {num(a.change.p95)}
                              <br />
                              <small>
                                Δ {num(a.delta_mae)} / {num(a.delta_p95)}
                              </small>
                            </>
                          )
                        );
                      }),
                    )}
                  </tbody>
                </table>
              </div>
            </>
          )}
          <div className="sectionhead">
            <h3>闭环试验</h3>
            <div className="row">
              <select
                aria-label="试验协议"
                disabled={!response.protocols.length}
                value={response.protocol}
                onChange={(e) => setProtocol(e.target.value)}
              >
                {!response.protocols.length && (
                  <option value="">暂无试验协议</option>
                )}
                {response.protocols.map((p) => (
                  <option key={p}>{p}</option>
                ))}
              </select>
              <button aria-pressed={verified} onClick={() => verify(!verified)}>
                {verified ? "仅已核验" : "全部记录 · 含未核验"}
              </button>
            </div>
          </div>
          <p>
            每阶段分别按全部试验和已进入该阶段的试验计数。95% Wilson
            区间。样本不足时勿以点估计定型。
          </p>
          {["simulation", "physical"].map((env) => (
            <div className="scroll" key={env}>
              <table>
                <thead>
                  <tr>
                    <th>{env === "simulation" ? "仿真" : "真机"}</th>
                    {modelsNow.map((m) => (
                      <th key={m.model}>{label(m)}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {["reach", "grasp", "lift"].flatMap((s) =>
                    ["all", "conditional"].map((k) =>
                      row(
                        stageNames[s] + (k === "all" ? " / 全部" : " / 已进入"),
                        (m) => <Rate v={m.closed[env][s][k]} />,
                      ),
                    ),
                  )}
                  {row("Overall 整体", (m) => (
                    <Rate v={m.closed[env].overall} />
                  ))}
                  {row("首个失败阶段", (m) =>
                    m.closed[env].overall.total
                      ? Object.entries(m.closed[env].failure_stages)
                          .map(([k, v]) => stageNames[k] + " " + v)
                          .join(" · ")
                      : none,
                  )}
                </tbody>
              </table>
            </div>
          ))}
          <p>
            {verifiedRanks.length
              ? "同版本已核验真机记录按整体成功率排序，平局再看 Lift · " +
                verifiedRanks.map(label).join(" → ")
              : "同版本、同协议下所有候选均有已核验真机试验后，选择“仅已核验”查看参考排序。未自动部署模型。"}
          </p>
          {can && (
            <Entry
              models={modelsNow}
              admin={me.role === "admin"}
              trials={response.trials}
            />
          )}
        </section>
      )}
      {[...new Set<string>(modelsNow.map((m) => m.job))].map((j) => (
        <div key={j}>
          <small>{jobs.find((x) => x.id === j)?.config.name}</small>
          <Gap job={j} />
        </div>
      ))}
    </>
  );
}
