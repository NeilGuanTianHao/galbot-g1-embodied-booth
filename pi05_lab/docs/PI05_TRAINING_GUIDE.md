# 训练与恢复手册

## 可用能力

[2026-12-17 Full 实测及限制](FULL_ACCEPTANCE.md)

V1.0 固定 π0.5 Base。训练入口 [runner.py](../training/runner.py) 调用官方 init_train_state、train_step、sharding 和 Orbax。`reports/capabilities.json` 是实测验收记录，`/api/v1/system` 中的 available 表示此刻能否调度。两个值必须同时允许。TTS 占卡时保留外部服务，暂停所有新建、启动、恢复。无自动降级和定时重试。

| 组合 | Fixture 验收 | 说明 |
|---|---|---|
| 单卡 LoRA | PASS | GPU 0，Batch 1，峰值 17,472,911,104 B |
| 双卡 LoRA | PASS | GPU 0 和 1，FSDP 2，Batch 2，37 个参数叶分片，峰值各约 12.39 GiB |
| 单卡 Full | PASS | GPU 0，Batch 1，EMA 0.99，进程采样最高 65.21 GiB |
| 双卡 Full | PASS | FSDP 2，Batch 2，EMA 0.99，实际分片 23 个参数张量，JAX 峰值每卡 37.35 GiB |

LoRA 峰值和双卡 Full 峰值来自测试进程的 JAX 分配器。单卡 Full 使用 platform 分配器，按训练 PID 每 100 ms 采样 nvidia-smi 的显存读数，可能错过瞬时峰值。整卡占用和其他服务另计。单卡只验收了 GPU 0。LoRA 使用 gemma_2b_lora、gemma_300m_lora 和官方冻结过滤器，关闭 EMA。总计 3,403,421,456 个参数，466,957,072 个可训练，含图像分支、投影和低秩参数。metadata.json 保留全部可训练叶、分片和首步实际变化证据。Full 使用官方完整参数集，共 3,353,433,872 个可训练参数，默认 EMA 0.99。

## 新建和调度

1. 新数据完整发布并核实契约后，在 Training Center 选定版本和通过验收的组合。不要用 history-2 或 Fixture 启动正式实验。
2. 勾选 GPU 组合，确保全局 Batch 可被 FSDP 数整除且不超过实测上限。核对步数、保存和验证间隔、随机种子、峰值学习率和 warmup。可保存草稿，或“检查训练配置”后确认启动。
3. 官方 CosineDecaySchedule 默认峰值 2.5e-5，预热 1,000 步，衰减周期 30,000 步，末值 2.5e-6。页面预填的 30 步、每 30 步保存、每 10 步验证为小规模接口检查的工程设置。它们未经 G1 收敛验证。`configs/fixture-{full,lora}-{1,2}.json` 是 3 步接口验收模板，均已作参数解析检查，无法绕过能力和资源校验。
4. Worker 在拉起前复查设备、PID 及创建时间、利用率、主存和磁盘。仅允许已核实的 MiniCPM 和 Qwen 服务在满足余量条件时与 LoRA 共存。未登记的外部进程触发隔离。利用率须低于 10%，主存可用至少 26 GiB。LoRA 单卡要求空闲 41,000 MiB，双卡每卡 19,200 MiB。Full 要求独占，单卡 72,800 MiB，双卡每卡 43,500 MiB。以上是启动保护阈值，不保证任意负载不会 OOM。
5. 预算按计划保存数再多预留一次保存空间，每份按 LoRA 13 GiB、Full 54 GiB 估算，另保留 16 GiB。导出时再次检查空间。保留历史 Checkpoint，保存过密会使任务被拒绝。
6. 查看 Training Monitor 和对应日志。编译期首步可能耗时较长。正常停止请求在安全点保存再退出。调度器已有任务时其他任务入队，实际运行一次一项。

## 从指定步恢复

Model Manager 中选一个完整 Checkpoint，填写大于该步的新总步数，创建恢复草稿，检查后启动。恢复分支使用原始模型、数据、超参和拓扑，另建实验目录。不得把总目标误当追加步数。Orbax 从保存的分片信息还原，跨拓扑恢复未验证。运维等价命令如下，标识符应替换为实际值。

~~~bash
cd /opt/pi05-g1
scripts/lab halt JOB
scripts/lab resume SOURCE_JOB STEP NEW_TOTAL
scripts/lab run NEW_JOB
~~~

`resume` 只建草稿。人工确认后才执行 run。异常中断优先检查 `saved-N.json`、`checkpoints/N/params`、`train_state`、`assets` 和日志。无完整快照时新建实验，不手动伪造标记。

## 离线评估

固定保留每条验证 Episode 的首个完整 50 帧窗口，种子 173，分别计算 validation_loss、反归一化动作绝对误差和分轴误差。尾批填充不计入汇总。该采样只覆盖每条轨迹开头，不代表全程。多量纲动作应逐轴解释。检查 `evaluation/<step>.json` 和 `metrics.jsonl`，仅对相同划分和语义作公平比较。实机成功率需独立采集。

## Full 独占窗口

日常使用训练中心和模型管理。选择 GPU 0 对应 Batch 1，选择 GPU 0 + 1 对应 FSDP 2、Batch 2。训练中断后只恢复已经提交的快照。两种配置都使用 EMA 0.99。Full 的参数、优化器和 EMA 保持原精度。双卡使用 JAX 默认分配器，单卡由 Worker 设置 `XLA_PYTHON_CLIENT_ALLOCATOR=platform`。单卡须有足够的连续空闲显存，不能与外部推理进程共享。

### 重新执行验收

下列运维流程在项目根目录执行，限独占窗口和固定的 fixture1。使用已有 Worker 排队，Web 保持运行。正常 Web 任务不会继承验收用的输出目录。

1. 核对 `/data` 和 `/data2` 的挂载点及空间。验收目录为 `/data2/pi05-g1/full-tests`，由 pi05 写入。Worker 在 `/etc/systemd/system/pi05-lab-worker.service.d/qualification.conf` 配置了写入例外和 56 GiB 内存上限，副本见 `configs/qualification.conf`。不要在新机器上直接复用磁盘 UUID。
2. 以服务用户运行第一段，记录返回的实验 ID。参数 2 为双卡，1 为单卡。等监控页显示完成，确认 Step 2 提交成功。

~~~bash
runuser -u pi05 -- bash -c 'source scripts/env.sh; umask 027; "$W" scripts/full_trial.py 2'
~~~

3. 以相同卡数运行第二段，替换 FIRST_ID。确认新进程日志先出现 RESTORED 2，再出现 SAVED 3 和 FINISHED 3。若出现错误，先保存日志并排查。

~~~bash
runuser -u pi05 -- bash -c 'source scripts/env.sh; umask 027; "$W" scripts/full_trial.py 2 --parent FIRST_ID'
~~~

4. 两段均正常结束后核验。替换两个 ID。检查通过才会更新对应训练能力。若只复查证据，去掉 `--publish`。

~~~bash
runuser -u pi05 -- bash -c 'source scripts/env.sh; umask 027; "$W" scripts/full_evidence.py FIRST_ID SECOND_ID --publish'
~~~

验收实验的 checkpoints 是指向专用盘的符号链接。迁移时须同时保全目标目录、原盘记录和数据库。普通训练的结果仍写入 `/data/pi05-g1/experiments`。每次保存前都按实际目标盘检查空间。Full 模型的 Orbax 保存先按约 1 GiB 分组传输，单个大张量单独传输，再合并元数据。恢复使用原 GPU 拓扑。升级 Orbax 前须重新执行 `tests/full_io.py` 验证与原版的双向兼容性。
