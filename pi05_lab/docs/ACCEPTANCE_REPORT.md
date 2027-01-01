# PI0.5 LAB V1.0 验收记录

2026-12-17 更新见 [Full 实测验收](FULL_ACCEPTANCE.md)。两种 Full 配置已通过 Fixture 验收。以下保留初次交付时的记录。

2026-12-16 · 192.168.31.37 · Ubuntu 24.04.4 LTS · 仅限受控环境内部使用

**结论为部分通过。** 平台已部署，数据、历史实验、模型管理和只读监控可用。两种 LoRA 组合的 PASS 仅针对先前的真实 Fixture 优化。当前有 Qwen3-TTS 负载，训练提交和恢复已隔离。Full 和新 G1 任务仍有前置条件。

判定规则为 PASS 表示有实测证据，FAIL 表示该次测试失败，BLOCKED 表示现有前置条件阻止执行，NOT TESTED 表示没有完成对应验收。重试通过的项目保留前次失败记录。

## E0 至 E2

| 验收项 | 结果 | 证据与范围 |
|---|---|---|
| E0 SSH 与系统审计 | PASS | [初始 Markdown](../reports/server_audit.md) · [JSON](../reports/server_audit.json) · [交付前复审](../reports/audit_2026-12-16T205305.084881+0800.md) |
| E0 型号、进程、显存 | PASS | 两张 RTX PRO 5000 72GB Blackwell，各 73,415 MiB。复审保留 3 项外部服务 |
| E0 基础部署磁盘 | PASS | /data 独立 880 GiB，最初可用 308 GiB，交付前约 213 GiB。未承诺可容纳无限快照 |
| E0 工具链、历史项目、端口、DNS | PASS | 审计文件列出实测。PyPI 间歇超时，HF 访问超时，训练离线运行 |
| E1 原版 NCCL 2.26.2 跨卡 | FAIL | [非法显存访问摘要](../reports/nccl-change.log)，原锁保留 |
| E1 GPU 0 单卡矩阵 | PASS | [JAX 数值检查](../reports/jax.json)，cuda:0 |
| E1 GPU 1 单卡矩阵 | PASS | 同一检查在 cuda:1 实际执行 |
| E1 双卡可见、矩阵分片、集合通信 | PASS | 局部预加载 [NCCL 2.28.9](../reports/nccl28.sha256) 后通过，psum 得到 [3,3] |
| E2 Base 下载、目录、版本与校验 | PASS | [29 个对象及单独 tokenizer](../reports/base-verified.json)，generation、长度、CRC32C 和本地 SHA256 |
| E2 GPU 初始化及直接推理 | PASS | [GPU 0](../reports/inference.json)，官方 ALOHA 测试输入，有限输出 [50,14] |
| E2 官方服务及客户端 | PASS | [回环 WebSocket](../reports/policy.json)，只用于接口验证，测试结束关闭 |

## E3 数据

| 验收项 | 结果 | 证据与范围 |
|---|---|---|
| 上传、SHA256、断点续传、取消及 ZIP 转换 | PASS | [真实 API](../reports/live-upload.json)，错误摘要、路径穿越及删除已发布版本被拒绝 |
| 浏览器上传 | PASS | [浏览器记录](../reports/browser_first.log)，实际上传小型 JSON 文件 |
| 文件夹、TAR.GZ、版本递增 | PASS | [独立 ASGI 会话](../reports/archive-session.json)，10,850,372 字节归档跨 8 MiB 分片、复用会话、二版原件核对、192 帧 CPU 转换 |
| CSV、JSON、JSONL、MP4、v2.1 再导入 | PASS | [格式回归](../reports/formats.json)，180 帧 |
| NPZ、四路 v3.0 转 v2.1 | PASS | [Fixture](../reports/fixture1-quality.json) 和 [历史抽样](../reports/history-2-quality.json)，历史只处理前两条 201+165 帧 |
| 抽样数据逐帧读取与训练分区统计 | PASS | [回读](../reports/readback.json)，合成 192 帧和历史 366 帧。独立复算训练分区的 128 和 201 帧统计 |
| 质检异常与时钟偏差 | PASS | [异常输入回归](../reports/quality-tests.json)，拒绝 10 种异常，包括 33 维动作、缺帧、非有限值、错误标签和四元数 |
| 路径、链接、解包上限、状态恢复及 API 隔离 | PASS | [29 项通过](../reports/unit-final.log)，含 [独立数据库重启测试](../tests/test_recovery.py) |
| 100 GiB 边界、多用户压力、完整历史库转换 | NOT TESTED | 仅验证分片与限额机制。授权历史范围限制为抽样 |
| 新 G1 数据契约与真实硬件同步 | BLOCKED | 尚无新采集样本和控制语义确认。旧样本的 16 维不外推 |

## E4 训练

| 组合 | 配置 | 实际优化及有限 Loss | 实际参数分片 | 保存 | 恢复后继续优化 |
|---|---|---|---|---|---|
| 单卡 Full | PASS | BLOCKED | 单卡不适用 | BLOCKED | BLOCKED |
| 双卡 Full | PASS | BLOCKED | BLOCKED | BLOCKED | BLOCKED |
| 单卡 LoRA GPU 0 | PASS | PASS | 单卡不适用 | PASS | PASS |
| 双卡 LoRA FSDP 2 | PASS | PASS | PASS | PASS | PASS |

- [单卡 Full 抽象状态](../reports/full-shape-1.json) 与 [双卡 Full 抽象状态](../reports/full-shape-2.json) 均为 3,353,433,872 个可训练参数。双卡 92 个叶是抽象布局。当前独占条件不满足，[预检拒绝执行](../reports/full-preflight.log)。
- [LoRA 验收](../reports/capabilities.json) 中，单卡 ftcheck01 到 ftcheck02、双卡 dual01 到 dual02 都从 Step 2 恢复后推进到 Step 3。核对 [单卡日志](../reports/experiments/ftcheck02/train.log)、[双卡日志](../reports/experiments/dual02/train.log) 与 [双卡参数变化及 37 个实分片](../reports/experiments/dual02/metadata.json)。
- Worker 训练、实时写指标和正常停止为 PASS。[从 Step 6 恢复后正常停在 9](../reports/live-stop.json)。[双卡 8 步实测](../reports/experiments/ce9bc10e893d45b6af1e193fed58780c/metrics.jsonl) 有单独验证损失和离线 MAE。全部使用 Fixture，未训练历史数据。
- 当前发起新训练为 BLOCKED。GPU 0 上 [TTS 占卡](../reports/gpu-occupancy.log)，保留所有服务。GPU 1 单独训练、跨拓扑恢复、长程收敛与不同批量压力为 NOT TESTED。

## E5 至 E6

| 验收项 | 结果 | 证据与范围 |
|---|---|---|
| 六页加载、SSE、双 GPU、损失及实验图表 | PASS | [浏览器自动化](../reports/browser.log) 和 [截图索引](DASHBOARD_USER_GUIDE.md) |
| 状态同步、历史日志、Checkpoint 登记 | PASS | 实际 API 训练，7 个 Checkpoint 和 23 条指标。重启后可查 |
| 训练隔离 | PASS | 网页入口禁用，临时库验证新建/启动/恢复被拒，线上未发起新训练 |
| 归档与取消归档、实验比较 | PASS | [重启前实测](../reports/before-restart.json)，恢复 ftcheck02-3 初始显示状态 |
| 首次导出 | FAIL | 重复传入 fps，失败记录 bf4f868c0b354ab897801c84081a6f9d 保留。已修正合并方式 |
| LoRA 完整包、校验、独立重载 | PASS | [复算结果](../reports/export-reload.json)，[TAR 摘要](../reports/fixture-model.sha256)，同机复算同一验证窗口 |
| 服务持续运行、停启与重启、持久化 | PASS | [重启后复核](../reports/delivery.json)，两单元 enabled 和 active，新 PID。数据库完整性及重启前后数量和状态一致 |
| Windows OpenSSH 隧道及下载 | PASS | [本机复核](../reports/windows-tunnel.json)，回环监听，HTTP 206，精确返回请求的 1,024 字节 |
| 非正常任务重启防自动续跑 | PASS | 临时 SQLite 含待启动和运行中等状态，实际 Worker 启动后标记 interrupted，不触发新训练 |
| 文档、源码、锁、运维工具 | PASS | [手册索引](README.md) 和根目录 SHA256SUMS，权重和实验数据独立保留 |
| 主机断电重启、在训硬中断、洁净新机复装、异地备份恢复 | NOT TESTED | 未影响现有服务，真实系统仅做应用级停启和重启 |
| 完整 9.4 GB 下载至 Windows、跨机模型复载、Base 独立导出 | NOT TESTED | 本机验证 Range，整包在服务器校验与复载 |
| Full 导出和 Full/LoRA 对照 | BLOCKED | 还没有可用的 Full Checkpoint |
| 新 G1 毛绒玩具训练、实机记录与抓取成功率 | BLOCKED | 缺新数据、语义及实机测试记录，训练目前隔离 |
| HALO/G1 Runtime 真机联调 | NOT TESTED | 本阶段无机器人控制或自动动作下发 |

浏览器、质量和训练测试可在各手册指定前提下复现。报告中的历史状态与当前调度权限分开保存，禁止将 Fixture 的任何数值解释为 G1 成功率。
