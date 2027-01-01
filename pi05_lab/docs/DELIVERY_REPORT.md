# PI0.5-G1 Training Platform V1.0 工程交付报告

交付基线为 2026-12-16。**平台已经上线，验收部分通过。** 现可使用数据、实验、模型管理和只读监控。LoRA 已用合成 Fixture 完成实际优化和恢复。Full 仍需独占窗口，真实 G1 毛绒玩具抓取模型尚未训练或发布。

## 1. 服务器环境

目标 192.168.31.37，Ubuntu 24.04.4 LTS，Kernel 6.17.0-1009-intel。Intel Xeon 6726P-B，42 核 84 线程，62 GiB 内存、8 GiB Swap。系统盘 937 GiB，复审剩余约 118 GiB。数据盘 880 GiB，首次审计可用约 308 GiB，复审约 213 GiB。

| GPU | 型号 | 单卡容量 | 交付复核空闲 | 外部进程 |
|---|---|---|---|---|
| 0 | NVIDIA RTX PRO 5000 72GB Blackwell | 73,415 MiB | 46,224 MiB | MiniCPM、Qwen3-TTS |
| 1 | NVIDIA RTX PRO 5000 72GB Blackwell | 73,415 MiB | 19,796 MiB | Qwen 3.5-27B |

显存按设备独立分配。驱动 595.99.02 支持 CUDA 至 13.2，原有 Toolkit 12.8.93。JAX/JAXLIB 0.5.3 采用隔离 CUDA 12 环境，局部预加载 NCCL 2.28.9。见 [审计原件](../reports/server_audit.md)、[实时状态快照](../reports/delivery.json) 和 [官方版本记录](OPENPI_SETUP.md)。

## 2. 部署结果

新建 pi05 非登录服务账户和独立工程。只为访问数据根路径增加 `/data` 的 pi05 穿越权限。保留既有 GPU 服务、历史权重和原始数据，未更换驱动、全局 CUDA、SSH 或防火墙配置。Windows OpenSSH 发起操作，未在服务器安装 Codex。

已部署官方 OpenPI 215abfb、Python 3.11.18、JAX、LeRobot、Web 和 Worker。pi05_base 的 29 个对象共 12,441,749,581 字节，通过长度和 CRC32C 校验，另记录 SHA256。官方直接推理和回环 WebSocket 均使用 ALOHA 测试输入，输出 [50,14]。测试服务已关闭。两项 systemd 常驻服务已做停启和重启，SQLite WAL 完整性复核通过。

## 3. 训练能力

| 模式 | 结果 | 实际证据 |
|---|---|---|
| 单卡 Full | BLOCKED | 配置和参数形状 PASS。训练态约 49.97 GiB，现有余量不足 |
| 双卡 Full | BLOCKED | 配置和分片形状 PASS。每卡训练态约 25 GiB，GPU 1 余量不足。未验证真实 Full 优化 |
| 单卡 LoRA | PASS | GPU 0、Batch 1，真实优化及权重改变，保存第 2 步，从第 2 步恢复至第 3 步 |
| 双卡 LoRA | PASS | GPU 0+1、Batch 2、FSDP 2，37 个参数叶真实分片，完成相同保存和恢复验证 |

LoRA 的可训练参数为 466,957,072，包含冻结策略保留的非低秩模块。全部训练记录均来自测试 Fixture。双卡 8 步任务末步训练 Loss 1.137312、验证 Loss 1.124276、离线 MAE 0.405470。验证仅采每条保留 Episode 的第一个完整 50 帧窗口。该结果只验证训练与评估路径。另一次任务从第 6 步恢复后在第 9 步完成正常停止和保存。

真实状态共 8 个实验条目，其中 6 个完成、1 个正常停止、1 个草稿。7 个 Checkpoint，另有 Base，23 条指标。当前调度隔离已阻止新建、启动、恢复，不终止外部进程，不自动重试。

## 4. 数据系统

支持 LeRobot v2.1/v3.0 文件夹、ZIP、TAR.GZ、MP4、CSV、JSON、JSONL、NPZ、Parquet 和预览图像。分片、断点续传、SHA256、原件保护、版本登记、安全解包、质检、转换及官方回读已测试。通用文件需按 [G1 契约](G1_DATA_FORMAT.md) 组成完整版本。

只读抽样 `handover_doll_1211_v2` 的前两条轨迹，366 帧、四视角、30 Hz、16 维状态和动作。与 192 帧软件 Fixture 分开存放，均完成逐帧回读和仅训练分区统计复算。历史数据未进入优化。新批次的关节数、顺序和动作语义仍待确认。

## 5. Dashboard

从 [本机回环](http://127.0.0.1:7860) 访问。六页、浏览器上传、SSE、曲线、比较、日志、归档及下载均留有证据。以下为运行界面，其他页面见 [操作手册](DASHBOARD_USER_GUIDE.md)。

![Overview](../reports/overview.png)

![Training Monitor](../reports/monitor.png)

## 6. 文件路径

| 类型 | 路径 |
|---|---|
| Windows 工程 / 压缩包 | `D:\杭州开发\pi05-g1` / `D:\杭州开发\pi05-g1-v1.0.tar.gz` |
| 服务器代码、源码、文档、证据 | `/opt/pi05-g1/{backend,frontend,adapters,training,openpi,scripts,tests,configs,docs,reports}` |
| 运行环境 | `/data/pi05-g1/environments/{web,train,nccl28}` |
| Base | `/data/pi05-g1/models/pi05_base` |
| 原始及处理数据 | `/data/pi05-g1/datasets/{raw,processed,fixtures}` |
| 实验、快照、日志 | `/data/pi05-g1/experiments/<id>/{config.json,metadata.json,train.log,metrics.jsonl,checkpoints,evaluation}` |
| 作业日志、数据库 | `/data/pi05-g1/logs`、`/data/pi05-g1/database/lab.sqlite` |
| 已复载的 Fixture 包 | `/data/pi05-g1/exports/e6b7ea540d3b412a8275a1e34fbcb8b0/model.tar` |
| 工程交付包 | `/data/pi05-g1/exports/pi05-g1-v1.0.tar.gz` |

工程包包含平台代码、锁、测试、文档和受控截图，不包含数据原件、上游 Git 目录、运行环境、模型或数据库。源代码版本由固定提交和锁文件复现。Fixture 模型 TAR 为 9,400,627,200 字节，通过服务端全包校验和独立重载复算，详见 [模型手册](MODEL_EXPORT_GUIDE.md)。

## 7. 使用方法

Windows 运行 `.\scripts\tunnel.ps1` 并保留会话。自动审批拒绝了后台认证辅助方案，使用标准交互式 OpenSSH。隧道随其进程结束，远端服务独立运行。服务器管理员在项目根执行 `scripts/lab status`、`start`、`stop`、`restart` 或 `logs` 子命令。

上传与质检走 Dataset Manager。条件满足后由 Training Center 确认启动，Training Monitor 正常停止。恢复时由 Model Manager 选快照和新总步数，生成新实验草稿，再手动启动。完整命令见 [训练与恢复](PI05_TRAINING_GUIDE.md)。

## 8. 未完成及限制

[逐项验收](ACCEPTANCE_REPORT.md) 列出所有 FAIL、BLOCKED 和 NOT TESTED。初次 NCCL 跨卡执行和首次模型导出失败，修复后对应测试通过。单卡与双卡 Full 实际训练、两种模式的正式对比、真实 G1 训练及实机指标被阻塞。未做物理主机断电、在训强杀、异机复装、跨拓扑恢复、整包下载至 Windows、极限容量压力或 HALO 实机联调。控制语义依赖现场复核，应用级只读保护不能替代离线备份。

## 9. 下一步建议

1. 保留 GPU 上既有服务。等 TTS 释放后复核当前负载，独占窗口到位后优先按每卡空闲量和磁盘余量验收 Full。每种组合独立记录优化、分片、保存和恢复结果。
2. 先上传至少两个独立采集批次，核对四路相机、时钟、单位、左右臂顺序、绝对或增量控制、坐标系、夹爪及结果标签。确保训练与验证各有完整动作窗口。
3. 固定数据版本与划分，在确认的资源窗口跑短程基线。审核离线逐轴误差、失败轨迹和异常样本，再制定长程预算。使用同一划分比较已通过验收的 LoRA 与 Full。
4. 导出并复载候选包，交付 HALO 离线核验。真实成功率单独依据经复核的机器人测试记录登记。
