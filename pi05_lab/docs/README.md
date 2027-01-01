# PI0.5 LAB 使用入口

面向 G1 毛绒玩具抓取的离线训练基础设施。V1.0 只做数据接入、训练、离线评估和交付包管理。没有机器人控制端点。文档和证据的基准日为 2026-12-16，时区为 Asia/Shanghai。

V1.1 [数据工作台与正式训练流程](DATA_STUDIO.md) · [验收结果](STUDIO_ACCEPTANCE.md)。

之前记录见 [单卡与双卡 Full 验收](FULL_ACCEPTANCE.md)。此前版本见 [V1.0.1 导航修复与训练复测](NAVIGATION_FIX.md)。旧交付报告保留 V1.0 当时的隔离状态。

## 开始使用

1. 在 Windows PowerShell 进入 `D:\杭州开发\pi05-g1`，运行 `.\scripts\tunnel.ps1`。OpenSSH 在需要时交互认证。
2. 访问 [Overview](http://127.0.0.1:7860)，确认实时连接、两张独立显卡和资源提示。关闭隧道仅中断本机访问。
3. 在 Dataset Manager 打开 `history-2` 查看两条只读历史轨迹，或选择 `fixture1` 核查软件流程。新采集文件按同一批次和数据集名称上传。
4. 在 Experiments 查看 `dual02` 和 `ftcheck02` 的实测训练记录，在 Model Manager 检查已完成的 Fixture 包。所有实验均为合成测试。TTS 在卡时，训练中心仅供查看。

## 手册

| 内容 | 入口 |
|---|---|
| 已交付范围和待办 | [工程交付](DELIVERY_REPORT.md) · [验收证据](ACCEPTANCE_REPORT.md) |
| 服务器与服务生命周期 | [部署](SERVER_DEPLOYMENT.md) · [依赖与权重](OPENPI_SETUP.md) |
| 采集规范、版本和质检 | [G1 格式](G1_DATA_FORMAT.md) · [数据管理](DATASET_MANAGEMENT.md) |
| 实验、评估与交付 | [训练](PI05_TRAINING_GUIDE.md) · [模型导出](MODEL_EXPORT_GUIDE.md) |
| 日常使用 | [控制台](DASHBOARD_USER_GUIDE.md) · [排错](TROUBLESHOOTING.md) |

## 系统边界

Windows 仅用于开发、SSH 操作和浏览器访问。FastAPI 负责 REST、SSE 和前端静态资源，SQLite WAL 保存状态。单独的 Worker 通过文件锁串行执行校验发布、转换、训练及导出。评估与训练共享同一模型状态，在训练子进程内按配置间隔执行。独立进程负责导出包重载验证。训练环境和 Web 环境分开维护。

`reports/` 保存交付时证据，实时情况以本机隧道里的 [系统接口](http://127.0.0.1:7860/api/v1/system) 为准。实机成功率必须绑定经复核的实测记录。
