# 故障处理

首先查看 `/opt/pi05-g1/scripts/lab status` 与 `scripts/lab logs`，匹配时间、实验 ID 和 Checkpoint。排查前保留日志，禁止终止未知进程或清理其他目录。

| 症状 | 处理 |
|---|---|
| 本机 7860 不通 | 在 PowerShell 检查 `Get-NetTCPConnection -LocalPort 7860`，运行 tunnel.ps1。确认远端回环监听和两个服务。主机指纹变更先由管理员核实 |
| 训练只读 | 查看 GET /api/v1/system 里的 isolation 与 blocked_by。TTS、未登记进程、PID 变化或显卡查询异常时停止提交，等资源释放并重新核对。不要给 TTS 添加例外 |
| Full 无法选中 | 目前只通过配置和形状验证。按训练手册在独占窗口重新验收。两张卡的显存分别计算 |
| 磁盘预算拒绝 | 看 `df -h /data`，核算计划快照、临时保存和导出空间。增加保存间隔或扩容。归档不会释放实际磁盘空间 |
| 跨卡非法显存访问 | 检查 `sha256sum -c reports/nccl28.sha256` 和 scripts/env.sh 的局部预加载，确认 2.28.9 及 lo。先停本平台故障任务，排查条件满足后重验双卡计算 |
| 服务重启后任务 interrupted | 核查已完成的标记及目录。用 Model Manager 从最后一个完整步新建恢复草稿，切勿强行把数据库状态改为 running |
| 恢复出现分片警告 | Orbax 可从保存的分片文件读取布局。保持原 GPU 数量与拓扑，检查 RESTORED、SAVED 和新步号。跨拓扑不在本次验收内 |
| 上传无法续传 | 检查名称、路径、顺序、大小、SHA256 和服务端偏移。不可对已发布版本追加。错误会话只能在未发布且停止校验后取消 |
| 转换报错 | 查看 `/data/pi05-g1/logs/<version>.log`，核查 g1.json、视频帧率及起止、Parquet、任务和状态同步。修复后创建新版本 |
| MAE 或验证曲线为空 | 核查是否达到验证间隔，以及该步是否在正常停止前完成验证。没有实测值时保留空状态 |
| 导出失败 | 先核对剩余空间、训练资产与导出状态，保留失败记录。早期重复 fps 键错误已修复，使用 ready 的导出 ID |
| 打包后前端体积告警 | ECharts 构建体积较大，生产构建及浏览器测试通过。局域网首次加载建议保留 HTTP 缓存 |

## 日志分布与验证

- 系统日志由 journalctl 的 pi05-lab-web 和 pi05-lab-worker 单元提供。任务原始日志位于 `experiments/<id>/train.log`，结构化指标位于同级 metrics.jsonl。
- SQLite 只读检查可运行 `/data/pi05-g1/environments/web/bin/python tests/delivery.py`。该脚本依赖实例的示例记录和空闲状态，无额外参数时仅查询。归档和重启验收参数只在维护窗口使用。
- 按 pi05 身份，在项目根执行 `source scripts/env.sh` 后运行 `"$W" -m pytest -q -p no:cacheprovider tests/test_safety.py tests/test_recovery.py`。后者使用临时 SQLite，模拟中断和外部进程切换。未对运行中的真实训练做断电或强杀试验。
- 本机数据盘尚有其他项目。告警时先确认占用归属，再按运维授权扩容或另行备份。不得自动删除失败证据或旧模型。
