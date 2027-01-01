# 服务器部署与运维

## 当前实例

- 目标为 `root@192.168.31.37`，从 Windows 发起 SSH。服务器没有安装 Codex。训练和 Web 服务以系统账户 `pi05` 运行，家目录为 `/data/pi05-g1`，禁止直接登录。
- 项目目录 `/opt/pi05-g1`，独立 ext4 数据盘 `/data`。为穿越上级目录给 pi05 增加了 `/data` 上的具名 ACL `--x`。变更前记录见 [data_acl_before.txt](../reports/data_acl_before.txt)。未给该账户授予整个数据盘的列目录权限。
- 两个 systemd 单元启用开机启动。脚本 [install-services.sh](../scripts/install-services.sh) 定义只读系统目录、可写数据目录、只读权重/环境/依赖源码、受限网络和私有临时目录。应用无公网认证层，仅适用于受控单用户主机。SSH 和防火墙配置未更改。
- 只监听 `127.0.0.1:7860`。`7861` 仅在官方推理测试期间短暂监听回环。禁止直接运行绑定所有网卡的上游服务入口。

## 操作现有实例

在 Windows 使用以下命令。主机指纹由 OpenSSH 的已知主机记录校验。保持窗口运行。

~~~powershell
Set-Location -LiteralPath 'D:\杭州开发\pi05-g1'
.\scripts\tunnel.ps1
~~~

也可直接使用 `ssh -N -T -o ExitOnForwardFailure=yes -L 127.0.0.1:7860:127.0.0.1:7860 root@192.168.31.37`。另开一个 SSH 会话运行下列命令。按需选择一项。

~~~bash
cd /opt/pi05-g1
scripts/lab status
scripts/lab logs
scripts/lab stop
scripts/lab start
scripts/lab restart
scripts/lab audit
~~~

`stop` 和 `restart` 会检查活动中的 Worker 任务。训练应先用 `scripts/lab halt JOB` 正常停止并核对 Checkpoint。服务重启时，未完成的任务标记为 interrupted，人工检查后从完整 Checkpoint 创建新实验。不会自动续跑。服务启动和重启已测试，未重启物理主机。

## 目录和备份

| 路径，相对 /data/pi05-g1 | 内容 |
|---|---|
| environments / src / cache | Python、训练和 Web 虚拟环境、独立 NCCL、LeRobot 和下载缓存 |
| models/pi05_base | 经校验的官方原始权重 |
| uploads / datasets/raw | 分片、归档、原始文件及内容清单 |
| datasets/processed / datasets/fixtures | 转换结果和接口样本 |
| experiments / exports / logs | 实验、交付包、长任务日志 |
| database/lab.sqlite | SQLite WAL 模式，schema 1，工作进程锁在同目录 |

做一致性备份时先等待所有活动停止，再执行 `scripts/lab stop`，备份项目代码、数据库目录、原始和处理数据、实验、权重、导出包及必要缓存到经授权的独立介质，保留属主和权限，随后启动服务。在线备份数据库时使用 SQLite backup API，避免只复制主文件遗漏 WAL。未执行跨盘备份或灾备切换。资源不足时不自动清理。

## 新机复现边界

以下流程仅供空目录复现，未以第二台机器端到端验收。不得在现有实例重装。先按 E0 审计硬件、网络、独立盘、端口和 GPU 进程。需要 Ubuntu、可用驱动、Git、uv、curl、Node 20、npm、FFmpeg、systemd 与已审核的网络出口。

1. 创建无登录 pi05 用户及上述目录，确认其可穿越父目录。在空根目录解压工程包，先运行 `sha256sum -c SHA256SUMS`。给 pi05 安装期写入项目根、frontend、configs、reports 及数据子目录的权限。不要将宿主系统路径整体改属主。
2. 在 `/data/pi05-g1` 创建 `environments src cache tmp models uploads datasets/raw datasets/processed datasets/fixtures experiments exports database logs`。切换到 `/opt/pi05-g1`，运行 `runuser -u pi05 -- bash scripts/setup-env.sh`。脚本校验提交及依赖，清空新机继承的 GPU 特例和能力标记，保留来源副本，下载校验 Base 并构建前端。
3. 用 [OpenPI 手册](OPENPI_SETUP.md) 和 [训练手册](PI05_TRAINING_GUIDE.md) 在新机重新验收。固定路径代码、脚本和安全配置由管理员维护，服务账户只需读权限。将项目及报告维持为受控组可读。
4. 管理员执行 `bash scripts/install-services.sh`，核对 `scripts/lab status` 及 `ss -lnt`。新主机不可复用本机 PID、能力或验收报告作为通过依据。
