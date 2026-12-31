# galbot-toy-service
本地开发验收骨架。只输出一次离线状态后退出，无守护进程、网络连接或真实执行器。ROBOT_MODE 缺省为 mock，其他值拒绝启动。.env.example 只供参考，不自动加载。

## 从 Windows 打开主工程
```powershell
code --remote wsl+Ubuntu-22.04 /home/louis/workspace/galbot/projects/galbot-toy-service
wsl -d Ubuntu-22.04 -u louis --cd /home/louis/workspace/galbot/projects/galbot-toy-service
```

## 在 Ubuntu 中运行
```bash
cd ~/workspace/galbot/projects/galbot-toy-service
source .venv/bin/activate
export ROBOT_MODE=mock
python -m pytest -q
python -m app
bash scripts/check_environment.sh
```

预期 7 项通过，程序输出 connected=false、mode=mock、state=ready。自检会在临时目录构建 C++17 并短暂绑定本地回环读取 SDK 文档。它不做真机验收。Windows 可在交付副本通过 PowerShell 运行 scripts/check_environment.ps1 联合检查。

## 重建和维护
在项目根执行以下命令。若已有 .venv，先停用并移到带日期的备份目录，勿覆盖。使用 Ubuntu 22.04 的 Python 3.10。
```bash
(cd ../../vendor/wheels && sha256sum -c SHA256SUMS)
python3 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links ../../vendor/wheels -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
```
Windows 副本使用 .venv\Scripts\python.exe -m pytest -q 或 -m app。两个仓库独立，后续编辑以 WSL 为准。禁止跨系统复制虚拟环境。依赖、系统恢复与权限边界详见工作区上层两级的 ENVIRONMENT_MANIFEST.md、DEPLOYMENT_REPORT.md 和本项目 AGENTS.md。

## Intel × GALBOT 展示系统 V1.0
上文描述的离线自检入口保持原样。展示服务单独启动，仅支持 ROBOT_MODE=mock。默认本机 8765 端口，/operator 与 /display 共用状态。运行 bash scripts/start_backend.sh 即可使用已构建的前端。构建、依赖、演示步骤与复测见 [操作手册](docs/OPERATIONS.md)，现场接线见 [双屏部署](docs/HDMI_DEPLOYMENT.md)。

[产品范围](docs/PRD.md) · [架构](docs/ARCHITECTURE.md) · [界面](docs/UI_DESIGN_SPEC.md) · [状态机](docs/TASK_STATE_MACHINE.md) · [API](docs/API_CONTRACT.md) · [视频](docs/VIDEO_INTEGRATION.md) · [品牌](docs/BRAND_ASSET_GUIDE.md) · [测试报告](docs/TEST_REPORT.md) · [待确认事项](docs/OPEN_ITEMS.md)

## V1.1 中英文切换
现有 /operator 默认中文，/display 默认双语。操作台顶部有两个独立选择器，展示屏可按 L 切换。已打开的 V1.0 页面请刷新一次。使用同一浏览器配置及同源地址。
[国际化技术说明](docs/I18N.md) · [术语表](docs/TERMINOLOGY.md) · [V1.1 验收与截图](docs/TEST_REPORT_V1.1.md)

## V1.2 实时对话
展示屏右下角展示语音原文与回复。操作台「演示管理」选择 E 可播放三轮 Mock 对话。原语言通道诊断移至「系统监测」。
[使用说明与语音接口](docs/LIVE_CONVERSATION.md) · [V1.2 验收与运行截图](docs/TEST_REPORT_V1.2.md) · [语言通道合同](docs/LANGUAGE_INTERACTION.md)

## V1.2 具身智能决策与执行
打开 [操作台](http://127.0.0.1:8765/operator) 的「演示管理」，在「具身智能全流程」选 B 并点击「启动全流程」。[展示屏](http://127.0.0.1:8765/display) 右上为六阶段 AI BRAIN，右下为实时对话，摄像头下方展示动作反馈与逐件进度。当前仅本机 MOCK。旧的「实时对话」入口仍可独立演示。
[八个场景及实测截图](docs/TEST_REPORT_V1_2.md) · [决策记录](docs/AI_DECISION_TRACE.md) · [语音接入](docs/CONVERSATION_INTEGRATION.md) · [执行反馈](docs/ROBOT_EXECUTION_TELEMETRY.md)
