# Galbot G1 Embodied Booth · 娃娃抓取展台全栈系统

> 面向 **杭州人形机器人赛训基地 / 芯枢未来展台** 的 **Galbot G1 具身智能迎宾与抓递全栈系统**。  
> 集成了 **视觉感知迎宾 → 全本地化实时语音交互 → 自主点单锁单 → 视觉闭环移动 → SAM 3 双臂标定抓递 → 三大 Web 管控与训练评估平台**，支持 **Ubuntu 服务器集中部署（局域网免安装访问）** 与 **Windows 开箱即用便携包** 双形态交付。

---

## 一、核心达成目标

- **端到端无人值守展台闭环**：从机器人视觉识别顾客（上衣颜色 / 佩戴眼镜 / 挥手动作）主动打招呼，到语音问答、玩偶点选（蓝色小牛 / 红色小老虎 / 黄色小鸡，单只手递或双只入篮）、底盘安全退步 30cm 与 ArUco 视觉闭环横移、SAM 3 双臂标定抓取（夹爪+视觉+力控三路校验与自动二次重试）、TensorRT 骨架追踪手递松爪，全流程自动衔接并恢复迎宾。
- **全栈本地化低延迟语音与推理**：基于 GPU 工作站全本地部署 **智元 SenseVoiceSmall / 流式 Paraformer（ASR ~60ms）+ CosyVoice-300M-SFT（流式标准活力男声 + 动态响度均衡）+ vLLM Qwen2.5-14B**，零公网 API 依赖。
- **跨电脑免插拔收音与零硬编码运维**：通过服务器远端 USB 无线麦 HTTP PCM 音频流与内置 WebSocket 三路视频中继（`/ws/v1/g1video`），局域网内任意电脑、平板或投屏大屏打开浏览器即可管控与观看。

---

## 二、实机演示视频

> 以下为 Galbot G1 在展台现场的实机运行录像（点击即可在 GitHub 页面直接播放）：

### 演示视频 1：双只玩偶入篮演示（鸡与牛）

https://github.com/user-attachments/assets/744ba019-e3b7-413f-a20b-9cc5ab797b60

### 演示视频 2：双只玩偶入篮演示（虎与牛）

https://github.com/user-attachments/assets/247ad314-19e1-4d8b-a27d-64096e6d7065

### 演示视频 3：双只玩偶入篮演示（双手夹虎）

https://github.com/user-attachments/assets/7b6424fe-3331-475e-8597-559a958d143c

### 演示视频 4：客户展示界面全流程录制

https://github.com/user-attachments/assets/e02b1176-f97d-4210-940f-951a6910bff7

### 演示视频 5：交互演示视频

https://github.com/user-attachments/assets/17f29378-8835-454c-bae2-7e50c600c4a2

### 演示视频 6：单只玩偶交付演示（蓝色小牛）

https://github.com/user-attachments/assets/df1a0271-8807-4283-996b-8087685f5565

---

## 三、系统总体架构

```mermaid
flowchart LR
    subgraph UI["局域网任意浏览器"]
        OP["G1 操作台 /operator"]
        DP["观众展示屏 /display"]
        SH["脚本总控台 /scripts"]
        DM["DM0.5 LAB :7875"]
        PI["PI0.5 LAB :7860"]
    end

    subgraph GPU["GPU 算力与调度工作站"]
        WEB["Showcase 网关 :8765<br/>视频中继 · 迎宾 · 脚本调度"]
        V8788["语音交互主控 :8788<br/>状态机 · 流式播报 · 防回声"]
        AI["AI 推理集群<br/>SAM3 · 智元语音 · vLLM 14B"]
        DMLAB["DM0.5 / PI0.5 LAB<br/>数据工作台 · 训练 · 策略推理"]
    end

    subgraph ROBOT["Galbot G1 机器人"]
        REC["上身迎宾与视觉 :8799<br/>衣服/眼镜识别 · BMS"]
        CAM["三路相机推流 :18104<br/>头部 · 左腕 · 右腕"]
        SKILLS["具身操作技能<br/>ArUco · SAM3抓取 · 骨架手递"]
    end

    OP & DP & SH <--> WEB
    DM & PI <--> DMLAB
    WEB <--> V8788 <--> AI
    WEB -->|视频隧道| CAM
    WEB -->|SSH 调度| SKILLS
    V8788 -->|迎宾与播报| REC
    SKILLS -->|分割请求| AI
```

---

## 四、核心操作、展示与训练评估平台

### 1. G1 操作台（`/operator`）
- **三路高清实时视觉**：头部、左腕、右腕三路视频经 `/ws/v1/g1video` 中继，局域网多屏免隧道同步观看。
- **右上角集成式迎宾栏**：支持切换 **服务器远端无线麦** / 本机麦、实时音量条、**降噪门限滑块（`0.06–0.55`）与红线刻度热更新**、一键启停迎宾。

![G1 操作台实时界面](docs/screenshots/operator.jpg)

### 2. 观众展示屏（`/display`）
- **全屏沉浸式多屏联动**：展示「娃娃抓取展台」三路实时视角、实时语音对话字幕、AI 决策步骤、抓取阶段进度（含首次失败自动二次重试提示）以及右上角机器人真实 BMS 电池电量与充电状态。

![观众展示屏实时界面](docs/screenshots/display.jpg)

### 3. 全功能脚本总控台（`/scripts`）
- **30 个核心脚本一站式聚合**：按 5 大分类管理，支持关键词实时搜索、全量 Python 语法与脚本健康自检（绿色胶囊实时反馈）、页内流式日志与一键急停；同一套界面自动兼容 Windows `.cmd` 与 Ubuntu Linux 原生执行，姿态复位脚本免 `y/n` 确认直跑（保留充电状态硬件拦截）。

![全功能脚本总控台界面](docs/screenshots/scripts_hub.jpg)

### 4. DM0.5 LAB 训练与评估平台（`:7875` / 策略推理 `:7891`）
- **数据与训练闭环**：只读同步 PI0.5 数据台（`:7860`）发布的 30Hz 三视角轨迹，支持人工评分、单卡 LoRA / MultiFlow / 价值优势加权采样、GPU 0/1 占卡预检与断点续训。
- **策略推理与真机验证**：配套策略推理容器管理（`:7891`）与 30Hz 真机闭环抓取启动器，支持多 Checkpoint 切换与零运动 Dry-Run 验证。

![DM0.5 LAB 训练与评估平台](docs/screenshots/dm05_lab.jpg)

### 5. PI0.5 LAB V1.1 数据与训练平台（`:7860`）
- **EBP 示教数据工作台（Data Studio）**：自动接入并质检 G1 LeRobot v3.0 / MCAP 三视角 30Hz 轨迹，支持三路视频同步逐帧回放、有效片段裁剪、自然语言指令改写、**Body Mask（状态与动作/Loss 分离监督）**、多人 RBAC 权限审核与训练集/验证集规范发布。
- **π0.5 离线训练与交付闭环**：支持单卡 / 双卡 FSDP、LoRA 与 Full Fine-tuning、AutoConfig 自动显存与参数规划、Checkpoint 断点续训、50 帧窗口离线 MAE 对比评估与标准模型交付包导出。
- 📘 完整图文手册：[`PI0.5 LAB V1.1 产品使用手册 (PDF)`](docs/manuals/PI0.5_LAB_V1.1_产品使用手册.pdf) ｜ 平台源码与 27 份技术文档见 [`pi05_lab/`](pi05_lab/)。

![PI0.5 LAB 训练总览](docs/screenshots/pi05_lab/overview.png)

![PI0.5 LAB 训练中心](docs/screenshots/pi05_lab/center.png)

> 完整图文使用说明、系统架构文档与模型评测记录见 [`docs/`](docs/) 目录。

---

## 五、仓库目录结构

```text
galbot-g1-embodied-booth/
├── README.md                          # 项目主页与快速上手
├── PROJECT_DEVELOPMENT_REPORT.md      # 项目开发说明与开发人员工作总结（完整工程复盘）
├── LICENSE                            # MIT 开源许可
├── .env.example                       # 环境变量配置模板
├── requirements.txt                   # 统一 Python 依赖
├── config/g1_env.cmd.example          # Windows 相对路径统一配置中心模板
├── showcase/                          # 操作台、观众展示屏、脚本总控台与 HALO 推理桥接
├── voice/                             # 小盖语音主控(:8788)、智元语音网关(:8013)与 VLM/Agent 原型
├── robot_skills/                      # 抓取/入篮/骨架手递/移动/迎宾/视频推流/自检/AprilTag 参考实现
├── pi05_lab/                          # PI0.5 LAB V1.1 完整源码（数据工作台/训练/评估/G1 URDF/测试/文档）
├── dm05_lab/                          # DM0.5 LAB 训练评估服务端代码与策略推理启动器
├── deploy/                            # Linux 服务器一键运维脚本 & Windows 开箱启动脚本
└── docs/                              # 各平台使用手册(含 PI0.5 LAB PDF)、系统架构、评测数据与截图
```

---

## 六、快速部署

### 方式 A：Ubuntu GPU 服务器集中部署（推荐，局域网浏览器免安装直连）
```bash
cp .env.example .env
# 编辑 .env 填入机器人 IP 与 GPU 服务器 IP，并确保已配置到机器人的免密 SSH
bash deploy/linux/setup_linux_37.sh
bash deploy/linux/start_all_37.sh
bash deploy/linux/status_37.sh
```
启动后，局域网任意设备浏览器打开：
- 操作台：`http://<GPU_SERVER_IP>:8765/operator`
- 观众展示屏：`http://<GPU_SERVER_IP>:8765/display`
- 脚本总控台：`http://<GPU_SERVER_IP>:8765/scripts`

### 方式 B：Windows 控制端部署
```cmd
copy config\g1_env.cmd.example config\g1_env.cmd
:: 先编译 showcase\frontend (npm install && npm run build)
:: 然后双击 deploy\windows\00_一键初始化环境.cmd 完成依赖初始化
```

详细操作与排障指南请查阅：
- [项目开发说明与开发人员工作总结](PROJECT_DEVELOPMENT_REPORT.md)
- [PI0.5 LAB V1.1 产品使用手册 (PDF)](docs/manuals/PI0.5_LAB_V1.1_产品使用手册.pdf)
- [GPU 服务器部署使用总手册](docs/00_37服务器部署使用总手册.md)
- [平台一：DM05Lab 使用手册](docs/01_DM05Lab_使用手册.md)
- [平台二：G1 操作台与观众展示屏使用手册](docs/02_G1操作台与观众展示屏_使用手册.md)
- [平台三：脚本总控台使用手册](docs/03_脚本总控台_使用手册.md)
- [系统架构、接口索引与三模型评测资料](docs/architecture/)

---

## 七、项目开发团队

| 姓名 | 院校与专业 | 年级 | 核心职责与贡献 |
| :--- | :--- | :--- | :--- |
| **关天昊** | 北京化工大学 · 管理科学与工程 | 研三 | 项目总体进度把握；语音交互程序部署；视觉抓取放置方案部署调试；脚本集成部署调试；机器人交互动作设计部署调试 |
| **聂清音** | 北方工业大学 · 人工智能 | 大三 | 交互语言设计；交互功能与动作配套设计；数据采集与清洗；数据与模型选择训练；VLA 方案调试处理 |
| **李思农** | 北京邮电大学 · 电信工程及管理 | 大一 | 交互界面设计及接通；全流程梳理；VLM 总架构实现；训练平台设计；数据采集与清洗；数据训练及调校 |
| **马睿棋** | 北京化工大学 · 机械设计制造及其自动化 | 研二 | 数据采集与清洗；VLA 方案调试处理；机器人交互系统选择及部署；测试现场管理 |
