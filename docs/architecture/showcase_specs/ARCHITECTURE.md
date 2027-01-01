# 本地部署与边界
Windows 两个浏览器窗口 → WSL 回环端口 8765 → FastAPI 单进程。生产预览由后端托管 Vite dist。开发时 Vite 5173 代理同源 REST、上传图片与 WS。

原 app.__main__.create_robot 是启动门禁，仅经 RobotAdapter 读取 Mock 状态。音频和视频适配层仅描述配置与状态。Demo Engine 逐条发出模拟信号，Mission Manager 按当前计划消费，事件、订单、快照在 SQLite 同一事务提交后通知两端。一个事件循环串行执行写入，禁止多 worker。订阅端重连拉取快照，历史按序号回看。服务重启中断正在执行的任务，需显式恢复。

config 为首次启动默认值。data 下保存本地状态与上传，禁止入库。备份时先停止服务再复制整个 data。摄像头只保存配置，不向浏览器返回凭证。无第三方运行时请求。

## 具身智能可视化 V1.2
沿用同一个 DemoEngine、MissionManager、ConversationManager 和 SQLite 连接。app/trace.py 将现有信号转换为三个互相独立的输出。ConversationAdapter 提供有明确来源的模拟转录和提交文本。DecisionAdapter 生成解析、公开决策及结构化计划。RobotFeedbackAdapter 只消费明确的执行回执。前端只访问同源 FastAPI。

同一步的基础事件、对话、决策和执行事件在单写入线程中分配序号，按事件更新 trace 后同事务提交状态、订单和事件，成功后才通知两个页面。历史事件保留原 JSON，state 增加可选 trace，units 作为快照中的有界展示窗口。旧状态没有记录时不补造决策。前端对短时间成组通知合并读取快照，按 sequence 忽略旧响应，重连重新读取快照。分层合同见 [决策](AI_DECISION_TRACE.md)、[语音](CONVERSATION_INTEGRATION.md)、[执行](ROBOT_EXECUTION_TELEMETRY.md)。
