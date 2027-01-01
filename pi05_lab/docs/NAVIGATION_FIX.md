# PI0.5 LAB V1.0.1 · 页面导航修复与训练复测

2026-12-16 21:30，上海时间。本文更新 V1.0 交付时的隔离状态和页面验收结果，旧报告及截图按当时状态保留。

## 访问与排查

已部署修复版。旧标签若仍是白屏，按 Ctrl+F5 强制刷新一次，或从下列地址重新打开。Windows 本机需要保持 SSH 隧道运行。服务只监听 127.0.0.1:7860。

[总览](http://127.0.0.1:7860/#overview) · [数据集](http://127.0.0.1:7860/#datasets) · [训练中心](http://127.0.0.1:7860/#center) · [训练监控](http://127.0.0.1:7860/#monitor) · [实验与评估](http://127.0.0.1:7860/#experiments) · [模型管理](http://127.0.0.1:7860/#models)

在本机内嵌浏览器复现旧版从总览切换数据集后整页空白，控制台显示 TypeError: d is not a function。React 页面效果直接返回 window.scrollTo 的调用结果，在返回 Promise 的浏览器中，切页时 React 将其当作清理函数调用。服务器原先的测试浏览器未复现。为旧版设置异步滚动返回值后，复现同一错误和空标题。

已将副作用改为显式无返回值，按哈希地址保留当前页面和实验 ID，窄屏导航分行展示。未重启训练服务。已在本机依次点击六页，并检查带实验 ID 的监控链接刷新后仍展示实时连接及 Step 6 快照。自动回归覆盖 1440、639 和 390 像素宽度，逐页点击、刷新、监控直达、前进及后退均通过。见 [测试代码](../tests/navigation.cjs)、[回归日志](../reports/nav-fix/browser.log)、[总览](../reports/nav-fix/current/overview-1440.png)、[监控](../reports/nav-fix/current/monitor-1440.png) 和 [窄屏](../reports/nav-fix/current/overview-390.png)。

## GPU 与训练

按明确指示终止独立 Qwen3-TTS 服务。确认 PID、启动时间、工作目录和无活动连接后发送 SIGTERM，进程退出，18103 端口释放。未改变开机启动配置。保留 MiniCPM 和 Qwen 的既有进程。GPU 0 空闲显存由 46,224 MiB 变为 51,004 MiB。检测到未批准的新 GPU 进程时仍会隔离。

| 任务 | Batch | Step | 训练 Loss | 验证 Loss | 离线 MAE | 快照 |
|---|---:|---:|---:|---:|---:|---|
| [单卡 LoRA](http://127.0.0.1:7860/#monitor/bfc98deec0084c58afe04dfbbe9700c7) | 1 | 6 | 0.411515 | 1.127120 | 0.412615 | PASS |
| [双卡 LoRA FSDP](http://127.0.0.1:7860/#monitor/a6f835944aae449aacad000c6b6eece1) | 2 | 6 | 0.754811 | 1.126925 | 0.413693 | PASS |

经实际训练 API 顺序启动，核对每步 Loss 有限、低秩权重发生变化、双卡 37 个参数叶分片、参数和训练状态目录均存在。两次均为 fixture1 合成数据。没有使用任何历史 G1 数据训练。完成后无在训任务，累计 10 个实验条目、35 条指标、9 个 Checkpoint。数据盘剩余约 195 GiB。

Full 单双卡预检均因其他服务仍在使用显卡而阻止启动。未自动改模式，未执行 Full 优化。正式抓取仍待新采集数据和控制语义确认。

[停服记录](../reports/tts-stop.json) · [训练复核](../reports/nav-fix/validated.json) · [Full 预检](../reports/nav-fix/full-preflight.log)

本机与服务器均保留原始 V1.0 压缩包。V1.0.1 另存新版工程包，不含模型权重及原始数据。
