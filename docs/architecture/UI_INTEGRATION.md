# Intel × GALBOT UI 集成说明

适用版本为 V1.2 具身智能演示与 HALO V2 视频版。供另一个 AI 或开发者据此接入上游服务、迁移组件或复现界面。项目采用 React 19、TypeScript、Vite、FastAPI、WebSocket 和 SQLite。前端不负责生成业务结果。

## 1. 入口与版本

| 路由 | 使用者 | 布局 | 状态来源 |
|---|---|---|---|
| `/display` | 观众 | 左侧相机占位、左下机器人执行和底栏、右上 AI BRAIN、右下聊天气泡 | V1.2 REST 快照与 WS 通知 |
| `/operator` 或 `/` | 工作人员 | 左侧六项导航、右侧工作区与表单 | 同一 V1.2 快照、操作 API、事件查询 |
| `/display?halo` | 观众 | 顶部三路视频，下方对话、AI BRAIN、只读检查三列 | HALO 快照轮询与独立视频流 |
| `/operator?halo` | 工作人员 | HALO 三列和视频，增加来源选择、文本或麦克风、播报和任务确认 | HALO 快照、HALO 操作 API 与独立视频流 |

本机默认地址为 `http://127.0.0.1:8765`。入口 `frontend/src/main.tsx` 依据路径区分展示屏和操作台，再依据是否有 `halo` 查询键决定渲染哪套界面。经典操作台右下角进入 HALO；HALO 操作台顶部可返回 V1.2、开观众屏、开独立 π0.5 LAB。LAB 在 7860，是单独应用。

两套界面共用语言偏好，任务分别存于 `missions.sqlite3` 与 `halo.sqlite3`。V1.2 是完整的模拟订单执行演示；HALO 的 `mock`、`replay`、`live` 是预测检查的数据来源。HALO 的相机 LIVE 仅表示当前视频流有合格帧，一个处于 REPLAY 的任务也可以同时显示 LIVE 视频。

## 2. V1.2 展示屏

### 版式与视觉

- `.tv > .canvas` 使用 1920 × 1080 逻辑画布，按宽高较小比例整体缩放，非 16:9 居中留边。整屏固定，无页面滚动。计划和对话允许局部滚动。
- 左右栏比例 1.825:1，逻辑栏隙 26 px，画布左右留白 58 px。顶部是 Intel 与 GALBOT 文字品牌、G1 标识、说明、MOCK 琥珀状态和本地时钟。相机外框在 1080p 验收约为 1149 × 725 CSS px。右侧 AI BRAIN 高约 485 px，对话高约 420 px。
- 底色 `#080e18`、卡片 `#101b2a`、边框 `#263548`、正文 `#f2f6fc`、次要文字 `#a1b2c8`。蓝 `#63c4ff` 表示当前或活跃，绿 `#59dfac` 表示完成，红 `#ff8e8e` 表示异常，琥珀 `#ffd086` 表示模拟或来源提醒。字体为本地 Inter Variable、JetBrains Mono，中文优先 Microsoft YaHei，回退 Noto Sans SC、PingFang SC。图标来自 Lucide。Framer Motion 随状态变化，并尊重系统减少动态效果设置。

| 区域 | 展示和交互 | 数据绑定 |
|---|---|---|
| LIVE ROBOT VISION | 相机名、光学占位、Resolution / FPS / Frame time。未配置显示占位，离线显示异常与重试提示。当前 V1.2 组件没有播放器 | `snapshot.camera` 指向 `snapshot.cameras[].id`。选择由操作台发起 |
| AI BRAIN | 感知、理解、决策、规划、执行、验证六行。蓝色当前阶段、已完成与失败状态。计划可局部滚动 | `trace.phase`、`trace.stages` 与各子对象，见下表 |
| ROBOT EXECUTION | 当前动作、商品、托盘、步号、已完成 / 总数、剩余件数、交付结果。多件显示最多三件的逐件窗口，单件显示订单、抓取、移动、递交、完成五个里程碑 | `snapshot.stage/message/order/completed/remaining/current/index/milestones`、`trace.robot`、`trace.result`、`snapshot.units` |
| LIVE CONVERSATION | 顾客蓝色气泡右对齐，G1 深蓝气泡左对齐。原文、语言、时间、ASR/TTS 阶段与来源。新消息自动到底部，历史在聊天区滚动。无记录时显示等待文案 | `conversation.messages`、`conversation.status`、连接状态。以 `message_id` 为行标识，`task_id` / `turn_id` 用于关联 |
| 系统底栏 | 连接状态、任务号、轮次、导航不可用提示 | WebSocket 状态、`order.task_id`、`trace.turn_id` |

| AI BRAIN 行 | 快照字段 | 展示规则 |
|---|---|---|
| PERCEPTION 感知 | `trace.perception.audio / language / asr` | 收音、BCP 47 语言代码、识别完成 |
| UNDERSTANDING 理解 | `trace.intent.intent / items / total` | 订购意图、商品卡、数量。商品卡可按 SKU 汇总，保留原始订单行顺序供执行 |
| DECISION 决策 | `trace.decision.strategy / reason` | `SINGLE_HANDOVER` 或 `BASKET_HANDOVER`，依据是单件或多件规则 |
| PLANNING 规划 | `trace.plan.cycle / repeat / final / items` | 单件为抓取、移至右桌、直接递交。多件逐件抓取、移至右桌、放入大篮子、返回抓取位，最后递交大篮子 |
| EXECUTION 执行 | `trace.robot.action / status / step / item_id / tray_id / completed / remaining` | 按执行回执更新动作和进度 |
| VERIFICATION 验证 | `trace.checks.PICK / PLACE / HANDOVER`、`trace.result` | 横线表示等待结果，模拟通过为 `MOCK_PASS`，失败为 `FAILED` |

聊天消息字段为 `message_id, turn_id, task_id?, role, content, language, status, timestamp, source, mock`。顾客阶段为 `PARTIAL / FINAL`，G1 为 `READY / SPEAKING / COMPLETED / FAILED`。面板底部语音状态来自 `conversation.status`，支持 `IDLE / LISTENING / TRANSCRIBING / THINKING / GENERATING_RESPONSE / SPEAKING / ERROR`。界面用纯文本显示原始文字，保持产品名、语言、时间和消息顺序。

任务和连接是独立状态。断线保留最后快照并提示 STALE，已重连的任务仍可能等待恢复。没有历史 trace 的旧订单显示不可用。区分 `COMMAND_ACCEPTED`、`ACTION_COMPLETED`、验证结果与已交付；多件装满仍需最终交付，场景 G 可出现递交动作结束而验证失败。

## 3. V1.2 操作台

桌面端 238 px 左侧导航，工作区最大 1400 px。1080 px 和 760 px 有布局断点，窄屏允许表单换行和纵向滚动，事件表可横向查看。顶部含当前栏目、两个独立语言选择器及观众屏链接。请求失败提供错误提示，服务断线保留最后数据并禁用相应任务控制。

| 栏目 | 控件与状态 | 接口或来源 |
|---|---|---|
| 运行概览 Dashboard | 状态、订单号、商品及完成数、服务状态、进入演示管理、恢复 / 停止 / 重置 | 快照、`POST /demo/resume`、`/demo/stop`、`/demo/reset` |
| 演示管理 Demo Manager | 事件间隔默认 1.5 秒，UI 为 0.2–5 秒、步长 0.1；可选异常；单件、多件预设；全流程 A–H；纯对话 A–I 播放和停止；自定义订单支持增删行、数量、合计、提交 | `POST /demo/scenarios/single` 或 `/demo/scenarios/multi`、`/demo/intelligence`、`/demo/conversation/play`、`/demo/conversation/stop`、`/demo/orders` |
| 商品管理 Item Manager | 固定 `ITEM_01–03` 与 `TRAY_01–03` 映射；预览或占位、上传、英文名最多 30、中文名最多 16、描述最多 300 字符、启用、保存 | `GET /config/items`、`PUT /config/items/{item_id}`、`POST /config/items/{item_id}/image`，multipart 的字段名为 `file`。JPEG、PNG、WebP，上限 3 MiB |
| 摄像头管理 Camera Manager | `stereo`、`left_arm`、`right_arm` 三槽；启用、选为观众画面、协议、地址、清除确认、分辨率、FPS、编码 | `GET /config/cameras`、`PUT /config/cameras/{id}`、`POST /config/cameras/{id}/select`。地址为空保留旧值，显式 `clear=true` 清除；读取只判断 `configured` |
| 事件监测 Event Monitor | 全部 / 当前 / 历史 / 故障范围，按类型筛选，正倒序，加载更多，展开事件 JSON。显示序号、时间、来源、事件码、订单 / 任务 / 轮次及异常原因 | `GET /events?limit=500`，界面每次加 200；API 另支持 `before` 游标 |
| 系统监测 System Monitor | 后端、前端、WS、展示屏、机器人适配器、音频、视频网关与摄像头；ASR/TTS 独立语种诊断；最近 20 条本地连接记录 | 快照服务字段、`input_language / output_language`、`useFeed.logs` |

表内 V1.2 路径统一加 `/api/v1`。运行中或仍有待恢复故障时全流程启动会冲突。停止订单与停止纯对话使用不同接口。订单重置清除当前演示视图，历史事件仍可查询。商品数量由后端校验为正整数，执行顺序按订单行。

全流程 A 中文→英文两只熊猫，B 英文→中文两只熊猫和一只兔子，C 单件，D 多件，E 理解失败，F 抓取失败，G 验证失败，H 多轮下单。A、B、H 可以显示场景商品别名。纯对话 A–I 是另一组脚本，覆盖语言组合、多轮、临时转写、生成中、播报中和异常。

## 4. V1.2 同步、语言与组件

- 打开 `/ws/v1/events?role=display|operator` 后取 `GET /api/v1/state/snapshot`。WS 是刷新通知。收到较新 `sequence` 后并合一小批通知再取完整快照，以严格更大的序号覆盖旧数据。约 5 秒定期复核，断线约 1.4 秒重连。事件表另取 `/api/v1/events`。
- WS 信封含 `schema_version,event_id,sequence,timestamp,source,event_type,mode,task_id,turn_id,order_id,stage,status,message,payload`。旧事件可缺 `mode` 和 `turn_id`。配置、连接及独立对话可无任务标识。
- 决策与执行事件包括 `AI_STAGE_UPDATED`、`INTENT_PARSED`、`DECISION_SUMMARY_CREATED`、`TASK_PLAN_CREATED/UPDATED`、`ROBOT_ACTION_STARTED/FEEDBACK/COMPLETED/FAILED`、`VERIFICATION_RESULT`。语音事件为 `CONVERSATION_MESSAGE_UPDATED`、`CONVERSATION_STATUS_UPDATED`、`LANGUAGE_IO_UPDATED`。
- `zh-CN`、`en-US`、`bilingual` 三种模式。默认操作台中文、展示屏双语。键为 `galbot.language.operator` 和 `galbot.language.display`。同源浏览器标签通过 storage 事件同步，经典展示屏支持 L 键。V1.2 双语通常英文主文、中文辅文。两份 locale JSON 的键与插值要同步。
- HTTP/WS 和上传路径以同源为基础。Vite 开发代理 `/api`、`/uploads`、`/ws`。生产由 FastAPI 托管 `frontend/dist`。合入 HTTPS 工作台时应按页面协议配置 WS 地址，当前 V1.2 源码使用本机 `ws://`。

| 文件 | 职责 |
|---|---|
| `frontend/src/main.tsx`、`state.ts` | 路由和语言上下文、快照类型、API、实时同步 |
| `Display.tsx`、`DisplayParts.tsx`、`Brand.tsx` | 画布、视觉、动作、底栏、共用标签与商品缩略图 |
| `Brain.tsx` | 六阶段、订单汇总、计划、验证标记、逐件窗口和单件里程碑 |
| `LiveConversation.tsx`、`LanguageInteraction.tsx` | 聊天气泡、原文、滚动和状态；操作台语种诊断 |
| `Operator.tsx` | 六个栏目、表单、选择器、任务按钮、事件表和通知 |
| `style.css`、`operator.css`、`languages.css`、`conversation.css`、`brain.css`、`language-interaction.css` | 视觉令牌、页面布局、语种样式、对话和六阶段组件 |
| `i18n/index.ts`、`i18n/terminology.ts`、`i18n/locales/`、`config/speech_languages.json` | 语言偏好、事件回退、文案和 ASR/TTS 标签 |
| `app/main.py`、`engine.py`、`trace.py`、`conversation.py`、`mission.py` | API、提交顺序、适配层、语音会话和任务状态机 |

## 5. HALO V2 界面和操作

`.halo2` 是独立壳。顶部是文字联名、在线状态、只读标识和语言切换。带视频版在业务面板上方显示三路视频。下方三列为 1.15 : 1 : 1.2，分别是 LIVE CONVERSATION、AI BRAIN、ROBOT EXECUTION。窄于 1050 px 叠为一列，页面可滚动，卡片最高 67vh 并支持内部滚动。视频窄于 850 px 时纵向排布。背景为 `#051322` 渐变、卡片 `#0b2036cc`、高亮 `#65dafa`、阶段亮起偏青绿。字号用 `clamp(16px, 1.08vw, 42px)`。样式在 `halo.css` 和 `video.css`。

| 区域 | 观众屏与操作台共用 | 仅操作台 |
|---|---|---|
| 顶栏与导航 | 联名、在线 / 断线、只读、语言循环按钮。部分状态与视频按钮固定双语 | V1.2、观众屏、π0.5 LAB 链接；REPLAY / LIVE / MOCK 选择；辅助确认开关 |
| G1 CAMERAS | 头部左相机、左腕、右腕；点击单路放大或还原；三路同屏、暂停 / 连接、全屏；显示 FPS、三路时差 Δ、帧号；过期清屏 | 同左，暂停只影响当前页 |
| LIVE CONVERSATION | 当前轮的原文及回复；无记录时显示问候与示例 | 文本输入、麦克风、结束并识别、提交、停止播报、重播当前回复、ASR/TTS 状态及错误、最近 50 条历史 |
| AI BRAIN | 状态、来源、件数、六个阶段标记、每件 0–2 项检查进度、当前技能、Task ID 与 Turn ID | 待确认可确认，待确认或运行中可取消 |
| ROBOT EXECUTION | 只读检查计数；最新结果优先，显示 GRASP / PUT、权重步数、帧数、耗时、预测张量维度、夹爪越界预测数、可选视觉描述和结果 ID | 同左 |

HALO 的 AI BRAIN 阶段标记由 `turn.status / items / active / results` 派生。提交后可能进入待澄清、一般对话或待确认。合计最多五件，示例商品为蓝色小牛、红色老虎、黄色小鸡。任务来源选择器默认 REPLAY。自动确认只用于 MOCK 和 REPLAY，LIVE 使用人工确认。浏览器录音最多 25 秒，结束后先 ASR 再提交转录，操作者可修改文本。停止播报只停止本地语音。每件结果最多两个检查，`complete` 表示预测流程结束，界面指标应继续使用“只读检查”含义。

| HALO API | 绑定 |
|---|---|
| `GET /api/v1/halo` | `{ auto, turn }`，当前轮或空。当前实现顺序轮询，上一轮完成后约 600ms 再取，3.5 秒超时 |
| `GET /api/v1/halo/history` | 最近最多 50 轮。展开历史面板时请求 |
| `POST /api/v1/halo/turn` | `{ id: uuid, text: string, source: "mock" / "replay" / "live" }`，文本 1–500 字符。相同 id 可去重，已有待确认或运行中任务时可能返回 409 |
| `POST /api/v1/halo/mode?auto=true` | 更新模拟 / 回放自动确认开关，返回快照 |
| `POST /api/v1/halo/{turn_id}/confirm` 或 `/cancel` | 以 `turn.id` 操作当前轮 |
| `POST /api/v1/halo/asr` | 直接发送 MediaRecorder Blob，使用响应的 `text` |
| `POST /api/v1/halo/speak` | `{ id, text }`，返回 WAV；当前服务取前 240 字符送语音合成 |

HALO 的 `turn` 包含 `id, task, text, reply, items, source, status, active?, results`。状态包括 `pending, running, complete, cancelled, failed, interrupted, chat, clarify`。检查项包含 `id,toy,skill,source,ms?,vision?,grip_out?,step?,frames?`。HALO 使用 `Halo.tsx`、`G1Video.tsx`、`halo.css`、`video.css`、`app/halo.py`，沿用共用语言偏好。它的 `live` 数据流和 V1.2 的 `trace` 没有直接类型转换关系。

### HALO 视频合同

- 现有组件连接 `ws://127.0.0.1:18104/g1`，作为独立的只读视频输入。接入其他环境时将地址作为运行配置，并保留对应的 CSP 和页面协议支持。任务 API 与视频可分别上线或离线。
- 浏览器逐次发送文本 `next`。视频帧为 8 字节头加 JPEG。头部偏移 0 是大端 uint32 帧序号，偏移 4 是大端 float32 三相机最大时差，单位 ms。JPEG 为 1920 × 480，按头部、左腕、右腕顺序切为三个 640 × 480 canvas。服务也可能发送 `wait / priority / retry` 等文本状态。
- 浏览器只把 0–20 ms 时差、尺寸正确且该次请求不超过约 700 ms 的帧渲染为 LIVE。约 900 ms 未收到新鲜画面则清屏，连接关闭后约 2.2 秒重试。隐藏标签页或点暂停时关闭该页订阅。Δ 表示相机之间的时差。

## 6. 交给另一个 AI 的实施任务

下面这段可以和整份说明一起提交。

> 请在目标项目集成 Intel × GALBOT UI。先识别需要启用的四个路由及可用服务。如果已有 React 实现，优先复用对应组件和 CSS。V1.2 绑定快照与事件通知，HALO 绑定独立轮询接口，三路预览再单独接视频。保留已有数据模型和任务 ID、Turn ID、事件序号的语义。组件内只做显示、选择、请求与数据整理。对于无接入的数据提供 loading、empty、stale、error 或 unavailable 状态。产品文案保持中英可切换，用户和模型的原文按实际来源显示。先用隔离的模拟服务或合同 fixture 验证，再接已提供的上游。提交路由及组件映射、接口字段映射、运行方式、各状态截图和测试结果。

验收用例建议沿用现有脚本和截图作为对照。

1. 打开四个路由，试中、英、双语和刷新。验证操作台与观众屏同步，操作入口仅出现在对应页面。检查 1920×1080、2560×1440、3840×2160。
2. V1.2 跑 B、C、E、F、G、H，核对三件装篮、单件递交、解析失败、抓取失败、验证失败、多轮关联。测试纯对话临时转写、TTS 失败、长文本和重连恢复。
3. HALO 验证文字与录音状态、待确认、取消、双页刷新、只读结果、历史与三路视频的画面占位、暂停、单路放大和清屏。
4. 使用 `npm test`、`npm run lint`、`npm run build`。项目自带 `acceptance.mjs`、`acceptance-i18n.mjs`、`acceptance-conversation.mjs`、`acceptance-language-io.mjs`、`acceptance-intelligence.mjs`、`acceptance-halo.mjs`、`halo-controls.mjs` 和 `acceptance-video.mjs`。带写操作的验收使用隔离数据目录。现有视频脚本默认访问 8765，复用时先确认目标。

## 7. 截图参考

- [V1.2 观众屏，放置中](screenshots/v12-display.png)
- [V1.2 操作台，演示管理](screenshots/v12-operator.png)
- [V1.2 验证失败](screenshots/v12-verification-failed.png)
- [V1.2 4K 双语](screenshots/v12-4k.png)
- [HALO 观众屏，三列结果](screenshots/halo-display.png)
- [HALO 操作台，三列和交互控件](screenshots/halo-operator.png)

截图来自项目既有验收记录。HALO 参考图采集时还没有新版三路视频条，视频条位于顶部导航与三列内容之间，应按第 5 节与 `G1Video.tsx`、`video.css` 实现。此说明按照本地源码、归档和既有验收材料整理，未重新运行实机、声源或现场视频。

完整参考源码可与本说明一并交付，工作区压缩包为 `showcase/HALO/HALO-V2-Video.zip`。如集成只需原 V1.2，则使用 `showcase/Embodied-AI-V1.2/Galbot-Embodied-AI-V1.2.zip`。API 的进一步细节见源码包的 `docs/API_CONTRACT.md`、`AI_DECISION_TRACE.md`、`CONVERSATION_INTEGRATION.md`、`ROBOT_EXECUTION_TELEMETRY.md` 与 `HALO.md`。
