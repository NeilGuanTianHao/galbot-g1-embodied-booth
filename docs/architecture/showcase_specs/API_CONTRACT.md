# Local API v1
根路径 /api/v1，交互模型见本机 /openapi.json。JSON 字段使用 snake_case。GET health、state/snapshot、orders/current、orders/history、config/items、config/cameras、events。PUT config/items/{item_id} 传 name_en、name_zh、description、enabled。POST 同路径加 /image 用 multipart file。PUT config/cameras/{camera_id} 更新配置，POST 同路径加 /select 切换。

POST demo/orders 示例
```json
{"items":[{"item_id":"ITEM_03","quantity":2},{"item_id":"ITEM_01","quantity":1}],"interval":1.5,"failure":"none"}
```
POST demo/scenarios/single 或 multi 接受可选 interval 秒与 failure。POST demo/stop、demo/reset、demo/resume 无正文。非法输入 422，冲突 409，未知资源 404，超限 413。

WS /ws/v1/events?role=display 或 operator。连接后先读 GET state/snapshot，以 sequence 为水位。每次推送 JSON 包含 schema_version 1.0、event_id、sequence、timestamp（含时区）、source、event_type、task_id、order_id、stage、status、payload、message.en 和 message.zh。任务事件来源 mock，配置和连接来源 system。按递增序号去重，发现更新重新读取一致快照。GET events 返回倒序事件，支持 limit 和 before 翻页。

### 演示与状态字段
- interval 范围为 0.1 到 30 秒。failure 取 none、pick、place、audio、camera、websocket、cancel、parse、robot 或 safety。单件不接受 place。运行中重复启动返回 409。所有 demo 路由强制校验 mock。
- 只接受正整数且总数不超过浏览器安全整数。重复行按原顺序保留。订单含 order_id、task_id、items、total_quantity、fulfillment_mode、basket_size、customer_position 与 status。
- 快照用 order、stage、status、message、completed、remaining、delivered、current、index 表达当前任务，用 request、parsed、phase、visited、milestones 表达已收到的阶段事件。未解析前前端不展示预设商品。items、cameras、camera、audio、robot、display_count、mode 表达配置和连接情况。
- 图片返回服务器生成的相对路径。摄像头协议允许空、WebRTC、MJPEG、RTSP Gateway、Other。端点空字符串保留原值，clear=true 清空。任何查询都不返回端点内容。
- 订阅端收到更高序号后拉取快照。5 秒低频复核，断开 1.4 秒后重连。断开期间的记录可从事件接口补查。当前使用本机信任边界，禁止转发公网或多用户共享。

### 语言交互增量
POST demo/language-io 注入明确标记为 mock 的单侧或双侧语种事件。WebSocket 事件名 LANGUAGE_IO_UPDATED。快照顶层新增 input_language 和 output_language，各包含 code、status、source。详见 [语言交互说明](LANGUAGE_INTERACTION.md)。

## V1.2 语音事件
[实时对话接口](LIVE_CONVERSATION.md)覆盖 conversation 快照、CONVERSATION_MESSAGE_UPDATED、CONVERSATION_STATUS_UPDATED、进程内 SpeechFeed 和本机演示 API。任务事件的原有字段保留，订单的 TTS_STARTED、TTS_COMPLETED 额外携带该次 Mock 播报的 response_text 和标识。

## V1.2 具身智能
新增 POST /api/v1/demo/intelligence，请求体例如下。

```json
{"scenario":"B","interval":0.5}
```

scenario 为 A 至 H，interval 缺省 1.5 秒，范围 0.1 至 30。返回当前快照。已有执行中或未解除中断的任务返回 409。未启用商品、非法场景和参数返回 422。原单件接口还可用 failure=verify。没有新增真机、任务重放或任意事件写入端点。

事件外层兼容 schema_version 1.0，新增 mode 和 turn_id。新 Mock 任务事件含 task_id、turn_id、唯一 event_id、递增 sequence、带时区 timestamp、source、event_type、payload。独立对话不自动绑定当前订单，系统或非任务事件可为空标识。保留 stage、status、message、order_id。旧记录缺少新字段也能读取。原始内容留在 payload。事件类型如下。

| 类型 | 来源与字段 |
|---|---|
| CONVERSATION_MESSAGE_UPDATED / CONVERSATION_STATUS_UPDATED | 语音适配器提供 session_id、message、status 及语种变化，见[对话合同](CONVERSATION_INTEGRATION.md) |
| AI_STAGE_UPDATED | phase、state 和可选感知观测 |
| INTENT_PARSED | intent、items、total、fixture_names |
| DECISION_SUMMARY_CREATED | strategy、reason |
| TASK_PLAN_CREATED / TASK_PLAN_UPDATED | cycle、repeat、final、items 或状态与动作上下文 |
| ROBOT_ACTION_FEEDBACK / ROBOT_ACTION_STARTED / ROBOT_ACTION_COMPLETED / ROBOT_ACTION_FAILED | action、status、step、item_index、item_id、tray_id、completed、remaining 和可选 cause |
| VERIFICATION_RESULT | kind、item_index、result、completed、remaining |

GET /api/v1/state/snapshot 增加 trace 与 units。trace 的 phase 和 stages 表示决策阶段，intent、decision、plan、robot、checks、result 分开存储。mode=MOCK 表示模拟。LIVE 仅留给已确认的真实来源。STALE 和 UNAVAILABLE 为显示层的数据可用性，不能当作成功结果。重放按原 sequence 过滤，禁止重新分配序号冒充新事实。接口保留在本机回环。
