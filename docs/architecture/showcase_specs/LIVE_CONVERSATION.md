# LIVE CONVERSATION · 实时对话 V1.2

## 演示

本机启动方式与 V1.1 相同。在 WSL 项目根目录运行 `bash scripts/start_backend.sh`，打开[操作台](http://127.0.0.1:8765/operator)和[观众展示屏](http://127.0.0.1:8765/display)。旧标签页请刷新一次。

1. 打开「演示管理」，在「实时对话 MOCK」选择 E，点击「播放对话」。事件间隔沿用上方滑块。默认每步 1.5 秒，第三轮约在半分钟内结束。
2. 在展示屏右下角查看用户原文、G1 回复、语种、浏览器本地时间和底部状态。鼠标滚轮或聚焦后用方向键查看历史。新消息自动滚到底部。长消息可在面板内完整阅读。
3. 「停止对话」停止独立场景并把交互状态切回待机，保留记录。「重置演示」同时重置任务与当前会话，历史事件表仍保留。独立场景可在任务暂停时播放，任务运行中使用订单自身的 Mock 语音事件。恢复或启动任务会停止独立播放。
4. 「系统监测」保留两路语言观测。无已知语种时不会依据界面、商品或文字猜测。旧订单缺少消息记录时仍可查看原订单语句，不会补造对话。

| 场景 | 内容 |
|---|---|
| A / B | 中文输入与英文回复，英文输入与中文回复 |
| C / D | 中中、英英同语种对话 |
| E | 三轮六条，自动滚动和历史回看 |
| F | 临时识别带虚线和标签，最终原文就地替换 |
| G / H | 延长生成回复、正在播报阶段 |
| I | 模拟语音中断，状态变为 ERROR |

## 事件合同

沿用 `/ws/v1/events`、原有事件外层结构和递增的 sequence。新增 CONVERSATION_MESSAGE_UPDATED 与 CONVERSATION_STATUS_UPDATED。前者 payload 含 session_id、message、变化的语言字段和可选的状态，后者含 session_id、status。外层 stage 与 status 仍对应任务。对话写 SQLite 成功后再通知，展示屏通过原有快照机制读取 `GET /api/v1/state/snapshot` 下的 conversation。刷新、断线恢复和重启沿用 session_id。连接断开显示重连提示，服务端重启若上次语音仍在进行，报告交互异常，保留历史。旧版 input_language、output_language 和 /demo/language-io 继续可用。

本机 Mock 入口 `POST /api/v1/demo/conversation/events` 每次接受一条 JSON。以下示例需顺序分别提交。

```json
{"event_id":"evt1","turn_id":"T1","message_id":"U1","transcript":"我想要两个熊猫玩偶。","detected_language":"zh-CN","status":"FINAL"}
```

```json
{"event_id":"evt2","turn_id":"T1","message_id":"R1","response_text":"Sure! I'll get two panda plush toys for you.","output_language":"en-US","tts_status":"READY"}
```

后续播报和完成事件保持 R1 与 response_text、output_language 不变，使用新的 event_id，tts_status 依次为 SPEAKING、COMPLETED。也可独立提交 `{"status":"LISTENING"}` 等状态事件。自动场景使用 `POST /api/v1/demo/conversation/play` 与请求体 `{"scenario":"E","interval":0.5}`。停止使用 `POST /api/v1/demo/conversation/stop`。

- 每轮每个角色使用唯一且稳定的 message_id，turn_id 关联双方。PARTIAL 可修订，FINAL 后冻结。回复须对应已存在的最终输入。TTS 阶段复用第一次提交的文字，冲突返回 409。缺少文字、只有音频或夹带非合同字段时返回 422。前端按纯文本渲染，不翻译、不生成回复。
- 推荐上游提供每次更新唯一的 event_id 以及带时区的 ISO 8601 timestamp。缺省时间由服务端记录。消息按首次出现的事件时间排列，更新不挪动原气泡。相同 event_id、已完成阶段重复发送或更早版本不重复追加。迟到的历史消息不能覆盖较新的交互状态。
- 状态为 LISTENING、TRANSCRIBING、THINKING、GENERATING_RESPONSE、SPEAKING、IDLE、ERROR。THINKING 仅为状态枚举。界面不接收内部推理内容。原始口述内容只显示一次，语种名称沿用 config/speech_languages.json 和中英文词典。
- 数据仅保存在本机 SQLite 的当前状态和事件表。会话内记录随历史增长，适合当前离线演示。现场接收真实语音前应明确留存范围及清理周期。交付压缩包不含运行数据库。

## 语音适配器

默认配置没有 GPU Server 端点，所有演示数据来自后端 Mock，未调用识别、合成、麦克风、音箱或机器人。上游接入点在 app/conversation.py 的 SpeechFeed。受信任的进程内适配器向应用工厂提供异步事件流，每条数据必须先构造为 ASR、TTS 或 VoiceStatus。

```python
from app.conversation import ASR, TTS, VoiceStatus, SpeechFeed
from app.main import create_app

async def observations(upstream):
    models = {"asr": ASR, "tts": TTS, "status": VoiceStatus}
    async for channel, payload in upstream:
        yield models[channel].model_validate(payload)

def build_for_fixture(upstream):
    return create_app(speech_feed=SpeechFeed(observations(upstream), mock=True))
```

上游必须在送入合成器时同步提供完全相同的 response_text。只有可信服务确实提供原始观测时，才由服务端装配代码指定该流的 mock=False。演示 HTTP 客户端不能选择来源。装配独立流后，语音演示写入口拒绝混写，任务本身不生成对话。此接口不发起外部连接，不改变机器人 Mock 模式。当前版本已用模拟上游测试，真实音频与实际输出的一致性仍需对接 GPU 服务后核验。
