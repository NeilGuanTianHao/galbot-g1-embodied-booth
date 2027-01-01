# LANGUAGE INTERACTION · 语言交互

## V1.2 使用
观众展示屏的语言名称已整合至[实时对话](LIVE_CONVERSATION.md)每条消息，输入输出诊断移至[操作台](http://127.0.0.1:8765/operator)「系统监测」。未配置时默认 NOT CONFIGURED。订单演示和独立对话场景会发送明确标记为 MOCK 的语音观测。界面语言仅影响显示。以下入口仍可在默认 Mock 模式独立测试语种字段，更新语种不会改写已有对话。

## 本机 Mock 测试
在 PowerShell 运行以下示例会更新当前展示页面，不启动、不重置订单，也不调用任何音频设备。需要时可把端口换成单独启动的 8766 测试实例。
```powershell
$uri = 'http://127.0.0.1:8765/api/v1/demo/language-io'
$body = @{
    detected_language = @{code='zh-CN'; status='IDENTIFIED'; source='asr'}
    output_language = @{code='en-US'; status='SPEAKING'; source='tts'}
} | ConvertTo-Json -Depth 4
Invoke-RestMethod -Uri $uri -Method Post -ContentType 'application/json' -Body $body | Select-Object input_language,output_language
```

只更新输出状态
```powershell
$body = @{output_language=@{code='en-US'; status='COMPLETED'}} | ConvertTo-Json
Invoke-RestMethod -Uri $uri -Method Post -ContentType 'application/json' -Body $body | Select-Object input_language,output_language
```

只清除语种模拟数据，不改变当前订单
```powershell
$body = @{detected_language=@{status='NOT_CONFIGURED'}; output_language=@{status='NOT_CONFIGURED'}} | ConvertTo-Json
Invoke-RestMethod -Uri $uri -Method Post -ContentType 'application/json' -Body $body | Select-Object input_language,output_language
```

## 接口与后续接入
- 本机 POST /api/v1/demo/language-io 仅允许 mock，事件外层 source 固定为 mock。内层 asr、tts 指明观测通道，不代表已连接服务。真实接入时由独立语音适配器消费上游事件，并走非演示的受信任事件入口。此版本未建立真实网络连接。
- 输入字段 detected_language 也接受 input_language 别名，二者不能同时提供。输出字段为 output_language。请求至少包含一侧，每侧是完整观测对象。缺省的一侧不变。不能传文本、控制参数、跨通道来源或非法状态，验证失败返回 422，整次更新不生效。
- 两侧支持的 BCP 47 标签在 config/speech_languages.json 统一维护。zh-CN、en-US、en-GB、ja-JP、ko-KR、fr-FR、de-DE 不区分大小写，返回规范大小写。格式完整但未支持的语言标为 UNKNOWN。禁止按语言前缀猜测地区。名称在 frontend/src/i18n/locales 中配置，由 languageIO.ts 映射。
- 输入状态为 WAITING_FOR_INPUT、DETECTING、IDENTIFIED、UNKNOWN、ERROR、NOT_CONFIGURED。输出状态为 WAITING_FOR_OUTPUT、PREPARING、SPEAKING、COMPLETED、UNKNOWN、ERROR、NOT_CONFIGURED。IDENTIFIED、SPEAKING、COMPLETED 缺少有效代码时显示 UNKNOWN。PREPARING 可暂时无语种。等待、识别中、错误、未知和未配置状态不沿用旧语种。
- WebSocket /ws/v1/events 沿用原协议，新增 LANGUAGE_IO_UPDATED，仅在 payload 中携带变化的 input_language 或 output_language 对象。卡片读取 GET /api/v1/state/snapshot 的同名顶层字段。原序列号机制负责去重和防止回退。页面刷新、重连及进程重启均从 SQLite 恢复。旧快照没有这些字段时按未配置处理。
- 语言事件不写订单表，不经过任务推进逻辑。两侧最近一次观测一直保留到下一次显式更新或操作员重置整个演示。界面不按时间推测语音完成。
