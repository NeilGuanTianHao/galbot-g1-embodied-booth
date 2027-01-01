# G1 采集页面原始复位调用链

2026-12-16，从数采服务器读取的源码显示，“保存并进入复位”向已运行的采集子进程写入输入。复位由该进程中的函数触发，经 GalbotProxy 请求机器人侧服务。此按钮没有独立的 Reset 脚本、专用启动参数或单独的 HTTP Reset API。

## 从按钮到采集进程

| 环节 | 服务器源码与行为 |
|---|---|
| 按钮 | `/opt/ebp-web/index.html:1966` 绑定 `saveNextCollectEpisode`。第 5890 行的函数调用 `sendCollectEpisodeCommand("next", "\u001b[C")`。发送内容为 ESC、左方括号和大写 C，即右方向键序列。 |
| 请求 | `index.html:5876` 调用 `EbpApi.recordings.input(task.sessionId, text, "raw")`。`/opt/ebp-web/src/api.js:164` 发起 `POST /api/recordings/{session_id}/input`，JSON 正文为 `{"text":"\u001b[C","mode":"raw"}`。`next` 用于页面状态，不在请求正文中。 |
| 后端 | `/opt/ebp-server/src/ebp_server/api/routes.py:1522` 检查会话类型并调用 `supervisor.send_input`。`/opt/ebp-server/src/ebp_server/runtime/processes.py:320` 将原始文本写入该进程的 stdin 并 flush。成功返回 `SessionView`，stdin 不可用时返回 HTTP 409。 |
| 子进程如何启动 | 开始采集时，`routes.py:1483` 启动 `ebp.scripts.ebp_record` 模块。参数由 `/opt/ebp-server/src/ebp_server/domain/commands.py:162` 根据创建采集任务的请求生成，包括机器人、遥操器、数据集、帧率、Episode 时长、复位等待时长和回合数。每次按复位按钮复用这个进程。 |

## 回合结束及复位的顺序

采集模块的完整路径为 `/opt/ebp-server/packages/ebp/src/ebp/scripts/ebp_record.py`。

1. 采集进程初始化输入监听（733 行）。`/opt/ebp-server/packages/ebp/src/ebp/utils/control_utils.py:167` 将收到的右方向键字节序列转换为 `exit_early=True`，回合采集循环在该事件出现时退出（535 行）。
2. 正常保存分支发布 `saving`，调用 `dataset.save_episode()`，增加已录回合数并发布 `saved`（774–780 行）。录满目标回合数或任务已停止时跳过回合间复位（784 行）。
3. 尚有下一回合时发布 `robot_reset`。按设备对逐一处理，若机器人对象提供 `reset()` 则先尝试调用，再尝试 `robot.zero()`（785–800 行）。这两个调用各自捕获异常并以 debug 级别记录。
4. 随后发布 `resetting` 并进入环境复位等待（801 行起）。`dataset.reset_time_s` 的源码默认值为 60 秒，可由采集任务覆盖。此等待期间不运行 `record_loop`。进入下一回合时重置动作处理器并恢复采集。

**状态含义。** HTTP 响应表明输入已交给进程。`saved` 表明 Episode 已保存。`resetting` 表明采集循环进入等待。即使机器人方法抛出异常，采集循环也可以进入等待，所以后两个状态都不足以验证机器人到位。

## G1 到 SDK 的路径

G1 类位于 `/opt/ebp-server/packages/ebp/src/ebp/robots/galbot_g1/galbot_g1.py`。其 `connect()`（128 行）根据任务配置的 `proxy_ip` 与 `proxy_port` 建立客户端，调用 `initialize(camera_sensors)`，记录返回的运动能力与相机信息，必要时从代理获取关节名称并校验。端口在 `config_galbot_g1.py` 中默认 8081，IP 由配置提供。

`GalbotG1.zero()`（884 行）检查连接并调用 `self._client.zero()`。代理代码位于 `/opt/ebp-server/packages/ebp/packages/galbot-proxy/src/galbot_proxy/`。`lib/client.py:253` 发出 `robot.zero` RPC，默认参数为 `use_motion=True`、`base_frame="base_link"`、`reference_frame="map"`、`is_blocking=True`、`velocity=0.2`、`timeout_s=15.0`。客户端给 RPC 的超时至少为运动超时加 1 秒。这些是客户端参数；具体 SDK 分支的使用方式不同。

代理的 `service/dispatcher.py:113` 识别 `robot.zero` 请求，核对布尔标志、参考坐标系等参数并要求速度和超时大于零。第 128 行将参数转交给适配对象的 `zero()`，在成功路径中封装响应。该适配方法位于 `service/sdk_adapter.py:896`。

| 代理源码中的分支 | 初始化依赖和复位行为 |
|---|---|
| AstraDev | 适配器在对应 SDK 可导入时选择该初始化路径，初始化 core 和 motion。复位时如 WBC 已激活，先调用 `stop_execution("left_arm")`，然后清除缓存目标，切换到 `Policy.NONE`，确认参考姿态列表含 `home` 后执行 `set_posture(posture_name="home")`、等待并检查结果。该调用没有显式传入上述速度或 15 秒超时。源码位置为 `service/sdk_adapter.py:905`。 |
| 旧版 GalbotSDK，有可用的 motion 接口 | 从 `galbot_sdk.g1` 加载 `GalbotRobot`、`GalbotMotion` 等对象，初始化机器人并调用 `motion.init()`。复位时先清除末端指令，再调用 `move_whole_body_joint_zero(is_blocking, velocity, timeout_s, params)` 并检查状态。源码位置为 `service/sdk_adapter.py:938`。 |
| 旧版 GalbotSDK，未选择或缺少上述 motion 方法 | 调用 `zero_whole_body_and_base(base_frame, reference_frame, is_blocking, velocity, timeout_s)` 并包装返回值。源码位置为 `service/sdk_adapter.py:949`。 |

**当前身体高度和左右臂角度尚无可报告的数值。** 这些调用指定整机参考姿态或 SDK 零位，应用层没有在该路径中传入高度或双臂角度。物理关节角、实际 SDK 版本、板卡部署的分支和参考姿态定义，需要现场运行配置或厂商姿态定义佐证。先前在 `192.168.1.88:8081` 观察到的连接属于标定程序，单凭该连接无法确定某个采集会话选用的代理。

## 对左右臂版本的影响

原有 HTTP 协议和 Episode 保存时序可以保留。复位的集成位置是采集循环调用的 G1 对象和代理适配方法。回到采集阶段后，`ebp_record.py:488` 仍调用 `pair.robot.send_action()`，而 `GalbotG1.send_action()` 会分发末端目标。因此仅改变一次 `zero()` 的目标，无法保证随后持续屏蔽 PICO 对指定手臂的输入。冻结侧的实测保持机制、控制权以及所有输入分支仍需单独审查。

采样时未发现命令行参数含完整模块名 `ebp.scripts.ebp_record` 的运行中进程，因此没有可引用的当前会话启动参数实值。本次只读审查没有启动 SDK 或采集任务，没有进行动作测试。完整终端采样留在原机，仅交付审查结论。
