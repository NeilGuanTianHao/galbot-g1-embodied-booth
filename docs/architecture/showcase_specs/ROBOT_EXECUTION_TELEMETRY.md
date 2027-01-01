# G1 执行反馈与结果验证

## 当前实现

app/trace.py 的 RobotFeedbackAdapter 只接收本机模拟器回执。在同一个事务内把原状态机的回执映射成动作、反馈、检查与计划进展事件。AI 面板和左下执行区均读取提交后的快照。当前系统没有向真实机器人发命令的接口。

| 收到的模拟器信号 | 完成动作 | 明确开始的动作 |
|---|---|---|
| ITEM_PICK_STARTED | — | 托盘抓取 |
| ITEM_PICKED | 托盘抓取 | 移至右桌 |
| PLACE_STARTED | 移至右桌 | 放进大篮子 |
| ITEM_PLACED | 放置 | 返回抓取位 |
| RETURN_COMPLETED | 返回抓取位 | 无。核对剩余数量 |
| HANDOVER_STARTED | 移至右桌 | 直接递交商品 |
| BASKET_HANDOVER_STARTED | — | 递交大号篮子 |
| ITEM_DELIVERED / BASKET_DELIVERED | 相应递交动作 | — |
| VERIFICATION_FAILED | 场景 G 的单件递交动作 | 无。验证失败 |

## 结果语义

1. ROBOT_ACTION_FEEDBACK 的 COMMAND_ACCEPTED 只表示模拟指令被接受。ROBOT_ACTION_STARTED 才表示动作运行中。
2. ROBOT_ACTION_COMPLETED 的 ACTION_COMPLETED 只描述动作结束。ROBOT_ACTION_FAILED 描述执行失败。通信中断保留动作上下文并标 PAUSED，重连只更新视图。
3. VERIFICATION_RESULT 分别记录 PICK、PLACE、HANDOVER。新一件开始时清除前一件的检查标志。模拟检查为 MOCK_PASS 或 FAILED，未收到时为横线。RESULT_VERIFIED 保留给未来独立可信的实际验证成功事件，本版从不发出。
4. 多件按 ITEM_PLACED 计入篮子，满篮后仍需返回、核对及交付。单件以 ITEM_DELIVERED 计数。场景 G 递交动作完成但验证失败，数量仍为 0/1。只有操作员明确恢复后才能再次检查，不重复模拟递交。

trace.robot 携带 action、status、step、item_index、item_id、tray_id、completed、remaining。篮子递交没有当前商品或托盘。units 是按订单原始行展开的最多三件上下文窗口，逐件标记待处理、执行中、已入篮或失败。更长订单滚动推进窗口，完整历史可在事件监测按 task_id 阅读。状态栏区分 WebSocket 在线和任务自身暂停。

## 后续适配

需原厂确认只读反馈接口、身份与时序、重试语义、机械臂和底盘动作生命周期，以及抓取、放置、递交验收的独立证据。正式接口必须先转换为受信任事件，再接入同一服务端写入点。应按任务、动作、尝试、事件标识做幂等处理，不能直接套用上表的模拟组合信号。未假设任何特定 SDK 或 ROS 回调。无验证来源时保留 UNAVAILABLE，网络失联时标 STALE。前端不连接机器人、相机网关或 GPU Server。
