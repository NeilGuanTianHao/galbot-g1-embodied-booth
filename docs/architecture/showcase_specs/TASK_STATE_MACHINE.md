# 状态与计数
IDLE → WAITING_FOR_CUSTOMER → AUDIO_LISTENING → ASR_PROCESSING → ORDER_UNDERSTANDING → ORDER_PARSED → TASK_PLANNING。只有订单解析后显示商品，ASR_RESULT 后显示模拟请求。没有导航遥测则不经过 PATH_PLANNING。

1. 单件 PICKING_FROM_TRAY → MOVING_TO_RIGHT_TABLE → HANDING_OVER_ITEM → COMPLETED。递交成功才计 1。
2. 多件 PICKING_FROM_TRAY → MOVING_TO_RIGHT_TABLE → PLACING_ITEM_IN_BASKET → RETURNING_TO_PICKUP_POSITION → CHECK_REMAINING_ITEMS。放置成功加 1。最后一次也要返回和检查。之后 HANDING_OVER_LARGE_BASKET → COMPLETED。计数满不代表交付成功。

失败、中断、急停保留游标和进度，显式恢复后重试当前步骤。取消终止当前订单，重置清空当前视图并保留历史。切换摄像头、视频断流或浏览器短暂离线均不推进任务。

## V1.2 观测与验证
六阶段 PERCEPTION → UNDERSTANDING → DECISION → PLANNING → EXECUTION → VERIFICATION 是面向观众的事件视图，原状态机阶段与游标保留。计划创建不触发动作。指令接受不产生完成计数。动作完成与检查结果分开发出。每件抓取开始时重置该件检查视图，前一件结果仍留在事件历史。

理解失败不生成计划，抓取失败不判交付成功。新增单件 verify 分支拦截 ITEM_DELIVERED，发出 VERIFICATION_FAILED，保留已完成动作和未通过的结果，限制交付计数为 0。只有显式恢复后才能检查结果，不回退重做递交。连接恢复不推进任务。详见 [执行合同](ROBOT_EXECUTION_TELEMETRY.md)。
