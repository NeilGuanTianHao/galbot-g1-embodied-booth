# AI BRAIN · 具身智能决策记录

## 观众能看到什么

右上角六行从后端事件更新。每行显示最近一次可公开的信息，蓝色表示当前阶段，红色表示失败或中断。面板显示 MOCK，来源缺失显示 UNAVAILABLE，断开连接显示 STALE。任务可以在执行时查看原计划，计划本身不会驱动进度。

| 阶段 | 输入 | 公开输出 |
|---|---|---|
| PERCEPTION 感知 | AUDIO_INPUT_RECEIVED 和有明确语种的模拟 ASR_RESULT | 语音接收、BCP 47 代码、最终识别状态。没有视觉识别信息 |
| UNDERSTANDING 理解 | ORDER_PARSED | INTENT_PARSED 的 intent、按行保存的 items、total。解析失败无结构化结果 |
| DECISION 决策 | 订单中明确的 fulfillment_mode | DECISION_SUMMARY_CREATED 的 strategy 和固定规则 reason |
| PLANNING 规划 | TASK_PLANNED | TASK_PLAN_CREATED 的 cycle、repeat、final 和原行顺序。计划进度另发 TASK_PLAN_UPDATED |
| EXECUTION 执行 | RobotFeedbackAdapter 的模拟回执 | 当前动作、商品、数量与动作状态 |
| VERIFICATION 验证 | VERIFICATION_RESULT | 抓取、放置、交付的模拟结果与最终结果 |

## 规则与示例

app/trace.py 的 DecisionAdapter 读取已解析订单。数量为一时，SINGLE_HANDOVER 对应 ONE_ITEM。多件时，BASKET_HANDOVER 对应 MULTIPLE_ITEMS。策略沿用原 Demo.order，决策说明只引用公开数量规则。没有模型推理过程、置信度、障碍物或导航轨迹。

固定 Mock Planner 直接引用 app/mission.py 中 SINGLE、BASKET 与 FINAL 的动作枚举。以下示例给出 B 场景的计划负载。

```json
{
  "items": [
    {"item_id": "ITEM_01", "quantity": 2},
    {"item_id": "ITEM_02", "quantity": 1}
  ],
  "cycle": [
    "PICKING_FROM_TRAY", "MOVING_TO_RIGHT_TABLE",
    "PLACING_ITEM_IN_BASKET", "RETURNING_TO_PICKUP_POSITION"
  ],
  "repeat": 3,
  "final": "HANDING_OVER_LARGE_BASKET"
}
```

将前四步按原订单顺序逐件重复三次，最后递交一次大号篮子，共 13 个动作。每件返回后有内部数量检查，不额外生成物理动作。展示屏把相同商品的数量合并显示，执行时保留重复行顺序。计划用重复次数表示，避免大订单生成海量对象。单件的 cycle 为抓取、移至右桌、直接递交，repeat 为 1，final 为空。

## 接入与重放

未来的 NLU、业务决策、规划器分别提供带任务和轮次标识的解析结果、公开规则、结构化计划。先在独立适配器中校验来源、版本、字段、顺序与任务归属，再提交给服务端单写入点。不要把上游自由文本作为决策依据。当前只有 Mock 适配器，未开放任意决策写入口。

快照 trace 保存本次任务阶段、数据、来源、更新序号和时间。apply_event 只接受当前任务和当前下单轮次、序号严格递增的模拟事件。标准事件的唯一序号和 event_id 在服务端生成，重复重放相同事件不会覆盖新状态。旧任务缺少 trace 时显示暂无数据，历史订单仍可查询，不推演此前的决策。
