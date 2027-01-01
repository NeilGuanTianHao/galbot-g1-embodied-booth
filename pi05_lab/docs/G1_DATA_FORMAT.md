# G1 采集与适配规范

## 接收范围

已有 LeRobot v3.0 或 v2.1 时，保留元数据、Parquet 和视频的相对路径，单个版本只放一个数据集。v3.0 读取 meta/episodes 下的索引、meta/tasks.parquet、各路相机独立 chunk/file 和起止时间。状态列为 `observation.state`，动作为 `action`。使用标准文件命名的 v2.1 可读取嵌入式图片和按 Episode 组织的视频。自定义命名、变帧率、多时钟异步重采样需单独适配。

其他来源在根目录放一个 `g1.json`。下面是便于理解结构的极简虚构示例，维度和视角均不代表 G1。单条 Episode 可检验转换，无法用于训练。可运行的多 Episode 例子见 [fixture.py](../tests/fixture.py)。

~~~json
{
  "fixture": true,
  "fps": 30,
  "state_names": ["fixture_x", "fixture_y"],
  "action_names": ["fixture_dx", "fixture_dy"],
  "views": {"base": "head"},
  "episodes": [
    {"id": "example-01", "batch": "demo-a", "file": "example.npz",
     "task": "Synthetic IO check", "success": null,
     "videos": {"head": "head.mp4"}, "offsets": {"head": 0}}
  ]
}
~~~

| 数据 | 约定 |
|---|---|
| Episode | id 在版本内唯一。batch 全填或全不填。task 为非空字符串。success 为 true、false 或 null，未知不计失败 |
| NPZ | `timestamp` 为 T 个秒值，`state` 和 `actions` 分别为 T×S 和 T×A 数值矩阵，不允许 pickle |
| CSV | 使用 timestamp、state、actions 列。后两列放正确 CSV 引号包围的 JSON 数组 |
| JSON / JSONL | 每帧对象含 timestamp、state、actions。JSON 为对象数组，JSONL 每行一帧 |
| 图像 | NPZ 以相机名存 T×H×W×3 的 uint8 RGB，或每路提供恒定帧率 MP4。两种来源不可重复定义同一路 |
| 同步 | 帧时钟严格递增，相对 1/fps 的单步偏差不超过 1 ms。视频 offsets 是各文件内的非负秒偏移，按真实起点填写 |
| 独立时钟 | 可在 Episode 的 timestamps 对象中提供 state、actions、各相机名对应的秒数组，NPZ 也支持 clock_state、clock_actions、clock_head 等键。所有通道必须已换算到同一时基，单调、等长、误差不超过半帧 |

上传单个 MP4 或 CSV 可以保存，但转换仍需完整的清单、图像、指令和向量。缺少通道时钟时只检查采集表和视频区间、频率与帧数。程序无法从图像推断真实硬件曝光和控制延迟。各路数据的原始时间基准及延迟应保存在采集元数据中。

## 现场契约

选择转换通过的新版本，在“确认动作语义与相机映射”逐项填写，人工核实后才将 confirmed 设置为 true。source 写可追溯的采集记录编号。state_names 和 action_names 各自完整、有序、唯一且与源数据一致。control 说明绝对目标、增量或速度，frame 写明参考坐标系及旋转约定，units 列出每组量纲，gripper 说明触发值、范围、方向及闭合阈值，sync 说明时钟、频率和误差。确认关节数量和顺序时需要对照采集端实际配置。

views 只用 base、left、right 分别映射实际主视角、左腕、右腕。base 必填，缺少的腕部键直接移除，未使用的原始视角仍保留。不可复制、互换相机或推断头部和胸部谁是主相机。进入模型的图像等比缩放并填边至 224×224，缺失视角由掩码标记。训练使用单个完整 Episode 内连续 50 步动作窗口。

S、A 各自需在 1 至 32 之间。标准化后填充到 32 通道，反归一化只还原记录的 A 个有效通道。大于 32 的数据在转换时明确拒绝，应另建模型变体，扩展动作输入、输出投影及状态处理，迁移重叠权重，初始化新增通道，重新验证冻结策略、损失、归一化、分片和推理。此分支尚未实现。

## 历史数据的边界

授权样本 `/data/ebp/datasets/Clawcrane/handover_doll_1211_v2` 为 63 条、10,250 帧、30 Hz。原始四路 AV1 包括头部和胸部 640×480，左右手 1280×720。历史 state/action 各 16 维，顺序是左末端 xyz 和 qx qy qz qw、右末端同样七项、左右夹爪 trigger。它不提供新采集任务的关节数及动作含义。

`history-2` 只取前两条，共 366 帧。两条 success 均未知，不计入成功率。原始目录只读，处理结果另存。历史样本在服务端禁止确认和训练。禁止把数据重新上传为正式任务规避限制。
