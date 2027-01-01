# 模型交付与校验

## 导出

1. 在 Model Manager 按实验、模式、数据版本和 Step 确认模型。检查训练与验证记录，区分 Fixture、Base 和离线微调模型。归档只更新显示状态，可以解除归档。Base 只读。
2. 选择导出。独立 Worker 将文件写入 `/data/pi05-g1/exports/<export_id>`，逐文件计算 SHA256，逐项读取 TAR 内容复核，通过后才将临时文件改名为 model.tar。磁盘不足时拒绝。历史包不被覆盖。
3. 在导出列表下载 ready 项。`GET /api/v1/exports/<export_id>/download` 支持分段。先核对包摘要，再在空目录解开可信包，运行 `sha256sum -c SHA256SUMS`。

| 微调模型包成员 | 含义 |
|---|---|
| checkpoint/ | 完整参数、Orbax 训练状态和资产，保留继续训练所需内容 |
| configuration.json | 配置、数据版本、来源及恢复信息 |
| normalization/ | 来自训练分区的 g1 统计 |
| dataset_metadata.json | 版本对应的质量、Episode 划分和相机信息 |
| io_contract.json | 图像格式、视角、字段、维度、频率、50 步窗口、量纲和语义 |
| evaluation.json | 对应步的离线评估，未评估则记录 NOT TESTED |
| provenance.json | 训练与模型来源、可训练叶和参数变化证据 |
| openpi-version.txt、uv.lock、paligemma_tokenizer.model | 上游版本、依赖和分词器 |
| SHA256SUMS | 校验清单 |

LoRA 导出提供低秩参数与一并更新的其他模块的完整快照。仅抽取低秩矩阵会漏掉其他可训练模块。Base 的导出路径只含基础资产及来源，不包含用户任务的 I/O 或评估。Base、Full 导出的运行时复载尚未验收。

## 本次实测包

`ftcheck02-3` 的 [Fixture TAR 下载](http://127.0.0.1:7860/api/v1/exports/e6b7ea540d3b412a8275a1e34fbcb8b0/download) 为 9,400,627,200 字节。服务器位置为 `/data/pi05-g1/exports/e6b7ea540d3b412a8275a1e34fbcb8b0/model.tar`。[包摘要](../reports/fixture-model.sha256) 和 [重载结果](../reports/export-reload.json) 已保存。下载前请确认本机至少能容纳包及解压结果。

`tests/load_export.py` 在独立进程校验 SHA256、读取快照与包内统计，使用本机已固定的环境、分词器缓存和对应原验证集，固定随机种子 173 复算首窗口 MAE。实测输出形状为 [1,50,32]，MAE 和参考值均为 0.4150385488403881。比较口径为聚合 MAE，并未做跨机器逐元素一致性验收。重载测试需要可用 GPU 和对应验证集，TTS 占卡期间不执行。

## HALO 接入边界

release 为 fixture-only 的包只用于软件验证。真实版本缺少人工确认的动作契约时不允许发起训练。经确认生成的包也只作 offline 交付，HALO 和 G1 Runtime 须先复核视角、归一化、时钟、坐标系和夹爪定义。平台不发送任何控制指令。

实机结果只能绑定至非 Fixture 微调模型。单独上传根文件 `real_trials.json`，包含 checkpoint（模型 ID）、robot（galbot_g1）、reviewed（布尔真）和 trials 数组。每项含唯一 id、timestamp、source 及布尔 success。由 Model Manager 绑定上传版本 ID，拒绝重复绑定、缺失字段及未复核记录。来源真实性仍需人工核验。当前没有这类实测记录。
