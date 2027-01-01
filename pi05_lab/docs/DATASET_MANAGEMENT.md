# 数据集管理

## 网页流程

1. 在 Dataset Manager 选择文件、LeRobot 文件夹或 ZIP/TAR.GZ。数据集名决定版本系列。确认文件数和名称，点击上传。
2. 页面先流式计算 SHA256，再以最大 8 MiB 分片传输。中断后重新选择完全相同的文件、顺序、相对路径和名称即可复用 uploading 会话，浏览器会重算摘要。可取消未发布任务。
3. 由 Worker 复算 SHA256、检查文件结构后发布为 stored。新版本建独立目录。上传完成后执行“质检并转换为 LeRobot v2.1”。出现 failed 时查看错误及日志，修正源数据后发布新版本。
4. 在 ready 版本检查 Episode 数量、成功/失败/未知、图像、视频、State/Action 曲线、划分和质检报告。只有人工核准 [G1 契约](G1_DATA_FORMAT.md) 的真实新数据可进入正式实验。
5. 在隔离期可照常发布、转换和查看，不会触发训练。相机显示和 MP4 播放还取决于访问端解码器。

## 原件、配额与质检

相对 `/data/pi05-g1`，分片位于 `uploads/<id>`。`datasets/raw/<id>` 包含 manifest.json、content 和需要时保留的 archives。发布采用同盘硬链接和只读权限，文件 0440、目录 0550。API 拒绝删除及覆盖已发布版本。该机制实现应用级不可变，管理员仍能修改文件，未提供异地备份或物理 WORM。

每次会话合计最多 100 GiB、20,000 个文件，磁盘保留 16 GiB。解包按可用容量、100 GiB、原大小 200 倍三者取小，单包最多 30,000 个成员。拒绝绝对路径、穿越、链接、嵌套归档、重复落盘、非法类型和 ZIP 加密。NPZ 单独限制 256 个成员、解包 4 GiB 和比例 500 倍。JSON 文件需小于 64 MiB。大批量数据应分版本。大容量边界尚未压力测试。

转换输出 `datasets/processed/<id>/lerobot`、`quality.json`、`epN.npz`、各路预览及 `assets/g1/norm_stats.json`。检查有限数值、序列长度、帧索引、时钟、任务、图片、字段顺序及符合 .qx/.qy/.qz/.qw 命名的四元数，模长偏差上限 0.05。动作变化超过中位数加 12 倍稳健偏差的项为候选异常，供人工复核，无法替代机器人范围和速度限制。来源没有 success 时保留 null。

使用固定种子 42，以采集批次为优先分组，没有独立批次时按 Episode 分组。至少两组时验证集取打乱后约 10% 的组且不少于一组。小样本的比例可能明显偏离 10%。只有一组仅供转换。均值、标准差和 1% / 99% 分位数均只用训练分区。每个分区至少要有一条 50 帧或更长的 Episode 才可训练。

## 接口与离线复核

API 前缀 `/api/v1`。写操作须带 `X-PI05: 1`。`POST /uploads` 接收 name 及 files 数组，每项带 name、size 和小写十六进制 sha256。`GET /uploads/{id}` 返回按文件排列的 offsets。`PUT /uploads/{id}/{idx}?offset=N` 使用原始字节。`POST /uploads/{id}/complete` 异步发布。`DELETE /uploads/{id}` 仅允许未发布且不在校验中的会话。`POST /datasets/{id}/convert` 发起转换，`GET /datasets/{id}/quality` 查询结果。完整结构见 [OpenAPI](http://127.0.0.1:7860/openapi.json)。

手动转换只用于独立验证，输出目录必须尚不存在，命令不自动登记到控制台。使用 pi05 身份运行。

~~~bash
cd /opt/pi05-g1
source scripts/env.sh
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
"$T" -m adapters.convert "$D/datasets/raw/$VERSION/content" "$D/tmp/check-$VERSION"
"$T" tests/readback.py
~~~

`VERSION` 使用已有上传版本 ID。readback 专门复核本机样本，检查首尾和中间所有帧、任务及训练统计。`tests/quality.py` 在独立临时目录回归异常输入，`tests/formats.py` 回归 CSV、JSON、JSONL、MP4 与 v2.1 再导入。
