# OpenPI、JAX 与权重

## 审定来源

以 [官方 OpenPI 固定提交](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) 的 README、pyproject、uv.lock、scripts/train.py、src/openpi/models、training、policies 和 serving 为准。数据读取器使用 [LeRobot 固定提交](https://github.com/huggingface/lerobot/tree/0cf864870cf29f4738d3ade893e6fd13fbd7cdb5)。适配代码放在独立目录，官方仓库保留原样。

| 组件 | 锁定值 |
|---|---|
| OpenPI | 215abfb217dbac7d5f1273282331b9b1866c0479 |
| ALOHA | d1dc83afd89ded4379851257fe5d85632d31d5ec |
| LIBERO | f78abd68ee283de9f9be3c8f7e2a9ad60246e95c |
| LeRobot | 0cf864870cf29f4738d3ade893e6fd13fbd7cdb5，v2.1 读取器 |
| Python / uv | 3.11.18 / 0.13.7 |
| JAX / JAXLIB / CUDA12 plugin / PJRT | 0.5.3 |
| NumPy / Flax / Optax / Orbax | 1.26.4 / 0.10.2 / 0.2.4 / 0.11.13 |
| torch / PyArrow | 2.7.1 / 20.0.0 |
| 驱动 / 支持的 CUDA 上限 | 595.99.02 / 13.2 |
| 已有 Toolkit | 12.8.93，实际指向 root 私有目录，服务不依赖它 |
| Python 环境的 CUDA runtime / nvcc | 12.6.77 / 12.9.41 |
| NCCL | 原锁 2.26.2，运行覆盖为 2.28.9 |

官方锁 SHA256 为 `793488b5a55bb87200db90a61fd0af51922b686d94e1da4f4c587ab119b37d74`。副本在 `configs/openpi.uv.lock`。`configs/official.txt` 是带哈希的冻结导出。OpenPI、客户端和 LeRobot 从指定本地 checkout 以 editable 方式安装。因 PyPI 超时，部分依赖通过镜像获取。训练环境 `uv pip check` 验证了 202 个包。另有 `configs/train.txt`、`configs/web.txt`、`frontend/package-lock.json` 及浏览器测试用 Playwright 锁。安装步骤见 [setup-env.sh](../scripts/setup-env.sh)。

## 经验证的兼容覆盖

双卡集合通信在锁定版 NCCL 环境出现非法显存访问，见 [原始摘要](../reports/nccl-change.log)。独立安装 2.28.9 后在 `scripts/env.sh` 仅对平台进程预加载该库，设置 `NCCL_SOCKET_IFNAME=lo`、关闭 XLA 预分配、禁用外发和遥测。系统 CUDA、驱动及上游锁保持原状。两卡矩阵计算、跨卡归约、LoRA FSDP 训练和恢复均通过。库的哈希在 `reports/nccl28.sha256`。这是单机配置。

## 权重与校验

`gs://openpi-assets/checkpoints/pi05_base` 有 29 个对象，共 12,441,749,581 字节。`configs/base-manifest.json` 另列独立 tokenizer，共 30 条。`scripts/base.py` 通过 GCS generation 下载，使用 .part 断点续传，校验长度与 CRC32C，保存本地 SHA256 和只读文件。目标 `/data/pi05-g1/models/pi05_base`，分词器在 `cache/openpi/big_vision`。原有 Safetensors 权重未混入。

~~~bash
cd /opt/pi05-g1
sha256sum -c reports/nccl28.sha256
cmp openpi/uv.lock configs/openpi.uv.lock
runuser -u pi05 -- uv pip check --python /data/pi05-g1/environments/train/bin/python
~~~

只在 GPU 可用、外部负载解除且取得独占测试窗口后，切换至 pi05 并在项目根下执行以下复测。会更新对应测试报告，应先保留上次证据。

~~~bash
source scripts/env.sh
CUDA_VISIBLE_DEVICES=0,1 "$T" tests/probe.py jax
CUDA_VISIBLE_DEVICES=0 "$T" tests/probe.py inference
CUDA_VISIBLE_DEVICES=0 "$T" tests/policy.py
~~~

官方 ALOHA Fixture 在直接调用和回环 WebSocket 两种路径均返回有限的 `[50,14]` 动作。这一维度只对应 ALOHA 接口。测试后推理端口已关闭。
