# 控制台操作手册

使用 [本机隧道](SERVER_DEPLOYMENT.md) 打开 [PI0.5 LAB](http://127.0.0.1:7860)。前端由 Vite 编译，使用 React 18、TypeScript 及 ECharts。所有图表来自服务状态或已记录训练。标题中的 Fixture 表示软件测试。

| 页面与实测截图 | 主要操作 |
|---|---|
| [Overview](../reports/overview.png) | 核对每张卡的显存、温度、功耗、利用率，查看 CPU、内存、磁盘、网络和最近任务。SSE 约每 3 秒刷新 |
| [Dataset Manager](../reports/datasets.png) | 上传文件或文件夹，检查版本、校验结果和转换，浏览四路预览、文件、各轴曲线及分组。历史样本只读 |
| [Training Center](../reports/center.png) | 配置与确认、保存草稿。隔离期间禁止新建。未验收组合保留禁用原因 |
| [Training Monitor](../reports/monitor.png) | 切换历史任务，查看 Loss、学习率、Step Time、GPU 占用、日志和快照。样本不足时不估算剩余时间 |
| [Experiments & Evaluation](../reports/experiments.png) | 对照实验参数、训练和验证指标、离线动作误差，结合数据版本和采样范围解读 |
| [Model Manager](../reports/models.png) | 查看 Base 和 Checkpoint、归档或恢复显示、导出下载、基于快照创建恢复草稿、绑定经复核实测记录 |

[窄屏截图](../reports/mobile.png) 展示 390 像素视口。浏览器上传验证记录在 [browser_first.log](../reports/browser_first.log)，最新隔离检查见 [browser.log](../reports/browser.log)。数据集截图含受控样本画面，勿对外分发。

## API 速查

统一前缀 `http://127.0.0.1:7860/api/v1`。非 GET/HEAD 请求带 `X-PI05: 1`，JSON 另带 Content-Type。仅接受受信本机来源。完整请求定义见 [接口描述](http://127.0.0.1:7860/openapi.json)。

| 功能 | 路径 |
|---|---|
| 系统和事件 | GET /system，GET /events，后者是 SSE |
| 数据版本 | GET /datasets、/datasets/{id}、/quality、/preview、/series/{ep} 为详情下的子接口，POST /datasets/{id}/contract |
| 训练 | POST /jobs、/jobs/{id}/start、/stop、/resume?step=N&steps=M，GET /jobs/{id}/logs |
| 实验 | GET /experiments、/experiments/{id}、/experiments/{id}/metrics、/compare?ids=ftcheck02,dual02 |
| 模型 | GET /models、/models/{id}，POST /models/{id}/archive?archived=true、/export、/trials?version=ID |
| 下载 | GET /exports、/exports/{id}/download，支持 Range |

重载页面或断开 SSH 隧道不影响远端后台作业。监控连接断开时恢复隧道后再核对最新状态，避免重复提交。
