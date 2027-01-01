# 演示操作手册
### 本机启动
在 Windows PowerShell 执行
```powershell
Set-Location 'D:\杭州开发\showcase'
.\scripts\windows\start-showcase.ps1
```
Windows 脚本副本与 WSL 源码分开，避免从网络共享路径执行未签名脚本。使用 -NoWindows 可只启动服务。默认使用 127.0.0.1:8765。同一服务提供静态前端、REST 与 WebSocket。若当前已有本项目服务，脚本复用该服务。未连接副屏时会发出提示，在本机打开页面。停用时运行 .\scripts\windows\stop-showcase.ps1，手动关闭浏览器窗口。

### 现场排练
1. [操作台](http://127.0.0.1:8765/operator) 检查 MOCK SIMULATOR READY 与 WebSocket。打开[展示屏](http://127.0.0.1:8765/display) 后确认 Public Display 为 CONNECTED。窗口连接数不能确认电视有画面。
2. Demo Manager 中选择 Normal。Single item demo 对应 ITEM_01 × 1。Multi item demo 对应 ITEM_01 × 2，再取 ITEM_02 × 1。间隔默认 1.5 秒，用于下一次启动。Custom order 依次选择每行商品和正整数数量，Add item 增行，Start order 启动。
3. 选择 Place failed 后运行多件演示，第二件放置失败应保留 1 / 3。Resume 收到恢复事件后重试，Stop demo 结束订单，Reset demo 返回待机。服务重启会中断正在运行的演示，需点 Resume。视频中断独立重试，5 秒后回到未配置。WebSocket 演示会真正断开本地订阅，重连恢复快照后仍需人工恢复任务。
4. Item Manager 选图后立即上传，名称与启用状态点 Save changes。图片上限 3 MiB、1200 万像素，接受 JPEG、PNG、WebP，解码并转换为最长边 1024 像素的 PNG。长名称仅在电视上省略显示。停用商品影响后续订单。
5. Camera Manager 选 Show on display 切换。参数只保存草案，端点不会回显。演示环境请保持端点空白，勿输入生产凭证。历史可在 Event Monitor 切换 Current、History、Failures 和排序，点消息展开原始事件。System Monitor 提供本窗口连接日志。

### 在 WSL 中开发和复测
```bash
cd /home/louis/workspace/galbot/projects/galbot-toy-service
export PATH="$PWD/.tools/node/bin:$PATH" ROBOT_MODE=mock
source .venv/bin/activate
python -m app
python -m pytest -q
(cd frontend && npm run lint && npm test && npm run build)
bash scripts/start_backend.sh
```
本机已有项目虚拟环境、项目级 Node 22.16.0 与 npm 10.9.2。新环境用 Python 3.10 创建独立 venv，安装 requirements-showcase.lock，使用 Node 22 和 npm 10 在 frontend 执行 npm ci 与 npm run build。安装依赖需要预先准备包或联网，演示运行不依赖网络。不要覆盖原来的 .venv。源码交付包包含已构建前端，不含工具链与依赖目录。

开发热更新模式先停用 8765，再用 bash scripts/start_dev.sh 同时启后端和 5173，另一个终端 bash scripts/stop_dev.sh 停止。只跑 Vite 可用 bash scripts/start_frontend.sh。单进程后端，不对外监听。

### 浏览器验收
在独立 WSL 终端启动专用测试实例
```bash
cd /home/louis/workspace/galbot/projects/galbot-toy-service
SHOWCASE_PORT=8766 SHOWCASE_DATA=data/acceptance ROBOT_MODE=mock bash scripts/start_backend.sh
```
在本机 Windows PowerShell 使用可用的 node 与 Chrome。测试会修改 8766 上的演示数据并重写 docs/screenshots。
```powershell
Set-Location '\\wsl.localhost\Ubuntu-22.04\home\louis\workspace\galbot\projects\galbot-toy-service\frontend'
node acceptance.mjs
```
完成后在 WSL 运行 SHOWCASE_PORT=8766 bash scripts/stop_dev.sh。
