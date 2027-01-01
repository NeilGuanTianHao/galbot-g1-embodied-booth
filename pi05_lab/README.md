# PI0.5 LAB · G1 Training Platform V1.1

本机通过 SSH 访问 `192.168.31.37` 上的训练平台。先执行 `.\scripts\tunnel.ps1`，再打开 [控制台](http://127.0.0.1:7860)。隧道窗口需保持运行。

- [数据工作台](http://127.0.0.1:7860/#studio) · [正式训练操作手册](docs/DATA_STUDIO.md) · [V1.1 验收](docs/STUDIO_ACCEPTANCE.md)
- [旧版交付报告](docs/DELIVERY_REPORT.md) · [操作手册与目录](docs/README.md) · [逐项验收](docs/ACCEPTANCE_REPORT.md)
- [服务管理](docs/SERVER_DEPLOYMENT.md) · [数据接入](docs/G1_DATA_FORMAT.md) · [训练与恢复](docs/PI05_TRAINING_GUIDE.md) · [导出](docs/MODEL_EXPORT_GUIDE.md)
- [首次审计](reports/server_audit.md) · [交付复核](reports/delivery.json) · [训练记录](reports/experiments/dual02/train.log)

[V1.0.1 更新](docs/NAVIGATION_FIX.md) 已修复切页白屏。TTS 已停止，单卡、双卡 LoRA 均通过复测，当前是否能调度取决于实时资源。TTS 再次占卡时仍禁止创建、启动和恢复训练。V1.1 已按单卡和双卡分别通过 Full 与 LoRA 的合成数据训练测试。未发布任何 G1 控制策略。

本地交付包含内部主机信息、实验记录和历史样本预览，请保存在受控环境内。权重、数据集原件、SQLite 和训练环境留在服务器上。
