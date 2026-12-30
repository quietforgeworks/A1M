# 在 VS Code 运行 A1M

用 VS Code 打开 `A1M.code-workspace`。保存代码后按 **⇧⌘B**，默认任务会用本机 Xcode 编译当前源码，并打开独立的 A1M 离线预览窗口。窗口标题会显示设备控制已禁用。再次预览前可关闭上一轮窗口。

通过 **Terminal → Run Task → A1M 无硬件自检** 检查 Python 后端和项目资源。

工作区使用完整 A1M 开发目录中的 `01_Mac/.venv`（Python 3.12）。构建还使用随原开发包提供的 `01_Mac/legacy_engine` 模型资源及本机原生依赖。Git 仓库管理源码、配置和已有提交历史。新机器需要配齐原开发包资源及兼容的 Xcode、Python 和原生依赖才能运行。
