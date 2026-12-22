# Colab MiniMax-H3 Studio (`colab-minimax-h3-gui`)

[![Release](https://img.shields.io/badge/release-v0.8.4-blue.svg)](https://github.com/deancyl/colab-minimax-h3-gui/releases/tag/v0.8.4)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)

独立隔离的 **MiniMax-H3 云端连贯视频生成 Windows 桌面客户端**（支持 Free T4 / Pro L4 / A100 / G4 / H100，内置多账号编排、Google Drive 共享断点缓存、常驻 NDJSON Worker 池与 Pro 防暗烧闭环）。

## 核心特性

- **🆓 / ⚡ Free 与 Pro 账号硬隔离 + 精准防暗烧止损**：
  - **免费模式**：仅展示与勾选 `Free` 账号、锁死 `T4 GPU`，支持多号错峰抢卡与 `503`/掉线自动轮换接力，**绝不静默动用 Pro 额度**；试镜选帧期自动 **150 秒轻心跳保活**。
  - **Pro 付费模式**：支持 `L4 / T4 / A100 / G4 / H100` 与高内存参数自适应（`L4/G4/H100` 自动省略多余 `high_mem` 标志防开卡失败，A100 按 40GB/80GB 细分速率）；发起 `create_runtime()` 前先原子落盘 `pending: True` 预登记，GPU 探活通过后原地转正，明确拒绝（`401/412/invalid_hardware/quota/ineligible`）即刻清理，超时/取消/崩溃则保留以便停机止损；支持 3 分钟热机宽限期复用与托盘一键 **「释放云端 GPU（止费）」**。
  - **官方 Remote MCP 原因码精准拆解**：优先区分 `NO_RUNTIMES`、`TOO_MANY_ACTIVE_RUNTIMES`、`QUOTA_EXCEEDED_USAGE_TIME`、`DENYLISTED` 并跳过 `eligible: false` 不可用规格。
- **🎬 两段式四维防漂移出片流 (`FL2VA` → `Ref2VA`)**：
  - 支持 5 秒快速试镜 / T2I 4 帧定妆选角，或直接上传主角定妆照跳过试镜；连拍阶段锁定首帧衔接 + 原定妆图锁脸锁舞台 + 整首 BGM 驱动 + 全局固定场景，由本机 `FFmpeg` 无缝拼接，支持 4 帧实时预览轮播与极简模式 3 张一键傻瓜最优场景卡片（⚡ 免费极速试拍 / 🎬 免费连贯长片 / 🏆 Pro 电影终稿）。
- **⚡ 常驻 `--serve` NDJSON Bridge Worker 池 & 加固桌面外壳**：
  - 复用常驻子进程（热复用 `list_accounts` 提速 **~309×**），内置 `pythonw.exe` 无黑框兼容、`crash.log` 崩溃落盘、2 MB 有界日志、`SO_EXCLUSIVEADDRUSE` 端口探测、GUI 账号解绑、OAuth 链接一键复制及旧版 `google-colab-cli < 0.8.1` 顶部提醒。

## 快速启动与外发打包

- **安装依赖**：
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
  ```
- **无黑框桌面启动**：双击 `run-gui.vbs`，或运行 `.\create-shortcut.ps1 -AlsoDesktop` 生成桌面快捷方式。
- **调试启动 / 停止**：`.\run.ps1` / `.\stop.ps1`
- **运行单元测试**：
  ```powershell
  .\.venv\Scripts\python.exe -m unittest discover -s tests -q
  ```
- **导出便携外发包**：运行 `.\export-portable.ps1` 生成不含任何本机 Token 与视频存档的干净便携包 `dist/Colab-MiniMax-H3-Studio-Portable.zip`，解压后运行 `.\install.ps1` 并在界面右上角点击 **`+ 绑定 Google 账号`** 即可使用。
