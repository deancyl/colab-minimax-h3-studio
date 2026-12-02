# Changelog

All notable changes to **Colab MiniMax-H3 Studio** will be documented in this file.

## [0.1.0] - 2026-12-02

首个公开预览版本，打通 **Windows 独立桌面客户端 + Colab Notebook + AI Agent Skill** 全链路。

### Added
- **Windows 独立桌面工作室 (`desktop-studio/`)**
  - 原生无黑框启动（`run-gui.vbs` 纯 ASCII + Edge/Chrome `--app` 独立隔离 Profile + 系统托盘友好退出）。
  - **两阶段四维防漂移工作流**：5 秒清晰试镜（`balanced` 6 步）定妆选帧（支持跳过试镜直接上传定妆照）+ `Ref2VA` 四维锁连拍（`5s / 15s / 30s / 60s`）+ 本机 FFmpeg `0.042s` 首帧去重无缝拼接。
  - **Free / Pro 算力池硬隔离**：免费模式锁死 T4 绝不误扣 Pro CCU；Pro 模式支持 `L4 / T4 / A100 / G4 / H100` 及高 RAM，配备试镜 3 分钟自动停机与任务终态强制释放止损。
  - **多账号智能调度与自愈**：
    - 冷却感知账号排序（存活热机 > 未冷却空闲 > 冷却中垫底）。
    - 两两错峰 `1.5s` 竞速抢卡，同时抢到多余 T4 时互斥锁原子裁决并自动释放归还额度。
    - 非阻塞快胜唤醒（慢号超时自动降权，不拖慢胜出账号）。
    - 申请超时先探查领养（`adopt_runtime`），避免重复 `/assign` 触发自致 HTTP 412；真实 412 弹出用户确认框支持一键打断重试。
    - 轮询/上传/下载瞬断原地指数退避重试 + 幂等 `launch_code`（防止同一张 T4 重复拉起两个 14B 进程）。
    - Free T4 `720p` 长片自动切分为 5 秒微幕逐幕落盘，规避 ~100 分钟 VM 回收导致白跑。
  - **Google Drive 单网盘共享缓存与真断点续传**：
    - 全账号共用 1 份大空间 Google Drive 模型缓存（`ColabMiniMaxH3_Cache/{ckpts,jobs}`），按需增量下载（`FL2VA` 与 `Ref2VA` 互不拉取对方 14GB 权重）。
    - 启动前可选快速核验 HuggingFace ETag，仅权重更新时重下并通过 `PATCH` 原位覆写。
    - 真正字节级断点续传上传（HTTP 308 `bytes */<total>`）与 6 路并发 HTTP 206 分片位图断点下载。
    - L2 云端分幕断点备份与跨机/断网抢救恢复。
    - GCP 服务条款与 Drive API 启用内置浏览器一键跳转与就绪复检卡片。
    - 安全退出重启后完整记忆上次使用的 Drive 账号偏好与任务级落盘网盘绑定。
  - **零额外显存实时去噪预览**：挂钩 Wan2GP `AsyncStream`，支持 25 秒随心跳零开销回传与 8 秒限流手动抓帧。
  - 内置无个人数据 `vendor/colab-bridge` 引擎骨架与一键便携包导出脚本 `export-portable.ps1`。
- **Colab Notebooks (`notebooks/`)**
  - `MiniMax_H3_Visual_Studio.ipynb`：一键可视化四维连贯工作室。
  - `MiniMax_H3_Free_T4_GDrive.ipynb`：免费 T4 + Google Drive 缓存 + 原生滑窗长片脚本。
  - `MiniMax_H3_Pro_L4.ipynb`：Pro L4 / A100 高速版 + 自动防烧 CCU 停机。
- **AI Agent Skill (`skill/colab-minimax-h3/SKILL.md`)**
  - 沉淀经硬件实测的 T4 避坑铁律、四维锁提示词模板、预设对比表与标准 SOP。
- **自动化测试**：23 项完整单元测试覆盖多账号冲突、Free/Pro 隔离、412 领养、Drive 308/206 真断点续传、跨重启 Drive 偏好持久化与老任务断点续拍升级。
