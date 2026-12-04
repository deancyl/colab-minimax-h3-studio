# Changelog

All notable changes to **Colab MiniMax-H3 Studio** will be documented in this file.

## [0.3.0] - 2026-12-04

重磅功能与稳定性迭代：**0-CCU 免费 CPU 预热 5TB 缓存**、**0-CCU 无审查 4B AI 导演与 PW 四拍工作流**、**三关键帧桥接二创 (Remix)**、**Pro 热卡宽限续拍 (Warm-Lease)**、**工作台 UI/UX 全面重构** 与 **Windows `[WinError 5]` 多层韧性修复**。

### Added
- **⚡ 0-CCU 免费 CPU 预热 5TB Google Drive 缓存 (`--prewarm-drive-cache`, `POST /api/drive/prewarm`)**：
  - 自动调度空闲 Free 账号纯 CPU（`0 CCU` 消耗）将目标 GPU/画质档位（如 A100 `20B Pruned` / `32B Q4` / `X2-Detail`、L4 `X2-Detail INT8`、T4 `14B + 4B TE`）全部缺失权重拉取并写入共享 Google Drive 后自动停机，彻底避免在付费 GPU 上空烧 CCU 下载模型。
  - 校准全部 15 条 `DeepBeepMeep/MiniMax-H3` HuggingFace 仓库路径，并覆盖 `FL2VA` 与 `Ref2VA` 所需 VAE/骨干。
- **🎬 0-CCU 免费 CPU 无审查 4B AI 导演 (`Qwen3-4B-Instruct-2507-abliterated`) & `PW` 四拍叙事工作流**：
  - 支持在免费 CPU 上由 4B 导演模型将创意拆解为电影叙事 **4 拍递进动作（`PW`）** 与微切片递进提示词（`Stage 1/3 Entry → Stage 2/3 Dynamic Peak → Stage 3/3 Flowing Transition`），杜绝长镜头重复动作。
  - 修复 `15s` 任务错误复制 4 幕、防雷同提示词实时体检（`#promptLintWarn`）与直观节拍时间轴 UI。
- **🎭 三关键帧桥接换主角二创 (`Remix · FL2VA`)**：
  - 支持上传参考视频自动抽取 3 张关键帧（`10% / 50% / 90%`），替换 1~3 张主角帧后通过 `image_start + image_end` 首尾帧桥接并重配原生立体声音画无缝拼接。
- **🔥 Pro 完片后 3 分钟热卡宽限期 (`Warm-Lease`)**：
  - Pro 正常出片后默认保留热机 `180s`（单调时钟看门狗到期自动停机止损），支持同账号同硬件一键续拍跳过冷启与下模型，或随时手动「立即释放热机止损」。
- **🎨 桌面工作室 UI/UX 全面重构 (`app.js?v=30`)**：
  - 精简侧边栏、新增剧本/导演/二创标签页工作台、优化大白话状态翻译与一键安全退出重启提示。

### Changed & Fixed
- **🛡️ Windows `[WinError 5] 拒绝访问。` 多层容错加固**：
  - 在 `ColabBridgeAdapter._call` 为 `subprocess.run` 与只读/幂等 RPC 增加 Windows `PermissionError` / `WinError 5` / `WinError 32` 退避重试；在 `bridge_worker_cli.py` 运行期为 `storage.atomic_write_bytes` 与 Drive 下载替换注入重试保护。
  - 将 `WinError 5/32`、`PermissionError`、`拒绝访问`、`RPC_PROCESS_ERROR` 纳入 `_is_failover_error`，云端轮询遇瞬间文件锁争用时原地重连而不丢弃热机；挂机重试改用渐进退避 `(2, 4, 6, 10, 15, 20, 30)` 秒。
- **🔄 过夜挂机稳定性修复**：
  - 修复 `404` 僵尸会话自动清理与 `session_epochs` 轮换（`-e1`）、`403` 临时 3 分钟冷却不误踢健康账号、`401` 二次复检防误踢，以及 `sync_drive_cache_upload` 瞬断重试与活跃 PID 领养。
- 自动化测试扩展至 **64 项全通过**。

---

## [0.2.0] - 2026-12-03

重磅升级版本：**挂机模式（Goal-Loop）**、**Pro A100 (40GB/80GB) 与 Pro L4 非大内存方案 C 四档自适应引擎**、**长视频四重一致性保障** 与 **全链路实战鲁棒性加固**。

### Added
- **🎯 挂机模式（Goal-Loop · 无人值守自动续传与守卡）**：
  - **Free 多号自动断电续传**：开启挂机后自动启用 `persistent` 无限守卡策略，支持试镜完成后基于拉普拉斯锐度 + 曝光评分自动优选最清晰锚点帧并复用热机直奔全片连拍；单幕遇 60 分钟回收 / 404 / `SSLEOFError` 等瞬断自动自愈并跨号接力，支持最长守望时长门禁与真实守望轮次统计。
  - **Pro 持续算力守望与中断自愈**：突破 5 次短重试上限，遇 A100/L4 短期 503 缺货时按 `15s → 25s → 45s → 75s → 90s` 持续守望（每轮先做 `adopt_runtime` 防孤儿付费机）；内置 **CCU 余额止损红线**（默认 `15 CCU`）与确定性报错快速止损（绝不空烧 CCU）；中途断连先原地探活热机，失联则安全释旧机并回到守望循环断点续拍；全链路支持一键 **「手动打断挂机」** 并秒级释放付费卡。
  - **断电/重启 10 秒自动续拍横幅**：软件重启检测到未完成挂机任务（含试镜刚完的 `awaiting_anchor` 状态）时，顶部弹出 10 秒倒计时自动续拍横幅（支持立即续拍或取消），并完整保留原任务的账号池、挂机开关、CCU 止损线与绑定网盘。
- **🚀 Pro A100 (40GB / 80GB) 四档自适应引擎**：
  - 全面移除死板 `--preload 24000`，升级 `mmgp` 原生 **Dynamic Preload**（`preload_mb=0`, `video_preload_mode="dynamic"`）。
  - 14B/20B 分层骨干：`speed`/`balanced` 走 14B HyperFlow + `Sol VAE` + `Sol-Attn` + `Profile 1` 全常驻；`quality_480p` 升级 **20B Pruned PDD 8步 + Qwen3-VL-32B Q4 + 原生 `X2-Detail VAE` (`h3_vae*2`) 直出 `1664×960`**（40G INT8 / 80G BF16）；`quality` 升级 **20B Pruned 720p 两阶段 Regenerate 2K IC (`8+3` 步) + 32B Q4 + 纯 SDPA**。
  - 支持试镜与正片同骨干复用（省双倍下载）及 Drive 精准权重隔离过滤，实时展示参考 CCU 预算区间。
- **⚡ Pro L4 (24GB VRAM · Ada `sm_89` · 非大内存) 方案 C 四档引擎**：
  - 移除硬锁 `--preload 12000`，统一采用 **`Profile 4 + Dynamic Preload`** 错峰卸载防非大内存 OOM。
  - `speed`（14B 4步 + Sol VAE/Attn）、`balanced`（14B 8步 + Sol VAE/Attn 零新增下载）、`quality_480p`（**方案 C：14B 8步 + 原生 `X2-Detail INT8 VAE` 直出 `1664×960`**，仅 +2.64 GB 缓存彻底淘汰外挂 RealESRGAN 涂抹感）、`quality`（14B 720p 两阶段 `6+3` + 32B Q4 错峰卸载 + Sol VAE + 纯 SDPA，低内存 `<28GB` 自动回退 4B TE）。
- **🎬 长视频四重一致性保障**：
  - 新增 `score_frame_quality()` 与 `select_best_anchor_frame()` 自动评选最清晰定妆帧；
  - 新增 `extract_best_tail_frame()` 在上一幕最后 8 帧中防糊防眨眼精选衔接帧并返回精准裁尾时间戳（兼容 FFmpeg 8.x `-fps_mode passthrough`）；
  - 第 2+ 幕启用 **双参考锁脸（`<Picture 1>` 全局定妆照 + `<Picture 2>` 上幕中段延续帧）**；
  - `merge_acts_seamless()` 支持按精选尾帧精准裁切 + 幕间音轨 `60ms` `acrossfade` 零爆音平滑过渡。
- **🛡️ 调度、网盘与交互全面升级**：
  - **Free 查后再抢串行策略**：先只读 `GET /tun/m/ccu-info` 判资格与余额，确认空闲后激进串行抢卡（`max_in_flight=1`）。
  - **Drive 三档容量分级保护**：`>=60GB` 完整模型缓存 + 断点、`5..60GB` 轻量分幕断点模式（保护 15GB 免费网盘）、`<5GB` 显式提示空间不足；互补式三向断点续拍 + 损坏分幕自动从 Drive 自愈。
  - **Drive 模型回写异步实时进度日志**：每 12 秒上报文件序号、已传/总 GB、实时 MB/s 与 ETA 并天然保活会话。
  - **全局防冲突二次确认 + 混合冲突一键并行**：本地任务不重叠、仅目标账号挂有网页端旧实例时，支持一键「仅释放重叠网页端实例，并与现有任务并行启动」。
  - **大白话增量可复制日志 & 5 阶段可视化进度条**：不打断文本选中与上翻阅读；修复错误日志被进度正则吞字、修复多行/空行提示词触发 Wan2GP `multi_prompts_gen_type='PG'` 报错。

### Changed & Fixed
- Pro 503 默认重试提升至 5 次（`8s → 12s → 18s → 25s`）并在每次 503 前先做 `adopt_runtime` 校验。
- 全量纳入 `SSLError / SSLEOFError / UNEXPECTED_EOF_WHILE_READING / IncompleteRead / RemoteDisconnected / No space left` 瞬断识别，轮询层直接原地重连不影响云端生成。
- 自动化测试由 23 项扩展至 **37 项全通过**。

---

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
