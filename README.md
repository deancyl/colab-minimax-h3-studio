# Colab MiniMax-H3 Studio

[![Release](https://img.shields.io/badge/release-v0.8.5-blue.svg)](https://github.com/deancyl/colab-minimax-h3-studio/releases/tag/v0.8.5)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Google Colab T4/L4/A100](https://img.shields.io/badge/Colab-Free%20T4%20%7C%20Pro%20L4%2FA100-F9AB00.svg)](notebooks/)
[![Docs](https://img.shields.io/badge/Docs-Wiki%20%26%20Guides-informational.svg)](docs/wiki/Home.md)

**基于 Google Colab 的 MiniMax-H3 四维防漂移连贯长片工作室** — 一体化提供 **Windows 独立桌面客户端**、**Colab 一键运行 Notebook (`.ipynb`)** 与 **AI Agent Skill (`SKILL.md`)**。

全面支持 **Free T4（15.00 GiB / 12 GiB RAM）**、**Pro L4（24 GB · 方案 C 原生 X2-Detail VAE）** 与 **Pro A100（40 GB / 80 GB · 20B Pruned + 32B Q4 + Regenerate 2K）** 全硬件阶梯自适应；内置 **常驻 `--serve` NDJSON Worker 池（热复用提速 ~309×）**、**Pro 原子预登记防暗烧闭环**、**挂机模式（Goal-Loop 无人值守自动续传与持续守卡）**、**极简 3 张傻瓜最优场景卡片** 与 **Google Drive 单网盘三档分级缓存与实时进度回写**，彻底终结“5 秒抽卡、换机重下大模型、半夜断连白跑与 Pro 孤儿机暗烧”的痛点。

---

## 核心亮点

| 维度 | 能力说明 |
| :--- | :--- |
| **四维锁防漂移连拍 (`FL2VA` → `Ref2VA`)** | 第 1 步先拍 **5 秒试镜** / T2I 抽取 4 帧挑选定妆基准（或直接上传定妆照跳过试镜）；第 2 阶段自动切 `Ref2VA`，同时锁死 **① 上一幕末帧衔接 (`image_start`) + ② 原定妆图锁脸锁舞台 (`image_refs`) + ③ 整首 BGM 原生驱动 (`audio_guide="AS"`) + ④ 全局固定场景 (`scene_lock`)**，拍完由本机 FFmpeg 去重首帧 (`0.042s`) 无缝拼接，并提供极简模式 **3 张一键场景卡片**（⚡ 免费极速试拍 / 🎬 免费连贯长片 / 🏆 Pro 电影终稿）。 |
| **Free / Pro 硬隔离、MCP 精准分流与原子预登记防暗烧** | 免费模式仅显示并勾选 Free 账号、锁死 T4、**绝不误扣 Pro CCU**；优先拆解官方 Colab Remote MCP `ErrorInfo.reason`（精准区分 `NO_RUNTIMES` / `TOO_MANY_ACTIVE_RUNTIMES` / `QUOTA_EXCEEDED_USAGE_TIME` / `DENYLISTED`，并跳过 `eligible: false` 规格）。Pro 发起 `create_runtime()` 前先原子落盘 `pending: True` 预登记，GPU 探活通过后原地转正，明确拒绝（`401/412/invalid_hardware/quota/ineligible`）即刻清理，超时/取消/崩溃则保留以便释放流程精准停机止损；支持 `L4/G4/H100` 高内存自动归一化、A100 40G/80G 速率细分与 3 分钟热机宽限期复用。 |
| **常驻 Worker 池与桌面外壳/托盘闭环** | 内置线程安全 `--serve` 常驻 NDJSON Bridge Worker 池（连续 `list_accounts` 热复用提速 **~309×**）；加固 `pythonw.exe` 无黑框 stdio、`crash.log` 落盘、2 MB 有界日志、`SO_EXCLUSIVEADDRUSE` 端口探测；托盘直达 **「释放云端 GPU（止费）」** 与 **「退出程序（释放算力）」**；支持 GUI 账号解绑、OAuth 一键复制链接与旧版 `google-colab-cli < 0.8.1` 顶部提醒。 |
| **Google Drive 单盘全号共享缓存 + 真断点续传** | 全账号共用 **1 个大空间 Google Drive 账号** 存放模型权重与分幕备份（目录 `ColabMiniMaxH3_Cache/{ckpts,jobs}`），运行期通过一次性内存消费短效令牌（60 分钟有效期，读入内存立即删盘）注入任意 Colab 实例；上传支持 HTTP 308 字节级续传，下载支持 6 路 HTTP 206 Range 分片位图续传；支持启动前快速核验 HuggingFace ETag。 |
| **L2 云端分幕断点 + 安全实时预览** | 每幕拍完同步备份至 `ColabMiniMaxH3_Cache/jobs/<job_id>/<step>.mp4`，断网或换机自动抢救；支持 4 帧实时去噪预览轮播、5 档位双引擎 0-Pro-CCU 视觉导演与跨重启配置记忆。 |

---

## 系统架构

```mermaid
flowchart LR
    UI["Windows 独立桌面客户端<br/>Edge/Chrome App Mode + FastAPI"]
    JM["多账号编排引擎<br/>Free 两两竞速 / Pro 止损 / 412 领养"]
    DR[("共享 Google Drive 缓存<br/>ColabMiniMaxH3_Cache/{ckpts,jobs}<br/>HTTP 308 上传 / 206 分片下载")]
    C1["Colab VM (账号 A)<br/>Wan2GP HyperFlow INT8"]
    C2["Colab VM (账号 B/C/D)<br/>无缝接力 / 热机复用"]
    FF["本机 FFmpeg<br/>0.042s 去重无缝拼接"]

    UI <--> JM
    JM <-->|"一次性短效 Token"| DR
    JM -->|"上传脚本 / 心跳 / 预览"| C1
    JM -.->|"503/回收自动接力"| C2
    C1 <-->|"高速恢复权重 & L2 备份"| DR
    C2 <-->|"秒级接力复用权重"| DR
    C1 -->|"输出 act_XX.mp4"| FF
    C2 -->|"输出 act_XX.mp4"| FF
```

---

## 仓库目录导航（三种使用方式）

本仓库同时收录三种形态，按需选用：

| 目录 | 面向人群 | 特点与入口 |
| :--- | :--- | :--- |
| **[`desktop-studio/`](desktop-studio/)** | Windows 桌面重度用户（**最推荐**） | 独立无黑框桌面应用，内置常驻 `--serve` Worker 池、Pro 原子预登记防暗烧、Pro `SparseGP/SageGP` 注意力加速、挂机模式（Goal-Loop）、Pro L4/A100 专属引擎、0-CCU CPU 预热缓存、4B AI 导演、三关键帧二创与 FFmpeg 无缝合成。👉 [桌面端安装指南](desktop-studio/README.md) 或直接下载 [Release v0.8.3 便携包](https://github.com/deancyl/colab-minimax-h3-studio/releases/tag/v0.8.3) |
| **[`notebooks/`](notebooks/)** | 零本机安装 / 浏览器直接使用 | 3 份经实测的 Google Colab Notebook（可视化工作室版、免费 T4 GDrive 缓存版、Pro L4 高速版），点开即跑。👉 [Notebook 使用说明](notebooks/README.md) |
| **[`skill/colab-minimax-h3/`](skill/colab-minimax-h3/SKILL.md)** | Antigravity / Claude / 自动化 Agent 用户 | 标准化 `SKILL.md` 规范，可直接导入 AI 编程助手触发 `/colab-minimax-h3` 自动化出片流水线。 |

---

## 实测硬件与画质档位参考（Tesla T4 15.36GB / 12GiB RAM）

底层引擎强制锁定 `--profile 5 --attention sdpa --fp16`（实测禁用 `--profile 4 --preload` 与 `sol3` 防止 T4 爆内存/CUDA Graph 卡死）：

| 预设档位 | 分辨率 | 推理步数 | VAE 档位 | T4 资源峰值 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`speed`（极速档）** | `832x480` | `4 步` (1 Phase) | `lightvae_int8` | ~`4.3 GiB` RAM / `2.3 GB` VRAM | 快速试镜、动作草稿验证 |
| **`balanced`（均衡档 · 推荐）** | `832x480` | `6 步` (1 Phase) | `int8_convrot` | `5.2 GiB` RAM / `2.6 GB` VRAM | 清晰定妆、长片四维连拍主力档 |
| **`quality_480p`（长片高细档）** | `832x480` | `8 步` (1 Phase) | `int8_convrot` | `5.2 GiB` RAM / `2.6 GB` VRAM | HyperFlow 8 步高细节兼顾长片耗时 |
| **`quality`（原生 720p 两阶段）** | `1280x720` (`1280x704`) | `6+3 步` (2 Phases) | `int8_convrot` | `6.7 GiB` RAM / `5.5 GB` VRAM | 精品短片或 Pro L4/A100（Free T4 长片自动切 5s 微幕防回收） |

---

## 快速上手（Windows 桌面客户端）

### 方式 1：直接下载 Release 便携包（推荐）
1. 前往 [Releases](https://github.com/deancyl/colab-minimax-h3-studio/releases/tag/v0.8.3) 下载 `Colab-MiniMax-H3-Studio-v0.8.3-Windows-Portable.zip` 并解压到任意英文/无特殊字符路径。
2. 确认本机已安装 **Python 3.10+** 与 **FFmpeg**（如无 `ffmpeg`，安装脚本会提示）。
3. 右键或终端运行一键安装：
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
   ```
4. 双击 `run-gui.vbs` 无黑框启动（或运行 `.\create-shortcut.ps1 -AlsoDesktop` 创建桌面快捷方式）。
5. 点击界面右上角 **`+ 绑定 Google 账号`**，按指引绑定 1~N 个 Google 账号即可开拍！

### 方式 2：从源码运行
```powershell
git clone https://github.com/deancyl/colab-minimax-h3-studio.git
cd colab-minimax-h3-studio\desktop-studio
powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
wscript.exe run-gui.vbs
```

### 运行单元测试
```powershell
cd desktop-studio
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 完整 Wiki 文档

更深入的原理与排障手册已收录于 **[`docs/wiki/`](docs/wiki/Home.md)**（并同步提供 GitHub Wiki 源文档）：

- [🏠 Wiki 首页与组件选型](docs/wiki/Home.md)
- [🎬 四维防漂移连贯长片架构 (FL2VA → Ref2VA)](docs/wiki/Architecture-4D-Ref2VA.md)
- [⚡ 多账号算力池、错峰竞速与容灾接力](docs/wiki/Multi-Account-Pool-and-Failover.md)
- [☁️ Google Drive 共享缓存与真断点续传](docs/wiki/Google-Drive-Cache-and-Resume.md)
- [🚀 快速部署、便携外发与 Agent Skill 导入](docs/wiki/Quick-Start-and-Portable-Deploy.md)
- [🛠️ 常见报错排障与避坑指南 (FAQ)](docs/wiki/Troubleshooting-and-FAQ.md)

---

## 隐私与安全说明

- 所有 Google OAuth 令牌与账号信息仅保存在本机 `desktop-studio/data/`（已列入 `.gitignore`），**绝不上传任何第三方服务器**。
- 注入到 Colab VM 的 Drive 临时令牌均为 60 分钟短效 `access_token`，Worker 启动读入内存后**立即 `unlink()` 删盘**，且严格屏蔽日志与 `job.json` 落盘。
- 本项目仅调用 Google 官方 OAuth 与 Colab/Drive API，请合理遵守 Google Colab 服务条款，勿滥用免费算力。

## 致谢与许可

- 底层低显存推理引擎基于开源项目 [deepbeepmeep/Wan2GP](https://github.com/deepbeepmeep/Wan2GP) 与 **MiniMax-H3** 模型。
- 本仓库代码遵循 [MIT License](LICENSE) 开源。
