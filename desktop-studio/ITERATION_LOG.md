# Colab MiniMax-H3 Studio — 迭代日志 (ITERATION_LOG)

## 2026-12-03 · Pro 热卡宽限续拍 + 0 CCU CPU 预热网盘缓存 + 三关键帧桥接换主角二创

### 变更摘要
1. **Pro 完片后 3 分钟热卡宽限期（Warm-Lease Grace Period）(`src/job_manager.py`, `src/main.py`, `src/static/app.js`)**：
   - Pro 非挂机正常成片后保留运行时 `180s`（`pro_post_idle_stop_sec=180.0`），后台单调时钟看门狗到期自动停机止损，支持随时手动释放；
   - 新建 Pro 任务同账号同硬件时自动复用（或显式传 `reuse_warm_job_id`）跳过冷启下模型；前端完片卡片实时显示倒计时与「继续用此热机拍下一条」「立即释放热机止损」按钮。
2. **0 CCU 免费 CPU 预热 5TB Google Drive 缓存 (`src/remote_worker.py`, `src/job_manager.py`, `src/main.py`, `src/static/index.html`, `src/static/app.js`)**：
   - 新增 `--prewarm-drive-cache` 远端入口与 `POST /api/drive/prewarm` 接口，使用空闲 Free 账号纯 CPU（`gpu=None`，**0 CCU 消耗**）拉取目标 GPU/档位（如 A100 20B/32B Q4/X2-Detail）缺失权重并同步至共享 5TB Drive 后自动关机；左侧网盘面板新增「0 CCU 预热 5TB 缓存」按钮与进度提示。
3. **三关键帧桥接换主角二创模式（Keyframe-Bridge Remix）(`src/video_media.py`, `src/remote_worker.py`, `src/job_manager.py`, `src/main.py`, `src/static/index.html`, `src/static/app.js`)**：
   - `video_media.py` 新增 `extract_bridge_keyframes()` 从原视频抽取 3 张场景关键帧（`POST /api/remix/extract-frames`）；
   - 支持用户替换 1~3 张新主角帧，`remote_worker.py` 与 `job_manager.py` 按 `image_start` + `image_end` 驱动 MiniMax-H3 首尾帧分段桥接并重配原生立体声音画，最后无缝拼接输出。

### 验证结果
- 单元测试：**44/44 PASS**（原 38 项 + `tests/test_new_features.py` 新增 6 项端到端测试）。
- 静态检查与打包：`py_compile`、`node --check`、`export-portable.ps1` 全部 PASS。

---

## 2026-12-03 · 过夜挂机黑匣子根因修复与防雷同体验升级

### 变更摘要
1. **404 僵尸会话自动清理与轮换 (`src/job_manager.py`)**：Free/Pro 抢卡循环维护 `session_epochs`，遭遇 `404 / no longer active / sessionnotfound` 时立即调用 `stop_runtime` 清掉僵尸会话并轮换 `-e1` 新会话名，根治 182 轮空转。
2. **临时 HTTP `403` 降级冷却 + `401` 二次复检 (`src/job_manager.py`)**：将 `403` 归为 `forbidden_transient`（清旧会话 + 3 分钟冷却后自动回归），彻底防止健康账号被误踢出抢卡池。
3. **微切片三段式递进导演 & 放松 `Ref2VA` 过死姿态锁 (`src/job_manager.py`, `src/remote_worker.py`)**：新增 `_build_micro_act_action()` 对 12×5s 微幕自动注入 `Stage 1/3 Entry → Stage 2/3 Dynamic Peak → Stage 3/3 Flowing Transition` 递进引导并拉开 Seed 步长；`Ref2VA` 模板改为锁人/衣/景、释放身体姿态与运镜自然演进。
4. **前端 UX 升级 (`src/static/index.html`, `src/static/app.js?v=27`)**：12 微幕按「第 X 大幕 (1/3 · 2/3 · 3/3)」分组展示；新增 `#promptLintWarn` 防雷同提示词实时体检；顶部旧后台黄条新增「一键安全退出以重启」按钮。

### 验证结果
- 单元测试：**38/38 PASS**（含新增 `test_overnight_audit_404_rotation_403_cooldown_and_micro_progression`）。
- 静态检查与打包：`py_compile`、`node --check`、`export-portable.ps1` 全部 PASS。

---

## 2026-12-02 · 挂机模式（Goal-Loop）与长视频四重一致性保障

### 变更摘要
1. **Free / Pro 统一挂机模式 Goal-Loop (`src/job_manager.py`, `src/main.py`)**：
   - **Free 多号自动断电续传**：开启 `goal_mode` 后自动锁定 `persistent` 无限守卡策略；试镜完成支持 `goal_auto_anchor` 按清晰度+曝光评分自动锁定最佳锚点帧并复用热机直奔全片连拍；单幕遇 60 分钟回收/404/掉线自动记录自愈计数、清理残片并跨号断点接力直到完成；软件重启后未完成挂机任务自动标记 `auto_resume_pending=True`。
   - **Pro 持续算力守望与中断自愈 (`_run_pro_with_goal_watchdog`)**：突破 5 次短重试上限，遇 503/缺货持续按 `15s → 25s → 45s → 75s → 90s` 守望直到抢到目标 GPU；每轮抢卡前先做只读 `ccu-info` 探查并执行 **CCU 余额止损红线**（默认 `15 CCU`）与 **最长守望时长**（默认 `6h`）；中途断连先原地探活已付费热机，失联则安全释旧机并回到守望循环从断点续拍；全链路支持毫秒级手动打断并自动 `stop_runtime` 止损。
2. **长视频四重一致性引擎 (`src/video_media.py`, `src/remote_worker.py`, `src/job_manager.py`)**：
   - `score_frame_quality` + `select_best_anchor_frame`：基于 Pillow 拉普拉斯边缘方差与亮度分布自动评估候选帧清晰度。
   - `extract_best_tail_frame`：在上一幕最后 8 帧（~0.33s）中防糊防眨眼精选最清晰衔接帧作为 `image_start`，并输出精确 `cut_end_sec`（兼容 FFmpeg 8.x `-fps_mode passthrough`）。
   - 双参考锁脸（`image_refs = [anchor_ref, prev_mid_ref]`）：第 2+ 幕同时传入 `<Picture 1>`（全局定妆锚点）与 `<Picture 2>`（上一幕中段延续帧），长片跨号不漂移。
   - `merge_acts_seamless` 升级：按 `act_cut_ends` 精准裁尾去重 + 幕间音轨 `60ms` `acrossfade` 零爆音平滑过渡。
3. **前端挂机控制台与重启 10 秒倒计时自动续拍横幅 (`src/static/index.html`, `src/static/app.js?v=25`)**：
   - 左侧新增「🎯 挂机模式」设置卡片（主开关、试镜自动选帧、最长时长、Pro CCU 止损下限）；主监控区新增挂机状态条（守望轮次、自动自愈次数、一键「手动打断挂机」）；顶部新增重启断电恢复 10 秒倒计时横幅（支持立即续拍或取消）。

### 验证结果
- 单元测试：**37/37 PASS**（含深度审计 6 项加固回归测试 `test_goal_mode_audit_hardening_invariants` 与 `SSLEOFError` 瞬断自愈测试）。
- 静态检查与打包：`py_compile`、`node --check`（`app.js?v=26`）、`export-portable.ps1` 全部 PASS。

---

## 2026-12-02 · Pro L4 非大内存方案 C 四档升级 + 实战鲁棒性修复

### 变更摘要
1. **Pro L4 (24GB VRAM · Ada `sm_89` · 非大内存 ~53GB RAM) 方案 C 四档引擎 (`src/remote_worker.py`, `src/job_manager.py`, `src/static/app.js`, `src/static/index.html`)**：
   - `resolve_hardware_profile()` 取消 L4 硬锁 `preload_mb=12000`，统一升级为 `Profile 4 + Dynamic Preload`（错峰卸载编码器/主模型防非大内存 OOM + 自动吃满 22.5GB 显存）。
   - `resolve_runtime_plan()` 新增 Pro L4 专属四档策略（100% 复用现有 14B 缓存，不影响 Free T4 与 Pro A100）：
     - `speed`：14B HyperFlow 4步 + `4B TE` + `Sol VAE INT8` (4x解码) + `Sol-Attn (1.4)`。
     - `balanced`：14B HyperFlow 8步 + `4B TE` + `Sol VAE INT8` + `Sol-Attn (1.2)`（零新增下载）。
     - `quality_480p`（**方案 C 推荐甜点**）：14B HyperFlow 8步 + 原生 **`X2-Detail INT8 VAE` (`h3_vae*2`, 2.64 GB)** 潜空间直出 `1664×960` + `Sol-Attn (1.1)`（淘汰外挂 RealESRGAN 涂抹感，且免下 20B 权重）。
     - `quality`：14B HyperFlow 720p 两阶段 `6+3` 步 + `Qwen3-VL-32B Q4`（Profile 4 错峰卸载，若 `ram_gb < 28` 自动回退 `distilled_4b,lower_ram`）+ `Sol VAE INT8` + 纯 `sdpa`。
   - 前端 `app.js?v=24` 新增 `isL4Selection()`，基于 SSOT 元数据（`l4_label`/`l4_min_per_5s`/`l4_desc`）动态同步 L4 档位下拉、任务卡 `preset_label`、耗时与 CCU 预算。
2. **Pro 503 5 次退避重试与孤儿机领养 (`src/job_manager.py`, `src/static/app.js`)**：
   - Pro 分配遇 503/超时先 `adopt_runtime` 防重复开卡暗烧 CCU，未领养到后按 `8s → 12s → 18s → 25s` 自动最多 5 次尝试；修正大白话日志按真实 `accelerator=A100/L4/T4` 翻译。
3. **混合冲突精细并行与 Drive 回写实时进度日志 (`src/main.py`, `src/job_manager.py`, `src/remote_worker.py`, `src/static/app.js`)**：
   - 当本地任务账号不重叠、仅目标账号挂有网页端旧 Colab 实例时，支持一键「仅释放重叠网页端实例，并与现有任务并行启动」，不动正在跑的 Free 任务。
   - Drive 模型回写改为后台异步 + 每 12s 轮询上报实时进度（文件序号、已传/总 GB、MB/s、ETA）并保活会话。
4. **多行/空行提示词防拒收与错误日志直通 (`src/remote_worker.py`, `src/static/app.js`)**：
   - 自动将提示词换行折叠为空格并显式设置 `multi_prompts_gen_type="FG"`，彻底杜绝空行触发 Wan2GP `'PG'` 拆任务退出码 1；前端错误行优先直通并提取 `[ERROR]`，杜绝被进度正则吞字。

### 后续开发计划 (Roadmap)
- **0 CCU 免费 CPU 预热网盘缓存**：在启动 Pro GPU（尤其首次跑 A100 20B / 32B Q4 新权重）前，提供可选的免费 CPU 运行时前置搬运阶段，直接从 HuggingFace 将缺失权重下载并写入 5TB Google Drive，避免在付费 GPU 上空耗 CCU 下载与回写。

---

## 2026-12-02 · Pro A100 40GB / 80GB 精细自适应引擎与四档画质升级

### 变更摘要
1. **A100 40GB vs 80GB 精细硬件自适应 (`src/remote_worker.py`)**：
   - `resolve_hardware_profile()` 拆分 `device_tier`（`a100_40g` / `a100_80g` / `l4_24g` / `t4_16g`），A100 全面移除死板 `--preload 24000` 改为 `preload_mb=0` + `video_preload_mode="dynamic"`（启用 Wan2GP/mmgp 原生 Dynamic Preload，按真实激活峰值动态填满安全显存防 OOM）。
   - 新增联合规划器 `resolve_runtime_plan()`，保持 **Free T4 / Pro L4 零回归**，为 Pro A100 落地四档分层策略：
     - `speed`（极速草稿）：14B HyperFlow 4步 + `distilled_4b` + `sol_int8` VAE + `Sol-Attn (Tau 1.4)` + `Profile 1` 全常驻。
     - `balanced`（均衡主力）：14B HyperFlow 8步 + `Qwen3-VL-32B GGUF Q4_K_M` + `sol_int8` VAE + `Sol-Attn (Tau 1.2)` + `Profile 1` 全常驻。
     - `quality_480p`（高清甜点 · 推荐）：**20B Pruned PDD 8步** + `Qwen3-VL-32B Q4` + 原生 **`MiniMax-H3 X2-Detail VAE` (`h3_vae*2`)** 潜空间直出 `1664×960`（关闭外部 RealESRGAN 二次重编）；40GB 走 `Profile 3 + X2 INT8`，80GB 解锁 `Profile 1 + X2 BF16`。
     - `quality`（电影极致）：**20B Pruned** + 官方两阶段 **Regenerate 2K IC (`8+3` 步, `1280×720`)** + `Qwen3-VL-32B Q4` + `SDPA` 全密集零稀疏损失；40GB 走 `Profile 3 + sol_int8`，80GB 解锁 `Profile 1 + 完整 BF16 VAE`。
   - 40GB/80GB 统一 `transformer_quantization="int8"` 共享 1 份 5TB Drive 主权重缓存，严格禁用 `nvfp4`，启动前探查 `triton` 不可用时自动无感降级 `sdpa`。
2. **试镜与正片同骨干复用 (`src/job_manager.py`, `src/remote_worker.py`)**：
   - `spec.json` 透传 `is_audition`、`target_preset_key`、`target_gpu`；当 A100 正片选 20B 档位时，试镜自动复用 20B Pruned PDD (480p) 骨干，杜绝同机先下 14B 再下 20B 白烧 CCU。
3. **Google Drive 缓存精准过滤 (`src/remote_worker.py`)**：
   - 升级 `_should_restore_for_task()`，严格隔离 14B / 20B / PDD / 32B Q4 / X2-Detail INT8 vs BF16 / 常规 VAE / Regenerate LoRA，防止共用 5TB Drive 时跨任务误拉无关大权重。
4. **前端 A100 文案与 CCU 预算双显 (`src/static/app.js`, `src/static/index.html`)**：
   - 升级 `app.js?v=20`，基于 `/api/presets` SSOT 元数据在切换到 Pro A100 时动态切换档位文案，并在 `#etaBadge` 实时展示预计耗时 + 热机参考 CCU 消耗区间 + 引擎策略摘要 + 同骨干试镜复用提示。

### 验证结果
- 单元测试：`28/28 PASS`（含新增 `test_pro_a100_40g_vs_80g_adaptive_plan_and_drive_filter` 与更新后的 `test_resolve_hardware_profile_matrix`）。
- 静态检查：`py_compile` 全量源码 PASS，`node --check src/static/app.js` PASS。
- 便携包：`export-portable.ps1` 重建 `dist/Colab-MiniMax-H3-Studio-Portable.zip` PASS。
