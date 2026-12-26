# Colab MiniMax-H3 Studio — 迭代日志 (ITERATION_LOG)

## 2026-12-27 · v0.8.6 前后端单一真相源 (SSOT)、WebUI P0-P2 全量修复与 Free T4 SparseGP 实测收口

### 变更摘要
1. **后端配置契约单一真相源 (`src/main.py`, `src/job_manager.py`, `src/jm_pipeline.py`)**：
   - 重构 `_build_gpu_preset_matrix()` 直接复用 `remote_worker.resolve_runtime_plan()` 输出 4 桶（`free_t4`/`pro_l4`/`pro_a100_40g`/`pro_a100_80g`）真实步数、阶段数、`steps2`、`upscale_mode`（Free T4 `post_2x` vs Pro `native_x2_vae`）、`*_label`/`*_desc` 与 `est_min_per_5s`；顶层新增 `gpu_tier_routing`（修正 `G4` 与 `A100:high_mem` 归入 `pro_a100_80g`）。
   - 统一默认值分裂：`lint`/`autofix`/`byo-pack`/`vision-suggest` 的 `pacing_mode` 统一默认为 `narrative`；`jm_pipeline.py` 的 `use_storyboard` fallback 统一为 `False`。
   - 新增 4 个可选高级推理参数透传（默认 `None` 向后兼容）：`first_block_cache_threshold`、`h3_reference_compression`（映射 `spec["ref_compression"]`）、`use_32b_te`、`lock_single_model`。
   - 新增 `tests/test_config_contract_ssot.py`（4/4 OK）。
2. **WebUI 易用性 P0/P1/P2 全量修复 (`src/static/*`)**：
   - 消费 `/api/presets` 的 `gpu_preset_matrix` 与 `gpu_tier_routing` 作为 SSOT（保留同步兜底），修复 `G4`/`A100+high_mem` 路由及步数/原生 X2 VAE 文案漂移。
   - **6 项 P0 清零**：`#btnSingleBeatExpand` 改展开内联 `#aiDirectorDrawer`（消除幽灵导演 Tab）；参考图全链路统一 `getSelectedRefFilesSSOT()`（修复 `#btnSkipAudition` 状态漂移）；`submitRemixJob()` 复用 `compatMode`/`compute_mode`/`gpu`（`hybrid` 强锁 `T4`）；`#btnFinalUpgradeHq` 校验 `quality_480p` 支持性并 Toast 引导；解耦 `#simpleAutoFinishCheck` 与 `persistent` 死磕挂机（新增 `#simpleWaitPolicySelect`）；窄屏保留 `#btnAddAccount` 并在空态内置绑号按钮。
   - **P1/P2**：场景卡联动高亮、节奏卡不强改时长、无 Pro 账号点终稿卡展开引导、历史记录拆分「查看」与「载入配置」、极简模式保留 `#simpleEtaHint`/`#etaBadge`、全局 `#h3ToastHost`、移除隐藏 `#readinessBar` 2.5s 轮询并修 `hybrid` 账号过滤、`storyboard_grid.js` 局部增量更新+换图 loading、4 帧轮播悬停暂停/大图弹窗/`onerror`、AI 分镜 JSON 导入改 `<dialog><textarea>`、CSS 合并去重与 `1440px` 3 栏阈值微调。
   - 新增 `tests/test_webui_p0_p1.py`（9/9 OK），修复 `tests/test_new_features.py` 版本号硬编码断言（改为正则 `r'/static/app\.js\?v=\d+'`）。
3. **远端执行器 SOTA 安全升级与 T4 `sm_75` 长序列闭环实测 (`src/remote_worker.py`)**：
   - 新增 `_detect_wan2gp_capabilities()`、`_safe_int()` / `_coerce_bool()`（修复字符串 `"false"` 误判 `True` 及异常 `sm_major` 报错）并加固 `use_32b_te`、`ref_compression`、`skip_steps_cache_type` 门禁。
   - 在 Colab Free `Tesla T4`（`14913 MiB`, `sm_75`, PyTorch `2.14.1+cu130`, Triton `3.8.0`）对 `sparsegp==1.2.2` (`sol3_attention`) 与 `SDPA` 完成 `N=1024..16384`、`gaussian`/`structured_local`、`tau=1.9/2.5/3.5` 共 **24 组**闭环实测：全部 `0.060×–0.195×`（比 `SDPA` 慢 **5.1×–16.5×**）且峰值显存多占 **+56%～+195%**。据此将 Free T4 `SparseGP` 默认设为**关闭**（`disabled_by_default(t4_sm75_bench_slower_than_sdpa)`），仅保留 `H3_ENABLE_T4_SPARSEGP=1` 实验开关与探活回退保护。
   - 新增 `tests/test_sota_worker_upgrades.py`（7/7 OK）；全量回归 **197/197 通过**，临时只读 `/api/health` 与 `/api/presets` 探针 `200 OK`，Colab 测试实例已停机归零。

---

## 2026-12-24 · v0.8.5 只读自查复核全量修复（P0 安全与超时 / P1 核心收口与缓存清理 / P2 拆分与卫生）

### 变更摘要
1. **P0 安全、防漏停计费与子进程超时加固**：
   - 收紧 `.gitignore`（忽略 `config/*`、`.env`、`.env.*`、`*.key`、`*.pem`、`credentials.json`、`secrets/`，保留 `!config/config.example.json`），解除 `config/config.json` Git 跟踪并新增真实默认字段脱敏模板 `config/config.example.json`；同步修改 `export-portable.ps1` 改打 `config.example.json`，防止便携包带出本机配置。
   - 修复 `src/core/bridge_adapter.py` 官方 MCP 路径 `stop_runtime(stop_all_for_account=True)` 静默吞掉 `list_runtimes()` 异常的问题：可回退 `ColabMCPError` 自动回退 CLI 释放，其他异常显式抛出 `MCP_STOP_ALL_INCOMPLETE`，杜绝假阳性 `ok: True` 导致漏停计费实例。
   - 为 `src/remote_worker.py` 全部 8 处无超时 `subprocess` / `proc.wait()` 补齐超时（`git clone` `180s`、`pip CORE_PACKAGES` `600s`、`spandrel` `180s`、`llama-cpp`/`transformers` `300s`、`proc.wait(timeout=60)` 超时后 `terminate → kill` 并写 `WGP_WAIT_TIMEOUT`），4 处 `text=True` 统一改为二进制 + `_decode_bytes()` 降级解码；修复 Drive 缓存上传异常静默吞没（记录 `drive_upload_errors`）；同步补齐 `scripts/bench_attention_ab.py`（2 处）及测试脚本（10 处）子进程超时。
   - 新增 `tests/test_self_audit_p0.py`（6 项静态与行为守卫，TDD 红灯 → 绿灯）。
2. **P1 `src/core/` 收口与安全缓存清理**：
   - 将 `bridge_adapter.py` 与 `bridge_worker_cli.py` 迁入 `src/core/`，原路径保留 `sys.modules` 兼容垫片，兼顾既有测试与 `export-portable.ps1` 自闭环打包。
   - 新增 `scripts/clean_edge_cache.ps1`（默认 Dry-Run，Edge 运行检测，白名单清理可再生缓存、绝不动登录态与 `data/jobs/`）；本机实测 `-Apply` 安全释放 `426.43 MB`（187 个文件）。
3. **P2 最小风险拆分与代码卫生**：
   - 清理 `src/jm_*.py` 与 `src/job_manager.py` 拆分遗留未使用顶层导入（补回 `jm_pro_runtime.py` 被 `except Exception: pass` 掩盖的 `datetime, timezone`）。
   - 为前端 `app.js:apiJson` 与 `workbench_ux.js:apiJsonSafe` 增加 `AbortController` 默认 `120s` 超时守卫。
   - 拆分 `src/jm_aux_jobs.py`（2,097L → 22L）为 `src/jm_prewarm.py` + `src/jm_director.py`；从 `src/static/app.js` 抽出 `src/static/storyboard_grid.js`；拆分 `tests/test_gui_app.py`（3,637L → 1,167L）为 `test_drive_resumable.py` + `test_pro_adaptive.py`；保持 `src/remote_worker.py` 单文件远端上传契约不变。
   - 验证：`py_compile` + `node --check` 全过，单元测试 **`177/177 OK`**，便携包冒烟核验不含 `config/config.json`。

---

## 2026-12-22 · 借鉴 `ComfyUI-Banzhang-All` 高价值思路独立落地与 Colab 真机闭环

### 变更摘要
1. **源码实证对照与边界收口（零 GPL 传染）**：
   - 对照 `banzhangcaptain/ComfyUI-Banzhang-All` (`v2.2.6`) 与上游 `deepbeepmeep/Wan2GP` (`v22.02`, `mmgp 5.3.0`)：暂缓入侵主链路实现「动态前缀 Mask」（上游 `constants.py:L132-134` 明文 `H3_CONTROL_LATENT_CONTINUATION = False`）与「`TAEH3` 预览」（上游 `wgp.py:L9973-10021` 默认预览已是零 GPU/零显存纯 NumPy RGB 投影）。
2. **中文参考标签自动纠偏 (`src/remote_worker.py`, `src/prompt_engine.py`)**：
   - 在 `remote_worker.py` 新增 SSOT `normalize_h3_ref_tags()`，支持 `<图片1>`/`<图 01>`/`<图像3>`/`<视频1>`/`<音频2>` 及全角 `＜...＞` 幂等转为 `<Picture N>`/`<Video N>`/`<Audio N>`；`prompt_engine.py` 同步接入 `W_CN_REF_TAG` lint 警告与 `auto_fix_prompts()` 自动修复；`guard_prompt_text()` 与 `build_wan2gp_task()` 全分支兜底纠偏。
3. **`17k+5` 帧栅格对齐与 `17k+1` overlap 守护 (`src/remote_worker.py`, `src/jm_pipeline.py`, `src/jm_aux_jobs.py`)**：
   - 新增 `align_h3_frames()`（默认 `ceil` 对齐 Wan2GP `frame_scheduler.py`：`121→124`, `240→243`, `360→362`）与 `align_h3_overlap()`（`17k+1`）；`build_wan2gp_task()` 发送端与 `jm_pipeline.py` BGM 切片时间计算统一对齐，保留 `DURATION_MAP`/`PACING_MODES` 原契约不破坏既有单测；修正 `jm_aux_jobs.py` 中两处 `121` → `124`。
4. **Wan2GP 原生加速开关与真机崩溃护栏 (`src/remote_worker.py`)**：
   - 接入原生 `first_block_cache`（默认关，仅 Pro 非蒸馏多步如 A100 80G 18 步终稿允许合法阈值 `0.06..0.14`）与 `h3_reference_compression`（CodecOPSD：`off`/`on`/`strong`；支持环境变量 `H3_FBC_THRESHOLD` / `H3_REF_COMPRESSION`）。
   - **Colab 真机闭环实测（Pro 测试账号 / `Tesla T4 15 GiB, 12.7 GB RAM`，消耗 `0.4215 CCU`，已停机双重核验 `assignments_count: 0`）**：
     - `off` 基线组（传入 `121` 帧 + 中文 `<图片1>`）：成功对齐发送 `video_length=124` 与 `<Picture 1>`，`WanGP v22.02` 实际输出 **124 帧** MP4（`832×480 @ 24fps = 5.167s`，去噪 `485s` / 总耗时 `832.06s` / 峰值显存 `3.11 GiB`）。
     - `on` 实验组（`h3_reference_compression="on"`）：真机触发 **`NotImplementedError` (`shared/attention_kit.py:L1934`: `lora_rows needs projections that mmgp computes by ranges of rows (offload.linear_rows_supported)`)**，且 CodecOPSD LoRA 额外占 `>510 MB` RAM 导致 `transformer` 可 Pin 内存从 `3342 MB` 跌至 `513 MB`；实测静态测试图裁掉 `98%` 参考 token（`9/390` kept）。据此立即收紧护栏：**`h3_reference_compression` 仅允许 `Pro` + `sm_major >= 8` + `vram_gb >= 20.0`（排除 T4）**。
     - `a100_80g` `first_block_cache` 契约已在 Colab 环境验证通过（`video_length=124`, `skip_steps_cache_type="first_block"`, `threshold=0.08`）。
5. **TDD 与回归验证**：
   - 新增 `tests/test_h3_ideas_enhancements.py`（7 项测试，见证红灯 → 绿灯），全量回归 **`171/171 OK` (`97.032s`)**；补齐 T4 `ref_compression` 拒写护栏红灯 → 绿灯回归通过。

---

## 2026-12-20 · Pro 专属注意力加速（SparseGP v1.2.2 + SageGP v1.0.6）与 T4/L4 实证闭环

### 变更摘要
1. **Free T4 / Pro L4 云端实测结论（基于 `deepbeepmeep/Wan2GP` `mmgp 5.2.0` + Colab `cu130` / `triton 3.8.0`）**：
   - **Free T4 (`sm_75`, `fp16`)**：PyPI `sageattention 1.0.6` 在 Triton 3.8.0 编译报错 `PassManager::run failed`；`sol3` 比 `sdpa` 慢 **6.2×～10.0×**。生产保持严格锁定 `sdpa`，零改动、零额外下载。
   - **Pro L4 (`sm_89`, `bf16`)**：安装 Wan2GP 官方预编译包 `SparseGP v1.2.2`（9.64 MB）+ `SageGP v1.0.6`（37.48 MB，Linux `cu130`）后，`sol_classic` 注意力层由纯 Triton **`2.02×～2.37×`** 升级至 `packed CUDA` **`3.68×～4.65×`**（聚类余弦 `0.9993`）；`sage2`（稠密无稀疏误差，随机噪声余弦 `0.9992` 且兼容 `head_dim=64` 音频注意力）相对 `sdpa` 提速 **`1.53×～1.69×`**。
2. **Pro 预编译 Wheel 按需安装与 `sage2` 数值自检 (`src/remote_worker.py`)**：
   - 新增固定版本常量 `PRO_SPARSEGP_WHEEL_URL` / `PRO_SAGEGP_WHEEL_URL`、平台守卫 `_is_sagegp_platform_compatible()`（校验 `linux` + `torch>=2.10` + `cuda 13.x` + `sm>=8`）、1 秒数值自检 `_probe_sage2_numeric()`（校验 `isfinite` + `cosine_sim > 0.99`）与容错安装器 `_ensure_pro_attn_wheels()`（失败静默降级不阻断生成）。
   - `resolve_runtime_plan()` 与 `build_wan2gp_task()` 新增 `sage2_available: bool = False`：仅在 Pro L4 与 A100 40G 的 `quality` 两阶段档位自检通过时将 `attention_mode` 切换为 `"sage2"`（保持 `attention_override=""` 零破坏旧契约）；A100 80G 非蒸馏 18 步终稿与 Free T4 严格锁定 `"sdpa"`。
   - 调整启动顺序为 `_ensure_wan2gp()` → `_ensure_pro_attn_wheels()` → `resolve_runtime_plan(..., sage2_available=...)` → `_write_wgp_config()`，确保首轮 Pro 启动即享完整加速。
3. **测速脚本同步 (`scripts/bench_attention_ab.py`) & TDD 单测 (`tests/test_pro_attention_accel.py`)**：
   - 测速脚本新增 `--install-pro-wheels` 与 `sol_classic_packed` 探测；新增 6 项零 GPU 单测并见证红灯（6/6 ERROR）→ 绿灯（13/13 PASS），叠加 `test_audit_fixes` + `test_pro_pending_registration` + `test_v080_core_and_ux`（36/36 PASS）及 `test_gui_app` 4 项硬件/规划契约测试（4/4 PASS）。

---

## 2026-12-18 · v0.8.2 `/ponytail-audit` 全量 12 项缺陷修复与防回归加固

### 变更摘要
1. **前端所见即所行修复 (`src/static/app.js`, `src/static/workbench_ux.js`)**：
   - 修复顶部 3 张「傻瓜最优场景预设」卡点击不切时长/画质的缺陷：按严格顺序先切 `compute_mode`（触发 `syncPresetOptionLabels` 重建选项），再选中 `input[name="duration_sec"]` 单选框（15s/60s），最后按真实 `PRESET_MAP` 键（`speed` / `balanced` / `quality` / `quality_480p`）切换 `#presetSelect` 并刷新极简摘要。
   - 修复极简模式顶栏 `#simpleConfigSummary` 永远显示「均衡画质」的缺陷：改为读取 `#presetSelect` 并绑定 `change` 监听，映射表对齐全部 5 个真实画质档位。
2. **Pro 止费防暗烧与挂机自愈闭环 (`src/jm_pro_runtime.py`, `src/main.py`)**：
   - 多 Pro 账号切号前：当 `create_runtime()` 已成功（`sess_may_be_live=True`）或遭遇客户端超时/断连（`RPC_TIMEOUT`/`timed out`/`connection reset`）且存在下一候选账号时，立即调用 `_release_failed_pro_session()` 释放前一个异常账号，杜绝切号期间暗烧 CCU；同时保留 Google 服务端明确拒绝（`503 Service Unavailable`）不发多余停机请求的契约。
   - Pro 挂机守望外层异常分类收窄为 `401`/`need_auth`/`invalid_grant`，使运行时级 `403` 正确落入 `pro_session_epochs[acct] += 1` 自愈重连分支。
   - 右下角托盘「释放云端 GPU（止费）」提取 `_job_needs_gpu_release()`：覆盖 `touched_pro_sessions`（含 `pending: True`）并对 `warm_lease: None` 做安全类型守卫；托盘退出先 `icon.stop()` 再后台优雅停机（最长等待 8s），避免网络慢时托盘菜单假死。
3. **底层运行与账号管理稳健 (`src/bridge_adapter.py`, `src/main.py`, `install.ps1`, `run.ps1`)**：
   - `_PersistentBridgeWorkerPool` 增加 `_spawning` 锁内占位计数与 `try/finally` 释放，杜绝并发请求突破 `max_workers` 上限。
   - `POST /api/accounts/remove` 增加活跃任务（`running`/`waiting_gpu`/`pending`）409 拦截；解绑成功后自动清理 `adapter._mcp_token_cache` / `_mcp_specs_cache` / `_account_quota_projects` 与 `drive_cache_account` / `drive_cache_preferred` 残留引用。
   - 修复 `_build_gpu_preset_matrix()` 无效键 `"fast"` -> `"speed"` 并从 `resolution` 正确解析 `width`/`height`；`api_config()` 直接复用 `api_presets()` 消除 22 行重复代码。
   - `install.ps1` 与 `run.ps1` 便携依赖下限对齐至 `"google-colab-cli>=0.8.1"`。
4. **TDD 回归门禁 (`tests/test_v080_core_and_ux.py`, `tests/test_pro_pending_registration.py`)**：
   - 升级前端测试为 DOM ID + `PRESET_MAP` 契约校验，新增并发池上限、Pro 切号止费、403 自愈、托盘 pending 释放、解绑保护与脚本版本等 6 项测试，总用例数增至 **151 项**。

---

## 2026-12-18 · v0.8.1 Pro 原子预登记 (`pending: True`) 防暗烧闭环

### 变更摘要
1. **Pro 运行时原子预登记与精准清理 (`src/jm_pro_runtime.py`)**：
   - 新增 `_record_pending_pro_session()`、`_clear_pending_pro_session()` 与 `_is_definite_pro_reject()`，在 `_record_touched_session()` 中按 `(account, session_name)` 原地转正并清除 `pending` 标志，消除重复条目。
   - 同步优化 `_stop_all_pro_sessions_for_job()` 的会话去重逻辑（按 `(account, session_name)` 归一化），防止带 `pending` 与正式条目重复停机。
   - 在常规 Pro 路径 (`_run_remote_single_clip`) 与挂机守望路径 (`_run_pro_with_goal_watchdog`) 中，发起 `create_runtime()` 前先原子写入 `pending: True` 并落盘 `job.json`；GPU 探活通过后原地转正并清除 `pending`；分配前明确拒绝（`401/412/invalid_hardware/quota/ineligible/denylisted/low_ccu_protection`）立即清理预登记；等待/探活窗口超时、取消或崩溃则保留记录，确保释放流程与退出钩子精准停机止损。
2. **回归测试 (`tests/test_pro_pending_registration.py`)**：新增 4 项 TDD 专项单测，全量 **145/145 PASS**。

---

## 2026-12-18 · v0.8.0 跨 6 大 Colab 项目底座融合升级（常驻 Worker 池 + 外壳/托盘/账号闭环 + 极简 3 场景卡）

### 变更摘要
1. **常驻 `--serve` NDJSON Bridge Worker 池 (`src/bridge_worker_cli.py`, `src/bridge_adapter.py`)**：
   - 新增 `--serve` 常驻循环（`os.dup(1)` 独占协议句柄 + `sys.stdout = sys.stderr` 隔离杂散输出 + `__ping__` / `__shutdown__`），并保持 one-shot 向后兼容。
   - 新增线程安全 `_PersistentBridgeWorkerPool(max_workers=4, idle_ttl_sec=300s)` 与 `is_transport_error()` 异常淘汰重建、`atexit` / `close()` 对称回收。
   - 实测连续 3 次 `list_accounts(False)` 延迟由 One-shot `[873.8, 744.5, 742.4] ms` 降至 Persistent `[658.8, 2.7, 2.4] ms`（热复用提速 **~309×**）。
2. **桌面外壳与托盘稳健加固 (`src/main.py`)**：
   - 补齐 `ensure_valid_stdio()`、`uvicorn.Config(..., log_config=None)`（防 `pythonw.exe` `isatty()` 崩溃）、`sys.excepthook` 崩溃落盘 `logs/crash.log`、`append_bounded_log()`（2 MB 有界日志）、Windows `SO_EXCLUSIVEADDRUSE` 端口独占探测、`owns_pid_files = not args.no_browser` 防探活覆写主实例 PID。
   - `_compute_disk_build_id()` 扩展至 `.py / .html / .js / .css` 全后缀，`/api/health` 同步输出 `buildStale` / `build_stale` / `needs_restart` / `colab_cli_version` / `colab_cli_outdated`。
   - 托盘菜单升级为 4 项（新增 **「释放云端 GPU（止费）」** 与明确 **「退出程序（释放算力）」**），优先加载 `.ico` 图标，退出对称调用 `adapter.close()`。
3. **账号闭环、顶部引导与极简 3 场景卡 (`src/static/index.html`, `styles.css`, `app.js`, `src/main.py`)**：
   - 新增 GUI 解绑账号（`POST /api/accounts/remove` + 账号行「解绑」按钮）与 OAuth 绑定弹窗「📋 复制链接」按钮。
   - 新增顶部旧版 `google-colab-cli < 0.8.1` 黄色提醒条、`#readyChecklistBar` 就绪清单、以及极简模式 **3 张一键傻瓜最优场景卡片**（免费极速试拍 / 免费连贯长片 / Pro 电影终稿）。
4. **回归测试 (`tests/test_v080_core_and_ux.py`)**：新增 5 项 TDD 专项单测，全量 **141/141 PASS**。

---

## 2026-12-18 · v0.7.2 官方 Colab API `ErrorInfo.reason` 精准分流与不可用规格过滤

### 变更摘要
1. **官方 `ErrorInfo.reason` 精准拆解 (`src/colab_mcp_client.py`, `src/jm_common.py`, `src/jm_pro_runtime.py`)**：
   - `_classify_mcp_error_code` 在泛化 `FAILED_PRECONDITION` / `PERMISSION_DENIED` 之前优先识别 `NO_RUNTIMES`、`TOO_MANY_ACTIVE_RUNTIMES`、`QUOTA_EXCEEDED_USAGE_TIME`、`DENYLISTED`，且绝不误触发 MCP → Legacy 回退。
   - `_classify_acquire_error`、`_is_failover_error`、`_is_non_retryable_remote_error` 同步对齐 4 类 reason：`NO_RUNTIMES` 归为瞬态缺货（继续抢/换号）、`TOO_MANY_ACTIVE_RUNTIMES` 归为 `too_many`、`QUOTA_EXCEEDED_USAGE_TIME` 归为 `quota`、`DENYLISTED` 归为 `fatal` 立刻止损。
   - Pro 单次申请与挂机 Watchdog 排除上述非 412 reason 被 `"precondition"` 一刀切误判为 412，避免机房没货时误触发 `adopt_runtime` 或进入 `blocked_412_accounts`。
2. **跳过不可用运行时规格 (`src/bridge_adapter.py`)**：
   - `_resolve_mcp_runtime_spec()` 遍历 `list_runtime_specs()` 时跳过 `eligible is False` 的规格，并向后兼容未携带 `eligible` 键的返回。
3. **回归测试 (`tests/test_audit_fixes.py`)**：新增 3 项 TDD 单测，全量 **136/136 PASS**。

---

## 2026-12-11 · v0.7.1 Pro 模式 `G4 / H100` 高内存开卡修复与 A100 40G/80G 消耗速率细分

### 变更摘要
1. **后端高内存参数归一化 (`src/bridge_adapter.py`)**：
   - 新增 `HIGH_MEM_ONLY_PRO_GPUS = frozenset({"L4", "G4", "H100"})` 与 `normalize_effective_high_mem(gpu, high_mem)`，在 `create_runtime()`、`exec_code()` 与 `_resolve_mcp_runtime_spec()` 回退路径中自动省略固定高内存卡的多余 `shape=HIGH_RAM` / `-highmem` 参数，避免勾选高内存启动 `G4 / H100` 失败；`A100 / T4 / CPU` 保持原样透传。
2. **前端速率细分与高内存联动提示 (`src/static/app.js`)**：
   - 将 `GPU_CCU_RATE_PER_HR` 细分为 `A100_40G`（`5.5–8.5 CCU/h`）与 `A100_80G`（`10.0–14.5 CCU/h`），新增 `resolveProCcuRate(gpu, highMem)` 与 `syncProHighMemHint()`，对无固定速率型号显式标注“消耗速率未知”。
3. **回归测试 (`tests/test_audit_fixes.py`)**：新增 2 项 TDD 单测，全量 **133/133 PASS**。

---

## 2026-12-05 · Free T4 单模型零切换 3 档 + Pro 三卡 9 档矩阵 + 真无缝拼接 + 混合流短熔断解耦

### 变更摘要
1. **Free T4 单模型 `FL2VA-14B` 锁死与 3 档分层 (`src/remote_worker.py`, `src/jm_pipeline.py`, `src/jm_common.py`)**：
   - 根治 `20261205_154257_89a5c5` 实片审计暴露的 Act 2/3 自动切 `Ref2VA-14B` 问题：Free T4 全档默认 `lock_single_model=True`，视频生成阶段全程锁定 `FL2VA-14B`（消除 14.5GB 二次下载与首帧降级导致的 5.9s 剧烈甩镜），仅在 `image_mode=1` 静态分镜生图时保留参考图通道。
   - 新增可选 `director_cut`（导演正反打档），切机位幕标记 `seam_mode="hard_cut"` 干净硬切，连续幕标记 `seam_mode="continuous"`，并修复 `fast_cut` 3 幕跳过连续性过渡词的缺陷。
2. **Pro 三卡 ≥3 档实证矩阵 (`src/remote_worker.py`, `src/main.py`)**：
   - 全档锁定 `guidance_scale=1`（开源 MiniMax-H3 为 CFG 蒸馏模型，禁用高 CFG），彻底剔除 33B Full。
   - 修正 `A100 40G balanced` 显存策略为 `Profile 3 Dynamic`（防长窗挂 32B Q4 OOM）；补齐 `A100/H100 80G quality` 专属非蒸馏电影终稿分支（`20B Pruned`、`activated_loras=[]`、18 步 `res_multistep`、`BF16`、`Profile 1`）；补齐 L4 `balanced` 可选 `use_32b_te` 与 `/api/presets` `gpu_preset_matrix`。
3. **真无缝拼接与音画对齐 (`src/video_media.py`)**：
   - 新增 `detect_duplicate_leading_frames()`（灰度 `MAD < 1.0` 自适应剥离 1–4 帧重复首帧），根治幕间 2–3 帧 `MAD=0.00` 冻结卡顿。
   - 真正启用 `acrossfade=d=0.06:c1=tri:c2=tri` 并在拼接前对非末段音频预延伸 `cf_d`（`seg_dur + cf_d`），抵消 `acrossfade` 重叠缩短，将连续拼接音画漂移压回 `< 0.08s`。
4. **3 种算力模式收敛与 Free→Pro 混合流硬熔断 (`src/jm_remote_exec.py`, `src/job_manager.py`, `src/main.py`, `src/static/*`)**：
   - 混合流 Phase 1 强制 `2 轮 / 180s` 短熔断（禁用持久死等），超时抛出 `HybridFreeTimeoutError` 并记录 `hybrid_fallback`；新增 `POST /api/jobs/{job_id}/handoff-pro` 实现两段解耦派生全新 Pro 任务（复用 `anchor_ref.png` 与 `drive_cache_account`，不污染原任务 `mode` 与 Pro 180s 热机宽限期）。
   - 前端收敛为「纯 Free / 纯 Pro / Free→Pro 混合」3 模式 + 按显卡动态渲染的 ≥3 档卡片 + 混合流超时降级操作条（`styles.css?v=7`、`app.js?v=33`）。

### 关键经验沉淀（Learn）
- **MiniMax-H3 参数红线**：全档锁定 `guidance_scale=1`；Pro 统一以 `20B Pruned` 为上限（80G 终稿用非蒸馏 18 步 `res_multistep`）。
- **FFmpeg `acrossfade` 音画公式**：N 幕 `acrossfade=d=cf_d` 会缩短音频 `(N-1)*cf_d`，必须先对前 `N-1` 段音频预延伸 `cf_d` 再交叉淡化。
- **混合流状态机隔离**：严禁在单任务内动态翻转 `mode/accounts/gpu`，必须用“Free 产定妆资产 → 派生独立 Pro 任务”两段解耦。

### 验证结果
- 全量单元测试：**118/118 PASS**（含新增 `tests/test_plan_v2_matrix_and_hybrid.py` 4 项真 FFmpeg / 矩阵 / 混合流回归测试）。
- Live 容器 E2E：`sandbox_minimax_webui` 重启健康（`build_id == disk_build_id == 59b18f52cb3c`），`/api/presets`、`/`、`POST /api/jobs/{id}/handoff-pro` 404 护栏与容器日志均 0 报错（0 Pro CCU）。

---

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

---

## 2026-12-06 · v0.6.0 Free T4 单模型精准修复、通用编辑提示与可观测性升级

### 变更摘要
1. **Free T4 单模型静帧与连拍链路修复 (`src/remote_worker.py`, `src/jm_pipeline.py`)**：
   - 修复 `build_wan2gp_task()` 在 `plan["model_type"] != "minimax_h3_ref2va_hyperflow"`（含 Free T4 单模型锁定）且 `image_mode=1` 静帧模式下仍误发 Ref2VA `<Picture 1>` 提示词与 `image_refs` 的错配缺陷，同时完整保留 Pro L4/A100 多模型桥接与 Ref2VA 路径。
   - Free 单模型连续拍摄第 2 幕起跳过未使用的 `anchor_ref` / `mid_ref` 抽帧与上传，仅传递尾帧 `act_XX_last.png`，并将状态文案精准同步为 `尾帧衔接（Free 单模型 FL2VA）`。
   - 支持分幕自定义起止帧（`act_XX_start.png` / `act_XX_end.png`）与可选分幕环境字段 `act_envs_json` / `act_envs` / `act_env`（`src/main.py`, `src/job_manager.py`, `src/jm_pipeline.py`, `src/remote_worker.py`），缺省为空时 100% 向后兼容旧任务。
2. **提示词软校验与 Free 通用编辑引导 (`src/prompt_engine.py`, `src/main.py`, `src/static/index.html`, `src/static/app.js`)**：
   - `lint_prompts()` 与 `/api/prompt/lint` 新增 3 条非阻塞软告警：`W_CONT_SHOT_JUMP`（连续尾帧模式跨幕景别跳变）、`W_SHORT_VERB`（1 秒瞬时姿势词缺持续位移/运镜）、`W_AUDITION_RISK`（跳过定妆首帧选图风险），并为内置 `H3_BLUEPRINTS` 增加 `recommended_mode` 标注。
   - WebUI 新增模式联动 `#freeWorkflowBanner` 常驻要点条、速查卡 Free T4 单模型细则（`#freeGuideDetails`）、参考图跳过定妆提醒（`#freeRefTip`）以及编辑期实时前端软校验。
3. **幕前准备可观测性与运动质检离线标定 (`src/jm_remote_exec.py`)**：
   - 新增单行幕前 4 步耗时打点（`worker / img(N) / spec / drive_auth / total` ms），为后续冷启动/上传瓶颈优化提供实测依据。
   - 完成 18 幕离线运动质检标定（AB-2）：相比全画幅 `freezedetect=n=0.055:d=2.0`（14/18 准确率），中心 60% ROI + 8×8 空间网格后半段中位数（`gp50_tail < 6.0` 且 `act6_tail < 0.50`）叠加去尖峰 MAD（`roi_dsp < 9.5`）在 18 幕样本上实现零误报零漏报，为下一阶段 `src/video_media.py` 升级提供标定基线。

### 验证结果
- 单元测试：新增 `tests/test_track_a_fixes.py`，全量 `unittest discover -s tests -v` 通过（124 项，含前端契约与 A1–A5 回归）。
- 静态检查：`.venv/bin/python -m py_compile src/*.py` PASS，`node --check src/static/app.js` PASS。
- 实时服务：`sandbox_minimax_webui` 已以 `0.0.0.0:8788 -> 8788` 映射局域网运行，`/api/health` 与 `/api/prompt/lint` 实测通过。
