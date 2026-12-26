# Changelog

All notable changes to **Colab MiniMax-H3 Studio** will be documented in this file.

## [0.8.6] - 2026-12-27

一次围绕“**界面说真话、选项不打架、新手好上手、T4 不踩负优化**”的全链路闭环升级：**打通前后端单一真相源（`/api/presets` SSOT）消除步数/路由/文案漂移**、**清零 WebUI 6 项 P0 易用性隐患与核心 P1/P2 交互痛点**、**透传 4 项高级推理参数并加固类型护栏**，同时通过 **Colab Free T4 (`sm_75`) 24 组长序列真机实测**果断将 `SparseGP` 在 T4 上默认关闭，避免反向减速。

### Fixed, Changed & Verified（白话体验 + 技术细节）
- **🎯 界面显示的档位、步数与算力路由终于“所见即所行” (`src/main.py`, `src/job_manager.py`, `src/jm_pipeline.py`, `src/static/app.js`)**：
  - **大白话**：以前前端界面里写死了一套显卡档位表，和后台/云端真正跑的步数、推荐项、超分方式对不上号（比如 `A100 80G` 写 6 步实际跑 4 步，`Pro` 明明走原生高清却还写“2×超分”，`G4` 和 `A100 高内存` 也分错了档）。现在界面直接从后台实时读取同一份真数据，再也不怕改了一边忘了另一边。
  - **技术细节**：重构 `src/main.py` `_build_gpu_preset_matrix()`，直接复用 `remote_worker.resolve_runtime_plan()` 输出 `free_t4` / `pro_l4` / `pro_a100_40g` / `pro_a100_80g` 4 个桶（修复原 `description` 键恒空问题，正确输出各 GPU 专用 `*_label`、`*_desc`、`steps`、`guidance_phases`、`steps2`、`upscale_mode`：Free T4 为 `post_2x`、Pro 为 `native_x2_vae`）；顶层新增 `gpu_tier_routing`（`G4` 与 `A100:high_mem` 正确映射 `pro_a100_80g`）；前端 `app.js` 消费 `/api/presets` 为 SSOT（保留同步更新的 fallback 兜底）。
- **🧭 统一默认行为 & 打通 4 项高级推理参数 (`src/main.py`, `src/job_manager.py`, `src/jm_pipeline.py`)**：
  - **大白话**：以前不同接口的默认剪辑节奏和分镜开关不统一（有的默认叙事、有的默认快剪；有的默认开分镜、有的默认关），直调接口和点网页表现不一致。现在全部统一了默认值，还把几个原本藏在云端环境变量里的高级开关打通到后台接口（默认自动，老用法完全兼容）。
  - **技术细节**：`lint`/`autofix`/`byo-pack`/`vision-suggest` 的 `pacing_mode` 统一默认为 `"narrative"`；`jm_pipeline.py` 的 `use_storyboard` fallback 从 `True` 统一为 `False`；`/api/jobs` → `create_and_start_job()` → `_attach_optional_inference_opts()` 按需透传 `first_block_cache_threshold`、`h3_reference_compression`（映射为 `spec["ref_compression"]`）、`use_32b_te`、`lock_single_model`（省略或空串/`"auto"` 均为 `None`）。
- **🛠️ 清零 WebUI 6 项 P0 隐患 (`src/static/index.html`, `app.js`, `workbench_ux.js`, `styles.css`)**：
  - **大白话**：
    1. 点“交给 AI 导演扩写”不会再跳进已经隐藏的旧标签页了，现在统一打开内联抽屉；
    2. 上传/删减多张参考图时，“跳过定妆”按钮不会再误禁用或误报错；
    3. “视频换主角（Remix）”在混合模式下严格锁定免费 T4，绝不会误扣 Pro 额度；
    4. 免费 T4 点成片区的“升高清 960p 重拍”不再默默失效，会弹提示引导切换 Pro；
    5. 极简模式下把“全自动出片”和“6 小时死磕挂机”拆开了，你可以直接看到并切换等待策略；
    6. 手机/窄屏下也能直接看到“+ 绑定账号”，空账号时不再陷入死胡同。
  - **技术细节**：`#btnSingleBeatExpand` 改走 `H3WorkbenchUx.openAiDrawer` / `startCpuDirector`；全链路统一 `getSelectedRefFilesSSOT()`（清除残留 `refImageInput.files[0]`）；`submitRemixJob()` 复用 `submitJob()` 的 `compatMode`/`compute_mode`/`gpu` 边界逻辑；`#btnFinalUpgradeHq` 校验 `quality_480p` 选项存在性并调用 `showH3Toast()`；解耦 `#simpleAutoFinishCheck` 与 `persistent` 并新增 `#simpleWaitPolicySelect`（与 `#waitPolicySelect` 双向同步）；窄屏 CSS 保留 `#btnAddAccount` 可见并在 `#accountList` 空态渲染直达绑号按钮。
- **✨ 核心 P1/P2 交互打磨 (`src/static/*`)**：
  - **大白话**：场景卡点击后会跟着手动参数联动高亮，节奏卡不再偷偷冲掉你选好的时长；历史记录把“查看详情”和“载入配置”拆开，防止误点覆盖正在写的剧本；极简模式重新显示精简耗时/费用提示；新增右上角全局 Toast 提醒；分镜格子改图时不再冲掉其他格子没保存的文字；4 帧预览支持悬停暂停、点击看大图；导入 AI 分镜 JSON 改成多行弹窗。
  - **技术细节**：新增 `syncTopScenarioCards()`、`#simpleEtaHint`、`#h3ToastHost`、`#byoJsonDialog`、`#previewLightboxDialog`；清理隐藏 `#readinessBar` 的 2.5s 无效轮询并修复 `hybrid` 账号过滤；`storyboard_grid.js` 改按 `data-kf-index` 局部增量更新+换图禁用/loading；合并重复 `styles.css` 规则，专业 3 栏阈值微调至 `1440px`、`.account-list` `max-height: 160px`。
- **📊 远端 SOTA 能力探测、护栏加固与 Free T4 `SparseGP v1.2.2` 长序列闭环实测 (`src/remote_worker.py`)**：
  - **大白话**：本来打算把 `SparseGP v1.2.2` 下放给免费 T4 提速，但我们没有盲目猜，直接上 Colab 免费 T4 真机把从 `1024` 到 `16384` 的长短序列、白噪声和模拟视频局部相关分布测了个遍——结果 **24 组测试全军覆没，最理想情况也比原生 `SDPA` 慢 5 倍多、还多占 68% 显存**。所以我们果断在 T4 上默认关闭它（省下每次白装包的等待时间），同时留了个实验环境变量给后续测试用，并给 A100 18 步终稿与 32B 文本编码器加上了严格的能力检测与安全护栏。
  - **技术细节**：
    - 在 Colab `Tesla T4`（`14913 MiB`, `sm_75`, PyTorch `2.14.1+cu130`, Triton `3.8.0`, FP16 `B=1, H=8, D=128`）实测 `sparsegp==1.2.2` `sol3_attention` vs `SDPA`（5 次中位数）：
      - `gaussian`（`N=1024..16384`, `tau=1.9/2.5/3.5`）：加速比 **`0.060×–0.071×`**（慢 14×–16.5×），`cos_sim 0.6259–0.7095`；
      - `structured_local`（`N=1024..16384`, `tau=1.9/2.5/3.5`）：加速比 **`0.087×–0.195×`**（慢 5.1×–11.5×），`cos_sim=1.0000`，峰值显存多占 **`+56%～+195%`**。
    - `_ensure_t4_sparsegp_wheel()` 默认返回 `disabled_by_default(t4_sm75_bench_slower_than_sdpa)`，仅在显式设置 `H3_ENABLE_T4_SPARSEGP=1` 时启用（仍强制探活与 `sdpa` 回退）。
    - 新增 `_detect_wan2gp_capabilities()`（已在最新 Wan2GP HEAD `339dd1d` / `2026-12-26` 实机核验：`first_block_cache`/`mag_cache`/`tea_cache`/`spectrum_cache`/`dwd`/`pdd_2step` 为 `True`、`lightvae=False`）、`_safe_int()` 与 `_coerce_bool()`（修复字符串 `"false"` 误判 `True` 及异常 `sm_major` 抛 `ValueError`），严禁对 4–8 步 HyperFlow 或 `lock_single_model=True` 开启跳步缓存。
- **🧪 回归与实测基线**：
  - 新增 `test_config_contract_ssot.py` (4)、`test_webui_p0_p1.py` (9)、`test_sota_worker_upgrades.py` (7)，修复 `test_new_features.py` 版本号硬编码断言（改正则匹配 `?v=\d+`）；本地全量单测 **`197/197 OK`**，`py_compile` + `node --check` 全过，临时只读 `/api/health` 与 `/api/presets` 探针 `200 OK`。

---

## [0.8.5] - 2026-12-24

一次面向“长期稳跑、不漏停计费、不泄漏本机配置、不卡死”的**全量只读自查复核与 P0→P1→P2 修复**：**堵死官方 MCP 全部释放时静默漏停的隐患**、**补齐云端与本地全部无超时命令**、**外发便携包与 Git 隔离本机配置**、**新增安全清理浏览器缓存脚本（实测释放 426 MB 且不动登录态）**，并完成 **`src/core/` 收口与巨型模块最小风险拆分**。

### Fixed, Security & Changed（白话体验 + 技术细节）
- **🛡️ 防止“以为全停了、其实云端还在扣费” (`src/core/bridge_adapter.py`)**：
  - **大白话**：以前在官方 MCP 模式下点“释放账号全部运行时”，如果查询远端机器列表失败，程序会悄悄吞掉错误并返回“释放成功”，可能导致没记在本地缓存里的机器继续扣费。现在只要查列表失败就会如实报错或回退到另一套通道继续释放，绝不报假平安。
  - **技术细节**：修复 `stop_runtime(stop_all_for_account=True)` 中吞掉 `client.list_runtimes()` 异常的问题：若为 `_is_mcp_fallback_error()` 命中的 `ColabMCPError`（如权限/API 未启用），直接外抛触发 CLI 回退；其他异常保留至 `list_err` 并在清理已知会话后显式抛出 `BridgeAdapterError(..., code="MCP_STOP_ALL_INCOMPLETE")`。
- **🔒 外发包与 Git 彻底隔离本机配置 (`config/config.example.json`, `.gitignore`, `export-portable.ps1`)**：
  - **大白话**：以前导出的便携包和 Git 仓库会直接把 `config/config.json` 带走，以后如果你在本地填了代理地址或项目 ID，就容易不小心打包发给别人。现在改成只分发干净的模板 `config.example.json`，并补全了 `.env` / 密钥文件的忽略规则。
  - **技术细节**：`.gitignore` 新增 `config/*`、`!config/config.example.json`、`.env`、`.env.*`、`*.key`、`*.pem`、`credentials.json`、`secrets/`；双仓执行 `git rm --cached config/config.json`（保留本地运行配置不删盘）；新增包含全部默认字段（`port: 18775`、`heartbeat_interval_sec: 150`、`drive_cache_*`、`colab_backend` 等）的 `config/config.example.json`；`export-portable.ps1` 改打 `config.example.json`。
- **⏱️ 杜绝云端与本地命令永久卡死，并让错误看得见 (`src/remote_worker.py`, `scripts/bench_attention_ab.py`, `src/static/app.js`, `src/static/workbench_ux.js`)**：
  - **大白话**：以前云端装依赖、拉代码或等视频进程收尾如果遇上网络抖动，可能一直傻等不退出；网页请求也没超时上限；导演模型把权重上传到网盘如果失败了也没提醒。现在全部加上了合理的超时熔断，卡住会自动止损并说清楚原因。
  - **技术细节**：
    - `remote_worker.py` 补齐 8 处超时：`git clone` `180s`、`pip install CORE_PACKAGES` `600s`、`spandrel` `180s`、`transformers`/`llama-cpp-python`（CUDA/CPU）`300s`、`proc.wait(timeout=60)` 超时后 `terminate → wait(10) → kill → wait(5)` 并写入 `code="WGP_WAIT_TIMEOUT"`（`exit 124`）。
    - `remote_worker.py` 4 处 `subprocess.run(..., text=True)` 统一改为二进制捕获 + `_decode_bytes()`（`utf-8 → gbk → cp936 → latin1 → replace`）降级解码。
    - 修复视觉导演 Drive 上传 `except Exception: pass`，改为记录 `drive_upload_errors` 并原子回写 `result_payload`。
    - `bench_attention_ab.py`（2 处）与测试套件（10 处）补齐 `timeout`；前端 `apiJson` / `apiJsonSafe` 新增 `AbortController` 默认 `120s` 超时守卫。
- **🧹 新增一键安全清理浏览器缓存脚本 (`scripts/clean_edge_cache.ps1`)**：
  - **大白话**：客户端内置的独立 Edge 浏览器用久了会攒下几百 MB 的扩展包和缓存（实测 **426 MB**）。新脚本默认只做“演练检查不真删”，加 `-Apply` 后只清理可再生缓存，**绝不碰你的登录态和已经生成的视频**。
  - **技术细节**：前置校验无 `msedge.exe` 占用本工具独立 `data/edge-profile`；白名单清理 `component_crx_cache`、`ProvenanceData`、`Default\Cache`、`Edge Entity Extraction`、`BrowserMetrics`、`GPUPersistentCache`、`Default\{GPU,DawnWebGPU,DawnGraphite}Cache`；仅校验存在性确认保留 `Local State`、`Login Data`、`Web Data`、`Sessions*`、`Sync Data`、`Preferences`。
- **🧱 `src/core/` 收口与巨型模块最小风险拆分**：
  - **大白话**：把核心通信层规整到 `src/core/`，并把几个两三千行的“巨无霸文件”拆小，后续改 Bug 和升级更稳、更不容易互相牵连；云端 `remote_worker.py` 刻意保持单文件上传不变，零破坏原有出片流程。
  - **技术细节**：
    - `bridge_adapter.py` 与 `bridge_worker_cli.py` 迁入 `src/core/`，原路径保留 `sys.modules` 兼容垫片（完整兼容既有 `mock.patch("bridge_adapter.subprocess.run")` 与属性赋值单测）。
    - `src/jm_aux_jobs.py`（`2,097L → 22L`）拆分为 `src/jm_prewarm.py`（`457L`）与 `src/jm_director.py`（`1,765L`），清理 `jm_*.py` 与 `job_manager.py` 拆分遗留未使用顶层导入（并补回回归中发现被 `except Exception: pass` 掩盖的 `jm_pro_runtime.py` `datetime, timezone`）。
    - `src/static/app.js` 抽出 `src/static/storyboard_grid.js`（`87L`），保持 `/static/app.js?v=40` 与现有 DOM 契约不变。
    - `tests/test_gui_app.py`（`3,637L → 1,167L`）拆分为 `test_drive_resumable.py`（`1,405L`）与 `test_pro_adaptive.py`（`1,210L`）；新增 `tests/test_self_audit_p0.py`（6 项静态与行为守卫），全量回归扩充至 **177 项全绿**。

---

## [0.8.4] - 2026-12-22

基于对 `ComfyUI-Banzhang-All` (`v2.2.6`) 与上游 `deepbeepmeep/Wan2GP` (`v22.02`, `mmgp 5.3.0`) 的一手源码核查与 Colab 真机闭环测试，**零 GPL 传染独立重写**落地：**中文参考标签自动纠偏**、**`17k+5` 帧栅格与音频切片精准对齐**、**Wan2GP 原生加速开关受控接入（`first_block_cache` / `h3_reference_compression`）**，并在真机实测中**提前抓到并堵死了 `CodecOPSD` 在 T4 上必崩的 `NotImplementedError`**。

### Added & Fixed（白话体验 + 技术细节）
- **🏷️ 中文参考标签自动纠偏，再也不怕“写了 `<图片1>` 模型没认出来” (`src/remote_worker.py`, `src/prompt_engine.py`)**：
  - **大白话**：以前中文提示词里习惯写 `<图片1>`、`<图 02>`、`<视频1>`、`<音频2>` 甚至全角 `＜图片1＞`，但 MiniMax-H3 底层分词器只认英文标签，写中文会直接对不上号。现在体检器会自动提醒并一键修复，发往云端前也会兜底自动转成标准英文标签，彻底杜绝参考图/音视频失效。
  - **技术细节**：在 `remote_worker.py` 新增 SSOT `normalize_h3_ref_tags(text) -> (str, int)`，覆盖半/全角尖括号 `<\s*(?:图片|图像|图|视频|音频)\s*0*(\d+)\s*>` → `<Picture N>` / `<Video N>` / `<Audio N>`（幂等）；`prompt_engine.py` 在 `lint_prompts()` 中新增 `W_CN_REF_TAG` 警告并在 `auto_fix_prompts()` 自动纠偏；`guard_prompt_text()` 与 `build_wan2gp_task()` 全分支执行归一化。
- **🎞️ 帧数栅格与配乐切片严丝合缝 (`src/remote_worker.py`, `src/jm_pipeline.py`, `src/jm_aux_jobs.py`)**：
  - **大白话**：MiniMax-H3 对视频帧数有固定“格子”（`17n+5`），以前本地按 `121 / 240 / 360` 帧规划并切配乐，但云端实际按 `124 / 243 / 362` 帧出画，长片多幕累积会有微妙的音画错位。现在发送给云端和本地切 BGM 全部统一按真实帧格算齐，同时保持旧任务存档格式兼容不报错。
  - **技术细节**：新增 `align_h3_frames(n, rounding="ceil"|"floor"|"nearest")` 与 `align_h3_overlap(overlap)`（`17k+1`：`0, 1, 18, 35...`），与 `Wan2GP` `frame_scheduler.py` / `video_autoencoder.py` 完全对齐（`121→124`, `240→243`, `360→362`）。`build_wan2gp_task()` 非 `is_still` 场景自动对齐 `video_length` 与滑窗参数；`jm_pipeline.py` 的 `act_step_sec` / `slice_dur` 改用对齐后帧数；`jm_aux_jobs.py` 两处 `121` 修正为 `124`；保留 `DURATION_MAP`/`PACING_MODES` 原值确保旧单测契约无破损。
- **🚀 接入 Wan2GP 原生加速开关 + T4 真机崩溃护栏 (`src/remote_worker.py`)**：
  - **大白话**：为后续高阶加速预留了两个“默认关闭、稳字当头”的安全开关（暂不给小白界面塞多余按钮）：一个是 **A100 80G 18 步终稿专用**的步间缓存；另一个是 **参考图/视频静态区压缩（CodecOPSD）**。我们专门上 Colab 真机跑了对比，**当场抓出参考压缩在 T4 上会直接崩溃且抢占内存拖慢速度**，所以立刻加上了硬件闸门，T4 绝不会误触发。
  - **技术细节**：
    - `first_block_cache_threshold`（环境变量 `H3_FBC_THRESHOLD`）：仅允许 `Pro` 非蒸馏多步（无 `hyperflow`/`dwd`/`turbo`/`lightx2v`/`dmad`/`pika`/`regenerate` LoRA 且 `guidance_phases>=2` 或 `steps>=16`）与合法阈值 `(0.06, 0.08, 0.10, 0.12, 0.14)` 时写入 `skip_steps_cache_type="first_block"`。
    - `ref_compression`（环境变量 `H3_REF_COMPRESSION`）：在 Colab `Tesla T4`（`15 GiB`, `12.7 GB RAM`, `WanGP v22.02`, `mmgp 5.3.0`）真机实测 `h3_reference_compression="on"` 触发 `NotImplementedError`（`shared/attention_kit.py:1934`: `lora_rows needs projections that mmgp computes by ranges of rows (offload.linear_rows_supported)`），且 `minimax_h3_ref2va_codecopsd_lora_bf16.safetensors` 额外占用 `>510 MB` RAM 导致 `transformer` 可 Pin 内存从 `3342 MB` 跌至 `513 MB`（静态测试图裁掉 `98%` token：`9/390` kept）。已收紧护栏为 **仅 `Pro` + `sm_major >= 8` + `vram_gb >= 20.0`** 且 `video_prompt_type` 含 `I` 或纯 `V`。
- **🧪 真机闭环与全量回归 (`tests/test_h3_ideas_enhancements.py`)**：
  - **实测结果**：Colab `Tesla T4` `off` 基线组传入 `121` 帧 + `<图片1>` → 实发 `video_length=124` + `<Picture 1>` → **实际产出 124 帧 MP4**（`832×480 @ 24fps = 5.167s`，去噪 `485s` / 总耗时 `832.06s` / 峰值显存 `3.11 GiB`）；`a100_80g` `first_block_cache` 契约校验通过；全量单测扩充至 **171 项全绿**。
  - **明确暂缓项（避免负优化与入侵主链路）**：动态前缀 Mask（上游 `Wan2GP` `constants.py:L132-134` 明文 `H3_CONTROL_LATENT_CONTINUATION = False`）；`TAEH3` 预览（上游 `wgp.py:L9973-10021` 默认预览已是零 GPU/零显存纯 NumPy 线性 RGB 投影）。

---

## [0.8.3] - 2026-12-20

基于 Free T4 与 Pro L4 真实云端实测，合入 **Pro 专属注意力加速（`SparseGP v1.2.2` + `SageGP v1.0.6` 预编译 Wheel）**：**Pro `sol` 档注意力层由 `2.0×–2.4×` 升级至 `3.7×–4.7×`（`packed CUDA`）**、**Pro L4 / A100 40G 的 `quality`（720p 两阶段）自动启用无稀疏近似误差的 `sage2`（提速 `1.5×–1.7×`）**，同时 **Free T4 保持锁定 `sdpa` 避开实测崩溃与降速**，并新增多显卡 A/B 测速脚本。

### Added & Changed（白话体验 + 技术细节）
- **⚡ Pro 模式自动启用预编译注意力加速（省时间、省计算单元） (`src/remote_worker.py`)**：
  - **大白话**：用 Pro L4 / A100 拍片时，系统现在会按需自动装两个小巧的官方加速包（合计约 **47 MB**、免编译约 10 秒），不用折腾环境：平时拍片（`speed` / `balanced` / `director_cut` / `quality_480p`）注意力算子直接快一倍左右；拍 **720p 高画质两阶段**（`quality`）也会自动切到几乎无损的新算子加速，并且连背景音的注意力也一起提速。如果装不上或环境不匹配，会自动默默退回原模式，绝不会把任务跑崩。
  - **技术细节**：
    - 固定版本拉取官方预编译包：`SparseGP v1.2.2`（`sparsegp-1.2.2-py3-none-any.whl`，`9.64 MB`）与 `SageGP v1.0.6`（`sagegp-1.0.6+cu130torch2.10.0andhigher-cp310-abi3-linux_x86_64.whl`，`37.48 MB`）。
    - 新增 `_is_sagegp_platform_compatible()` 硬校验 `linux` + `torch >= 2.10` + `cuda 13.x` + `sm_major >= 8`；`_probe_sage2_numeric()` 在 GPU 上执行约 1 秒小张量数值自检（`torch.isfinite` 且余弦相似度 `> 0.99`），通过才向 `resolve_runtime_plan(..., sage2_available=True)` 放行。
    - 调整启动时序为 `_ensure_wan2gp()` → `_ensure_pro_attn_wheels()` → `resolve_runtime_plan()` → `_write_wgp_config()`，保证首轮 Pro 任务即生效且 `wgp_config.json` 与 `--attention` 参数一致。
    - `speed` / `balanced` / `director_cut` / `quality_480p` 保持 `attention_override="sol"`（装好 `SparseGP` 后 Wan2GP 自动从纯 Triton 升级至原生 `packed CUDA`）；Pro L4 与 A100 40G 的 `quality` 两阶段档在自检通过时切至 `attention_mode="sage2"`（保持 `attention_override=""` 兼容既有契约）；A100 80G 非蒸馏 18 步终稿档严格保留 `"sdpa"`。
- **🛡️ Free T4 实测避坑：继续锁死 `sdpa`（零改动、零额外下载）**：
  - **大白话**：很多人好奇“社区新出的 SageAttention 能不能救免费 T4”——我们专门上 Colab 真机实测了一遍：免费 T4 上装 `sageattention 1.0.6` 会直接编译报错崩溃，`sol3` 则比现在慢 **6～10 倍**。所以免费模式绝不盲目跟风，继续稳稳走最适合 T4 的 `sdpa`。
  - **技术细节**：在 Colab `Tesla T4`（`15.0 GiB`, `sm_75`, `torch 2.14.1+cu130`, `triton 3.8.0`）实测：`sage 1.0.6` 在 `TritonGPUAccelerateMatmul` 编译报错 `PassManager::run failed`（`hdim=64/128` 均崩溃）；`sol3(tau=0.8)` 在 `T=16384/32768` 下耗时仅为 `sdpa` 的 `0.10×–0.16×`（慢 `6.2×–10.0×`）。
- **📊 实测对比基准（Colab Pro `NVIDIA L4`, `22.49 GiB`, `sm_89`, `bf16`, `H=16, D=128`）**：
  - `sdpa`：`T=16384` `34.80 ms` (`1.00×`) / `T=32768` `135.39 ms` (`1.00×`)
  - `sage2`（SageGP 预编译，支持 `head_dim=64`）：`22.20 ms` (`1.57×`) / `80.11 ms` (`1.69×`)，聚类余弦 `0.9992`（随机噪声余弦 `0.9992`）
  - `sol_classic`（纯 Triton，升级前）：`17.01 ms` (`2.02×`) / `57.29 ms` (`2.37×`)
  - `sol_classic` + `SparseGP`（`packed CUDA`，升级后）：**`8.91 ms` (`3.90×`) / `29.12 ms` (`4.65×`)**，聚类余弦 `0.9993`
- **🧪 新增独立多显卡 A/B 测速脚本与 TDD 单测 (`scripts/bench_attention_ab.py`, `tests/test_bench_attention_ab.py`, `tests/test_pro_attention_accel.py`)**：
  - **大白话**：附带一个不碰主程序的独立小脚本，后续无论拿到 T4、L4、A100、H100 还是 Blackwell，都能一键跑测速体检并自动输出加速比表格。
  - **技术细节**：支持 `--probe-only`（零模型下载自检）、`--install-pro-wheels`、`--quality-720p`、`--ref-image`（`custom_settings.h3_reference_compression` 对比）及 `--dry-run` 零 GPU 校验；新增 13 项专项单测，全量单元测试扩展至 **164 项**。

---

## [0.8.2] - 2026-12-18

全量质量审计（`/ponytail-audit`）12 项缺陷彻底闭环：**修复傻瓜场景卡与极简摘要“点了没变”的前端脱节**、**堵死多 Pro 账号切号与托盘止费的最后两处暗烧死角**、**锁定常驻 Worker 池并发上限**、**账号解绑防误删与 40 分钟旧令牌自动清理**，以及**开箱装机 CLI 版本一步对齐**。

### Fixed & Changed（白话体验 + 技术细节）
- **🎬 顶部 3 张「傻瓜最优场景预设」卡真正一键到位 (`src/static/app.js`)**：
  - **大白话**：以前点顶部「⚡ 免费极速试拍 (15s)」「🎬 免费连贯长片 (60s)」「🏆 Pro 电影终稿」三张大卡片时，只有高亮框和 Free/Pro 切了，视频时长和画质其实纹丝不动。现在点哪张卡，算力、时长、画质和网盘缓存都会一步到位切换好。
  - **技术细节**：修复了 `#quickScenarioCards` 误查不存在的 `#durationSelect` 和非法预设键（`speed_480p`/`balanced_480p`/`quality_720p`）的问题；改为严格按序派发 `compute_mode`（先让 `syncPresetOptionLabels()` 重建对应显卡的 `<option>`）→ 选中 `input[name="duration_sec"]` 单选框 → 按真实 `PRESET_MAP` 键（`speed`/`balanced`/`quality`/`quality_480p`）设置 `#presetSelect` 并调用 `H3WorkbenchUx.refreshFlowUi()`。
- **🏷️ 极简模式顶部配置摘要实时同步画质 (`src/static/workbench_ux.js`)**：
  - **大白话**：极简模式下切了极速或 720p，顶栏那一行摘要以前永远死死显示「均衡画质」。现在切什么画质，顶栏立刻同步显示什么画质。
  - **技术细节**：将 `_updateSimpleConfigSummary()` 和事件绑定从不存在的 `input[name="preset_key"]` 修正为 `#presetSelect`，并对齐 5 个真实画质档位映射。
- **🛡️ Pro 多账号切号 & 托盘一键止费：零死角防暗烧 CCU (`src/jm_pro_runtime.py`, `src/main.py`)**：
  - **大白话**：① 多 Pro 账号拍片时，如果账号 A 开卡超时失联或开完卡探活失败，系统切去账号 B 之前会先把账号 A 的付费卡当场停掉，不再让它在后台白烧几十分钟；② 右下角托盘点「释放云端 GPU（止费）」时，就算任务还卡在刚申请显卡的阶段也能精准停掉，且点「退出程序」不会再把托盘菜单卡死几秒；③ 挂机守望遇到临时 `403` 会自动换新会话重连，不再整单报错退出。
  - **技术细节**：
    - `_run_remote_single_clip()` 在 `create_runtime()` 成功后立即置 `sess_may_be_live = True`；多候选账号切号前若 `sess_may_be_live` 或遭遇客户端超时/断连（`RPC_TIMEOUT`/`timed out`/`connection reset`/`broken pipe`），立刻调 `_release_failed_pro_session()` 止损，同时保留 Google 明确 `503 Service Unavailable` 不发多余 `stop_runtime` 的契约。
    - `_run_pro_with_goal_watchdog()` 将永久鉴权中止收窄为 `401`/`need_auth`/`invalid_grant`，释放原被提前截胡的 `403` `pro_session_epochs[acct] += 1` 自愈分支。
    - 托盘新增 `_job_needs_gpu_release()` 覆盖 `touched_pro_sessions`（含 `pending: True`）并做 `isinstance(warm_lease, dict)` 双级守卫；`on_exit` 先 `icon.stop()` 再在后台线程完成 `job_mgr.shutdown()` + `adapter.close()`（上限 8s）。
- **⚡ 常驻 Worker 池严格守住并发上限 (`src/bridge_adapter.py`)**：
  - **大白话**：刚打开软件或多账号并发抢免费 T4 时，后台不会再瞬间飙出 6–8 个多余的 Python 进程卡顿占内存了。
  - **技术细节**：`_PersistentBridgeWorkerPool` 在条件变量锁内新增 `_spawning` 占位计数，按 `len(self._in_use) + self._spawning < self.max_workers` 控流，并在 `try/finally` 中原子扣减与 `notify_all()`，彻底消除并发超额 `Popen` 竞态。
- **🔐 账号解绑防误删与 40 分钟旧令牌自动清理 (`src/main.py`, `src/bridge_adapter.py`)**：
  - **大白话**：账号正在跑任务时点解绑会被礼貌拦截提醒先停任务；解绑后立刻换新号重绑，不会再被旧账号残留的 40 分钟缓存令牌或旧网盘偏好坑到报 401。
  - **技术细节**：`POST /api/accounts/remove` 校验 `running`/`waiting_gpu`/`pending` 活跃任务并返回 HTTP 409；解绑成功后同步清理 `adapter._mcp_token_cache` / `_mcp_specs_cache` / `_account_quota_projects` 并把命中的 `drive_cache_account` / `drive_cache_preferred` 重置为 `"auto"`。
- **🔧 后端画质矩阵、重复路由精简与装机脚本对齐 (`src/main.py`, `install.ps1`, `run.ps1`)**：
  - **大白话**：便携版空白电脑首次装机一步到位装上 `google-colab-cli>=0.8.1`，不再刚打开软件就弹升级警告横幅；同时修复了后端画质矩阵返回 `0×0` 分辨率和排序错乱的问题。
  - **技术细节**：`_build_gpu_preset_matrix()` 将无效键 `"fast"` 修正为 `"speed"` 并从 `resolution` 解析真实整数 `width`/`height`；`api_config()` 直接复用 `api_presets()` 净删 22 行重复代码；`install.ps1` 与 `run.ps1` 下限统一更新为 `"google-colab-cli>=0.8.1"`。
- **✅ 前端契约测试与全量回归 (`tests/test_v080_core_and_ux.py`, `tests/test_pro_pending_registration.py`)**：
  - **技术细节**：前端单测升级为 DOM ID + `PRESET_MAP` 契约校验（防止再次出现不存在的元素 ID 或预设键），新增 6 项专项 TDD 用例，全量单元测试扩展至 **151 项全通过**。

---

## [0.8.1] - 2026-12-18

Pro 运行时防暗烧最后一块拼图闭环：**分配前原子预登记 (`pending: True`)**、**探活通过原地转正**、**分配前明确拒绝自动清理** 与 **超时/取消/崩溃保留记录以便精准停机止损**。

### Fixed & Changed
- **🛡️ Pro 运行时原子预登记防暗烧 (`src/jm_pro_runtime.py`)**：
  - 新增 `_record_pending_pro_session()`、`_clear_pending_pro_session()` 与 `_is_definite_pro_reject()`，升级 `_record_touched_session()` 按 `(account, session_name)` 原地转正并清除 `pending` 标志（杜绝重复条目）。
  - 优化 `_stop_all_pro_sessions_for_job()` 去重逻辑（按 `(account, session_name)` 归一化），确保含 `pending: True` 条目在停机时不重复请求。
  - 在常规 Pro 路径 (`_run_remote_single_clip`) 与挂机守望路径 (`_run_pro_with_goal_watchdog`) 中：
    - 发起 `create_runtime()` 前先原子写入 `{"account": ..., "session_name": ..., "pending": True}` 并落盘 `job.json`；
    - 分配并完成 GPU 探活（`auto_create=False`）通过后转正并清除 `pending`；回落无卡 CPU 时立即停机止损；
    - 分配前明确拒绝（`401` / `need_auth` / `412` / `too_many` / `invalid_hardware` / `quota` / `usage limit` / `ineligible` / `denylisted` / `low_ccu_protection`）立即清理预登记；
    - 等待/探活窗口发生超时、取消或崩溃则保留记录，确保 `release_job_runtime()` / `_stop_all_pro_sessions_for_job()` / `shutdown()` 精准停机止损。
- **✅ 回归测试**：新增 [tests/test_pro_pending_registration.py](desktop-studio/tests/test_pro_pending_registration.py) 4 项 TDD 用例，全量单元测试扩展至 **145 项全通过**。

---

## [0.8.0] - 2026-12-18

跨 6 大 Colab 桌面项目实战精华融合升级：**常驻 `--serve` NDJSON Bridge Worker 池（热复用提速 ~309×）**、**桌面外壳与托盘一键止费加固**、**GUI 账号解绑与 OAuth 复制链接**、**旧版 `google-colab-cli < 0.8.1` 零子进程探测提醒** 与 **极简模式 3 张傻瓜最优场景卡片**。

### Added & Changed
- **⚡ 常驻 `--serve` NDJSON Bridge Worker 池 (`src/bridge_worker_cli.py`, `src/bridge_adapter.py`)**：
  - 新增 `--serve` 常驻循环（`os.dup(1)` 独占协议输出流 + `sys.stdout = sys.stderr` 隔离杂散打印 + `__ping__` / `__shutdown__`），100% 兼容 one-shot 模式与历史单测。
  - 新增线程安全 `_PersistentBridgeWorkerPool(max_workers=4, idle_ttl_sec=300s)` 与 `is_transport_error()` 异常淘汰重建、`atexit` / `close()` 对称回收。
  - 实测连续 3 次 `list_accounts(False)` 耗时从 `[873.8, 744.5, 742.4] ms` 降至 `[658.8, 2.7, 2.4] ms`（热复用提速 **~309×**）。
- **🛡️ 桌面外壳与托盘稳健加固 (`src/main.py`)**：
  - 补齐 `ensure_valid_stdio()`、`uvicorn.Config(..., log_config=None)`（防 `pythonw.exe` `isatty()` 崩溃）、`sys.excepthook` 崩溃落盘 `logs/crash.log`、`append_bounded_log()`（2 MB 有界日志）、Windows `SO_EXCLUSIVEADDRUSE` 端口独占探测、`owns_pid_files = not args.no_browser` 防探活覆写主实例 PID。
  - `_compute_disk_build_id()` 扩展扫描 `.py / .html / .js / .css` 全后缀，`/api/health` 同步输出 `buildStale` / `build_stale` / `needs_restart` / `colab_cli_version` / `colab_cli_outdated`。
  - 托盘升级为 4 项菜单（新增 **「释放云端 GPU（止费）」** 与 **「退出程序（释放算力）」**），优先加载 `.ico` 图标，退出对称关闭常驻 Worker 池。
- **🎛️ 账号闭环、顶部引导与极简 3 场景卡 (`src/static/index.html`, `styles.css`, `app.js`)**：
  - 新增 GUI 账号解绑（`POST /api/accounts/remove` + 账号行「解绑」按钮）与 OAuth 弹窗 **「📋 复制链接」**。
  - 新增顶部旧版 `google-colab-cli < 0.8.1` 黄色提醒条、`#readyChecklistBar` 就绪清单，以及极简模式 **3 张傻瓜最优场景卡片**（⚡ 免费极速试拍 / 🎬 免费连贯长片 / 🏆 Pro 电影终稿）。
- **✅ 回归测试**：新增 [tests/test_v080_core_and_ux.py](tests/test_v080_core_and_ux.py) 5 项 TDD 用例，全量单元测试扩展至 **141 项全通过**。

---

## [0.7.2] - 2026-12-18

算力获取可靠性加固（Free / Pro 双模式受益）：**精准拆解官方 Colab API `ErrorInfo.reason`（防止把机房没货误判为 412 占满）** 与 **`list_runtime_specs` 跳过 `eligible: false` 不可用规格**。

### Fixed & Changed
- **🛡️ 精准拆解 `FAILED_PRECONDITION` / `PERMISSION_DENIED` 下的官方 `ErrorInfo.reason` (`src/colab_mcp_client.py`, `src/jm_common.py`, `src/jm_pro_runtime.py`)**：
  - 优先识别 `NO_RUNTIMES`、`TOO_MANY_ACTIVE_RUNTIMES`、`QUOTA_EXCEEDED_USAGE_TIME`、`DENYLISTED` 四个官方原因码，且不会误触发 MCP → Legacy 回退：
    - `NO_RUNTIMES` → 归为瞬态缺货（继续抢卡/换号），不再被 `"precondition"` 一刀切误判为 412 占满，不再无意义触发 `adopt_runtime` 或拉黑进 `blocked_412_accounts`；
    - `TOO_MANY_ACTIVE_RUNTIMES` → 归为 `too_many`（先领养或标 412 阻断）；
    - `QUOTA_EXCEEDED_USAGE_TIME` → 归为 `quota`（切号/冷却）；
    - `DENYLISTED` → 归为 `fatal` 确定性错误，立刻止损防空转。
- **🔎 跳过不可用运行时规格 (`src/bridge_adapter.py`)**：
  - `_resolve_mcp_runtime_spec()` 遍历 `list_runtime_specs()` 时自动跳过服务端明确标记 `eligible: false` 的规格，同时向后兼容未携带 `eligible` 键的响应。
- **✅ 回归测试**：新增 3 项 TDD 单测，全量单元测试扩展至 **136 项全通过**。

---

## [0.7.1] - 2026-12-11

Pro 模式专项修复与体验微调（不影响纯 Free T4 链路）：**修复勾选「高内存」启动 `G4 / H100` 失败** 与 **A100 40GB / 80GB CCU 消耗速率细分显示**。

### Fixed & Changed
- **🛡️ 修复 Pro 模式勾选「高内存」启动 `G4 / H100` 失败 (`src/bridge_adapter.py`)**：
  - 新增 `HIGH_MEM_ONLY_PRO_GPUS = frozenset({"L4", "G4", "H100"})` 与 `normalize_effective_high_mem(gpu, high_mem)`。
  - 在 `create_runtime()`、`exec_code()`（Legacy `colab-bridge` 与官方 Remote MCP 两条路径）及 `_resolve_mcp_runtime_spec()` 回退路径中自动省略固定高内存卡的多余 `high_mem` / `-highmem` 参数，避免 `/tun/m/assign` 拒绝分配；`A100 / T4 / CPU` 保持原样透传。
- **📊 A100 40GB / 80GB 消耗速率细分与未知速率提示 (`src/static/app.js`)**：
  - 将 `GPU_CCU_RATE_PER_HR` 细分为 `A100_40G`（`5.5–8.5 CCU/h`）与 `A100_80G`（`10.0–14.5 CCU/h`），新增 `resolveProCcuRate(gpu, highMem)` 按高内存勾选状态实时切换显示；无预设速率的型号明确标注 `消耗速率未知（以 Colab 实时扣费为准）`。
  - 新增 `syncProHighMemHint()` 并在模式/GPU/高内存切换时联动提示固定高内存卡自动省略参数。
- **✅ 回归测试**：新增 2 项 TDD 单测，全量单元测试扩展至 **133 项全通过**。

---

## [0.7.0] - 2026-12-10

大版本合流升级（同步 `colab-minimax-h3-gui` 主线 `v0.6.0` → `v0.7.0` 并收归单一 `main` 分支）：**5 档位双引擎视觉导演（0 Pro CCU）**、**60s 图间转场编排与本地自定义视觉模型库**、**防冻结/反重力提示词引擎**、**官方 Colab Remote MCP 客户端** 与 **工作台 UI/UX 全面重构**。

### Added
- **👁️ 5 档位双引擎视觉导演（0 Pro CCU）**：
  - 支持 Free CPU 3B（GGUF）、Free T4 7B（GGUF `cu130`），以及 Free T4 `transformers` 4-bit NF4（`torch.float16` + `sdpa`/`eager` + 动态 `max_pixels` 防 OOM）内置 `Qwen3-VL-8B-Instruct`、`Qwen3-VL-8B-Thinking`（含 `<think>` 剥离与 `4096` token 预算）、`MiniCPM-V 4.5`。
  - Free T4 下单图升级至 `1008px`，2–6 图走原生多图无裁切输入；多图模式支持 `60s` 完整时长并在 JSON 中前置 `story_transitions` 逐对分析图间视觉差异、剧情因果与转场桥接。
- **🧩 本地多槽位自定义视觉模型库 (`POST /api/director/vision-custom-models`)**：
  - 支持最多 12 个本地自定义槽位与 4 套 T4 参数模板，配置严格隔离在 `.gitignore` 的 `data/local_config.json`，不再回写 `config/config.json`。
- **📝 MiniMax-H3 提示词工程引擎 (`src/prompt_engine.py`)**：
  - 内置静态冻结词 / 反重力词检测与自动改写、确定性镜头编译器与 BYO-Chat 导演包，从源头压低滑窗 PPT 冻结与空中漂浮伪影。
- **🔌 官方 Colab Remote MCP 客户端 (`src/colab_mcp_client.py`)**：
  - 基于纯 Python 标准库实现 Google 托管 Colab Remote MCP JSON-RPC 2.0 协议与官方分块文件传输 REST 接口，兼容 HTTP/HTTPS 代理且无 WebSocket 握手依赖。
- **🎨 工作台 UI/UX 全面重构 (`src/static/workbench_ux.js`, `app.js`, `index.html`, `styles.css`)**：
  - 支持极简/专业双模式与移动端适配、统一 `i` 提示浮层、任务分组与一键清理（`POST /api/jobs/cleanup`）、有图自动路由视觉导演、分幕精确时间段标注（`0–5s` … `55–60s`）与导演内联停止控制。

### Changed & Fixed
- 修复隐藏表单 `max_pixels` 步进校验、去重极简模式配置项、同进程重装 CUDA 轮子 `sys.modules` 缓存、T4 降级 CPU 缓存键污染及 `_is_transient_rpc_error` 未定义等缺陷。
- 自动化测试扩展至 **131 项全通过**（含 `test_colab_mcp_client.py`、`test_plan_v2_matrix_and_hybrid.py`、`test_prompt_engine_and_freeze.py`、`test_track_a_fixes.py`）。

---

## [0.6.0] - 2026-12-06

> 注：本版本演进自 `colab-minimax-h3-gui` 主线，已随 `v0.7.0` 完整合入本仓库 `main`。

### Added & Changed
- **🆓 Free T4 单模型 `FL2VA-14B` 锁死与 3 档分层**：
  - 视频生成阶段全程锁定 `FL2VA-14B`（消除幕间切模型导致的 14.5GB 二次下载与甩镜），连续拍摄第 2 幕起仅传尾帧 `act_XX_last.png`；新增 `director_cut`（导演正反打档）与分幕自定义起止帧 / 可选分幕环境字段 `act_envs`。
- **⚡ Pro 三卡 9 档实证算力矩阵 (`L4 / A100 40G / A100·H100 80G`)**：
  - 全档锁定 `guidance_scale=1`，补齐 `A100/H100 80G quality` 专属非蒸馏电影终稿分支（`20B Pruned`、18 步 `res_multistep`、`BF16`）与 `/api/presets` `gpu_preset_matrix`。
- **🔀 三种算力模式收敛与 Free→Pro 混合流硬熔断**：
  - 前端收敛为「纯 Free / 纯 Pro / Free→Pro 混合」3 模式；混合流 Phase 1 强制 `2 轮 / 180s` 短熔断，新增 `POST /api/jobs/{job_id}/handoff-pro` 两段解耦派生独立 Pro 任务。
- **🎞️ 真无缝音画合片与重复首帧剥离 (`src/video_media.py`)**：
  - 新增 `detect_duplicate_leading_frames()`（灰度 `MAD < 1.0` 自适应剥离 1–4 帧重复首帧）与 `acrossfade=d=0.06` 前置音轨预延伸补偿，将连续拼接音画漂移压回 `< 0.08s`。
- **🔍 Free 编辑实时软校验与幕前可观测性**：
  - 新增 `W_CONT_SHOT_JUMP`、`W_SHORT_VERB`、`W_AUDITION_RISK` 3 条非阻塞软告警、模式联动常驻引导条以及幕前 4 步耗时打点（`worker / img / spec / drive_auth / total`）。

---

## [0.4.0] - 2026-12-04

重磅架构与创作流升级：**三阶段文生图/分镜 FL2VA 工作流**、**4 帧实时预览轮播**、**`job_manager` 七模块解耦重构** 与 **外审 Phase 1–4 全链路加固**。

### Added
- **🖼️ 三阶段 T2I / 分镜 FL2VA 工作流**：支持按分镜先出定妆静帧再进 FL2VA 连拍，降低多幕主体漂移。
- **🎞️ 4 帧实时预览轮播**：任务监控区新增 4 帧实时去噪/分镜预览轮播，生成过程即时可见。
- **🧱 `job_manager` 七模块解耦重构**：将原单体 `job_manager.py` 拆分为 `job_manager.py` + `jm_common.py`、`jm_drive.py`、`jm_pipeline.py`、`jm_pro_runtime.py`、`jm_remote_exec.py`、`jm_aux_jobs.py`。

### Fixed
- **🛡️ 外审 Phase 1–4 Colab 保命与韧性加固**：
  - 修复 Linux 僵尸进程（`Z`）检测与安装阶段状态识别、预热任务子进程崩溃静默假完成、上传文件无界读取内存峰值（`max_bytes + 1` 上限）、热机心跳失败时自动清理失效 `touched_pro_sessions`、`jm_drive` 独立导入空指针防护，以及 `probe_media` 全路径 `fps` 解析。
- 自动化测试扩展至 **86 项全通过**（新增 `test_audit_fixes.py`、`test_storyboard_and_preview.py`）。

---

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
