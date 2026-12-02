---
name: colab-minimax-h3
description: >-
  Dual-mode MiniMax-H3 video generation workflow on Google Colab: Mode A (Pro L4/A100 fast
  generation with CCU watchdog and auto-stop) and Mode B (Free T4 low-VRAM streaming offload via
  Wan2GP HyperFlow 14B INT8 + Distilled Qwen3-VL-4B, supporting 4D coherent Ref2VA chaining with
  image_start + image_refs + audio_guide("AS"), native sliding_window multi-paragraph story mode,
  and empirically verified T4 speed/balanced/quality(720p two-phase) presets). Supports chaining
  with /colab-video on Free T4 accounts for post-processing. Use whenever the user invokes
  /colab-minimax-h3 or asks to generate videos with MiniMax-H3 on Colab.
---

# `colab-minimax-h3` — Google Colab MiniMax-H3 双模与四维连贯生视频工作流

本技能封装了基于 Google Colab 的 **MiniMax-H3** 双模视频生成流水线，配套本地工具位于 [desktop-studio](../../desktop-studio/README.md)：

1. **方案 A（Pro L4 / A100 高速出片 + CCU 护栏）**
   - 适用于已绑定的 `pro` 账号：默认分配 **`L4`（24GB 显存）**；**分配 `A100`/`H100` 前必须征得用户明确确认**。
   - 内置 `H3_MAX_RUNTIME_SEC`（默认 `1800` 秒）超时自毁看门狗，成片下载到本地后**必须立即调用 `colab_stop_runtime(...)` 释放 Pro 运行时**，严禁闲置烧 CCU。
2. **方案 B（已全链路实测验证 · 免费 T4 15.36GB VRAM / 12GiB RAM 四维连贯管线）**
   - **底层引擎硬锁**：`deepbeepmeep/Wan2GP` 必须固定 **`--profile 5 --attention sdpa --fp16`**。
     - **实测避坑铁律 1（禁用 `--profile 4 --preload`）**：实测 T4 在 `832x480` 下算力已满载 100%，强拉 `--profile 4 --preload 9500` 仅提速 ~3%（`84.6s -> 82.1s/步`），却会把系统内存推至 `10GiB / 12GiB` 危险线。
     - **实测避坑铁律 2（T4 禁用 `sol3`）**：`sol3` 在 T4 (`sm_75`) 上会触发 50 层 CUDA Graph + DP4A 编译长时间卡顿（单步超 3 分钟且内存飙升），必须坚持 `sdpa`。
   - **严禁**未经用户允许主动 `stop` 或 `unassign` 免费账号上正在运行的任务。

---

## 一、四维连贯长片架构（反“5秒抽卡”与“末帧滚雪球漂移”）

在 [remote_worker.py](../../desktop-studio/src/remote_worker.py) 中实现了经 T4 实测跑通的双引擎四维锚定流水线：

1. **双引擎接力（`FL2VA` 首幕定妆 -> `Ref2VA` 后续全幕锁死）**
   - **第 1 幕（`minimax_h3_fl2va_hyperflow`）**：纯文生（或首帧图生）生成基准镜头，抽帧质检通过后固定基准参考图 `anchor_ref.png`（或直接使用用户提供的定妆/场景图）。
   - **第 2..N 幕（自动切 `minimax_h3_ref2va_hyperflow`）**：只要传入 `H3_IMAGE_REFS`（如 `/content/inputs/anchor_ref.png`），自动切换 `Ref2VA-HyperFlow` 并同时启用四维锁：
     - **`image_start`（`image_prompt_type="S"`）**：上一幕最后一帧，保证动作姿态丝滑衔接；
     - **`image_refs`（`video_prompt_type="I"`）**：原始基准定妆/舞台图，每幕强行拉回原人物五官、服装纹路与固定舞台结构，彻底终结“背景跨幕乱跳”与“细节越传越偏”；
     - **`audio_guide` + `audio_prompt_type="AS"`**：传入同一条完整 BGM/人声，由 Wan2GP 按滑动窗口原生切片同步驱动画面，彻底消灭“每 15 秒音乐硬切”；
     - **原生滑窗（`sliding_window_size=124`，`overlap=18`，`discard_last_frames=5`，`multi_prompts_gen_type="PW"`）**：空行（`\n\n`）分隔分幕动作，单次大幕连贯推进。
2. **双层剧本模板（全局不变锁 `H3_SCENE_LOCK` + 分幕动作表）**
   - 通过 `H3_SCENE_LOCK` 锁死角色外观、服装、舞台结构、灯光与固定机位；
   - `Ref2VA` 模式下自动封装为实测验证过的 `subject_definitions` + `summary` + `retention_analysis` + `detailed_description` 结构；
   - **防字面幻觉规则**：严禁在提示词中出现易触发动物/异物幻觉的隐喻词（如拍“骑马舞”严禁写 `horse/riding/reins/gallop`，改用纯肢体动作描述并加 `solo dancer only, empty floor, no animals`）。
3. **跨幕无停顿拼接规范**
   - 拼接第 `2..N` 幕时，对第 2 幕起裁剪首帧重复锚点 `0.042s`（1 帧 @ 24fps），以 `libx264 -crf 17 -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart` 统一封装。

---

## 二、Colab 全设备自动适配与三档性能预设

[remote_worker.py](../../desktop-studio/src/remote_worker.py) 与可视化工作室 [MiniMax_H3_Visual_Studio.ipynb](../../notebooks/MiniMax_H3_Visual_Studio.ipynb) 均内置 `detect_runtime_hardware()` 自动探测：

| Colab 运行时设备 | 自动下发引擎策略 | 说明 |
| :--- | :--- | :--- |
| **`T4 GPU`（12GiB 标准 RAM）** | `--fp16 --profile 5 --attention sdpa` | 免费 T4 实测最稳，内存锁在 `5.2~6.7 GiB` 零 OOM |
| **`T4 GPU` + 开启`高 RAM`** | `--fp16 --profile 4 --preload 6000 --attention sdpa` | 高 RAM 解除 12G 限制，降低换页开销 |
| **`L4 GPU`（22.5GB VRAM）** | `--bf16 --profile 4 --preload 12000 --attention sdpa` | Ada 架构 BF16 加速 + 12GB 显存常驻，默认开启拍完自动停机 |
| **`A100 GPU`（40GB / 80GB）** | `--bf16 --profile 3 --preload 24000`（80G 切 `profile 1`） | 绝大部分权重常驻显存，高速出片，默认开启拍完自动停机 |
| **`H100 GPU` / `G4 GPU`（80~96GB）** | `--bf16 --profile 1 --attention sdpa` | 全模型常驻零卸载极速出片，默认开启拍完自动停机 |
| **`CPU` / `v5e-1` / `v6e-1 TPU`** | **友好中文拦截** | Wan2GP 依赖 NVIDIA CUDA/Triton，不支持 TPU 与实用级 CPU 推理，启动时直接提示切换 GPU |

以下 4 个画质/速度预设（通过 `H3_PRESET` 选择）全部已在标准 **Tesla T4（15.36 GB VRAM / 12 GiB RAM）** 上完成硬件实测：

| 预设名 (`H3_PRESET`) | 分辨率 | 步数 / 阶段 | VAE 档位 | T4 实测资源峰值 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`speed`（极速档）** | `832x480` | `4 步` (1 Phase) | `lightvae_int8` | ~`4.3 GiB` RAM / ~`2.3 GB` VRAM | 提速约 33%，快速试镜、动作验证、草稿预演 |
| **`balanced`（均衡档 · 默认）** | `832x480` | `6 步` (1 Phase) | `int8_convrot` | **`5.2 GiB` RAM / `2.6 GB` VRAM** | 清晰无涂抹，四维 Ref2VA 锁死主力档（~75~85s/步） |
| **`quality_480p`（长片高细档）** | `832x480` | `8 步` (1 Phase) | `int8_convrot` | ~`5.2 GiB` RAM / ~`2.6 GB` VRAM | HyperFlow 原生最高细节 8 步调度，兼顾长片耗时 |
| **`quality`（原生 720p 两阶段超分）** | `1280x720` (实出 `1280x704`) | **`6+3 步` (`guidance_phases=2`)** | `int8_convrot` | **`6.7 GiB` RAM / `5.5 GB` VRAM**（零 OOM） | 内置 3D 潜空间放大，线条与五官锐度跃升（~21.5 分钟/5.2s 窗口，适合精品短片或 Pro L4） |

---

## 三、核心运行铁律

1. **动态发现账号（禁止硬编码）**  
   每次执行前先调用 `colab_list_accounts(refresh_usage=True)` 获取账号 `tier`、`ccu_balance` 与 `cooldowns`。
2. **禁止用 `colab_run_ephemeral` + 必须 2~5 分钟轻量心跳保活**  
   - 必须复用具名持久会话（如 `session_name="h3-task"`）。
   - Colab 免费版约 12–15 分钟无内核活动即回收容器，后台推理启动后必须每 **2~4 分钟** 发轻量 `colab_exec_code` 查 `/content/h3_status.json` 与进程日志。
3. **远程路径铁律（Contents API 根目录规则）**  
   传递给 `colab_upload_file` / `colab_download_file` 的 `remote_path` **必须以 `content/` 开头（无前导 `/`）**：
   - Worker 脚本：`content/h3_bin/h3_free_t4.py` / `content/h3_bin/h3_pro_l4.py`
   - 参考图与音轨：`content/inputs/<name>.png`、`content/inputs/<bgm>.wav`
   - 输出视频：`content/outputs/h3_free_t4_output.mp4`
4. **本地产物保存与链接规范**  
   成片保存于 `desktop-studio/data/jobs/<job_id>/output/` 下对应项目目录，交付时必须提供可点击 `file://` 链接并先抽帧目视核验。

---

## 四、标准作业流程 (SOP)

1. 调用 `colab_list_accounts(refresh_usage=True)` 选择目标账号；向用户确认目标预设档位（默认 `balanced`，可选 `speed` / `quality_480p` / `quality`）。
2. 上传 [remote_worker.py](../../desktop-studio/src/remote_worker.py) 到 `content/h3_bin/`；若已有定妆参考图或整段 BGM，一并上传到 `content/inputs/`。
3. **首幕定基调**：先跑 1 窗口（`H3_FRAMES="124"`，`H3_PRESET="balanced"`），下载抽 4 帧目视核验无幻觉、画风过关后，提取基准图 `anchor_ref.png` 与末帧 `act1_last.png`。
4. **后续长片四维锁死接力**：设置 `H3_PRESET` + `H3_SCENE_LOCK` + `H3_IMAGE_START`（上一幕末帧）+ `H3_IMAGE_REFS`（原始 `anchor_ref.png`）+ `H3_AUDIO_GUIDE`（完整 BGM）+ `H3_FRAMES="240~360"`，后台运行并每 **4 分钟** 心跳轮询。
5. 拉回各幕成片，按 `0.042s` 首帧去重规则做 `ffmpeg` 拼接与 6 帧全片抽检；若使用了 **Pro 账号**，下载完成后**立即调用 `colab_stop_runtime(...)`**。
6. 若需继续拉高至 1080p/4K 或 60fps，可衔接 `/colab-video` 在免费 T4 账号池完成超分补帧。
