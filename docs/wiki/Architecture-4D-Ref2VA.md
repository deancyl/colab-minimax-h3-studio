# 四维防漂移连贯长片架构 (FL2VA → Ref2VA)

## 一、为什么传统文生视频长片一定会“崩脸/跳背景”？

如果单纯用“上一幕最后一帧图生下一幕（I2V）”循环拼接：
- 第 2 幕相对第 1 幕有轻微模糊/色偏；
- 第 3 幕放大第 2 幕的误差；
- 到第 4 幕时，人物五官、服装纹路与背景结构会像复印机反复复印一样彻底雪崩漂移。

---

## 二、两阶段四维锁方案

本项目的 `desktop-studio/src/remote_worker.py` 与 `notebooks/` 实现了经 T4 实测验证的双引擎接力方案：

### 阶段 1：5 秒定妆试镜（`minimax_h3_fl2va_hyperflow`）
- 先用 `balanced`（`832x480`, 6 步, `int8_convrot`）或 `speed`（4 步）快速生成 **5 秒（124 帧）** 试镜视频。
- 本机 FFmpeg 自动均匀抽取 4 张候选帧供人工确认画风与主角外观（无畸变、无幻觉），选定其中 1 帧作为全片唯一基准锚点 **`anchor_ref.png`**。
- 若你已有现成的主角定妆照，可直接上传并点击 **「跳过试镜：直接按定妆图连拍全片」**。
- 如果目标成片就是 `5 秒` 且所选正式画质与试镜档位一致，确认选帧后将**零重拍直接复用试镜 MP4**。

### 阶段 2：全片四维锚定连拍（`minimax_h3_ref2va_hyperflow`）
一旦传入 `image_refs`（`anchor_ref.png`），自动切换至 `Ref2VA-HyperFlow` 并同时开启四维约束：

1. **动作连续锁（`image_start` / `image_prompt_type="S"`）**：第 `N` 幕以第 `N-1` 幕最后一帧作为起手帧，保证动作姿态自然衔接。
2. **外观与舞台防漂移锁（`image_refs` / `video_prompt_type="I"`）**：每一幕都强制参考原始 `anchor_ref.png`，将五官、发型、服饰与背景结构拉回初始基准。
3. **音乐节拍同步锁（`audio_guide` / `audio_prompt_type="AS"`）**：支持上传整首 BGM，按各幕时间轴精确切片并原生驱动画面节奏，避免每幕音乐硬切。
4. **结构化场景文本锁（`scene_lock` + 分幕动作）**：自动封装为 `subject_definitions` + `summary` + `retention_analysis` + `detailed_description` 格式。

### 阶段 3：无停顿无缝拼接
- 本机 FFmpeg 拼接第 `2..N` 幕时，自动裁掉第 2 幕起首帧重复锚点 **`0.042s`（1 帧 @ 24fps）**，避免跨幕出现轻微卡顿；统一按 `libx264 -crf 17 -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart` 封装。

---

## 三、Tesla T4（15.36GB VRAM / 12GiB RAM）硬件实测红线

以下结论全部经过真实 Free T4 容器压测验证：

| 配置项 | 强制策略 | 实测原因 |
| :--- | :--- | :--- |
| **Wan2GP 内存档位** | `--profile 5 --fp16` | 严禁在 12GiB 标准 RAM T4 上强开 `--profile 4 --preload 9500`：仅提速 ~3%，却将系统内存推到 `10GiB / 12GiB` 极易 OOM 崩溃 |
| **注意力后端** | `--attention sdpa` | 严禁在 T4 (`sm_75`) 上开启 `sol3`：会触发 50 层 CUDA Graph + DP4A 编译卡顿（单步超 3 分钟且内存暴涨） |
| **防字面幻觉规则** | 内置关键词预警 | 描述“骑马舞”等隐喻动作时严禁出现 `horse / riding / reins / gallop`，否则模型会真的画出一匹马；应改写为纯肢体动作并附加 `solo dancer only, empty floor, no animals` |
| **Free T4 + 720p 长片** | 自动 5 秒微幕切分 | T4 原生 720p 两阶段单窗口约 `21~28` 分钟；若单幕跑 15 秒（4 窗口 ~112 分钟）会撞上 Free T4 约 100 分钟重负载回收红线，因此自动切分为 5 秒微幕逐幕落盘 + 云端备份 |
