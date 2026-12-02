# Google Drive 共享缓存与真断点续传

## 一、为什么采用“单网盘全账号共享”架构？

通过实测 Google Drive v3 API 与 `drive.file` OAuth Scope，我们验证了两条关键事实：
1. `drive.file` 权限下，跨账号直接读取另一个账号分享的文件会返回 `HTTP 404`；且部分免费账号名下甚至没有活跃的 GCP 项目（无法自行调用 Drive API）。
2. 因此，最优解是 **选定 1 个大空间 Google Drive 账号作为共享缓存盘**，全账号池共用其目录下的 `ColabMiniMaxH3_Cache/`（仅需存 1 份 ~22–36 GB 权重，所有 Colab 账号通用）：

```text
ColabMiniMaxH3_Cache/
├── ckpts/                           # L1 模型权重共享缓存（FL2VA / Ref2VA / VAE / Qwen3-VL / LTX2）
└── jobs/
    └── <job_id>/
        ├── audition.mp4             # L2 云端断点：试镜成片
        ├── act_01.mp4               # L2 云端断点：第 1 幕成片
        └── act_02.mp4               # L2 云端断点：第 2 幕成片
```

---

## 二、安全机制：零持久凭证落盘

- 本地客户端在每次启动推理前和出片后，各向共享网盘账号实时签发一次 **60 分钟短效 `access_token`**，连同 `X-Goog-User-Project` 写入临时文件传至 Colab VM。
- 远端 `remote_worker.py` 启动后通过 `_consume_drive_auth()` **读入内存并立即 `unlink()` 删除磁盘文件**。
- `access_token` 绝不写入 `job.json`、前端状态或运行日志。

---

## 三、按需增量下载 + HuggingFace 版本核验

- **按需跳过无关 14GB 大文件**：跑 `FL2VA`（试镜）时自动跳过 `Ref2VA` 14GB 权重；跑 `Ref2VA`（连拍）时自动跳过 `FL2VA` 14GB 权重；跑 480p 时跳过 720p 潜空间放大器，大幅节省换机恢复耗时与空间。
- **可选启动前核验 HuggingFace 版本**：开启后，恢复权重前会以 5 秒超时向 HuggingFace 发送轻量 `HEAD` 请求比对 ETag 与文件大小；
  - 未更新：直接复用 Google Drive 缓存（零 HF 下载）；
  - 已更新：由 Wan2GP 拉取最新权重，出片后通过 Drive API **`PATCH` 原位覆盖旧 `file_id`**，绝不产生重复的 14GB 孤儿副本。

---

## 四、真正的字节级 & 分片级断点续传

1. **上传真断点续传（Colab → Drive）**：
   - 使用 Google Drive Resumable Upload 协议（`32MB` 分块），将会话 URI 持久化到 `.drive_upload_resume.json`。
   - 遇到断网、503 或重试时，先发送 `PUT Content-Range: bytes */<total>` 查询服务端已接收的准确字节偏移（HTTP `308 Resume Incomplete`），**直接从断点字节继续传，不重传已完成部分**。
2. **下载真断点续传（Drive → Colab / Drive → 本机）**：
   - 采用 6 路并发 HTTP `206 Partial Content` Range 分片下载，搭配 `.drv.part` 与 `.drv.part.json` 分片位图记录。
   - 中途断开重试时跳过已校验完成的 chunk，直接续传剩余分片，全部校验通过后原子重命名落盘。

---

## 五、首次启用 GCP 条款 / Drive API 引导与跨重启记忆

- **内置浏览器一键引导**：若你指定的网盘账号首次通过 API 访问 Google Drive 时返回 `UREQ_TOS_NOT_ACCEPTED`（尚未同意 Google Cloud 通用服务条款）或尚未开启 `drive.googleapis.com`，桌面端会立即展示引导卡片，提供 **一键打开官方同意页/启用页按钮 + 复检按钮**，绝不静默跳过。
- **安全退出跨重启记忆**：
  - 界面上切换共享网盘账号或开关后，立即持久化至 `config/config.json`，下次启动自动还原；
  - 每个任务实际挂载成功后会将 `drive_cache_resolved_account` 写进 `job.json`；重启后点击「断点续拍」会自动锁定该任务原网盘，就算后续切了其他网盘也会自动回查旧网盘的 L2 云端分幕断点。
