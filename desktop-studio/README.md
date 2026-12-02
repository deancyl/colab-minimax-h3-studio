# Colab MiniMax-H3 Studio（Windows 桌面客户端）

独立隔离的 **MiniMax-H3 云端连贯视频生成桌面客户端**，采用 **FastAPI + 原生 Web UI（Edge/Chrome `--app` 独立隔离模式）+ 内置多账号 Colab Bridge 引擎**，实现无终端黑框的桌面级体验。

---

## 环境要求

- **操作系统**：Windows 10 / 11 (x64)
- **Python**：Python 3.10 或更高版本（需勾选 Add to PATH 或可通过 `py -3` 调用）
- **FFmpeg**：系统 PATH 中可用 `ffmpeg` 与 `ffprobe`（用于抽帧、音频切片与 `0.042s` 首帧去重无缝拼接）
- **浏览器**：Microsoft Edge 或 Google Chrome（优先自动探测并以无地址栏独立应用模式启动；缺失时自动回退系统默认浏览器）

---

## 安装与启动

### 1. 首次一键安装（创建独立 `.venv`）
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
```

### 2. 日常桌面静默启动（无黑框）
- 直接双击 `run-gui.vbs`；
- 或生成桌面快捷方式：
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File .\create-shortcut.ps1 -AlsoDesktop
  ```

### 3. 调试启动 / 安全停止
- 控制台调试启动：`.\run.ps1`
- 停止后台服务：`.\stop.ps1`（或直接点击界面右上角 **「安全退出」**）

### 4. 打包便携外发包
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\export-portable.ps1
```
将在 `dist/Colab-MiniMax-H3-Studio-Portable.zip` 生成零个人账号 Token、零本地缓存视频的干净压缩包。

---

## 核心功能速览

1. **多账号绑定与 Free/Pro 隔离**
   - 点击右上角 `+ 绑定 Google 账号` 走官方 OAuth PKCE 流程绑定多个 Google 账号。
   - 免费模式自动过滤并锁定 Free 账号 + T4 GPU；付费模式支持选择 `L4 / T4 / A100 / G4 / H100` 与 `高 RAM`，并开启试镜 3 分钟自动停机护栏。
2. **Google Drive 单盘全号共享缓存 + 断点续传**
   - 只需选定 **1 个大空间 Google Drive 账号**（或保持自动选择），所有绑定账号（哪怕本身无 GCP 项目）均可共享同一份 `ColabMiniMaxH3_Cache` 模型缓存与分幕云端断点。
   - 如所选账号首次使用 Google Cloud/Drive API 需要同意条款或启用服务，界面会自动弹出 **一键打开浏览器按钮 + 复检按钮**，绝不静默失败。
   - 每次切换网盘账号或开关都会实时写入 `config/config.json`，安全退出重启后自动还原。
3. **两阶段四维防漂移出片**
   - **第 1 步（5 秒清晰试镜）**：快速验证主角外观、画风与场景，自动抽 4 帧供挑选定妆锚点（也可直接上传主角定妆照跳过试镜）。
   - **第 2 步（Ref2VA 全片连拍）**：勾选 `5s / 15s / 30s / 60s`（如选 `5s` 且档位与试镜一致则零重拍秒复用），自动逐幕拍摄并无缝拼接输出 MP4。

---

## 自动化测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
