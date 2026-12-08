# Colab MiniMax-H3 Studio (`colab-minimax-h3-gui`)

独立隔离的 **MiniMax-H3 云端连贯视频生成桌面客户端**（复用已绑定 Colab 账号池或外发独立绑号使用，与 `minimax-h3-colab` 及 `/colab-minimax-h3` Skill 互不干扰）：

- **账号区彻底区分 Free / Pro**：
  - `🆓 免费模式`：仅显示并勾选 `Free` 账号，显卡锁死 `T4 GPU`，支持多号 `503`/掉线自动轮换接力，**绝不静默动用 Pro 额度**；试镜选帧等待期自动 **150 秒轻心跳保活**（最长 45 分钟），保住 15GB+ 模型缓存。
  - `⚡ Pro 付费模式`：按需挑选 `L4 / T4 / A100 / G4 / H100` 及 `高 RAM`，试镜完成后 **3 分钟无操作自动停机**，全片结束/失败/取消后立即释放止费。
- **两段式四维防漂移出片流**：先拍 5 秒快速试镜选定 `[1..4]` 定妆帧（或直接上传主角定妆照跳过试镜），再开启 `Ref2VA` 四维锁定（首帧衔接 + 原定妆图锁脸锁舞台 + 整首 BGM 按幕驱动 + 全局固定场景）连拍 `5s / 15s / 30s / 60s` 全片并由本机 `FFmpeg` 无停顿合成播放。

## 启动与打包

- **本机无黑框桌面启动**：双击 [run-gui.vbs](file:///tools/colab-minimax-h3-gui/run-gui.vbs) 或先运行 `.\create-shortcut.ps1 -AlsoDesktop` 生成桌面快捷方式。
- **调试启动 / 停止**：`.\run.ps1` / `.\stop.ps1`
- **打包外发给他人电脑**：运行 `.\export-portable.ps1` 生成干净便携包 `dist/Colab-MiniMax-H3-Studio-Portable.zip`（不含任何本机 Token 与视频存档）；对方解压后运行 `.\install.ps1` 即可独立安装并通过界面右上角 `+ 绑定 Google 账号` 登录使用。
