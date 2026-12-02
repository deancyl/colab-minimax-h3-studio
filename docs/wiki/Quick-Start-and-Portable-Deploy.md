# 快速部署、便携外发与 Agent Skill 导入

## 方式一：Windows 桌面客户端（最推荐）

### 1. 使用 Release 便携包（零 Git 依赖）
1. 前往 [Releases](https://github.com/deancyl/colab-minimax-h3-studio/releases/tag/v0.1.0) 下载 `Colab-MiniMax-H3-Studio-v0.1.0-Windows-Portable.zip`。
2. 解压至本地目录（建议路径不含特殊符号，例如 `D:\Tools\Colab-MiniMax-H3-Studio\`）。
3. 确认本机已安装 **Python 3.10+** 与 **FFmpeg**（终端执行 `ffmpeg -version` 可见版本号）。
4. 运行首次安装脚本创建独立虚拟环境：
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
   ```
5. 双击 `run-gui.vbs` 无黑框启动应用（首次可运行 `.\create-shortcut.ps1 -AlsoDesktop` 生成桌面图标）。
6. 在界面右上角点击 **`+ 绑定 Google 账号`**，按 OAuth 指引粘贴回调链接或授权码即可完成多账号绑定。

### 2. 自行打包分享给他人
在 `desktop-studio/` 目录执行：
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\export-portable.ps1
```
生成的 `dist/Colab-MiniMax-H3-Studio-Portable.zip` 仅包含纯源码与零个人数据的 `vendor/colab-bridge` 引擎骨架，**绝对不会打包你的 OAuth Token、本地视频存档或浏览器配置**。

---

## 方式二：Google Colab Notebook（浏览器零安装）

无需安装 Python 或 FFmpeg，直接在浏览器打开以下任一 Notebook：

1. **[MiniMax_H3_Visual_Studio.ipynb](https://colab.research.google.com/github/deancyl/colab-minimax-h3-studio/blob/main/notebooks/MiniMax_H3_Visual_Studio.ipynb)**：可视化工作室界面，支持免费 T4 与 Pro L4/A100 自动适配。
2. **[MiniMax_H3_Free_T4_GDrive.ipynb](https://colab.research.google.com/github/deancyl/colab-minimax-h3-studio/blob/main/notebooks/MiniMax_H3_Free_T4_GDrive.ipynb)**：免费 T4 + Google Drive 挂载缓存 + 原生滑窗故事模式。
3. **[MiniMax_H3_Pro_L4.ipynb](https://colab.research.google.com/github/deancyl/colab-minimax-h3-studio/blob/main/notebooks/MiniMax_H3_Pro_L4.ipynb)**：Pro L4/A100 高速出片 + 超时自毁看门狗。

> 提示：运行前请在 Colab 菜单选择 **代码执行程序 → 更改运行时类型 → GPU**。

---

## 方式三：导入 AI Agent Skill

仓库中的 [`skill/colab-minimax-h3/SKILL.md`](https://github.com/deancyl/colab-minimax-h3-studio/blob/main/skill/colab-minimax-h3/SKILL.md) 遵循标准 Agent Skill 规范：
- 将 `skill/colab-minimax-h3/` 文件夹复制到你的 Antigravity / Claude / Cursor Skills 目录即可启用 `/colab-minimax-h3`。
- 配合已连接的 Colab MCP 工具（如 `colab-bridge`），AI 助手将自动遵循硬件红线、4 分钟心跳保活、Pro 拍完立刻停机与四维锁分幕 SOP 完成全自动出片。
