# Colab MiniMax-H3 Studio Wiki

欢迎来到 **Colab MiniMax-H3 Studio** 官方技术文档中心！本项目围绕 Google Colab（含免费 Tesla T4 与 Pro L4/A100/H100）打造了一套**四维防漂移长片视频生成体系**，解决开源视频生成模型在免费算力上的三大老大难问题：

1. **画风与人物跨幕漂移**：通过 `FL2VA → Ref2VA` 四维锚定 + **防糊精选尾帧 + 双参考锁脸（全局锚点 + 上幕延续）+ 60ms 音频平滑淡化**，摆脱“5 秒抽卡”。
2. **免费 T4 抢卡难、易断连 & Pro 高峰缺货**：通过 **挂机模式（Goal-Loop）**、Free 查后再抢串行接力、Pro 持续守卡 + CCU 止损红线 + 重启 10 秒自动续拍实现过夜级稳定出片。
3. **每次换机重下 22~36 GB 权重太慢**：通过 **Google Drive 单网盘三档分级共享缓存 + HTTP 308/206 真断点续传 + 异步实时上传进度 + L2 分幕云端自愈**，实现跨账号复用同一份模型与分幕进度。
4. **Pro L4 / A100 算力潜能最大化**：A100 40G/80G 解锁 20B Pruned + 32B Q4 + Regenerate 2K；L4 24GB 启用 Profile 4 Dynamic 错峰卸载 + 方案 C（14B + 原生 `X2-Detail INT8 VAE` 直出 `1664×960`）。

---

## 三种形态如何选择？

| 使用场景 | 推荐组件 | 说明 |
| :--- | :--- | :--- |
| Windows 日常高频出片、多免费号接力、断网续拍 | **[Windows 桌面客户端 (`desktop-studio/`)](Quick-Start-and-Portable-Deploy.md)** | 功能最完整，支持多号竞速、Drive 真断点续传、实时去噪预览、FFmpeg 自动无缝合成 |
| 零本地环境、Mac/Linux/平板浏览器直接体验 | **[Colab Notebooks (`notebooks/`)](Quick-Start-and-Portable-Deploy.md#方式二google-colab-notebook浏览器零安装)** | 一键在 Colab 打开 `MiniMax_H3_Visual_Studio.ipynb` 即可运行 |
| 接入 AI 编程助手自动调度出片 | **[Agent Skill (`skill/colab-minimax-h3/SKILL.md`)](Quick-Start-and-Portable-Deploy.md#方式三导入-ai-agent-skill)** | 导入 Antigravity / Claude 等 Agent，直接通过 `/colab-minimax-h3` 按实测 SOP 执行 |

---

## 文档目录

- [🎬 四维防漂移连贯长片架构 (FL2VA → Ref2VA)](Architecture-4D-Ref2VA.md)
- [⚡ 多账号算力池、错峰竞速与容灾接力](Multi-Account-Pool-and-Failover.md)
- [☁️ Google Drive 共享缓存与真断点续传](Google-Drive-Cache-and-Resume.md)
- [🚀 快速部署、便携外发与 Agent Skill 导入](Quick-Start-and-Portable-Deploy.md)
- [🛠️ 常见报错排障与避坑指南 (FAQ)](Troubleshooting-and-FAQ.md)
