# Google Colab Notebooks

本目录提供 3 份经过实测验证的独立 `.ipynb` 笔记本，**无需安装任何本机桌面软件**，可直接在浏览器导入 Google Colab 运行。

| Notebook | 推荐算力 | 核心特点 | 一键打开 |
| :--- | :--- | :--- | :--- |
| **[`MiniMax_H3_Visual_Studio.ipynb`](MiniMax_H3_Visual_Studio.ipynb)** | Free T4 / Pro L4 / A100 | **推荐首选**：内置 Gradio 可视化工作室界面、自动硬件探测、四维锁连拍与预设切换 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/deancyl/colab-minimax-h3-studio/blob/main/notebooks/MiniMax_H3_Visual_Studio.ipynb) |
| **[`MiniMax_H3_Free_T4_GDrive.ipynb`](MiniMax_H3_Free_T4_GDrive.ipynb)** | Free T4 (15GB VRAM) | 免费 T4 极简表单版，原生挂载 Google Drive 缓存 22GB+ 模型权重，支持 Wan2GP 原生滑窗故事模式 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/deancyl/colab-minimax-h3-studio/blob/main/notebooks/MiniMax_H3_Free_T4_GDrive.ipynb) |
| **[`MiniMax_H3_Pro_L4.ipynb`](MiniMax_H3_Pro_L4.ipynb)** | Pro L4 / A100 / H100 | 付费高速出片版，启用 BF16 + 权重常驻显存，内置超时看门狗与拍完自动停机防烧 CCU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/deancyl/colab-minimax-h3-studio/blob/main/notebooks/MiniMax_H3_Pro_L4.ipynb) |

## 使用建议
1. 打开后先在 Colab 顶部菜单选择 **代码执行程序 → 更改运行时类型 → GPU（T4 / L4 / A100）**（不支持 TPU 与 CPU）。
2. 如需**多账号自动抢卡、掉线接力、后台无浏览器常驻与本机无缝拼接**，推荐使用 [`desktop-studio/`](../desktop-studio/README.md) 桌面客户端。
