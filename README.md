# AI Edge Engineer 进阶计划与实战代码库

本仓库统一托管了 **AI Edge Engineer 12周进阶计划** 的学习文档与每日实战练习代码。

- **学习大纲**：请参阅 [plan.md](./plan.md)
- **知识图谱**：请参阅 [knowledge_graph.md](./knowledge_graph.md)

---

## 🌐 个人文档网站 (VitePress)

本项目已集成 **VitePress** 个人文档网站框架，支持通过精美的网页界面阅读全套 12 周（84 天）学习笔记与大纲：

### 本地阅读与开发

```bash
# 1. 安装项目依赖
npm install

# 2. 启动本地文档开发服务器 (热重载)
npm run docs:dev

# 3. 静态网页打包 (产物位于 .vitepress/dist)
npm run docs:build

# 4. 本地预览打包产物 (启动预览服务器)
npm run docs:preview
```

启动开发服务器后在浏览器打开 `http://localhost:5173`，或者在打包后启动预览服务器并在浏览器打开 `http://localhost:4173`，即可获得带侧边栏树状导航、全文搜索与深色模式的离线网页阅读体验。

### 在线发布 (GitHub Pages)

仓库已集成 GitHub Actions 自动化部署流水线 (`.github/workflows/deploy.yml`)。提交代码至 `main` 分支后，在仓库 **Settings -> Pages** 中设置 Source 为 **GitHub Actions**，系统将自动发布到 GitHub Pages 页面。

---

## 1. 环境准备

本项目的 Python 脚本依赖 `numpy`、`matplotlib`、`psutil` 和 `scipy`。建议使用 Conda 建立隔离的虚拟环境。

### 安装 Conda 环境

```bash
# 1. 创建 python 3.10 环境
conda create -n edge-ai python=3.10 -y

# 2. 激活环境
conda activate edge-ai

# 3. 安装依赖包
pip install numpy matplotlib psutil scipy
```

---

## 2. 脚本运行指南

所有的实战练习脚本已经与文档协同放置在对应的阶段和星期文件夹中。执行以下命令前，请确保当前终端的 Working Directory 为本仓库根目录，且已激活 `edge-ai` 环境。

### 运行 Phase 1 / Week 1 脚本 (NumPy 与基础)

```bash
# Day 1: NumPy 连续内存模型与 Python 列表指针数组对比
python phase1/week1/day1.py

# Day 2: 维度 (Axes) 与广播机制 (Broadcasting) 图像归一化模拟
python phase1/week1/day2.py

# Day 3: 行优先 (C) vs 列优先 (F) 求和的 CPU Cache 命中率与 Strides 实验
python phase1/week1/day3.py

# Day 4: 原生 Python 三层嵌套循环矩阵乘法性能 Benchmark 压测
python phase1/week1/day4.py
```

### 运行 Phase 1 / Week 2 脚本 (Transformer 基础)

```bash
# Day 8: Softmax 数值溢出风险与 Stable Softmax (数值稳定版) 实现对比
python phase1/week2/day8.py
```

---

## 3. VS Code 开发环境适配

本仓库包含预设的 VS Code 工作区配置文件：
- `.vscode/settings.json` 和 `ai-edge-engineer-plan.code-workspace`

当你使用 VS Code 打开 [ai-edge-engineer-plan.code-workspace](./ai-edge-engineer-plan.code-workspace) 时，Python 扩展会自动识别并激活 Conda `edge-ai` 虚拟环境。
