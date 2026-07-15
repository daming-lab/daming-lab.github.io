# AI Edge Engineer 进阶计划与实战代码库

本仓库统一托管了 **AI Edge Engineer 12周进阶计划** 的学习文档与每日实战练习代码。

- **学习大纲**：请参阅 [plan.md](file:///Users/wudaming/Workplace/Personal/ai-edge-engineer-plan/plan.md)
- **知识图谱**：请参阅 [knowledge_graph.md](file:///Users/wudaming/Workplace/Personal/ai-edge-engineer-plan/knowledge_graph.md)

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

当你使用 VS Code 打开 [ai-edge-engineer-plan.code-workspace](file:///Users/wudaming/Workplace/Personal/ai-edge-engineer-plan/ai-edge-engineer-plan.code-workspace) 时，Python 扩展会自动识别并激活位于 `/opt/homebrew/Caskroom/miniconda/base/envs/edge-ai` 路径下的 `edge-ai` Conda 虚拟环境。
