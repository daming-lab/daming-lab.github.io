# Day 1: 环境配置与 NumPy 内存模型

## 今日目标
搭建 AI 开发环境，并从内存物理布局的角度理解 `ndarray`。

## 详细任务

### 1. 环境搭建 (30 min)
- **Miniconda 安装**：确保你的 Python 环境是隔离的。
    ```bash
    conda create -n edge-ai python=3.10
    conda activate edge-ai
    pip install numpy matplotlib
    ```
- **IDE 配置**：推荐 VS Code + Jupyter Extension，方便实时观察张量形状。

### 2. 核心概念：为什么是 NumPy？ (45 min)
- **底层表示**：理解 `np.ndarray` 是对 C 语言数组的封装。
- **内存连续性**：对比 Python List（存储对象的指针，内存碎片化）与 NumPy（存储原始字节，内存连续）。
- **实验**：使用 `id(element)` 查看 List 中各元素的地址，感受其随机性。

### 3. 实战练习 (60 min)
- **任务**：创建一个 `float32` 类型的万级数组，并修改其中一个元素。
- **深入**：查看 `arr.nbytes` 和 `arr.itemsize`，计算 1GB 内存能存多少个 `float16` 权重。

## 推荐阅读
- [NumPy 官方文档 (English)](https://numpy.org/) —— 最权威、最实时的参考手册
- [菜鸟教程 NumPy 教程](https://www.runoob.com/numpy/numpy-tutorial.html) —— 适合语法快速查阅
- [CS231n NumPy 教程 (知乎/GitHub 中文版)](https://github.com/whyscience/CS231n-Note-Translation_CN/blob/master/CS231n%201%EF%BC%9APython%20Numpy%E6%95%99%E7%A8%8B.md) —— AI 工程师必读精品
- [Visual NumPy (动画演示)](https://jalammar.github.io/visual-numpy/) —— 理解内存布局的神器

---
> [!TIP]
> 记录下你在 List vs NumPy 内存占用上的观察，这是端侧开发对“显存”敏感的第一步。

## 学习记录
- **环境激活**：`conda activate edge-ai`（进入专属工具箱）
- **环境退出**：`conda deactivate`（回到系统默认环境）

## TODO
- [ ] **工程最佳实践**：坚持“一个项目 = 一个独立目录 + 一个专属 Conda 环境”，避免由于库版本冲突导致的后期部署失败。
