# Day 6: 高维张量与模型权重模拟

## 今日目标
摆脱 2 维限制，掌握处理深度学习中真实 3/4 维数据的能力。

## 详细任务

### 1. 深度解析：张量维度分布与底层逻辑 (45 min)

在 AI 边缘计算中，理解维度的本质是进行算子优化（Kernel Optimization）和内存管理的前提。

#### **A. 计算机视觉 (CV)：4D 张量与线性寻址**
张量不仅是逻辑上的多维数组，更是内存中的**一维寻址**。
- **线性寻址公式**：对于张量 `(N, C, H, W)` 中的元素 `(n, c, h, w)`，其内存偏移量为：
  $$Offset = n \times (C \times H \times W) + c \times (H \times W) + h \times W + w$$
- **布局博弈 (NCHW vs NHWC)**：
    - **NCHW (Channels First)**：同一通道数据连续。适合 GPU，因为 GPU 的并行核心能更高效地批量读取整片通道数据。
    - **NHWC (Channels Last)**：同一像素点通道连续。适合 CPU，因为像素点的 RGB 数据紧贴，能极大提高 CPU 缓存（L1/L2 Cache）的命中率。
- **Edge AI 视角**：在手机或嵌入式 NPU 上，常用 `NHWC` 以减少内存访问跳转，甚至存在私有的对齐格式（如分块存储）。

#### **B. 自然语言处理 (NLP)：Transformer 维度流转逻辑**
NLP 数据的核心是**序列对齐 (Alignment)** 与**特征深度 (Depth)**。
- **维度流转全程图解**：
    1.  **输入 (B, L)**：原始 Token 的 ID 序列。
    2.  **嵌入 (B, L, D)**：每个 ID 被映射为 $D$ 维向量。这是业务语义表达的开始。
    3.  **多头切分 (B, L, H, d_k)**：将 $D$ 维特征切分为 $H$ 个头（每头维度 $d_k = D/H$）。
    4.  **维度置换 (B, H, L, d_k)**：通过 `transpose(1, 2)` 将 “头” 维度提前。
- **核心逻辑**：为什么要换成 `(B, H, L, d_k)`？
    - 为了进行 **Batch Matrix Multiplication (BMM)**。
    - 这样对于每一个头 $H$，我们可以并行处理两个维度为 `(L, d_k)` 的矩阵乘法，结果生成的 `(L, L)` 矩阵每一项都代表了序列中词与词之间的 **Attention Score**。

> [!TIP]
> **知识小贴士：BERT 与 GPT**
> - **BERT (编码器系)**：Google 开发的“理解式”战神。擅长完形填空、语义理解。其工业标准维数为 `(Batch, 512, 768)`。
> - **GPT (解码器系)**：OpenAI 开发的“生成式”王者。擅长续写文本、对话。同样沿用 `(Batch, Seq, Hidden)` 的三维布局。
> - **联系**：两者在张量物理层面的数据形状（Shape）完全一致。

#### **C. 机制洞察：元数据、步长（Strides）与零拷贝**
理解为什么维度变换在 Python 层表现得如此之快。
- **Strides (步长)**：元数据中的核心。它定义了在某个轴上移动 1 个元素需要在物理内存中跨越多少个 Byte。
- **零拷贝转置 (Zero-copy Transpose)**：
    - `np.transpose` 或 `tensor.permute` **不移动任何内存数据**。
    - 它仅仅修改了元数据（Header）中的 `Shape` 和 `Strides` 定义。所以即使对于 GB 级的张量，转置操作也是 $\mathcal{O}(1)$ 复杂度的。
- **连续性 (Contiguity) 与 .contiguous()**：
    - 转置后的张量逻辑顺序与内存物理顺序不一致。许多算子要求内存物理连续。调用 `.contiguous()` 才会真正引发一次 **Memory Copy**，将数据重新排布。

### 2. 形状变换 (Reshape) 的安全性 (60 min)
- **任务**：创建一个一维数组，通过 `reshape` 转化为 `(2, 3, 4)`。
- **深度检查**：Reshape 后，数据的底层内存存储顺序发生了改变吗？（参考 Day 3 的 Strides）。

### 3. 实战练习 (60 min)
- **权重提取模拟**：
    - 下载一个 Transformer 的层级权重（模拟数据）。
    - 针对 (Batch, 512, 768) 的输入，进行一次 Linear 层投影计算（输出为 1024）。
    - 尝试手动剥离 Batch 轴，理解单样本推理的逻辑。

## 推荐阅读

### 1. NLP 核心原理
- [图解 Transformer](https://cuijiahua.com/blog/2021/01/dl-basics-3.html) (Jack Cui：直观展示三维数据的堆叠与变换)
- [词嵌入 Embedding 详解](https://zhuanlan.zhihu.com/p/344267232) (简单清晰解释 ID 如何变成高维特征)

### 2. CV 与内存布局
- [图解：NCHW 与 NHWC 空间分布](https://blog.csdn.net/bxlover007/article/details/144994620) (包含直观的 3D 渲染图与内存映射)

---
> [!NOTE]
> 在 NLP 模型中，大部分 Bug 都源于维度对齐错误。养成随时打印 `tensor.shape` 的习惯。
