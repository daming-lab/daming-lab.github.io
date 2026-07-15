# Day 9: 多头注意力 (MHA) 数学实现

## 今日目标
手写核心 Attention 公式，理解 Q, K, V 的投影与缩放逻辑。

## 详细任务

### 1. 核心公式拆解 (45 min)
- **公式回顾**：$\text{Attention}(Q, K, V) = \text{softmax}(\frac{QK^T}{\sqrt{d_k}})V$。
- **缩放因子 ($\sqrt{d_k}$)**：为什么要除这个数？（防止极小的梯度导致学习停滞）。

### 2. 多头 (Multi-Head) 的逻辑 (60 min)
- **任务**：理解如何将隐藏维度 `H` 切分为 `N` 个 Head。
- **实验**：使用 `transpose` 和 `reshape` 实现 Head 的切分与合并，确保 Batch 轴位置正确。

### 3. 实战练习：语义注意力分析 (60 min)
- **核心场景**：以 `"我想吃水果，最好是苹果"` 为输入，分析语义关联。
- **具体任务**：
    1. **语义建模**：参考下方的 Embedding 表构造输入张量 $X$ (Shape: [7, 3])。
    2. **投影计算**：定义三个投影矩阵 $W_Q, W_K, W_V$ (Shape: [3, 3])。
       *   *初级建议*：全部初始化为**单位矩阵 (Identity Matrix)**，这样 $Q=X, K=X, V=X$，最容易观察原始语义的相关性。
       *   *进阶建议*：尝试给 $W_Q$ 的“偏好”维度设置更高权重，观察“苹果”是否会更强烈地注意到“最好是”。
    3. **实现算法**：手写 `scaled_dot_product_attention` 函数。
    4. **逻辑验证**：验证计算出的 Attention Map 是否符合预期（如 Apple 关注 Fruit）。
- **挑战**：尝试添加一个 **Mask** 屏蔽掉分词中的“，”号。

#### 附：模拟 Embedding 参考表 (d_model=3)
| Token | 向量 [食物, 动作, 偏好] | 说明 |
| :--- | :--- | :--- |
| 我 | `[0.0, 0.1, 0.1]` | 普通主语 |
| 想 | `[0.1, 0.8, 0.5]` | 意图与动作强关联 |
| 吃 | `[0.6, 1.0, 0.1]` | 核心动词，与食物中度关联 |
| 水果 | `[1.0, 0.0, 0.0]` | 纯食物语义 |
| ， | `[0.0, 0.0, 0.0]` | 无语义符号 |
| 最好是 | `[0.0, 0.2, 1.0]` | 纯偏好说明 |
| 苹果 | `[0.9, 0.1, 0.3]` | 强食物语义，带微弱偏好 |

## 推荐阅读
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)
- [Zhihu: Multi-Head-Attention的作用到底是什么](file:///Users/wudaming/Workplace/Personal/ai-edge-engineer-plan/phase1/week2/zhihu_mha_role.md)

---
> [!IMPORTANT]
> 理解 $QK^T$ 是在计算相关性矩阵，这是 Transformer 能够并行处理长文本的核心秘密。
