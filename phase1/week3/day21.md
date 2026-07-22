# Day 21: 复盘：Phase 1 基础知识地图总结

恭喜你完成了 **Phase 1: 感知与表示图式 (Perceptual & Representation Schema)** 的全部 21 天学习！

在 **AI Edge 知识图谱** 中，Phase 1 的目标是帮助你打破对深度学习与大模型的“黑盒认知”，建立对**张量内存布局、Transformer 架构组件、自回归推理机制以及硬件性能瓶颈**的物理直觉。

今天我们将把过去三周的孤岛知识串联成面，并通过 **20 道底层架构自测题** 进行深度复盘，为进入 Phase 2 模型量化与压缩打下坚实的基石。

---

## 1. Phase 1 全局认知图式拓扑图

```mermaid
graph TB
    subgraph W1["Week 1: 张量与硬件底座直觉"]
        Memory["张量内存布局 (Strides, NCHW/NHWC)"] --> Vectorization["矢量化计算 (NumPy 图像处理)"]
        Vectorization --> GEMM["矩阵乘法 (GEMM) 硬件特性与缓存友好性"]
    end

    subgraph W2["Week 2: Transformer 架构解构"]
        Softmax["Safe Softmax (数值稳定性与溢出)"] --> MHA["多头注意力 (MHA / GQA 维度置换)"]
        MHA --> Norm["LayerNorm / RMSNorm (归一化)"]
        Norm --> FFN["MLP & GELU / SwiGLU 激活函数"]
        FFN --> Block["Transformer Block 组装与参数量计算"]
    end

    subgraph W3["Week 3: 动态推理与性能瓶颈"]
        Autoregressive["自回归解码 (Greedy Search)"] --> TwoPhase["Prefill vs Decode 两段式物理瓶颈"]
        TwoPhase --> KVCache["KV Cache 理论推演与显存占用公式"]
        KVCache --> CodeCache["手写 StaticKVCache 原型"]
        CodeCache --> Sampling["Temperature / Top-K / Top-P 采样"]
        Sampling --> Metrics["性能指标体系 (TTFT / TPOT / TPS)"]
    end

    GEMM --> Softmax
    Block --> Autoregressive
```

---

## 2. 三位一体工程视角整合 (Three-in-One Perspective)

通过 Phase 1 的学习，你应当建立起贯穿深度学习的“三位一体”视角：

```
                    [ 1. 数学理论 ]
              (Softmax, Attention, Top-P)
                         / \
                        /   \
                       /     \
   [ 2. 软件与架构组件 ] <-----> [ 3. 硬件物理限制 ]
 (MHA/GQA, Block, Cache)      (DRAM 带宽, FLOPs/Byte, SRAM)
```

1. **数学理论** 决定了算法的功能定义（如点积计算相关度、Softmax 映射概率）。
2. **架构组件** 决定了张量在内存中的数据流转与空间组织（如 Reshape/Transpose 维度置换）。
3. **硬件物理限制** 决定了算法在端侧执行时的真实瓶颈（如 Decode 受限于 DRAM 带宽，Prefill 受限于 ALU 算力）。

---

## 3. Phase 1 底层架构自测 20 问（附标准答案与分析）

请尝试闭卷思考以下问题，检验你是否彻底掌握了底层原理：

### 基础张量与硬件篇 (Week 1)
1. **问：什么是张量的 `Strides`（步长）？为什么转置 `transpose()` 后的张量在内存中往往不连续？**
   - *答*：`Strides` 规定了在多维张量中沿着某个维度移动 1 个元素时，在底层一维连续内存中需要跨越的字节/元素数。转置操作仅改变了 `Strides` 步长元组而没有搬运底层数据，因此会导致原本连续的内存视图变得非连续。
2. **问：为什么图像数据在 CPU/NPU 部署中从 NCHW 改为 NHWC 能提升访存效率？**
   - *答*：NHWC 布局将同一个像素点的 RGB 通道保存在连续内存中，极大提升了 SIMD 指令（如 ARM NEON）在读取 RGB 像素时的 Cache Line 命中率与矢量化并行度。
3. **问：矩阵乘法（GEMM）分块（Tiling）算法的物理本质是什么？**
   - *答*：利用分块匹配芯片内部高速 L1/L2 Cache 或 SRAM 的尺寸，使得小块数据在 Cache 中被反复读取使用，减少向低速主存（DRAM）频繁读写数据的带宽消耗。

### Transformer 组件篇 (Week 2)
4. **问：在 Softmax 计算中，为什么输入 $x_i \ge 12$ 就会在 FP16 精度下导致上溢（Overflow）？如何数学解决？**
   - *答*：FP16 表示上限为 65504，而 $e^{12} \approx 162754 > 65504$。根据平移不变性，输入向量减去最大值 $x_{\text{max}}$ 后再取 $\exp$，使所有指数项 $\le 0$，彻底消除上溢。
5. **问：Scaled Dot-Product Attention 中为什么要除以 $\sqrt{d_k}$？**
   - *答*：防止随着维度 $d_k$ 增大，点积结果方差增大至 $d_k$，导致 Softmax 进入梯度饱和区（导数接近 0），引发梯度消失。
6. **问：MHA 投影后，为什么要将 Shape 从 `[B, S, N, H]` 转换为 `[B, N, S, H]`？**
   - *答*：为了使最后两维对齐为 `[SeqLen, HeadDim]`，方便对每个头独立进行矩阵点积 $\text{MatMul}(Q, K^T)$ 得到 `[SeqLen, SeqLen]` 的 Attention Map。
7. **问：GQA（分组查询注意力）相比 MHA 解决了什么端侧痛点？**
   - *答*：GQA 让多组 Query 头共享同一个 Key/Value 头，将 KV Cache 体积剧降 75%~87.5%，大幅缓解了端侧解码阶段的显存压力与访存带宽瓶颈。
8. **问：RMSNorm 相比 LayerNorm 做了什么简化？为什么现代大模型普遍采用 RMSNorm？**
   - *答*：RMSNorm 舍弃了均值计算与平移偏置 $b$，仅保留均方根缩放。计算量更小，硬件访存开销低，且保持了相同的归一化效果。
9. **问：SwiGLU 激活函数的表达式是什么？相比 ReLU 有何优势？**
   - *答*：$\text{SwiGLU}(x) = (x W + b) \otimes \text{SiLU}(x V + c)$。它引入了门控机制（Gating Mechanism），平滑的非线性变化使得梯度流动更稳定。
10. **问：如何纸面估算一个 Llama-7B 模型的权重显存占用？**
    - *答*：参数量 $\approx 7 \times 10^9$。FP16 精度下每参数 2 Bytes $\implies 14\text{ GB}$；INT4 量化下每参数 0.5 Byte $\implies 3.5\text{ GB}$。

### 动态推理与性能指标篇 (Week 3)
11. **问：自回归生成为什么不能在时间维度上开启并行计算？**
    - *答*：因为第 $t$ 个 Token 的生成依赖于第 $t-1$ 个 Token 作为输入，具有严格的时间先后串行依赖。
12. **问：Prefill 阶段与 Decode 阶段的算术强度（Arithmetic Intensity）有何本质不同？**
    - *答*：Prefill 阶段序列长，算术强度高，属于 **Compute-bound（算力密集型）**；Decode 阶段单步序列长为 1，算术强度极低（$\approx 1\text{ FLOP/Byte}$），属于 **Memory-bound（访存密集型）**。
13. **问：为什么不能缓存 Query (Q) 向量？**
    - *答*：当前 Query 仅用于与历史 Key 点积。时间步推进后，使用的是新 Token 的 $q_{t+1}$，历史 $q_{1:t}$ 永远不会再被用回到。
14. **问：请写出 KV Cache 显存占用的精确推导公式。**
    - *答*：$\text{Bytes} = 2 \times b \times l \times s \times n_{\text{kv\_heads}} \times d_{\text{head}} \times \text{precision\_bytes}$。
15. **问：给 Llama-3-8B（GQA 8 头）增加 1024 长度的 KV Cache，FP16 下增加多少显存？**
    - *答*：$2 \times 1 \times 32 \times 1024 \times 8 \times 128 \times 2 = 134,217,728\text{ Bytes} = 128\text{ MB}$。
16. **问：Temperature 为何不能设为 0？设为 0.1 和 2.0 分别有何效果？**
    - *答*：除以 0 会引发除零异常。设为 0.1 使得概率分布极度尖锐，趋近于 Greedy Search；设为 2.0 使得分布平坦，增加随机性与混乱度。
17. **问：Top-P 采样相比 Top-K 的核心优势是什么？**
    - *答*：Top-P 采用动态累积概率截断，能够根据概率分布的平坦或尖锐自适应地收缩或扩展候选词集合。
18. **问：什么是 TTFT？如何降低 TTFT？**
    - *答*：TTFT (Time To First Token) 是首词延迟。可以通过 Prefill 阶段算子融合、FlashAttention 或芯片算力提升来降低。
19. **问：什么是 TPOT？端侧提升 TPS 最直接的手段是什么？**
    - *答*：TPOT 是逐词间隔时间，$\text{TPS} = 1 / \text{TPOT}$。最直接手段是对权重进行 INT4/INT8 量化，减少每次搬运的内存体积。
20. **问：在端侧为什么通常设置 Batch Size = 1？**
    - *答*：端侧设备服务于单个用户，追求极低的首词延迟与顺滑的单用户 TPS，无需云端的大 Batch 高吞吐吞吐调度。

---

## 4. 面向 Phase 2 的过渡与预告

在 **Phase 1 (感知与表示图式)** 中，我们明确了端侧部署最大的敌人是 **内存体积与访存带宽**。

下周起我们将正式跨入 **Phase 2: 同化与优化图式 (Assimilation & Optimization Schema)**：
* **Week 4-5**：模型量化实战（YOLO INT8 PTQ 校准与缩放因子、LLM AWQ / GPTQ 低比特量化原理）。
* **Week 6-7**：计算图优化与算子融合（Conv+BN+ReLU 融合、QKV 融合、内存池重用）。

准备好你的工具，我们将正式开始对模型进行“挤压与魔改”！

---

> [!TIP]
> **全阶段小结**：
> 基础越牢固，上限越高。恭喜你构建了完备的 Phase 1 底层认知体系！
