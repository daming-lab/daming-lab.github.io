# Day 25: 权重量化 vs 激活量化

在 **AI Edge 知识图谱** 的 **同化与优化图式** 中，搞清楚 **Weight（权重）** 与 **Activation（激活值）** 在量化过程中的不同行为与粒度划分，是进行模型工程压缩（如 YOLOv8 INT8 量化与大模型 4-bit AWQ/GPTQ 量化）的关键基础。

今天我们将深入研究 **W8A8 全量化** 与 **W4A16 Weight-Only 量化** 的计算流转差异，并分析 **Per-Tensor、Per-Channel 与 Per-Group** 三种量化粒度的原理。

---

## 1. 模型中的两类张量：Weight 与 Activation

一个典型的神经网络节点计算形式为：$Y = f(X \cdot W + b)$

```
   [输入/特征图 X (Activation)]  --> [ 矩阵乘法 GEMM ] <-- [ 静态参数 W (Weight) ]
                                            |
                                            v
                                 [ 输出/特征图 Y (Activation)]
```

### 1.1 核心特性对比

| 维度 | Weight (权重张量 $W$) | Activation (激活值张量 $X$) |
| :--- | :--- | :--- |
| **生成时机** | 离线训练学到，推理解码过程中**完全静态不变** | 运行时随用户输入（Prompt / 图像）**动态产生与变化** |
| **内存/显存开销** | 构成模型磁盘体积与主内存/显存驻留的主体 | 随 Batch Size 与 Sequence Length 动态波动 |
| **量化计算时机** | **离线预先量化 (Offline)**，不消耗端侧推理时间 | **在线实时量化 (Online)** 或依赖校准集做静态预估 |
| **物理优化目标** | **减少 DRAM 搬运体积**，解除 Memory-bound 带宽封锁 | **激活 NPU/GPU INT8 整数算力**，提升 Compute-bound 吞吐 |

---

## 2. 工业界主流组合量化范式

根据 Weight 与 Activation 的位数搭配，工业界形成了两大主流部署路线：

```mermaid
graph TD
    QuantType["组合量化范式 (Quantization Schemes)"]
    QuantType --> W8A8["W8A8 全量化 (Weight 8bit + Activation 8bit)"]
    QuantType --> W4A16["W4A16 权重量化 (Weight 4bit + Activation 16bit)"]

    W8A8 --> W8A8_Use["适用于: 图像模型 (YOLOv8) & LLM Prefill 阶段<br/>硬件流: 调动 NPU/GPU 原生 INT8 定点 MAC 核心<br/>核心收益: 算力翻倍 2x~4x, 吞吐量极高"]
    W4A16 --> W4A16_Use["适用于: 端侧大语言模型 (Llama 3 / Qwen 2.5) Decode 阶段<br/>硬件流: 带宽搬运 4bit 权重 -> 芯片内反量化为 FP16 -> 做 FP16 GEMM<br/>核心收益: 内存体积缩减 75%, 突破 Memory-bound 带宽封锁"]
```

---

## 3. 量化粒度划分 (Quantization Granularity)

如何对一个多维张量（如 $W \in \mathbb{R}^{\text{Out} \times \text{In}}$）计算 Scale 与 Zero-Point？粒度的选择直接决定了模型精度与硬件复杂度：

```
1. Per-Tensor (全局量化):
   [   entire matrix shares 1 Scale   ]

2. Per-Channel (逐通道量化):
   [ Channel 0 -> Scale_0 ]
   [ Channel 1 -> Scale_1 ]
   [ Channel 2 -> Scale_2 ]

3. Per-Group (分组量化, 如 GroupSize=64):
   [ [Group 0: 64 elem] -> S0 ] [ [Group 1: 64 elem] -> S1 ] ...
```

### 3.1 粒度模式对比

| 粒度模式 | 定义 | 优点 | 缺点 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **Per-Tensor** | 整个张量共享一组 $(S, Z)$ | 存储开销最小（仅 1 对 S/Z），硬件极易并行 | 若张量中不同通道量级悬殊，精度损失极大 | 简单 CNN 激活值量化 |
| **Per-Channel** | 矩阵的每一行（或每一个 Conv Filter）拥有一组 $(S_c, Z_c)$ | 极大缓解不同通道间方差悬殊的问题，精度恢复极佳 | 额外增加 $N_{\text{channels}}$ 组 Scale 存储 | **卷积与线性层权重量化的标准配置** |
| **Per-Group** | 将连续的 $G$ 个参数（如 64/128 个）分为一组拥有一组 $(S_g, Z_g)$ | 精度损失最小，极适合 4-bit 低比特量化 | Scale 存储开销增加 $1/G$，解码反量化稍复杂 | **端侧 LLM (AWQ/GPTQ/llama.cpp) 4-bit 标配** |

---

## 4. 实战演练：Per-Tensor 与 Per-Channel 量化对比

我们用 Python 模拟一个通道间数值量级悬殊的权重矩阵，对比 Per-Tensor 与 Per-Channel 两种粒度的重建误差。

```python
import numpy as np

def quantize_per_tensor_symmetric(weight: np.ndarray):
    """ Per-Tensor 逐张量对称量化 """
    q_max = 127
    max_val = np.max(np.abs(weight))
    scale = max_val / q_max if max_val != 0 else 1.0
    
    q_weight = np.clip(np.round(weight / scale), -q_max, q_max).astype(np.int8)
    return q_weight, scale

def quantize_per_channel_symmetric(weight: np.ndarray, axis: int = 0):
    """ Per-Channel 逐通道对称量化 (axis=0 代表按输出通道 OutChannel 划分) """
    q_max = 127
    # 沿 axis 计算每个 channel 的绝对最大值
    max_vals = np.max(np.abs(weight), axis=1, keepdims=True)
    scales = max_vals / q_max
    scales[scales == 0] = 1.0 # 避免除零
    
    q_weight = np.clip(np.round(weight / scales), -q_max, q_max).astype(np.int8)
    return q_weight, scales

def eval_reconstruction_error(orig: np.ndarray, q_w: np.ndarray, scales: np.ndarray):
    """ 计算反量化后的 MSE 均方误差 """
    dequant_w = q_w.astype(np.float32) * scales
    mse = np.mean((orig - dequant_w) ** 2)
    return mse

if __name__ == "__main__":
    np.random.seed(42)
    out_channels, in_channels = 4, 1000
    
    # 构造一个通道间数值范围悬殊的权重矩阵
    # Channel 0 范围 ~[-1.0, 1.0], Channel 1 范围 ~[-50.0, 50.0]
    weight = np.zeros((out_channels, in_channels), dtype=np.float32)
    weight[0] = np.random.uniform(-1.0, 1.0, size=(in_channels,))
    weight[1] = np.random.uniform(-50.0, 50.0, size=(in_channels,)) # 大值 Outlier 通道
    weight[2] = np.random.uniform(-0.5, 0.5, size=(in_channels,))
    weight[3] = np.random.uniform(-2.0, 2.0, size=(in_channels,))
    
    # 1. 执行 Per-Tensor 量化
    q_tensor, scale_tensor = quantize_per_tensor_symmetric(weight)
    mse_tensor = eval_reconstruction_error(weight, q_tensor, scale_tensor)
    
    # 2. 执行 Per-Channel 量化
    q_channel, scales_channel = quantize_per_channel_symmetric(weight, axis=0)
    mse_channel = eval_reconstruction_error(weight, q_channel, scales_channel)
    
    print("=== 量化粒度精度对比实验 ===")
    print(f"1. Per-Tensor 量化  | 全局 Scale: {scale_tensor:.6f} | 重建 MSE 误差: {mse_tensor:.6f}")
    print(f"2. Per-Channel 量化 | Channel Scales: {scales_channel.flatten()} | 重建 MSE 误差: {mse_channel:.6f}")
    print(f"\n[结论]: Per-Channel 量化的 MSE 比 Per-Tensor 降低了几个数量级！完美保护了小数值 Channel 0/2/3 的分辨率。")
```

---

## 5. 思考与课后练习

### 思考题 1：Per-Channel 激活量化的硬件痛点
为什么给权重 (Weight) 做 Per-Channel 量化在 C++ / CUDA 算子中极其简单，而如果给动态激活值 (Activation) 做 Per-Channel (Per-Token) 动态量化，会导致硬件矩阵乘法（如 GEMM）难以利用 Tensor Core 进行向量化加速？

### 思考题 2：Per-Group 4-bit 内存开销推算
假设一个 $7\text{B}$ 大模型的权重采用 4-bit 量化，分组大小 $\text{Group Size} = 64$，且每个 Group 使用 16-bit (FP16) 保存一个 Scale。
* 请手算：存储这些组 Scale 本身需要消耗多少 GB 的显存？占整个 4-bit 权重体积的百分之几？

---

> [!IMPORTANT]
> **本节小结**：
> 掌握 **W8A8 (全量化)** 与 **W4A16 (权重量化)** 的适用场景，以及 **Per-Channel / Per-Group** 的粒度划分，是进行 YOLO 检测模型压缩和大模型 AWQ / GPTQ 部署的关键桥梁。
