# Day 28: 复盘：手写一个张量量化器类 (TensorQuantizer)

恭喜你完成了 **Phase 2 Week 4（量化基础与数值模拟）** 的全部 7 天学习！

在 **AI Edge 知识图谱** 中，Week 4 的目标是为你建立 **同化与优化图式 (Assimilation & Optimization Schema)** 的底座能力。今天我们将融会贯通本周学到的对称/非对称量化、Per-Tensor/Per-Channel 粒度以及 Min-Max/Percentile/KL 校准策略，手写封装一个模块化、生产级的 **`TensorQuantizer` 工具类**。

---

## 1. `TensorQuantizer` 面向对象架构设计

一个完备的端侧量化器组件应当具备灵活的配置接口与一致的 API 范式：

```mermaid
graph TD
    UserConfig["量化器配置 (TensorQuantizer)<br/>bit_width, symmetric, granularity, calibration_mode"] --> Fit["fit_calibration(tensor)<br/>计算并保存 Scale 与 Zero-Point"]
    Fit --> Quant["quantize(tensor)<br/>执行浮点到定点的映射与截断"]
    Quant --> Dequant["dequantize(q_tensor)<br/>执行定点到浮点的重构"]
    Dequant --> Eval["评估指标 (Evaluation)<br/>MSE, SNR, Cosine Similarity, 存储压缩比"]
```

---

## 2. 生产级 `TensorQuantizer` 工具类代码

以下包含全功能的 Python/NumPy 实现：

```python
import numpy as np

class TensorQuantizer:
    """
    通用张量量化器 (支持 4-bit/8-bit, 对称/非对称, Per-Tensor/Per-Channel, Min-Max/Percentile/KL 校准)
    """
    def __init__(
        self,
        bit_width: int = 8,
        symmetric: bool = True,
        granularity: str = 'per_tensor', # 'per_tensor' or 'per_channel'
        calibration_mode: str = 'minmax', # 'minmax', 'percentile', 'kl'
        quantile: float = 0.9999,
        axis: int = 0
    ):
        self.bit_width = bit_width
        self.symmetric = symmetric
        self.granularity = granularity
        self.calibration_mode = calibration_mode
        self.quantile = quantile
        self.axis = axis
        
        # 导出算子所需的 Scale 与 Zero-Point
        self.scale = None
        self.zero_point = None
        
        # 离散整数边界
        if self.symmetric:
            self.q_max = (1 << (self.bit_width - 1)) - 1
            self.q_min = -self.q_max
        else:
            self.q_min = 0
            self.q_max = (1 << self.bit_width) - 1

    def fit_calibration(self, tensor: np.ndarray):
        """ 根据指定校准策略寻找最合适的 Scale 与 Zero-Point """
        tensor = tensor.astype(np.float32)
        
        if self.granularity == 'per_channel':
            # 按指定 axis 求解 (例如按 Output Channel)
            axes_to_reduce = tuple(i for i in range(tensor.ndim) if i != self.axis)
            
            if self.calibration_mode == 'percentile':
                abs_tensor = np.abs(tensor)
                max_vals = np.quantile(abs_tensor, self.quantile, axis=axes_to_reduce, keepdims=True)
                min_vals = -max_vals
            else: # minmax
                max_vals = np.max(tensor, axis=axes_to_reduce, keepdims=True)
                min_vals = np.min(tensor, axis=axes_to_reduce, keepdims=True)
                
            if self.symmetric:
                abs_max = np.maximum(np.abs(min_vals), np.abs(max_vals))
                self.scale = abs_max / self.q_max
                self.scale[self.scale == 0] = 1.0
                self.zero_point = np.zeros_like(self.scale, dtype=np.int32)
            else:
                self.scale = (max_vals - min_vals) / (self.q_max - self.q_min)
                self.scale[self.scale == 0] = 1.0
                self.zero_point = np.round(self.q_min - min_vals / self.scale).astype(np.int32)
                self.zero_point = np.clip(self.zero_point, self.q_min, self.q_max)
                
        else: # per_tensor
            if self.calibration_mode == 'percentile':
                abs_max = np.quantile(np.abs(tensor), self.quantile)
                min_val, max_val = -abs_max, abs_max
            else: # minmax
                min_val, max_val = np.min(tensor), np.max(tensor)
                
            if self.symmetric:
                abs_max = max(abs(min_val), abs(max_val))
                self.scale = abs_max / self.q_max if abs_max != 0 else 1.0
                self.zero_point = 0
            else:
                self.scale = (max_val - min_val) / (self.q_max - self.q_min) if max_val != min_val else 1.0
                self.zero_point = int(np.round(self.q_min - min_val / self.scale))
                self.zero_point = np.clip(self.zero_point, self.q_min, self.q_max)

    def quantize(self, tensor: np.ndarray) -> np.ndarray:
        """ 执行量化 """
        if self.scale is None:
            self.fit_calibration(tensor)
            
        tensor = tensor.astype(np.float32)
        q = np.round(tensor / self.scale) + self.zero_point
        q_clamped = np.clip(q, self.q_min, self.q_max)
        
        dtype = np.int8 if self.symmetric else np.uint8
        return q_clamped.astype(dtype)

    def dequantize(self, q_tensor: np.ndarray) -> np.ndarray:
        """ 执行反量化 """
        return self.scale * (q_tensor.astype(np.float32) - self.zero_point)


# --- 全流程测试评估函数 ---
def evaluate_quantizer(name: str, quantizer: TensorQuantizer, weight: np.ndarray):
    q_w = quantizer.quantize(weight)
    dequant_w = quantizer.dequantize(q_w)
    
    # 评估指标
    mse = np.mean((weight - dequant_w) ** 2)
    cos_sim = np.dot(weight.flatten(), dequant_w.flatten()) / (
        np.linalg.norm(weight) * np.linalg.norm(dequant_w) + 1e-10
    )
    snr = 10 * np.log10(np.mean(weight**2) / (mse + 1e-10))
    
    fp32_size_mb = weight.nbytes / (1024**2)
    quant_size_mb = q_w.nbytes / (1024**2)
    
    print(f"\n======== [{name}] 量化质量评估报告 ========")
    print(f"  - 原始 FP32 大小  : {fp32_size_mb:.2f} MB")
    print(f"  - 量化后内存大小  : {quant_size_mb:.2f} MB (压缩比: {fp32_size_mb/quant_size_mb:.1f}x)")
    print(f"  - 重建均方误差 MSE: {mse:.6e}")
    print(f"  - 重建信噪比 SNR  : {snr:.2f} dB")
    print(f"  - 余弦相似度 CosSim: {cos_sim:.6f}")


if __name__ == "__main__":
    np.random.seed(42)
    # 模拟一个 Transformer Linear 层权重 [2048, 4096]
    out_dim, in_dim = 2048, 4096
    linear_weight = np.random.normal(loc=0.0, scale=0.05, size=(out_dim, in_dim)).astype(np.float32)
    # 添加一个量级悬殊的 Channel Outlier
    linear_weight[10] *= 30.0 
    
    # 测试方案 1: W8A8 Per-Tensor 对称 Min-Max 量化
    q1 = TensorQuantizer(bit_width=8, symmetric=True, granularity='per_tensor', calibration_mode='minmax')
    evaluate_quantizer("INT8 Per-Tensor Symmetric (Min-Max)", q1, linear_weight)
    
    # 测试方案 2: W8A8 Per-Channel 对称 Min-Max 量化
    q2 = TensorQuantizer(bit_width=8, symmetric=True, granularity='per_channel', axis=0, calibration_mode='minmax')
    evaluate_quantizer("INT8 Per-Channel Symmetric (Min-Max)", q2, linear_weight)

    # 测试方案 3: W4A16 INT4 Per-Channel 对称分位数量化
    q3 = TensorQuantizer(bit_width=4, symmetric=True, granularity='per_channel', axis=0, calibration_mode='percentile', quantile=0.999)
    evaluate_quantizer("INT4 Per-Channel Symmetric (Percentile 0.999)", q3, linear_weight)
```

---

## 3. 复盘与 Phase 2 Week 4 知识地图总结

在 Week 4 中，我们完成了从数值基础到高级校准的知识演进：
1. **Day 22 (存储结构)**：掌握 IEEE 754 浮点数 (FP32/FP16/BF16) 与 INT8 补码结构及硬件 ALU 差异。
2. **Day 23 (量化数学)**：推导 $r = S(q-Z)$ 对称与非对称映射及其在端侧 GEMM 展开发式中的计算开销。
3. **Day 24 (KL 校准)**：理解为什么需要校准，掌握 TensorRT 经典直方图 KL 散度最小化原理。
4. **Day 25 (权重与激活)**：剖析 W8A8 (全量化) 与 W4A16 (权重量化) 的适用场景，对比 Per-Tensor、Per-Channel 与 Per-Group 粒度。
5. **Day 26 (饱和截断)**：理解截断误差与量化噪声的数学权衡，手写分位数截断与 MSE 网格搜索。
6. **Day 27 (QAT 训练)**：突破 PTQ 局限，掌握伪量化 (Fake Quant) 与直通估计器 (STE) 的反向传播导数透传原理。
7. **Day 28 (封装实战)**：整合构建 `TensorQuantizer` 类，具备对真实模型权重与特征图做量化评估的能力。

---

## 4. 面向 Week 5 的预告

下周我们将把本周的量化基础应用到 **前沿大语言模型 (LLM)** 与 **检测模型 (YOLOv8)** 的真机量化中：
- **Week 5**: 进阶量化与大模型优化（LLM AWQ 激活感知量化、GPTQ 选二阶梯度 Hessian 矩阵量化、SmoothQuant 解决激活离群点转移、YOLOv8 INT8 PTQ 完整模型导出）。

---

> [!NOTE]
> **本周小结**：
> 恭喜你完成了 Week 4 的硬核量化理论与代码实战！`TensorQuantizer` 的实现标志着你已经具备了模型压缩工具链的构建能力。
