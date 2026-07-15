# Day 32: GPTQ 算法：基于 Hessian 矩阵的重构

## 今日目标
理解大规模离线量化的“数学暴力美学”。

## 详细任务

### 1. 错误补偿 (Error Compensation) (45 min)
- **核心逻辑**：当你量化一个权重产生误差时，能否微调其他权重来“抵消”这个误差？
- **数学工具**：海森矩阵 (Hessian Matrix) 的近似推导。

### 2. OBQ -> GPTQ (60 min)
- **优化路径**：理解 GPTQ 如何通过 Cholesky 分解大幅降低计算复杂度。
- **任务**：阅读 GPTQ 论文关于层级并行更新的图示。

### 3. 实战练习 (60 min)
- **任务**：逻辑模拟。
    - 针对一个小矩阵，手动（或用脚本）计算其二阶导数信息。
    - 比较“普通量化”与“带补偿量化”后的重建准确度。

## 推荐阅读
- [GPTQ: Post-Training Quantization for GPT Models](https://arxiv.org/abs/2210.17323)

---
> [!IMPORTANT]
> GPTQ 是量化领域的“重型武器”，它能让 4-bit 量化的 Llama 模型达到几乎无损的生成效果。
