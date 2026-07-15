# AI Edge 知识体系知识图谱（基于认知图式）

本知识图谱基于认知心理学的**“认知图式（Cognitive Schema）”**理论构建。在将传统移动端工程师培养为 AI Edge 专家（端侧 AI 优化与部署专家）的过程中，认知结构的重塑可以分为以下四个层级：

1. **感知与表示图式 (Perceptual & Representation Schema - "底座直觉")**：建立对张量、模型架构及硬件瓶颈的物理直觉，打破黑盒认知。
2. **同化与优化图式 (Assimilation & Optimization Schema - "压缩适配")**：将庞大的模型通过量化、剪枝等手段“同化”并塞进受限的端侧内存空间。
3. **顺应与执行图式 (Accommodation & Execution Schema - "底层释放")**：为了契合特定芯片（ARM/GPU/NPU）的微架构，编写极致性能的底层算子。
4. **交互与应用图式 (Interactive & Application Schema - "工程闭环")**：在真实的移动端系统中实现跨平台调用、显存管理、端侧 Agent 及极限压测。

---

## 知识图谱拓扑图 (Mermaid)

```mermaid
graph TB
    %% 样式定义
    classDef perceptual fill:#e8f4fd,stroke:#1e88e5,stroke-width:2px,color:#0d47a1;
    classDef assimilation fill:#efebe9,stroke:#5d4037,stroke-width:2px,color:#3e2723;
    classDef accommodation fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#1b5e20;
    classDef interactive fill:#fff3e0,stroke:#ef6c00,stroke-width:2px,color:#e65100;
    classDef core stroke:#d84315,stroke-width:3px,stroke-dasharray: 5 5;

    %% 1. 感知与表示图式
    subgraph S1["1. 感知与表示图式 (Perceptual and Representation Schema)"]
        direction TB
        Tensors["张量内存布局与图像算子<br/>(Strides & Conv Math)"] --> Vectorization["矢量化计算直觉<br/>(NumPy 图像处理与算子实现)"]
        Attention["Transformer 架构与 CV 基础<br/>(Self-Attention vs CNN/ViT)"] --> AutoRegressive["自回归与实时推理机制<br/>(Prefill/Decode vs Frame-by-frame)"]
        AutoRegressive --> KVCache["KV Cache 与访存机制<br/>(空间换时间第一性原理)"]
        KVCache --> Bottlenecks["性能瓶颈判定<br/>(Compute-bound vs Memory-bound)"]
        Bottlenecks --> Metrics["核心评估指标<br/>(FPS / TTFT / TPS / FLOPs)"]
    end
    class S1,Tensors,Vectorization,Attention,AutoRegressive,KVCache,Bottlenecks,Metrics perceptual;

    %% 2. 同化与优化图式
    subgraph S2["2. 同化与优化图式 (Assimilation and Optimization Schema)"]
        direction TB
        QuantBasic["模型量化技术<br/>(YOLO INT8 PTQ / LLM AWQ/GPTQ)"] --> QuantStrategy["校准策略与缩放因子<br/>(Scale/Zero-Point/KL散度)"]
        QuantStrategy --> QuantAdv["模型裁剪与先进量化<br/>(Channel Pruning / AWQ / GPTQ)"]
        QuantAdv --> GraphOpt["计算图优化<br/>(算子融合 Conv+BN+ReLU / 常量折叠)"]
        GraphOpt --> MemReuses["内存重用机制<br/>(In-place Operations / 内存池)"]
    end
    class S2,QuantBasic,QuantStrategy,QuantAdv,GraphOpt,MemReuses assimilation;

    %% 3. 顺应与执行图式
    subgraph S3["3. 顺应与执行图式 (Accommodation and Execution Schema)"]
        direction TB
        Engines["端侧推理引擎<br/>(MNN/NCNN for YOLO, llama.cpp for LLM)"] --> SIMD["SIMD 硬件加速<br/>(ARM NEON / x86 AVX 指令集)"]
        SIMD --> MemoryAlignment["微架构缓存对齐<br/>(L1/L2 Cache Alignment / 寄存器并行)"]
        MemoryAlignment --> GPU_NPU["端侧异构计算加速<br/>(OpenCL / Metal / Vulkan / NNAPI)"]
    end
    class S3,Engines,SIMD,MemoryAlignment,GPU_NPU accommodation;

    %% 4. 交互与应用图式
    subgraph S4["4. 交互与应用图式 (Interactive and Application Schema)"]
        direction TB
        CrossPlatform["移动端多媒体与桥接<br/>(Camera Stream / JNI / Swift)"] --> SysMemory["系统显存管理与调度<br/>(Unified Memory / 内存低压 OOM 抑制)"]
        SysMemory --> LocalAgent["端侧智能定损 Agent<br/>(Prompt Engine / Damage Report)"]
        LocalAgent --> Stability["极限性能压测<br/>(Power Profiling / Thermal Throttling)"]
    end
    class S4,CrossPlatform,SysMemory,LocalAgent,Stability interactive;

    %% 图式之间的认知演进联系
    Bottlenecks -.->|约束| QuantBasic
    MemReuses -.->|内存契合| Engines
    GPU_NPU -.->|硬件绑定| SysMemory
    Metrics -.->|优化指引| Stability
```

---

## 认知图式模块详解

### 1. 感知与表示图式 (Perceptual & Representation Schema)
*   **认知目标**：建立对大模型与经典 CV 模型的物理直觉。将“模型”从抽象的神经网络同化为具体的**张量乘法与访存操作**。
*   **核心图式要素**：
    *   **维度与布局**：理解张量在连续内存空间中的 `Strides`（步长），掌握图像处理中 NCHW 与 NHWC 内存布局对访存效率的影响。
    *   **数学与物理转换**：手写 NumPy 卷积与 Softmax 运算，对比 CNN（图像局部感受野）与 Vision Transformer / NLP Transformer（全局注意力机制）在访存特征上的差异；掌握 KV Cache 在生成阶段（Decode）如何将计算密集型转化为访存密集型。
    *   **评估图式**：能够通过首字延迟 (TTFT)、吞吐量 (TPS)、视频帧率 (FPS) 和硬件带宽物理上限推算设备推理能力的极限。

### 2. 同化与优化图式 (Assimilation & Optimization Schema)
*   **认知目标**：学会如何通过“损失精度换取空间与时间”的逻辑，对 YOLO 检测模型与轻量级大模型进行压缩与优化。
*   **核心图式要素**：
    *   **数值重塑**：从浮点数表示映射到定点数表示，掌握对称量化与非对称量化。对 YOLOv8-Nano 进行 INT8 训练后量化（PTQ）以适配边缘端芯片。
    *   **大模型优化**：理解激活值离群点对量化精度的破坏，掌握 AWQ 和 GPTQ 在降低低比特量化精度损失上的异同点。
    *   **拓扑变换**：在计算图（Computation Graph）层面进行算子融合（如 Conv + BatchNorm + ReLU 融合成一个算子，或者 Attention QKV 融合），减少中间张量在大容量 DRAM 与 SRAM 之间的无效迁移。

### 3. 顺应与执行图式 (Accommodation & Execution Schema)
*   **认知目标**：使软件计算逻辑完全“顺应”端侧硬件的微架构，榨干 ARM/GPU/NPU 芯片的物理极限。
*   **核心图式要素**：
    *   **指令并行**：掌握 ARM NEON SIMD 指令集，通过寄存器级并行对图像前处理、后处理（NMS）或矩阵乘法（GEMM）进行优化。
    *   **缓存友好性**：利用分块（Tiling）算法适配特定芯片的 L1/L2 Cache 尺寸，提高缓存命中率。
    *   **引擎异构协同**：掌握 MNN/NCNN (用于 YOLO 坏点检测) 以及 llama.cpp (用于端侧 LLM 报告生成) 引擎的架构，调用 Android NNAPI 或 iOS Metal 进行 GPU/NPU 异构加速。

### 4. 交互与应用图式 (Interactive & Application Schema)
*   **认知目标**：将端侧实时坏点检测与大模型 Agent 组合，封装成零拷贝的跨平台生产级应用。
*   **核心图式要素**：
    *   **多媒体流水线**：打通 NDK Camera/CameraX (Android) 或 AVFoundation (iOS) 相机流，通过 JNI 或 Swift Bridging 实现高性能 C++ 推理桥接，保障数据在图像缓冲区与模型输入间的“零拷贝”（Zero-copy）。
    *   **多模型协同与显存控制**：控制 YOLO（持续运行）与本地 LLM（触发式运行）的共存显存，利用 Unified Memory 机制，在系统级避免因显存突增引发的 Low Memory Kill (OOM)。
    *   **定损 Agent 逻辑**：实现端侧 Agent，在 YOLO 检出划痕、凹陷等坏点后，自动提取病灶特征并将其转化为结构化 Prompt，由本地端侧 LLM 生成对应的评估报告与维修建议。
    *   **稳定性监测**：针对持续运行的相机流检测场景，进行 Power Profiling，防止设备过热触发 Thermal Throttling（发热降频）导致 FPS 严重下滑。

---

## 12周进阶计划与认知图式的映射关系

本计划的设计严格遵循了这一认知结构的演进过程，并以“端侧车辆坏点/缺陷检测系统”作为贯穿始终的实战项目：

| 阶段 / 周次 | 对应认知图式 | 车辆缺陷检测实战项目落地 | 产出资产 |
| :--- | :--- | :--- | :--- |
| **Week 1-3** | **感知与表示图式** | 熟悉 NumPy 图像预处理（张量裁剪、归一化、维度转换）；对比手写 CNN 与 ViT 计算组件 | `cv-tensor-scratch` 图像处理与 Attention NumPy 实现 |
| **Week 4-5** | **同化与优化图式** | 对 YOLO 坏点检测模型进行 INT8 PTQ 量化与校准；对定损大模型进行 AWQ/GPTQ 量化 | 转换后的 INT8 YOLO 模型及端侧大模型量化文件 |
| **Week 6-7** | **顺应与执行图式** | 分析 MNN/NCNN 的 YOLO 推理计算图；手写 NEON 汇编优化 YOLO 后处理（如 NMS 的部分计算） | 经汇编优化的 YOLO 关键算子与 CPU/GPU 基准测试 |
| **Week 8-10**| **交互与应用图式** | 搭建 Android/iOS 工程，相机流接入 NCNN/MNN 推理并绘制检测框；集成端侧 LLM 建立定损 Agent 逻辑 | 完整的车辆坏点检测与自动定损报告生成移动端 Demo |
| **Week 11-12**| **图式综合与调优** | 在真机上解决发热降频导致 FPS 下滑的问题，优化并发显存，编写完备的 Benchmark 说明书 | 包含 Benchmark 的完整 GitHub 作品集与项目架构说明书 |
