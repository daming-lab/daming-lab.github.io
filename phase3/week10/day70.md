# Day 70: 复盘：Phase 3 端侧集成总结

恭喜你完成了 **Phase 3（集成与应用 / Edge Deployment & AI Logic）** 的全部 21 天实战学习！

在 **AI Edge 知识图谱** 的 **交互与应用图式** 中，Phase 3 的目标是将前两个阶段的模型优化与引擎技术落地为一套真实的移动端应用——**“端侧实时车辆缺陷检测 + 离线智能定损 Agent App”**。

今天我们将全面串联 Week 8（端侧部署环境）、Week 9（内存调优与零拷贝）与 Week 10（端侧 Agent 逻辑），梳理 Phase 3 的贯穿式项目架构全景，并迎接 Phase 4 的终极挑战。

---

## 1. Phase 3 贯穿式项目架构全景

```mermaid
graph TD
    subgraph MobileNative["1. 移动端原生应用层 (Android Kotlin / iOS Swift)"]
        CameraStream["CameraX / AVFoundation 640x640 实时相机流"]
        UI_Render["UI 界面 (60 FPS 绘制 YOLO 坏点框 + 打字机流式报告)"]
    end

    subgraph BridgeLayer["2. 跨语言零拷贝桥接层 (NativeBridge.cpp)"]
        JNI_Buffer["JNI DirectByteBuffer / Swift UnsafeRawPointer (0 字节拷贝!)"]
        LetterboxNEON["Letterbox + YUV2RGB (ARM NEON SIMD 加速)"]
        AffinityLock["sched_setaffinity (绑死 ARM CPU 大核)"]
    end

    subgraph DualModelManager["3. 双模型显存共存调度器 (Dual Model Manager)"]
        YOLO_Engine["YOLOv8-Nano 检测引擎 (MNN/NCNN - 常驻 50MB)"]
        LLM_Engine["1.5B 定损 Agent 引擎 (llama.cpp/MNN-LLM - 懒加载 1.5GB)"]
    end

    subgraph AgentRAG["4. 端侧 Agent & 嵌入式 RAG 引擎"]
        FunctionCall["Agent Dispatcher (解析 Tool Call JSON, 控制闪光灯/相机)"]
        LocalRAG["嵌入式 C++ 向量库 (HNSWlib - 384维 Cosine 本地查表)"]
        AES_Security["AES-256 内存解密 (Local-Only 隐私沙箱)"]
    end

    CameraStream --> JNI_Buffer
    JNI_Buffer --> LetterboxNEON
    LetterboxNEON --> AffinityLock
    AffinityLock --> YOLO_Engine
    YOLO_Engine -- 检出缺陷触发 --> DualModelManager
    DualModelManager --> LLM_Engine
    LLM_Engine --> FunctionCall & LocalRAG
    FunctionCall & LocalRAG --> AES_Security
    AES_Security --> UI_Render
```

---

## 2. Phase 3 三周核心技术点回顾

### Week 8: 移动端相机流与 NCNN/MNN 推理搭建
- **ONNX 模型转换与化简**：`onnx-simplifier` 常量折叠，剪切 Unsupported Custom Ops。
- **双端交叉编译环境**：Android NDK CMakeLists.txt 链接 `libncnn.a`，iOS Swift 通过 ObjC++ (`.mm`) 门面类混编。
- **硬件加速 API**：Android NNAPI 4 步生命周期与 iOS CoreML (Apple Neural Engine ANE) 极速低功耗推断。

### Week 9: 多模型显存共存管理与内存调优
- **零拷贝数据传递**：JNI `DirectByteBuffer` + `GetDirectBufferAddress` 消灭 100% 内存复制与 GC 停顿；Swift `UnsafeRawPointer` 作用域保护。
- **高性能预处理**：Letterbox 保持宽高比 padding 算法与 ARM NEON 矢量加速。
- **系统级调度**：`sched_setaffinity` 绑定 CPU 大核；内存低压警告 `didReceiveMemoryWarning` 与 Safe Reboot 重启状态机。

### Week 10: 本地智能定损 Agent 逻辑与功能实现
- **端侧小模型 Prompt 优化**：0.5B/1.5B 模型极简 Prompt、One-Shot 范例强化、前缀 static 预复用 KV Cache。
- **Function Calling & 工具路由**：Agent Dispatcher 将 YOLO 物理坐标转化为 `query_repair_price` 参数，AI 自动触发手机闪光灯补光与拍照。
- **嵌入式 RAG & Local-Only 隐私**：HNSWlib 384 维向量 Cosine 检索本地维修费率，AES-256 内存解密模型与隐私数据脱敏。

---

## 3. Phase 3 架构自测 5 问（含标准答案）

1. **问：在移动端相机制帧流处理中，从图像获取到引擎推理的全链路零拷贝 (Zero-Copy) 是如何达成的？**
   - *答*：Android 端利用 CameraX 输出的 `DirectByteBuffer` 直通 C++ `GetDirectBufferAddress`；iOS 端利用 `CVPixelBufferGetBaseAddress` 锁定物理首地址，通过 Swift `UnsafeRawPointer` 传入 C++，全程无任何内存复制。
2. **问：为什么 YOLO 预处理必须采用 Letterbox 算法，而不是直接将 1080P 图像 Rescale 强行拉伸为 640x640？**
   - *答*：因为直接强行拉伸会导致车辆物体发生严重形变失真，影响检测精度。Letterbox 保持原始宽高比等比例缩放，并填充灰色 `114` 边界，确保了预测框反向映射回原图时的物理精准度。
3. **问：在端侧 0.5B / 1.5B 极小语言模型上，为什么需要使用多 Agent 串行管道 (Context Pipeline)，而不是让单个模型处理所有任务？**
   - *答*：小模型参数量受限，单模型多任务容易发生注意力漂移 (Attention Drift) 和 Task 混淆。多 Agent 分工明确，且可在子任务完成后立即清空上一阶段上下文，极大降低了 KV Cache 显存占用。
4. **问：嵌入式向量数据库（如 HNSWlib）如何在离线无网车库中为定损 Agent 提供精准的零配件价格支持？**
   - *答*：将维修费率文本预先转为 384 维向量存储在手机本地。Agent 检索时通过 ARM NEON SIMD 极速计算 Cosine 余弦相似度，3 毫秒内拉取 Top-1 匹配项注入 Prompt，消除了大模型数值幻觉。
5. **问：在物理显存只有 3GB 的手机上，如何防止 YOLO 检测模型与 1.5B 定损大模型同时运行导致 OOM 强杀？**
   - *答*：采用“YOLO 常驻 (50MB) + 定损 LLM 懒加载按需 Evict 换出”策略。当触发定损时暂停 YOLO 并加载 LLM，定损生成完成后即刻解散卸载 LLM 显存，确保总显存始终处于安全警戒线以下。

---

## 4. 面向 Phase 4 的展望

恭喜你打通了 AI 边缘计算的算法、引擎、跨语言桥接与端侧 Agent 逻辑！

下周起我们将跨入最后一个阶段——**Phase 4: 创生与自我修正图式 (Generative & Self-Correction Schema - 终极实战与系统集成)**：
- **Week 11-12**：我们将针对端侧 AI 进行**极限性能压测、功耗 Profiling (Qualcomm Snapdragon Profiler / Apple Instruments)、热降频防护**，并完成一套商业级的端侧 AI 架构毕业设计！

---

> [!IMPORTANT]
> **阶段全景总结**：
> 从模型转换、JNI/Swift 零拷贝、NEON 预处理到端侧 Agent 与本地 RAG，你现在已经完全具备了独立交付一款百万级 DAU 移动端 AI 产品的工程与架构能力！
