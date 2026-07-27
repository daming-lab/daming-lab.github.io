# AGENTS.md - Project Workspace Rules & Context

本文件为 **AI Edge Engineer 进阶计划与实战代码库** 的工作区全局规则与 Agent 上下文指引文件。Antigravity / Gemini Agent 在每次对话时将读取本文件作为项目背景与行为约束。

---

## 🎯 1. 项目核心背景与贯穿式目标

- **项目名称**：AI Edge Engineer 12 周进阶计划（84 天从工程师到边缘计算专家）
- **统一贯穿式实战目标**：**“端侧实时车辆缺陷检测与离线 AI 定损 Agent 系统”**
  - **视觉检测端**：在移动端/车载设备上，使用 YOLOv8-Nano 实现 60 FPS 实时相机流车辆坏点（划痕、凹陷、破损）自动检测与框绘制。
  - **智能定损 Agent 端**：当检出坏点后，由端侧大模型（Qwen2.5-0.5B / Llama3.2-1B）调用本地 HNSWlib 向量数据库与函数工具 (Function Calling)，生成格式化车辆定损与维修建议报告。
  - **核心技术栈**：PyTorch, ONNX, MNN/NCNN 推理引擎, ARM NEON SIMD 汇编, Android NDK (CMake) / JNI DirectByteBuffer 零拷贝, iOS Swift Objective-C++ 混编, CoreML ANE 加速, 嵌入式向量 RAG, Thermal 热降频控制。

---

## 🧠 2. 认知图式 (Cognitive Schema) 架构拓扑

所有代码、算法推导与文档编写必须严格对齐 `knowledge_graph.md` 中的 5 大认知图式：

1. **同化与感性图式 (Assimilation & Perceptual Schema)**：
   - 解决“内存物理模型”、“Strides 字节步长”、“广播机制”、“Autograd 自动求导”、“KV Cache 物理预分配”与“Prefill (Compute-bound) vs Decode (Memory-bound) 瓶颈”。
2. **顺应与执行图式 (Accommodation & Execution Schema)**：
   - 解决“IEEE 754 & INT8/INT4 量化”、“SmoothQuant / AWQ / GPTQ”、“MNN/NCNN 前后端解耦”、“Kahn 拓扑排序”、“Conv+BN 离线数学融合”、“Greedy 张量内存复用”、“ARM NEON 128b Intrinsics”、“Tiling 矩阵分块”、“Winograd 变换”与“Roofline 性能天花板定量诊断”。
3. **交互与应用图式 (Interactive & Application Schema)**：
   - 解决“Android NDK / iOS Swift ObjC++ 混编”、“JNI DirectByteBuffer 零拷贝”、“Letterbox NEON 预处理”、“端侧 Agent Function Calling”、“嵌入式 HNSWlib 本地 RAG”与“Local-Only AES-256 内存加密沙箱”。
4. **创生与自我修正图式 (Generative & Self-Correction Schema)**：
   - 解决“Perfetto / Instruments 微秒打点”、“NPU TOPS/W 功耗计算”、“Thermal 热降频 Dynamic FPS 自愈”、“malloc_trim(0) 堆收缩”、“AddressSanitizer (ASan) 24h 零泄漏”、“大厂端侧 AI 系统设计 5 步答题法”与“STAR 简历量化”。

---

## 📝 3. 文档撰写与代码质量标准

在创建或修改本仓库的 Markdown 每日技术文档与代码脚本时，必须遵守以下质量规范：

1. **文档深度与密度**：
   - 每日 Markdown 技术文档长度须保持在 **5.0KB ~ 11.0KB** 深度技术规格，拒绝敷衍的短文。
2. **标准结构组成**：
   - **H1 标题 & 认知图式定位**：明确引入移动端真实工程场景。
   - **核心原理与微架构推导**：包含数学公式（LaTeX `$...$` / `$$...$$`）、物理内存分布与硬件机制。
   - **Mermaid 架构流程图**：使用 `mermaid` 代码块直观呈现算法或系统数据流。
   - **完整可运行代码**：包含纯 C++ / Python / Java / Swift 示例与测试用例，拒绝未定义的虚构函数。
   - **思考与课后练习**：每篇文档末尾附带 2 道具备深度的思考题与解答提示。
   - **Alert 总结模块**：包含 `> [!TIP]` / `> [!IMPORTANT]` / `> [!NOTE]` 提示框。
3. **VitePress 与 Markdown 兼容性与超链接规范**：
   - 保持标准的 GitHub Flavored Markdown 语法。
   - **文档间互引规范**：文档内部之间的交叉引用必须使用 **VitePress 相对路径**（例如 `./cover_theorem.md` 或 `../theory/cover_theorem.md`），严禁在 Markdown 文档内部使用 `file://` 绝对系统路径，以确保 `npm run docs:dev` 及打包编译时 VitePress 页面路由正常解析。
   - **术语词典同步**：在新增重要大模型 / 端侧 AI 核心概念或架构术语时，须同步更新根目录下的术语词典文件 [glossary.md](file:///Users/wudaming/Workplace/Personal/ai-edge-engineer-plan/glossary.md)。
4. **纯理论专题文档归档规则**：
   - 所有不属于 Day 1 ~ Day 84 具体实践任务的纯理论推导、数学证明与深度机制剖析文档（如 Cover 定理、MHA 特征纠缠机制等），必须统一存放在根目录下的 `theory/` 文件夹中，严禁分散混杂在 `weekX/` 每日实践目录内。
   - 新增理论文档时，须同时更新 `.vitepress/config.mts` 的 `/theory/` 专属 Sidebar 导航以及根目录 [glossary.md](file:///Users/wudaming/Workplace/Personal/ai-edge-engineer-plan/glossary.md) 的词条索引。

---

## 🛠️ 4. 关键工程约束与最佳实践

- **零拷贝原则 (Zero-Copy)**：在相机流数据传输中，绝对禁止 `memcpy` 数组拷贝，必须使用 `DirectByteBuffer` 或 `UnsafeRawPointer`。
- **内存对齐原则 (Alignment)**：所有物理 Buffer 申请强制进行 **64-Byte Cache Line 对齐**。
- **显存保护原则 (OOM Prevention)**：采用“YOLO 50MB 常驻 + LLM 懒加载按需 Evict 换出”策略，并在换出后强制执行 **`malloc_trim(0)`**。
- **绑核与并发原则 (Affinity)**：使用 `sched_setaffinity` 锁死 ARM 超大核与大核，线程数设定等于物理大核数。

---

> **Antigravity 说明**：Antigravity 在协助用户进行代码重构、技术答疑或文档更新时，应始终主动遵守上述工程约束与认知图式标准。

