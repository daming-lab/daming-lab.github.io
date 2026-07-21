---
# https://vitepress.dev/reference/default-theme-home-page
layout: home

hero:
  name: "AI Edge Engineer"
  text: "12 周进阶计划与实战知识库"
  tagline: "从基础内存模型、Transformer 架构到端侧推理加速、量化剪枝与 NPU/GPU 部署"
  actions:
    - theme: brand
      text: "📖 项目说明"
      link: /README
    - theme: alt
      text: "📅 12周学习大纲"
      link: /plan
    - theme: alt
      text: "🗺️ 知识图谱"
      link: /knowledge_graph

features:
  - icon: 🧠
    title: "Phase 1: 基础理论与核心组件"
    details: "NumPy 连续内存模型、Stable Softmax、Multi-Head Attention (MHA/GQA/MQA)、RoPE 旋转位置编码实战。"
    link: /phase1/overview
  - icon: 🚀
    title: "Phase 2: 轻量化模型与部署优化"
    details: "MobileNet 深度可分离卷积、RepVGG 结构重参数化、Int8 量化与剪枝技术、ONNX / TensorRT 导出。"
    link: /phase2/overview
  - icon: ⚡
    title: "Phase 3: 大语言模型 (LLM) 端侧推理"
    details: "KV Cache 优化机制、AWQ / GGPT 量化、vLLM / PagedAttention 机制与 LLaMA.cpp 深度移植。"
    link: /phase3/overview
  - icon: 🛠️
    title: "Phase 4: 综合实战与端侧引擎"
    details: "MLC-LLM / Executive 引擎部署、Mobile / IoT 芯片适配与端到端低延迟 Edge AI 应用搭建。"
    link: /phase4/overview
---
