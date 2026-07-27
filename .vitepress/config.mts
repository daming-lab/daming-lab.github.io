import { defineConfig } from 'vitepress'
import { withMermaid } from 'vitepress-plugin-mermaid'

export default withMermaid(
  defineConfig({
    title: 'AI Edge Engineer 进阶计划',
    description: '12 周进阶计划与实战代码库文档网站',
    lang: 'zh-CN',
    base: process.env.BASE_URL || '/',
    ignoreDeadLinks: true,
    markdown: {
      lineNumbers: true,
      math: true
    },
    mermaid: {
      // Mermaid specific options
    },
    themeConfig: {
      nav: [
        { text: '首页', link: '/' },
        { text: '项目说明', link: '/README' },
        { text: '学习大纲', link: '/plan' },
        { text: '知识图谱', link: '/knowledge_graph' },
        { text: '术语词典', link: '/glossary' },
        { text: '理论专题', link: '/theory/cover_theorem' },
        {
          text: '阶段导航',
          items: [
            { text: 'Phase 1: 基础理论与核心组件', link: '/phase1/overview' },
            { text: 'Phase 2: 轻量化模型与部署优化', link: '/phase2/overview' },
            { text: 'Phase 3: LLM 端侧推理加速', link: '/phase3/overview' },
            { text: 'Phase 4: 综合实战与端侧引擎', link: '/phase4/overview' }
          ]
        }
      ],

      sidebar: {
        '/theory/': [
          {
            text: '纯理论与深度数学推导 (Theory)',
            collapsed: false,
            items: [
              { text: 'Cover 定理与高维特征解耦', link: '/theory/cover_theorem' },
              { text: 'MHA 语义特征纠缠与高维解耦', link: '/theory/mha_feature_entanglement' },
              { text: '知乎 MHA 角色理解补充', link: '/theory/zhihu_mha_role' }
            ]
          }
        ],

        '/phase1/': [
          {
            text: 'Phase 1 概览',
            link: '/phase1/overview'
          },
          {
            text: 'Week 1: Python/NumPy 内存机制与性能分析',
            collapsed: false,
            items: [
              { text: 'Week 1 概览', link: '/phase1/week1/overview' },
              { text: 'Week 1 学习笔记', link: '/phase1/week1/note' },
              { text: 'Day 1: 内存模型', link: '/phase1/week1/day1' },
              { text: 'Day 2: 广播机制与维度', link: '/phase1/week1/day2' },
              { text: 'Day 3: C vs F 存储与 CPU Cache', link: '/phase1/week1/day3' },
              { text: 'Day 4: 矩阵乘法压测', link: '/phase1/week1/day4' },
              { text: 'Day 5: 向量化优化', link: '/phase1/week1/day5' },
              { text: 'Day 6: 内存视图与 Copy 优化', link: '/phase1/week1/day6' },
              { text: 'Day 7: 实战总结', link: '/phase1/week1/day7' }
            ]
          },
          {
            text: 'Week 2: Transformer 核心数学与手刷算子',
            collapsed: false,
            items: [
              { text: 'Week 2 概览', link: '/phase1/week2/overview' },
              { text: 'Day 8: Softmax 数值稳定性', link: '/phase1/week2/day8' },
              { text: 'Day 9: Self-Attention', link: '/phase1/week2/day9' },
              { text: 'Day 10: Multi-Head Attention', link: '/phase1/week2/day10' },
              { text: 'Day 11: MQA / GQA 变体', link: '/phase1/week2/day11' },
              { text: 'Day 12: RoPE 旋转位置编码', link: '/phase1/week2/day12' },
              { text: 'Day 13: LayerNorm vs RMSNorm', link: '/phase1/week2/day13' },
              { text: 'Day 14: SwiGLU 激活函数', link: '/phase1/week2/day14' },
              { text: 'Cover 定理与高维特征解耦', link: '/theory/cover_theorem' },
              { text: 'MHA 语义特征纠缠与高维解耦', link: '/theory/mha_feature_entanglement' },
              { text: '知乎 MHA 角色理解补充', link: '/theory/zhihu_mha_role' }
            ]
          },
          {
            text: 'Week 3: PyTorch 算子底层原理与剖析',
            collapsed: false,
            items: [
              { text: 'Week 3 概览', link: '/phase1/week3/overview' },
              { text: 'Day 15: Autograd 计算图原理', link: '/phase1/week3/day15' },
              { text: 'Day 16: Custom Autograd Function', link: '/phase1/week3/day16' },
              { text: 'Day 17: PyTorch Profiler 性能瓶颈诊断', link: '/phase1/week3/day17' },
              { text: 'Day 18: CUDA Stream & Async 异步执行', link: '/phase1/week3/day18' },
              { text: 'Day 19: GPU Memory Manager & OOM 防范', link: '/phase1/week3/day19' },
              { text: 'Day 20: TorchScript & JIT 编译追踪', link: '/phase1/week3/day20' },
              { text: 'Day 21: Phase 1 综合能力考核与算子库封包', link: '/phase1/week3/day21' }
            ]
          }
        ],

        '/phase2/': [
          {
            text: 'Phase 2 概览',
            link: '/phase2/overview'
          },
          {
            text: 'Week 4: 经典轻量化视觉/语音网络原理',
            collapsed: false,
            items: [
              { text: 'Week 4 概览', link: '/phase2/week4/overview' },
              { text: 'Day 22: Depthwise Separable Conv', link: '/phase2/week4/day22' },
              { text: 'Day 23: MobileNetV2 Inverted Residuals', link: '/phase2/week4/day23' },
              { text: 'Day 24: MobileNetV3 NAS与 Squeeze-and-Excitation', link: '/phase2/week4/day24' },
              { text: 'Day 25: RepVGG 结构重参数化实战', link: '/phase2/week4/day25' },
              { text: 'Day 26: ShuffleNet Channel Shuffle', link: '/phase2/week4/day26' },
              { text: 'Day 27: MobileViT 混合架构剖析', link: '/phase2/week4/day27' },
              { text: 'Day 28: 轻量化模型对比 Benchmark 实战', link: '/phase2/week4/day28' }
            ]
          },
          {
            text: 'Week 5: 模型量化 (Quantization) 原理与实战',
            collapsed: false,
            items: [
              { text: 'Week 5 概览', link: '/phase2/week5/overview' },
              { text: 'Day 29: 对称量化与非对称量化概念', link: '/phase2/week5/day29' },
              { text: 'Day 30: Per-Tensor vs Per-Channel 量化', link: '/phase2/week5/day30' },
              { text: 'Day 31: PTQ 静态量化与 校准 (Calibration)', link: '/phase2/week5/day31' },
              { text: 'Day 32: QAT 伪量化节点与 Straight-Through Estimator', link: '/phase2/week5/day32' },
              { text: 'Day 33: PyTorch FX Graph Mode Quantization', link: '/phase2/week5/day33' },
              { text: 'Day 34: 混合精度量化 (INT8/FP16/INT4)', link: '/phase2/week5/day34' },
              { text: 'Day 35: 量化模型精度损失排查与调试', link: '/phase2/week5/day35' }
            ]
          },
          {
            text: 'Week 6: 模型剪枝 (Pruning) 与蒸馏 (Distillation)',
            collapsed: false,
            items: [
              { text: 'Week 6 概览', link: '/phase2/week6/overview' },
              { text: 'Day 36: 非结构化剪枝与 L1/L2 Norm 衡量指标', link: '/phase2/week6/day36' },
              { text: 'Day 37: 结构化剪枝 Channel Pruning', link: '/phase2/week6/day37' },
              { text: 'Day 38: Iterative Pruning 渐进式剪枝与微调', link: '/phase2/week6/day38' },
              { text: 'Day 39: 知识蒸馏 (KD) 逻辑层蒸馏算法', link: '/phase2/week6/day39' },
              { text: 'Day 40: 特征层知识蒸馏 (Feature-based KD)', link: '/phase2/week6/day40' },
              { text: 'Day 41: Self-Distillation 自蒸馏技术应用', link: '/phase2/week6/day41' },
              { text: 'Day 42: 联合优化实战：剪枝 + 量化 + 蒸馏 Pipeline', link: '/phase2/week6/day42' }
            ]
          },
          {
            text: 'Week 7: 跨平台推理中间件 (ONNX & TensorRT)',
            collapsed: false,
            items: [
              { text: 'Week 7 概览', link: '/phase2/week7/overview' },
              { text: 'Day 43: ONNX 算子集与计算图结构', link: '/phase2/week7/day43' },
              { text: 'Day 44: PyTorch 导出 ONNX 动态维度', link: '/phase2/week7/day44' },
              { text: 'Day 45: ONNX GraphSurgeon 自定义节点修改', link: '/phase2/week7/day45' },
              { text: 'Day 46: TensorRT 架构原理与 Engine 构建步骤', link: '/phase2/week7/day46' },
              { text: 'Day 47: TensorRT INT8 校准器 (Int8Calibrator)', link: '/phase2/week7/day47' },
              { text: 'Day 48: ONNX Runtime C++/Python 高性能推理', link: '/phase2/week7/day48' },
              { text: 'Day 49: 边缘端推理性能压测与 Roofline 模型分析', link: '/phase2/week7/day49' }
            ]
          }
        ],

        '/phase3/': [
          {
            text: 'Phase 3 概览',
            link: '/phase3/overview'
          },
          {
            text: 'Week 8: LLM 端侧推理瓶颈与 KV Cache 原理',
            collapsed: false,
            items: [
              { text: 'Week 8 概览', link: '/phase3/week8/overview' },
              { text: 'Day 50: Auto-regressive 生成与 Prefill/Decode 阶段对比', link: '/phase3/week8/day50' },
              { text: 'Day 51: Memory Bandwidth Bound vs Compute Bound', link: '/phase3/week8/day51' },
              { text: 'Day 52: Standard KV Cache 机制', link: '/phase3/week8/day52' },
              { text: 'Day 53: KV Cache 内存显存开销精确计算', link: '/phase3/week8/day53' },
              { text: 'Day 54: Chunked Prefill 优化技术', link: '/phase3/week8/day54' },
              { text: 'Day 55: Multi-Query Attention 与 Grouped-Query Attention KV 节省', link: '/phase3/week8/day55' },
              { text: 'Day 56: Prompt Cache 提示词预加载加速', link: '/phase3/week8/day56' }
            ]
          },
          {
            text: 'Week 9: 大模型量化 (AWQ, GPTQ, GGUF) 部署',
            collapsed: false,
            items: [
              { text: 'Week 9 概览', link: '/phase3/week9/overview' },
              { text: 'Day 57: LLM 激活值 Outlier 离群值现象', link: '/phase3/week9/day57' },
              { text: 'Day 58: GPTQ (Second-Order Quantization) 算法原理', link: '/phase3/week9/day58' },
              { text: 'Day 59: AWQ (Activation-aware Weight Quantization)', link: '/phase3/week9/day59' },
              { text: 'Day 60: SmoothQuant (W8A8) 激活与权重协同量化', link: '/phase3/week9/day60' },
              { text: 'Day 61: GGUF 格式设计与 llama.cpp 量化等级 (Q4_K_M/Q5_K_M)', link: '/phase3/week9/day61' },
              { text: 'Day 62: INT4/INT3 Weight-Only CUDA Kernel 实现原理', link: '/phase3/week9/day62' },
              { text: 'Day 63: 端侧 LLM 量化精度与困惑度 (PPL) 评测', link: '/phase3/week9/day63' }
            ]
          },
          {
            text: 'Week 10: 高级推理引擎 (vLLM, llama.cpp, Ollama)',
            collapsed: false,
            items: [
              { text: 'Week 10 概览', link: '/phase3/week10/overview' },
              { text: 'Day 64: PagedAttention 虚拟内存管理原理', link: '/phase3/week10/day64' },
              { text: 'Day 65: vLLM 架构源码分析与 Continuous Batching', link: '/phase3/week10/day65' },
              { text: 'Day 66: llama.cpp 核心架构与 C/C++ 无依赖移植', link: '/phase3/week10/day66' },
              { text: 'Day 67: llama.cpp ARM Neon / Apple Metal 加速实战', link: '/phase3/week10/day67' },
              { text: 'Day 68: Ollama 服务化封装与 RESTful API 接入', link: '/phase3/week10/day68' },
              { text: 'Day 69: Speculative Decoding 投机采样加速原理', link: '/phase3/week10/day69' },
              { text: 'Day 70: 端侧多模态 LLM (VLM) 图像编码与 Cross-Attention 优化', link: '/phase3/week10/day70' }
            ]
          }
        ],

        '/phase4/': [
          {
            text: 'Phase 4 概览',
            link: '/phase4/overview'
          },
          {
            text: 'Week 11: 移动端/嵌入式异构计算加速 (NPU/GPU)',
            collapsed: false,
            items: [
              { text: 'Week 11 概览', link: '/phase4/week11/overview' },
              { text: 'Day 71: Apple CoreML 编译导出与 Neural Engine (ANE)', link: '/phase4/week11/day71' },
              { text: 'Day 72: Qualcomm QNN (Qualcomm Neural Network) SDK', link: '/phase4/week11/day72' },
              { text: 'Day 73: Android NNAPI / NDK 原生 C++ 推理集成', link: '/phase4/week11/day73' },
              { text: 'Day 74: OpenCL GPU 算子编写与移动端纹理优化', link: '/phase4/week11/day74' },
              { text: 'Day 75: NPU 算子回退 (Fallback) 诊断与性能瓶颈打点', link: '/phase4/week11/day75' },
              { text: 'Day 76: 移动端推理功耗 (Power Consumption) 与发热管控', link: '/phase4/week11/day76' },
              { text: 'Day 77: 异构平台硬件加速器 Benchmarking 统一套件', link: '/phase4/week11/day77' }
            ]
          },
          {
            text: 'Week 12: 端到端 Edge AI 项目部署与终极考核',
            collapsed: false,
            items: [
              { text: 'Week 12 概览', link: '/phase4/week12/overview' },
              { text: 'Day 78: 端侧 Agent 核心架构设计与工具调用', link: '/phase4/week12/day78' },
              { text: 'Day 79: 本地 Vector DB (Chroma/FAISS) 与 RAG 检索嵌入', link: '/phase4/week12/day79' },
              { text: 'Day 80: 离线语音识别 (Whisper.cpp) + 离线 LLM + 离线 TTS 串联', link: '/phase4/week12/day80' },
              { text: 'Day 81: iOS/Android 平台轻量级 Native 应用集成', link: '/phase4/week12/day81' },
              { text: 'Day 82: 极低时延端到端 Pipeline 优化 (TTFT & TPS 达标)', link: '/phase4/week12/day82' },
              { text: 'Day 83: 完整项目线上压测、边缘安全防护与隐私合规', link: '/phase4/week12/day83' },
              { text: 'Day 84: 毕业答辩、个人 Edge AI 算子库/推理引擎开源发布', link: '/phase4/week12/day84' }
            ]
          }
        ],

        '/': [
          {
            text: '核心导航',
            items: [
              { text: '📖 项目 README', link: '/README' },
              { text: '📅 12周学习大纲 (plan.md)', link: '/plan' },
              { text: '🗺️ 知识图谱 (knowledge_graph.md)', link: '/knowledge_graph' }
            ]
          },
          {
            text: '学习阶段',
            items: [
              { text: 'Phase 1: 基础理论与核心组件', link: '/phase1/overview' },
              { text: 'Phase 2: 轻量化模型与部署优化', link: '/phase2/overview' },
              { text: 'Phase 3: LLM 端侧推理加速', link: '/phase3/overview' },
              { text: 'Phase 4: 综合实战与端侧引擎', link: '/phase4/overview' }
            ]
          }
        ]
      },

      search: {
        provider: 'local'
      },

      docFooter: {
        prev: '上一页',
        next: '下一页'
      },

      outline: {
        level: [2, 3],
        label: '页面导航'
      },

      footer: {
        message: 'AI Edge Engineer 12周进阶计划与实战代码库',
        copyright: 'Copyright © 2026 AI Edge Engineer'
      }
    }
  })
)
