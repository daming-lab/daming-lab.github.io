# Day 67: 嵌入式向量数据库与本地 RAG 基础

## 今日目标
在不泄露隐私的前提下，让 AI 学会检索本地隐私文档。

## 详细任务

### 1. 向量数据库选型 (45 min)
- **推荐**：SQLite-vss 或 HNSWlib (C++)。
- **任务**：了解向量索引的核心原理（ANN：近似最近邻搜索）。

### 2. Embedding 生成 (45 min)
- **挑战**：在手机上运行 Embedding 模型。
- **任务**：尝试转换一个小型的 Bert-small 模型到 MNN，专门用于生成文本向量。

### 3. 实战练习 (60 min)
- **任务**：实现一个最简化的本地检索流程。
    - 将 10 条个人笔记转化为向量存入本地库。
    - 输入 Query：“我上周五在哪里开会？”
    - 在本地库中寻找相似度最高的 TOP-1 文档并打印。

## 推荐阅读
- [SQLite as a Vector Database](https://observablehq.com/@asane/introducing-sqlite-vss)

---
> [!IMPORTANT]
> 记录下向量检索的内存占用。端侧 RAG 是未来 AI 硬件（如 AI Pin, AI 眼镜）拉开差距的关键技术栈。
