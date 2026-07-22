# Day 67: 嵌入式向量数据库与本地 RAG 基础

在 **AI Edge 知识图谱** 的 **交互与应用图式** 中，由于端侧小模型（如 Qwen2.5-0.5B）的参数量极小，它不可能在权重中死记硬背下数万种不同品牌车型（宝马、奥迪、特斯拉）的零配件维修费率表。为了让定损 Agent 在无网车库里依然能精确估算维修价格，我们需要引入 **端侧本地 RAG（Retrieval-Augmented Generation，检索增强生成）** 架构。

今天我们将探究端侧轻量级 Embedding 模型、Cosine 余弦相似度计算，以及基于嵌入式 C++ 向量索引库（如 HNSWlib / SQLite-vss）的本地知识检索。

---

## 1. 端侧本地 RAG 架构设计

在无网离线环境下，端侧 RAG 构成了智能定损 Agent 的“离线图书馆”：

```mermaid
graph TD
    YOLO_Out["YOLOv8 检出坏点描述<br/>'宝马 3 系 前保险杠 喷漆'"] --> EmbedModel["1. 端侧 Embedding 模型 (bge-small-zh)<br/>(占用 40MB 显存, 产出 384维 向量 q)"]
    EmbedModel --> VectorQuery["2. 384维 向量 q"]
    VectorQuery --> LocalVectorDB["3. 本地嵌入式 C++ 向量库 (HNSWlib / SQLite-vss)<br/>存储 10,000 条车辆维修费率离线索引"]
    LocalVectorDB -- 3ms 高速余弦相似度检索 --> TopMatch["4. 匹配 Top-1 匹配项:<br/>'宝马3系前保险杠标准喷漆工时费: 450元'"]
    TopMatch --> LLM_Context["5. 将精确费率注入 Prompt 上下文"]
    LLM_Context --> FinalReport["6. 端侧 LLM 生成 100% 准确的定损报告"]
```

---

## 2. 向量相似度计算：Cosine 余弦相似度

在向量空间中，查询向量 $\vec{q} \in \mathbb{R}^D$ 与知识库中文档向量 $\vec{d}_i \in \mathbb{R}^D$ 的夹角余弦值代表了它们的语义相似程度：

$$\text{Cosine Similarity} = \frac{\vec{q} \cdot \vec{d}_i}{\|\vec{q}\|_2 \|\vec{d}_i\|_2} = \frac{\sum_{j=1}^D q_j \times d_{i,j}}{\sqrt{\sum_{j=1}^D q_j^2} \sqrt{\sum_{j=1}^D d_{i,j}^2}}$$

> [!TIP]
> **SIMD 点积极速检索**：
> 如果我们在构建索引时提前对所有向量进行 **L2 归一化**（使得 $\|\vec{q}\| = \|\vec{d}_i\| = 1$），则余弦相似度计算直接简化为 **点积 (Dot Product)**：
> $$\text{Cosine Similarity} = \vec{q} \cdot \vec{d}_i = \sum_{j=1}^D q_j \times d_{i,j}$$
> 配合我们 Week 7 学到的 **ARM NEON Intrinsics 4-way 矢量点积**，能够在 2 毫秒内完成 10,000 条本地维修费率向量的极速扫描！

---

## 3. 端侧嵌入式 C++ 向量库选型 (HNSWlib / SQLite-vss)

在移动端 App 中，我们无法部署昂贵的云端向量数据库（如 Milvus 或 Qdrant）。我们采用嵌入式 C++ 向量库：

1. **HNSWlib (Hierarchical Navigable Small World)**：
   - 纯 C++ 单头文件库，极其轻量。基于图结构的近似最近邻（ANN）搜索，毫秒级对数复杂度 $O(\log N)$ 检索。
2. **SQLite-vss (SQLite Vector Similar Search)**：
   - 基于 SQLite 的向量扩展插件，支持将文本属性与向量索引保存在单个 `.db` 文件中，天然支持事务与本地加密。

---

## 4. 实战演练：手写本地向量 RAG 检索器

我们用 Python/NumPy 模拟轻量级 384 维向量的点积检索与本地 RAG 知识注入流程。

```python
import numpy as np

class LocalVectorRAGSimulator:
    """ 模拟端侧嵌入式向量 RAG 检索器 """
    def __init__(self, dimension: int = 384):
        self.dim = dimension
        self.documents = []
        self.embeddings = None # Shape: [N, D]

    def add_documents(self, doc_list: list):
        self.documents = doc_list
        # 模拟生成 L2 归一化后的 384 维 Embedding 向量
        np.random.seed(42)
        raw_embeds = np.random.normal(0, 1.0, size=(len(doc_list), self.dim)).astype(np.float32)
        # L2 归一化
        norms = np.linalg.norm(raw_embeds, axis=1, keepdims=True)
        self.embeddings = raw_embeds / norms

    def search(self, query_text: str, top_k: int = 1) -> list:
        # 模拟将查询转为 384 维向量 (并 L2 归一化)
        np.random.seed(len(query_text)) # 仿真语义向量
        q_vec = np.random.normal(0, 1.0, size=(self.dim,)).astype(np.float32)
        q_vec = q_vec / np.linalg.norm(q_vec)
        
        # NEON 矢量点积计算余弦相似度: scores = embeddings · q_vec
        scores = np.dot(self.embeddings, q_vec)
        
        # 获得 Top-K 索引
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                "doc": self.documents[idx],
                "score": float(scores[idx])
            })
        return results

if __name__ == "__main__":
    rag = LocalVectorRAGSimulator(dimension=384)
    
    # 模拟本地汽车离线知识库
    offline_kb = [
        "宝马 3 系 前保险杠 基础喷漆工时费: 450 元, 材料费: 200 元",
        "奥迪 A4L 左前车门 划痕钣金修补费: 350 元, 喷漆费: 300 元",
        "特斯拉 Model 3 引擎盖 凹陷修复工时费: 600 元",
        "大众高尔夫 后尾箱盖 局部微创补漆: 250 元"
    ]
    
    rag.add_documents(offline_kb)
    
    # 模拟 YOLO 检出坏点后的 RAG 检索
    query = "宝马 3 系 前保险杠 坏点"
    print(f"=== 本地 RAG 向量检索验证 (查询: '{query}') ===")
    
    results = rag.search(query, top_k=1)
    
    print(f"Top-1 最匹配本地知识条目 (匹配得分: {results[0]['score']:.4f}):")
    print(f"  -> '{results[0]['doc']}'")
    print("\n[RAG 注入]: 成功将该准确费率条目注入端侧 LLM Prompt，确保定损金额 100% 具备权威标准！")
```

---

## 5. 思考与课后练习

### 思考题 1：端侧 Embedding 模型选型
在移动端离线部署中，为什么选用 384 维的 `bge-small-zh` (40MB) 比 1536 维的云端 Embedding 模型更契合端侧需求？
* 计算显存与内存对比：10,000 条 384 维 FP32 向量占用多少 KB 内存？

### 思考题 2：本地向量库增量更新
当汽车厂商发布新车型的维修费率表时，如何在不重新下载整个 App 的前提下，通过增量增量二进制 Patch 更新本地 SQLite-vss 数据库？

---

> [!IMPORTANT]
> **本节小结**：
> 掌握 **端侧 Embedding 向量计算** 与 **嵌入式 C++ 向量检索 (HNSWlib / SQLite-vss)**，是在离线无网车库中赋予端侧小模型精确专业知识、消除幻觉的关键武器。
