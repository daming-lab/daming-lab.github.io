# Day 34: GGUF 格式解析与端侧分发

## 今日目标
认识大模型在 GitHub/Llama.cpp 社区的通用“通行证”。

## 详细任务

### 1. 从 GGML 到 GGUF (45 min)
- **演进史**：为什么要从二进制 Raw 数据转向 KV 键值对描述？
- **优势**：向前兼容、扩展性强、支持所有元数据存储。

### 2. GGUF 文件结构拆解 (60 min)
- **任务**：阅读 GGUF Spec（规格说明书）。
- **主要字段**：Header, Tensors, Indexing。

### 3. 实战练习 (60 min)
- **任务**：解析元数据。
    - 下载一个极小的 GGUF 模型文件。
    - 编写 Python 脚本，读取并打印其包含的超参数（如 `n_head`, `n_embd`）。
- **挑战**：尝试识别 GGUF 中不同张量的量化类型 (Q4_K_M, Q8_0 等)。

## 推荐阅读
- [GGUF Specifications Official](https://github.com/philpax/gguf-spec)

---
> [!NOTE]
> GGUF 是 LLM 时代的“MP3 格式”，掌握它能让你轻松玩转 Hugging Face 上的万千开源模型。
