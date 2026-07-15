# Day 60: 端侧 Tokenizer 移植实战

## 今日目标
在移动端实现文本到 Token ID 的离线转换逻辑。

## 详细任务

### 1. Tokenizer 的计算开销 (45 min)
- **发现问题**：大语言模型的 Tokenizer (如 BPE, SentencePiece) 包含复杂的子词合并逻辑，在 Java/Swift 中处理数千个词会非常慢。
- **方案**：使用 Rust (`tokenizers` 库) 或 C++ 高性能库。

### 2. 预训练词表加载 (45 min)
- **任务**：加载 `tokenizer.json`。
- **内存考量**：词表通常有几万甚至十几万词，占几百 MB。如何通过内存映射 (mmap) 减少冷启动时间？

### 3. 实战练习 (60 min)
- **任务**：
    - 在 C++ 项目中集成一个简单的 Tokenizer 接口。
    - 输入：一段中文或英文文本。
    - 输出：对应的 `std::vector<int>`。
- **挑战**：处理特殊 Token（如 `bos`, `eos`, `pad`）的插入逻辑。

## 推荐阅读
- [SentencePiece C++ API](https://github.com/google/sentencepiece)

---
> [!NOTE]
> 记录下 Tokenize 的耗时。对于实时对话 App，如果 Tokenize 超过 200ms，用户会感觉到明显的卡顿。
