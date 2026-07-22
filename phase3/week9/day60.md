# Day 60: 端侧 Tokenizer 移植实战

在 **AI Edge 知识图谱** 的 **交互与应用图式** 中，随着我们将大语言模型（如 Qwen2.5-0.5B 或 Llama3.2-1B）移植到移动端用于车辆定损 Agent，我们需要在纯 C++ 环境下完成文本分词器——**Tokenizer 的移植**。

今天我们将探究 BPE（字节对编码）算法原理、移植纯 C++ 分词库 `tokenizers.cpp`，并解决端侧流式输出（Streaming Output）时的 **UTF-8 多字节字符乱码问题**。

---

## 1. 大模型分词器 (Tokenizer) 的物理职责

神经网络只认识数字 Tensor，不认识原始文本。Tokenizer 是文本与神经网络之间的桥梁：

```mermaid
graph LR
    UserText["原始用户 Prompt / 坏点数据<br/>'左车门划痕, 面积 15 cm²'"] --> Encode["Encoder 编码<br/>(BPE / WordPiece)"]
    Encode --> TokenIDs["Token ID 向量<br/>[1082, 4519, 990, 12, 15]"]
    TokenIDs --> LLM_Engine["端侧 LLM 推理引擎<br/>(llama.cpp / MNN-LLM)"]
    LLM_Engine -- 自回归逐 Token 产出 --> Decode["Decoder 流式解码<br/>(UTF-8 字符缓冲池)"]
    Decode --> StreamText["UI 流式打印定损报告<br/>'建议: 局部喷漆修复...'"]
```

---

## 2. BPE (Byte-Pair Encoding) 分词算法原理

现代大语言模型（Qwen, Llama, DeepSeek）广泛采用了 **BPE (字节对编码)** 或其变体 **Byte-Fallback BPE**：

1. **词表构建 (Vocab)**：从基础字符开始，统计文本集中相邻词对的出现频次，将最高频的词对合并为新 Token（词表大小通常为 32,000 ~ 151,643）。
2. **Byte-Fallback 安全退化机制**：对于遇到词表中不存在的极稀有字符、生僻字或 Emoji 表情，BPE 不会崩溃抛出 OOV，而是将其安全切退化回底层的 256 个原始 Byte 字节（`0x00` ~ `0xFF`）。

---

## 3. 端侧 C++ 流式解码与 UTF-8 乱码拼接池

在移动端 App 界面上，为了实现类似 ChatGPT 的**流式打字机效果（Streaming Print）**，模型每预测出一个新的 Token ID，就需要立即解码并在 UI 上渲染对应的字符。

### 致命陷阱：Multi-byte UTF-8 字符截断乱码！
在中文字符中，一个汉字（如 `"车"`）在 UTF-8 编码中占用 **3 个 Byte**：

```
汉字 '车' UTF-8 编码: [0xE8, 0xBD, 0xA6]
Token N:   输出了前 2 个 Byte [0xE8, 0xBD] ---> 强行转 String 抛出乱码  !
Token N+1: 输出了第 3 个 Byte [0xA6]       ---> 拼接错位!
```

### 解决方案：端侧 C++ 流式 UTF-8 缓冲池 (Streaming Buffer)

```cpp
class StreamingTextDecoder {
private:
    std::vector<uint8_t> byte_buffer;
    
public:
    std::string process_token_bytes(const std::vector<uint8_t>& new_bytes) {
        byte_buffer.insert(byte_buffer.end(), new_bytes.begin(), new_bytes.end());
        
        // 尝试检查 byte_buffer 中完整的 UTF-8 字符边界
        size_t valid_bytes = get_valid_utf8_length(byte_buffer);
        
        if (valid_bytes > 0) {
            std::string valid_str(byte_buffer.begin(), byte_buffer.begin() + valid_bytes);
            // 移除已解码的完整字符
            byte_buffer.erase(byte_buffer.begin(), byte_buffer.begin() + valid_bytes);
            return valid_str; // 安全返回完整中文字符串!
        }
        return ""; // 尚未凑齐完整 UTF-8，等待下一个 Token
    }
};
```

---

## 4. 实战演练：手写流式 UTF-8 缓冲解码器

我们用 Python/C++ 模拟端侧流式 Token 解码与 UTF-8 字符边界拼接的过程。

```python
class StreamingUTF8DecoderSimulator:
    """ 模拟 C++ 端侧流式 UTF-8 字符解码缓冲池 """
    def __init__(self):
        self.byte_buffer = bytearray()

    def process_bytes(self, new_bytes: bytes) -> str:
        self.byte_buffer.extend(new_bytes)
        
        # 尝试使用 strict 解码
        valid_len = 0
        for i in range(len(self.byte_buffer), 0, -1):
            try:
                decoded_str = self.byte_buffer[:i].decode('utf-8')
                valid_len = i
                # 将已解码部分弹出
                self.byte_buffer = self.byte_buffer[valid_len:]
                return decoded_str
            except UnicodeDecodeError:
                continue
        return ""

if __name__ == "__main__":
    decoder = StreamingUTF8DecoderSimulator()
    
    # 模拟汉字 "车" (UTF-8 3 字节: b'\xe8\xbd\xa6') 被分割在两个 Token 中输出
    token1_bytes = b'\xe8\xbd' # 只有前 2 字节
    token2_bytes = b'\xa6'     # 第 3 字节
    
    print("=== 端侧流式 Token UTF-8 解码缓冲测试 ===")
    
    out1 = decoder.process_bytes(token1_bytes)
    print(f"1. 收到 Token 1 (前2字节): 解码结果='{out1}' (有效扣留字节，避免产生  乱码!)")
    
    out2 = decoder.process_bytes(token2_bytes)
    print(f"2. 收到 Token 2 (第3字节): 解码结果='{out2}' (成功凑齐完整汉字!)")
```

---

## 5. 思考与课后练习

### 思考题 1：端侧 Tokenizer 的内存占用
对于 Qwen2.5 模型，其词表大小达 151,643 个 Token，原始 `tokenizer.json` 文件体积高达 7MB。
* **思考**：在移动端 C++ 移植时，如何将 JSON 词表预编译为高效的 **Trie 树 (前缀树)** 或 **FlatBuffers 二进制**，以实现毫秒级加载与极低内存占用？

### 思考题 2：Special Tokens (特殊标记) 的拦截
模型在输出 `<|im_end|>` 或 `<|endoftext|>` 时代表对话终止。
* 分析在 C++ Tokenizer 解码流中，为什么必须优先拦截 Special Token IDs，防止其被误渲染到 App UI 界面上？

---

> [!NOTE]
> **本节小结**：
> 掌握 **BPE 分词机制** 与 **流式 UTF-8 解码缓冲池**，是解决端侧大模型在移动端 App 上流畅、无乱码打字机渲染的核心技术保障。
