# Day 18: 实战：手动实现 KV Cache (Proto)

## 今日目标
在你的模型中加入增量推理逻辑。

## 详细任务

### 1. 修改模型接口 (45 min)
- **任务**：为你的 `Attention` 层增加可选的 `past_key_values` 参数。
- **逻辑**：如果存在 `past_key_values`，只计算当前单 Token 的投影，并拼接到缓存。

### 2. 缓存管理 (60 min)
- **任务**：实现一个简单的 `KVCacheStorage` 类。
    - 方法：`push(head_idx, key, value)`
    - 方法：`get_all(head_idx)`
- **约束**：初步实现可以采用 NumPy 的 `np.concatenate`，虽然效率不高但直观。

### 3. 实战练习 (60 min)
- **任务**：改造 Day 15 的解码器，使用 KV Cache 生成 10 个 Token。
- **基准对比**：
    - 记录开启 KV Cache 前后，生成第 10 个 Token 的单次耗时对比。
    - 验证：开启缓存后，单步耗时是否不再随 Seq Lenght 增加而迅速暴涨。

---
> [!TIP]
> 祝贺你！你现在掌握了所有端测大语言模型（如 vLLM, TensorRT-LLM）最核心的性能优化点。
