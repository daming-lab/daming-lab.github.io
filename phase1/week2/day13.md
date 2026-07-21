# Day 13: 组装你的第一个 Transformer Block

经过前面几天的“拆解”与手写，我们已经掌握了 Softmax 的数值防溢出、注意力机制的维度变换、LayerNorm 的数学特性以及 MLP 的非线性能力。今天，我们将像搭建积木一样，把这些零散组件拼装成一个**功能完整的 Transformer Block**。这是构成任何 GPT、Llama 大模型的最小砖瓦。

---

## 1. Pre-LN 与 Post-LN 的架构抉择

在拼接组件时，我们必须确定各个组件的顺序。历史上有两种主要的拓扑排列方式：

### 1.1 Post-LN (经典 Transformer 结构)

在 Attention is All You Need 奠基论文中采用的结构。层归一化（LN）加在残差连接之后：

$$x_{\text{mid}} = \text{LN}(x + \text{MHA}(x))$$
$$x_{\text{out}} = \text{LN}(x_{\text{mid}} + \text{MLP}(x_{\text{mid}}))$$

- **致命弱点**：随着层数加深，越靠近输出层的梯度越容易爆炸，导致训练极度不稳定，必须使用极其小心且缓慢的 Learning Rate Warmup 策略。

### 1.2 Pre-LN (现代 LLM 统一标准)

现代大模型（如 GPT-3, Llama, Qwen）普遍采用 Pre-LN 结构。LN 放置在子层（MHA/MLP）的输入端，残差通道则是干净的无阻碍通道：

$$x_{\text{mid}} = x + \text{MHA}(\text{LN}(x))$$
$$x_{\text{out}} = x_{\text{mid}} + \text{MLP}(\text{LN}(x_{\text{mid}}))$$

- **核心优势**：梯度可以直接通过残差加法通道一路向后传播，不受归一化缩放的阻碍。模型支持稳定训练至数百层而不会发生梯度消失或爆炸。

```
输入 X ───────┬─────────────────────────► (Add) ───► X_mid ───┬────────────────────────► (Add) ───► 输出 Y
              │                               ▲               │                              ▲
              ▼                               │               ▼                              │
          LayerNorm                       [残差分支]      LayerNorm                      [残差分支]
              │                               │               │                              │
              ▼                               │               ▼                              │
       Multi-Head Attention ──────────────────┘              MLP ────────────────────────────┘
```

---

## 2. 残差连接 (Residual Connection) 的工程意义

残差连接的数学表达极简：$y = x + \mathcal{F}(x)$。但它却是深度学习得以成功的关键。
在反向传播计算梯度时：

$$\frac{\partial y}{\partial x} = 1 + \frac{\partial \mathcal{F}(x)}{\partial x}$$

即使子层梯度 $\frac{\partial \mathcal{F}(x)}{\partial x}$ 由于网络极深而衰减为 0，常数项 $1$ 的存在也确保了**梯度能够无损地传回前层**，彻底解决了深层网络退化与梯度消失的世纪难题。

---

## 3. 端侧 AI 部署特殊考量：算子融合与内存池化

### 3.1 逐元素加法融合 (Element-wise Add Fusion)
在端侧 CPU/GPU 推理时，残差连接对应的加法 $x + \text{SubLayer}(x)$ 是一个逐元素相加（Element-wise Add）的操作。
- **问题**：如果将其设计为一个独立的算子节点，系统需要从外部内存读取 $x$ 和 $\text{SubLayer}(x)$ 的全部数据，在片上做完加法后再写回外部内存。由于其计算极其简单，瓶颈完全被困在**访存带宽**上。
- **优化**：推理引擎通常会执行 **Add-Fusion**。例如直接将 MLP 的最后一层投影算子（或 MHA 输出投影）的输出指针指向输入张量的同一片内存地址，实现 **就地相加 (In-place Add)**，省去多次显存擦写。

### 3.2 双缓冲区内存复用 (Ping-Pong Buffer)
一个 Transformer Block 包含多个中间变量（如 LN 的输出、MHA 的临时输出、MLP 的中间激活等）。
- **优化**：我们不需要为每个临时 Tensor 都申请新的物理内存空间。在端侧内存极度受限（如 2GB/4GB 运存的手机）时，可以采用类似 **Ping-Pong Buffer（乒乓缓存）** 机制。只需要交替擦写两块主要缓冲区 A 和 B，即可完成整条前向计算图，将显存占用压低到极限。

---

## 4. 实战练习：手写组装 Transformer Block

我们将本周编写过的简易组件，通过面向对象的形式组装在一起。为了方便运行，我们采用 NumPy 演示其拓扑流向。

### 4.1 核心组件 NumPy 模拟实现

新建并运行以下 Python 脚本，观察数据前向流动的 Shape：

```python
import numpy as np

# 1. 简易数值稳定 LayerNorm
def layer_norm(x, gamma, beta, eps=1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta

# 2. 简易 MLP 层 (Tanh 激活函数近似)
class SimpleMLP:
    def __init__(self, d_model, d_ff):
        self.W1 = np.random.randn(d_model, d_ff) * 0.02
        self.b1 = np.zeros(d_ff)
        self.W2 = np.random.randn(d_ff, d_model) * 0.02
        self.b2 = np.zeros(d_model)
        
    def forward(self, x):
        # 使用快速 Tanh 近似 GELU
        h = np.dot(x, self.W1) + self.b1
        h_act = 0.5 * h * (1.0 + np.tanh(np.sqrt(2 / np.pi) * (h + 0.044715 * h ** 3)))
        return np.dot(h_act, self.W2) + self.b2

# 3. 简易单头/多头注意力投影模拟 (用简单点积表示流程)
class SimpleAttention:
    def __init__(self, d_model):
        self.W_q = np.random.randn(d_model, d_model) * 0.02
        self.W_k = np.random.randn(d_model, d_model) * 0.02
        self.W_v = np.random.randn(d_model, d_model) * 0.02
        
    def forward(self, x):
        q = np.dot(x, self.W_q)
        k = np.dot(x, self.W_k)
        v = np.dot(x, self.W_v)
        
        # 简单注意力分数值计算
        scores = np.matmul(q, k.swapaxes(-1, -2)) / np.sqrt(q.shape[-1])
        # 稳定 Softmax
        scores_max = np.max(scores, axis=-1, keepdims=True)
        weights = np.exp(scores - scores_max) / np.sum(np.exp(scores - scores_max), axis=-1, keepdims=True)
        return np.matmul(weights, v)

# 4. 组装 TransformerBlock (Pre-LN 拓扑)
class TransformerBlock:
    def __init__(self, d_model, d_ff):
        self.attn = SimpleAttention(d_model)
        self.mlp = SimpleMLP(d_model, d_ff)
        
        # 初始化 LayerNorm 参数
        self.gamma1 = np.ones(d_model)
        self.beta1 = np.zeros(d_model)
        self.gamma2 = np.ones(d_model)
        self.beta2 = np.zeros(d_model)
        
    def forward(self, x):
        # 1. 第一个残差分支：X + Attention(LN(X))
        ln1 = layer_norm(x, self.gamma1, self.beta1)
        attn_out = self.attn.forward(ln1)
        x_mid = x + attn_out  # 残差相加
        
        # 2. 第二个残差分支：X_mid + MLP(LN(X_mid))
        ln2 = layer_norm(x_mid, self.gamma2, self.beta2)
        mlp_out = self.mlp.forward(ln2)
        x_out = x_mid + mlp_out  # 残差相加
        
        return x_out

# --- 验证模型数据流动 ---
d_model = 512
d_ff = 2048
batch_size = 1
seq_len = 16

# 生成测试输入 Tensor
dummy_input = np.random.randn(batch_size, seq_len, d_model)
block = TransformerBlock(d_model, d_ff)
output = block.forward(dummy_input)

print("=== Transformer Block 维度流转测试 ===")
print("输入 Shape: ", dummy_input.shape)
print("输出 Shape: ", output.shape)
assert dummy_input.shape == output.shape, "❌ 警告：维度不匹配，请检查转置逻辑！"
print("✅ 维度流转完全正确，残差连接完美闭合。")
```

---

## 5. 思考与课后练习

### 思考题 1：前置 LayerNorm 与后置 LayerNorm 对初始梯度的影响有什么差异？
从数学梯度流的角度看：
* 如果使用 **Post-LN**，随着层数 $L$ 的增加，由于每次加完残差后立即做 LN 归一化，回传的梯度在经过每个 LN 层时都会被除以当前的输出标准差。这会导致靠近输入的底层获得的梯度微乎其微。
* 如果使用 **Pre-LN**，输入端 $x$ 和输出端 $y$ 之间有一条直接加和的主通道，梯度从 $y$ 传到 $x$ 时的回传偏导数中包含一项恒等的 $+1$。这对训练稳定性有何决定性作用？

### 思考题 2：端侧推理框架中的静态显存优化
当你的模型堆叠了 32 层 Transformer Block 时：
* 在自回归推理时，我们已经将激活值用完即弃（除了需要保留的 KV Cache 外）。
* 这意味着 32 层的激活值是否需要 32 倍的独立内存空间？如果我们设计一个内存管理器，我们最少只需要多少组 Buffer 即可跑通全部的 32 层？

---

> [!IMPORTANT]
> 拼装好 Transformer Block 后，你已经打通了整个模型核心的骨架图。未来的模型迭代（如添加 RoPE 编码、更换 RMSNorm、引入门控 MLP），都只是在这个骨架图的不同接口上进行模块替换。
