# Multi-Head-Attention的作用到底是什么

​目录

## 导语

如果有人问你，Multi-Head-Attention的作用是什么？这个八股文一般的问题相信大家也都司空见惯了，《Attention Is All You Need》这篇文章中作者解释的原话是：将隐状态向量分成多个头，形成多个子语义空间，可以让模型去关注不同维度语义空间的信息。不过真的是这样的吗？如果是，这些子语义空间、不同维度的语义空间信息到底指的是什么？

笔者前段时间面试wxg的时候被问到了这个问题，于是乎笔者便引用了论文中的原话来回答，没想到这位微信的大佬明显不太满意我的回答，匆匆结束了面试。

本文欲对工作、面试、学术中有可能出现的一些Multi-Head-Attention的疑问进行探讨，尽可能的用通俗的语言和可视化的方法展现出Multi-Head-Attention的内部运作逻辑，涉及问题点：

1. 如何理解Self-Attention？Attention矩阵怎么读？为什么要 scale？为什么要用Self-Attention？（基础知识铺垫）
2. Multi-Head-Attention的作用到底是什么？(本文的核心讨论点)

笔者水平有限，很多观点仅作抛砖引玉，欢迎大家畅所欲言，提出质疑、解答、问题。

> 各位大佬，点赞，喜欢，关注三连搞起来！尤其是关注，这个对我很重要，感谢大家了。

## 1.Self-Attention碎碎念

> 第一大节主要为后面第二大节铺垫，了解Self-Attention的同学可以跳过该部分直入第二大节。

Self-Attention单头版本的公式如下：

\tilde{V}= Attention(Q, K, V) = softmax(\frac{QK^T}{\sqrt{d_k}}) * V

其中有：

\begin{cases}  Q=W_Q*x+b_Q \\ K=W_K*x+b_K \\ V=W_V*x+b_V \\ \end{cases}

通俗点理解Self-Attention就是用Q、K计算出每个token的权重进而对V向量进行提纯的方法，为什么叫Self-Attention呢，就是Q、K、V是来自于同一个输入经过三个不同的线性变换得到的。

对于BERT Base版本来说， Q, K, V\in \mathbb R^{t \times768} ，其中 tt 代表一句话的token个数，768是其隐状态维度。

则最终输出向量 \tilde{V}=Attention(Q,K,V) \in \mathbb R^{t \times768} 。

### 1.1 Attention矩阵应该怎么读？

一些文章里漫天飞舞的 attention 矩阵的热力图，看的懵懵的，到底应该怎么理解？比如‘王者荣耀怎么玩’这句话某一头的 attention 矩阵热力图如下所示，该怎么理解？

![image](https://pic2.zhimg.com/v2-78e307b4a21405a38844247ddb20f373_1440w.jpg)

我们回到attention的计算公式上，单头self-attention的最终输出公式为：

out=softmax(\frac{QK^T}{\sqrt{d_k}}) * V，Q, K, V\in \mathbb R^{t \times768}

而熟悉相似度计算的朋友知道， QK^T 其实就是一个相似度矩阵，其第 ii 行第 jj 列代表 QQ 中的第 ii 条向量和 KK 中的第 jj 条向量的点积相似度，给这个矩阵按行求 softmax 就得到了 attention 矩阵。

由上可知， attention 矩阵要一行一行的读（即在softmax的方向上）， attention[i,j] 就代表第 ii 个token对第 jj 个token的关注程度（即注意力），就热力图而言，颜色越深的地方注意力权重越大。举例来说，上面这张图中，‘王’字对自己本身的注意力是最高的，‘者’字对前面的‘王’字注意力最高，对自己本身的注意力偏小，但是比这句话中其他字的注意力还是要高不少的。

### 1.2 为什么要自己和自己做attention？意图是什么？

主要就是为了上下文交互，我们知道不论多高大上的双向语言模型，其实就是在建模一个经典的概率：

y=p(x_i|x_1,x_2, ... ,x_{i-1},x_{i+1},...,x_n)

翻译成人话就是已知一个词的上下文语境，预测这个词出现在这个位置的概率，核心思想就是用这个词的上下文表征这个词本身。建模的训练任务就是已知上下文的情况下猜测该中心词是哪个，啊就是完形填空。那要完成这样一个任务就必须让上下文按照顺序产生信息交互，先回顾下BERT之前的语言模型是怎么实现上下文交互的：

* 以Word2Vec为代表的词嵌入语言模型Cbow为列，用一个2k+1滑窗，对一个句子进行扫描，k是滑窗半径，一个中心词可以分别关注到上、下文的k个词语。

![image](https://pic2.zhimg.com/v2-04b9fe31da1c33ad8a1ec196d8f544a5_1440w.jpg)
Word2Vec

* 以ELMo为首的双向LSTM、RNN类语言模型，LSTM拥有长短时记忆门 and 循环输入序列计算的机制，可以关注到第i个单词前的i-1个单词的信息，对文本进行前向和后向的建模后，将前、后向得到的隐状态embedding拼接起来就可以得到第i个单词的表达，这其实也做到了前后向信息的交互。

![image](https://pic1.zhimg.com/v2-353aee7685f8ad2b5e8041a79c21782c_1440w.jpg)
ELMo

* 那BERT如何完成上下文信息交互呢？依靠Self-Attention。由公式 \tilde{V}=softmax(\frac{QK^T}{\sqrt{d_k}}) * V 可知，输出embedding \tilde{V} 中的每一行都代表一个token的embedding，它们都是由原始embedding VV 中的所有向量加权得到输出的embedding，每个token都融汇了其他token的加权信息，实现了上下文信息的交互。

![image](https://pic1.zhimg.com/v2-acaa2641c947b8e10bc9b4810028c934_1440w.jpg)

上图中第一句话的向量 \tilde{V} 是由 VV 中所有的向量按照 attention 矩阵第一行中的权重加权得到的，其余向量也是如法炮制。

### 1.3 既然是强调自己对自己交互，为什么还要乘以 $W_q$、$W_k$、$W_v$ 呢？直接用 $x$ 和 $x$ 做scale-dot不就好了？

假如直接用 $x$ 和 $x$ 做scale-dot就会到得一个对称矩阵，多样捕捉注意力的能力就会受限， $ii$ 、 $jj$ 位置之间的前后向注意力就会变得一样，而我们一般期望两个token在一句话中先后顺序也能反映一定的不同信息。

最重要的，这个对称矩阵的对角线上的值一定是本行最大的，（修正：这里并不一定是最大的，而是大概率是最大的，具体解释见评论区或者文章末尾的勘误[1]，感谢评论区老哥指出错误），这样 $softmax$ 后对角线上的注意力一定本行最大，也就是不论任何位置任何搭配，每个token的注意力几乎全在自己身上，这样违背了Transformer用来捕捉上下文信息的初衷。所以乘上 $W_q$、$W_k$、$W_v$ 后有三个好处：

* 增加了参数量，增加模型的表达能力。
* 加入了不同的线性变换相当于对 $x$ 做了不同的投影，将向量 $x$ 投影到不同空间，增加模型的泛化能力，不要那么hard。
* 允许某个token对其他位置token的注意力大于对自己的注意力，才能更好的捕捉全局位置的注意力。

### 1.4 BERT中的B是双向(bi-direction)的意思，那BERT的信息双向性体现在哪里？GPT 又是如何让信息变成单向的？

双向性还是体现在attention矩阵这里，每一个token可以看到前后所有token的attention权重，因此信息是双向的。而GPT被称为单向语言模型，都是Transformer为基础的模型为什么BERT和GPT不一样？

二者最核心的区别是建模的概率目标：

* BERT等双向语言模型建模的概率为：$y=p(x_i|x_1,x_2, ... ,x_{i-1},x_{i+1},...,x_n)$
* GPT等单向语言模型建模的概率为：$y=p(x_i|x_1,x_2, ... ,x_{i-1})$

简单来说GPT的建模思路是只能依靠前面出现的词来猜测下一个token，因此我们需要将 attention 矩阵中后向的信息mask掉，我们前面说了 $attention[i,j]$ 代表第 i 个token对第 j 个token的注意力，假设 $i$ 代表当前预测到的token，$j$ 代表施加注意力的token，单向因为只有模型前向信息，很显然只能在 attention 矩阵中保留 $i>j$ 部分的元素，即在 attention 矩阵中对应着下三角矩阵部分，那么想要mask掉后向信息则需要将上三角部分置为负无穷，然后再 $softmax$，由于 $e^{-\infty}=0$，自然就相当于掩盖了后向传输过来的信息，mask详细过程如下所示：

![image](https://pica.zhimg.com/v2-fe44616a10a712c382814259849d2c76_1440w.jpg)

### 1.5 为什么要scale？scale参数又为什么选择 $\sqrt{d_k}$ ？不除会怎么样？

* 为什么要进行scale？因为需要让softmax前的向量平缓一些，假设矩阵为[0.8, 0.1, 0.1], 直接softmax则输出为[0.50, 0.25, 0.25]，而scale后则为[0.43, 0.29, 0.29]，可以看到0处的概率相对于1、2处的位置，scale前后差距变小。一般情况下，不scale的attention一般都会接近一个one hot分布，这带来严重的梯度消失问题，导致训练效果差。
* scale为什么非要除 $\sqrt{d_k}$？Attention计算点积的过程中我们可以清晰地看到，由于每个Self-Attention的Q、K、V向量在输入前都被LayerNormalization归一化过，因此对每个Self-Attention的输入都有： $Q,K\in \mathbb R^{n \times d_k}$，其中每一行的均值都是0，方差都是1，那么点积后的矩阵每一行均值为0，方差为dk。因此需要除以标准差 $\sqrt{d_k}$ 以达到输出归一化的效果。
* 不scale会怎么样？大量实验已经验证如果不scale，模型预训练很难收敛（这里的收敛指模型mlm任务的loss，即模型根据上下文预测出中心词的能力），除非像T5那样事先在初始化前就多除一个 $\sqrt{d_k}$，同样可以让 $QK^T$ 初始方差变为1，模型也可以很好地收敛。

## 2. 熟悉又陌生的Multi-Head-Attention

> 铺垫完毕，正片开始，(⁎⁍̴̛ᴗ⁍̴̛⁎)

我们知道Multi-Head-Attention其实就是在单头Self-Attention的基础上，在隐状态维度的方向将其切分成H个头，公式如下所示：

\left\{   \begin{array}{**lr**}  head_i = Attention(Q_i, K_i, V_i) = softmax(\frac{Q_iK_i^T}{ \sqrt{d_k}}) * V , \ \ i\in[1, H]& \\ MultiHeadAttention(Q, K, V) = Concat(head_0, head_1, ..., head_H) \\ \end{array} \right.

假设 $H=3$，$d_k=6$，$T=3$，图解过程如下所示：

![image](https://pic4.zhimg.com/v2-6885c2ed3189c2596559454ee4363dc5_1440w.jpg)
多头注意力图解

在《Attention Is All You Need》这篇原论文原文中解释了多头的作用：将隐状态向量分成多个头，形成多个子语义空间，可以让模型去关注不同维度语义空间的信息（或者说让模型去关注不同方面的信息）。

现在我们抛开虚无炼丹，从实处仔细想想，这样解释对不对？这些多方面、多维度的语义信息到底是什么样的？

为了探究多头注意力的真正作用，笔者设计了一个观察实验，来观察BERT模型多头attention的变化情况：

* 被观察的模型为追一科技开源的RoBERTa-Tiny，该模型在笔者工作中立下汗马功劳，其效果也是毋庸置疑的，感谢苏神@苏剑林及其同事。
* 模型参数：
* 词表embedding维度：128维
* Attention头数：12头
* Transformer层数：4层
* 隐状态维度：312维
* 观察实验设计：
* 笔者首先观察了大量搜索语料中的query，观察它们在BERT中每一层的多头attention pattern。
* 通过变换大量语句中的token顺序，观察其位置、顺序与其每层注意力pattern之间的关系。
* 将大量同样长度的query的每层、每头attention矩阵都分别求平均，观察得到的多头attention的均值pattern。
* 注意事项：
* 以下query中'〇'代表CLS标识符，'※'代表SEP标识符，它们也参与到BERT的完整计算中。

笔者针对大量的query绘制了它们第1层的多头 attention 矩阵热力图，这些query长度不同，但它们却在相同位置拥有极其相似的多头注意力pattern，采样4条query的热力图如下：

![image](https://picx.zhimg.com/v2-4d29bc8e8f72e6d7b612f5318047c6c7_1440w.jpg)
4条query的第1层attention pattern

笔者对同样的4条query最后一层的多头attention热力图也做了一个输出，如下：

![image](https://picx.zhimg.com/v2-7bb6a08cbaaf2262c6bdcc25b0b8eebf_1440w.jpg)
4条query的第4层attention pattern

我们可以看到BERT每层的多头 attention 中，大部分pattern仅对当前token的附近几个token有较强的注意力，但总有那么几个特立独行的pattern，比如6~10头的pattern就是奇形怪状的，而且6、8、10的注意力全都集中在了CLS或者SEP这两个首尾的特殊Token上，第7、9个head的pattern好像没有特别明显的注意力规律。

### 2.1 花里胡哨的注意力

为了探究这些花里胡哨的注意力pattern到底有什么用，笔者又做了如下实验：

笔者对同样的query，将一些token的位置改变，词语颠倒，破坏语法，查看这个query中token的注意力变化情况。笔者惊讶的发现，并不是每个头都发生了预期的语法层面的变化，对于大部分头，固定搭配词语变换了顺序，甚至是错误的拆开，其pattern都是不怎么变的，这代表其实这一类pattern没有学习到token间的词法注意力。

举例来说，对于以下四句话，第一句是正常说法，第二、三句都一定程度上破坏了语法和词法，第四句是倒装，我们观察其第1层的多头attention pattern（其它层表现也差不多）：

```
["王者荣耀怎么玩", "怎耀么荣玩者王", "荣耀王者怎么玩", "怎么玩王荣者耀"]
```

![image](https://pic4.zhimg.com/v2-dc593b057faf0e37b9163e598fd21d05_1440w.jpg)
4条query的12个头的attention pattern

可以看到，第1~6、8、10~12head的pattern在破坏了语法/句法/词法前后都几乎没有任何改变：

![image](https://pic3.zhimg.com/v2-dea164f621fded6876e3be928c8b891c_1440w.jpg)
4条query的1~6头的attention pattern

只有7、9发生了明显预期的语法/词法层面的注意力改变。词法层面，可以看到拆开了“怎么”、“王者”这样的常见词组，第7、9head词语之间的注意力依然保持原来的相对水准没太大变化：

![image](https://pic1.zhimg.com/v2-ce651e078d85cba91ecdd95e6b58558a_1440w.jpg)
4条query of the 7th and 9th heads attention patterns

句法层面，对于"王者荣耀怎么玩", "怎么玩王荣者耀"这两句互为倒装句的query：

![image](https://pic1.zhimg.com/v2-3183fe177beba23ee5b55621b0917d1e_1440w.jpg)

可以看到第7个head，这两句倒装句的倒装主体之内的注意力是差不多的，即红框和绿框中的pattern在倒装后依然后相似的pattern，但是第9个head在倒装后上下黄框和绿框之间的pattern就发生了比较明显的变化。

笔者大量采样query，破坏语法/词法结构后观察多头pattern热力图，发现这个规律非常明显，因此可以说明该BERT底层第7个head记录下了语法和词法层面的pattern，第9个head只有词法层面的pattern。

那对于第1、3、4、5、11、12这些头就可以直接将其剪枝删除掉或者只保留一个吗？很遗憾，笔者目前也没办法给出一个结论，笔者更倾向于它们其实都有作用，只能让下游任务模型自己去甄别这些pattern。目前已经有论文证明在机器翻译等场景下剪枝掉某些head效果会更好。

### 2.2 可疑的大多数

对于大多数没怎么发生变化的pattern，实在太奇怪了。笔者怀疑大部分head只是学习到了position embedding主导的相关信息，即对于任何的query，只要是这个位置，attention pattern是差不多的，果然当笔者把position embedding去掉后，记录了词法、语法层面的第7、9head的pattern几乎没怎么变，而那些之前大部分一成不变的pattern，除了第5、12head外都发生了剧烈的变化，有的甚至开始凸显出了词法信息和语法信息（比如4、6head）：

![image](https://pic2.zhimg.com/v2-58836e2dc62e144572a0ea04cb13495d_1440w.jpg)
删除position embedding后的attention pattern

### 2.3 多头注意力初步的结论

这里可以得到一个结论，多头attention的有些头的功能是不一样的，有的头可能没啥信息（如第5head），有的头pattern由位置信息主导，有的头由语法信息主导，有的头由词法信息主导，而能够捕捉到语法/句法/词法信息的头其实是非常少的，那么multi-head的作用就是为了保证 these patterns 能够被抽取出来，需要让其有一定的头的基数，因为单头很容易就变成自己注意力全在自己身上了。

假如将12头强行变成2头，注意力pattern就会变成如下这种自己注意自己的pattern，因为12个头大部分pattern都是自己关注自己，向量拼接起来后token间的向量相似度会被大部分分量所裹挟，因此也变成自己关注自己。

![image](https://pic3.zhimg.com/v2-a2dd31307cfd9bd962519e0eef2df862_1440w.jpg)
将12个头变成2个头的attention矩阵热力图

bert本身是不期望multi-self-attention收敛到某一种固定pattern上的，它期望可以捕捉到一些多样化的pattern，bert这类语言模型，token的注意力很容易只看到自己，出现只关注自己的pattern，如下图所示：

![image](https://pic3.zhimg.com/v2-3e705147dfd9ff73a2c3f4496e1ef1c2_1440w.png)
只注意到自己的单一注意力pattern

而我们更期望还能捕捉出这类多样的pattern出来：

![image](https://pic1.zhimg.com/v2-42239ab05961826c78dfa78f203cf126_1440w.jpg)
多样的注意力pattern

注意！这里并不是说这种pattern就一定好，也不是说那种位置信息主导的pattern就一定不好，只是说我们期望捕捉更多的模式，从而利于下游多样的任务微调时，一旦这类pattern有用就可以激活出来让下游任务可以学习到，所以Transformer的角色定位是特征抽取器。所以多头对一个向量切分不同的维度来捕捉不同的pattern，这里就可以解释论文里原话中的不同维度的语义信息。

从另一个方面来解释，多头的核心思想就是ensemble，如随机森林一样，将特征切分，每个head就像是一个弱分类器，让最后得到的embedding关注多方面信息，不要过拟合到某一种pattern上。

### 2.4 多多益善？

那这样来说，头是不是越多越好呢？答案是否定的，已有论文证明，头数不是越多越好，论文实验结果如下：

![image](https://pic2.zhimg.com/v2-9dfba7c38a641bd11f107375960ca2c7_1440w.jpg)
头数实验

可以看到8/16个头时，PPL/BLEU最好，4/32个头次之，1个头最差。头确实不是越多越好，头太多了，每个qkv分到的维度就会降低，表达能力也就变差。

### 2.5 其它层也有话要说！

为了进一步验证BERT多层、多头之间的变化，笔者对10w条长度相同的query绘制了1~4层的多头 attention 矩阵热力图，将其多头 attention 矩阵求平均后绘制出如下热力图，从上到下依次是1~4层，从左到右依次是1~12个head：

![image](https://picx.zhimg.com/v2-67932425a3a0a006d8b3a31580f9ac31_1440w.jpg)
大量query下4层的attention pattern均值

这种大量数据矩阵平均的情况，如果某一头的均值attention还能保持一个明显的pattern，那就说明对于任何一个query，该层该头的pattern是差不多的，因此该头的pattern是以位置信息为主导的，几乎不包含语义信息。反之如果该层该头热力图出现大片同色系区域，则可以一定程度上说明该层该头有可能记录了大量的语义、语法、词法信息。

可以看到，对于第1、3、4、5、11、12这些头基本pattern是很固定的，随着层数的增加，pattern在慢慢在固定。

最后，基本所有head在最后一层都变得很固定（颜色很深，pattern很明显），随着层数的加深，大部分头和头之间的差异越来越小，即越来越包含更多的位置信息，极少部分head仍然保持着语义信息，这些head才是整个bert模型最终表达出语义信息的地方。

已有论文对层和多头pattern之间的关系做了探讨，结论是：头之间的差距随着所在层数变大而减少。换句话说，头之间的方差随着所在层数的增大而减小。

![image](https://pic3.zhimg.com/v2-73baa124efa2ab26dbd7da0fe1bc8204_1440w.jpg)
Attention pattern和层数之间的分布关系

### 2.6 他山之石

对于为什么使用多头还有另一个方面的解释，这个观点来自苏神 @苏剑林 的这篇回答，笔者也是非常认可的：

> 通过观察大量样本的attention矩阵我们发现，其实几乎每一个token在全句中的注意力都是稀疏的，即每个token只关注非常有限个其他token，其余注意力基本可以看成是0（softmax无法严格为0），大量稀疏就意味着我们可以对其进行低秩分解，那么对于一个 $512 \times 512$ 的大部分地方都为0的矩阵，我们将其用更小更简单的几个子矩阵的相乘来表示，比如SVD分解。
> 从SVD的角度来看，就是说每个实数Attention矩阵，SVD分解后接近于0的奇异值占了多数。而BERT base是分了12个头，相当于假设了：每个 $512\times 512$ 的Attention矩阵，其明显不等于0的奇异值不超过64个。这样每个Attention矩阵，我们都可以用 $Q,K\in\mathbb{R}^{512\times 64}$ 来通过 $QK^{\top}$ 拟合。
> 所以就算我们直接 $Q,K\in\mathbb{R}^{512\times 768}$ 算注意力矩阵，很可能跟 $Q,K\in\mathbb{R}^{512\times 64}$ 效果是差不多的，但计算量大很多。这时候倒不如用某种方式将 $Q,K\in\mathbb{R}^{512\times 768}$ 分割为12个 $Q,K\in\mathbb{R}^{512\times 64}$，然后算12次Attention矩阵，再以某种方式整合，这样一来计算量其实跟直接 $Q,K\in\mathbb{R}^{512\times 768}$ 算单个注意力差不多，而且这样相当于模型融合，效果应该至少不差于单个注意力，甚至可能更好，因此有了多头注意力。

总结一下就是，Bert类的attention矩阵是稀疏的，因此attention矩阵可以被低秩分解。D远大于d的情况下，T*D 的向量得到的attention矩阵和 T*d 的向量得到的attention矩阵信息量差不多，那不如把D切成若干个d，搞出若干个头来，相当于融合了，因此有了多头。

## 3. 总结

在此，笔者可以得到一些对Multi-Head-Attention的结论：

* 对于大部分query，每个头都学习了某种固定的pattern模式，而且12个头中大部分pattern是差不多的，但是总有少数的pattern才能捕捉到语法/句法/词法信息。
* 越靠近底层的attention，其pattern种类越丰富，关注到的点越多，越到顶层的attention，大部分head的pattern趋同，最后留下来的极少不相同的head的就是这个模型表达语义信息的head。
* head数越少，pattern会更倾向于token关注自己本身(或者其他的比较单一的模式，比如都关注CLS)。
* 多头的核心思想应该就是ensemble，如随机森林一样，将特征切分，每个head就像是一个弱分类器，让最后得到的embedding关注多方面信息，不要过拟合到某一种pattern上。
* 已有论文证明head数目不是越多越好，bert-base上实验的结果为8、16最好，太多太少都会变差。
* multi-head-attention中大部分头没有捕捉到语法/句法信息，但是笔者这里没办法做出断言说它们是没有用的，具体还是要看下游任务对其的适配程度。


## 4. 勘误

4.1. 感谢评论区 @Florient 指出错误：

原文位于1.3节开头：

> 如直接用 xx 和 xx 做scale-dot就会到得一个对称矩阵，多样捕捉注意力的能力就会受限， ii 、 jj 位置之间的前后向注意力就会变得一样，而我们一般期望两个token在一句话中先后顺序也能反映一定的不同信息。
> 最重要的，这个对称矩阵的对角线上的值一定是本行最大的。

这里“这个对称矩阵的对角线上的值一定是本行最大的”是不对的，这句话有个很强的条件，前提是对一条序列上每条向量l2归一后， $x$ 和 $x^T$ 的点积才是对角线上的值才是本行最大(即自己和自己的cos相似度最大)。不过由于transformer中的向量是layer_norm过的，其对角线最大的概率大大提升，我这边测了一下，全部对角线最大的概率可以达到0.71，80%对角线最大的概率为0.998。

![image](https://pic3.zhimg.com/v2-cf1e3eab473f90c54812d7f5118f53de_1440w.jpg)

测试代码：

```python
import numpy as np
from tensorflow.keras.layers import LayerNormalization


def not_norm(a):
    return a

def l2_norm(a):
    return  a / ((a ** 2).sum(axis=1, keepdims=1)) ** 0.5

def layer_norm(a):
    batch_a = np.array([a])
    return  LayerNormalization()(batch_a).numpy().squeeze()


def test(shape=(10, 4), n=10000, norm_fun="not_norm", rate=1.0):
    
    def get_vec(shape):
        a = np.random.random(shape)
        return eval(norm_fun)(a)
    
    seq_len = shape[0]
    res = []
    for i in range(n):
        a = get_vec(shape)
        dot = np.dot(a, a.T)
        s = sum(np.diag((dot == dot.max(axis=1, keepdims=True)).astype(int))) >= int(rate * seq_len)
        res.append(s)

    return res.count(True) / n


# rate代表一个seq中对角线占比最大的比例
>>> test(norm_fun="layer_norm", rate=1.0)   # 一个序列的所有token全都对角线上最大的概率
[out] 0.709
>>> test(norm_fun="layer_norm", rate=0.8)   # 一个序列中80%的token对角线最大的概率
[out] 0.998
```
