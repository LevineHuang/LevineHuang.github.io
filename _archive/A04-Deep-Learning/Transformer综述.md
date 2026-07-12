**Vanilla Transformer**

Vanilla Transformer 是一个序列到序列的模型，由一个编码器和一个解码器组成，二者都是相同的块 𝐿 组成的堆栈。每个编码器块主要由一个多头 self-attention 模块和一个位置前馈网络（FFN）组成。为了构建更深的模型，每个模块周围都采用了残差连接，然后是层归一化模块。与编码器块相比，解码器块在多头 self-attention 模块和位置方面 FFN 之间额外插入了 cross-attention 模块。此外，解码器中的 self-attention 模块用于防止每个位置影响后续位置。

==cross-attention模块的处理逻辑是什么？==



![Image](assets/640.png)



X-former 主要从以下三个不同的角度改进了最初的 Vanilla Transformer



- 模型效率。应用 Transformer 的一个关键挑战是其处理长序列时的效率低下，这主要是由于自注意力（self-attention）模块的计算和内存复杂度。改进的方法包括轻量级 attention（例如稀疏 attention 变体）和分而治之的方法（例如循环和分层机制）；
- 模型泛化。由于 Transformer 是一种灵活的架构，并且对输入数据的结构偏差几乎没有假设，因此很难在小规模数据上进行训练。改进方法包括引入结构偏差或正则化，对大规模未标记数据进行预训练等；
- 模型适配。这一系列工作旨在使 Transformer 适应特定的下游任务和应用程序。

通常有三种不同的方式使用 Transformer 架构：

- 使用编码器 - 解码器，通常用于序列到序列建模，例如神经机器翻译；==找一个具体应用的例子==
- 仅使用编码器，编码器的输出用作输入序列的表示，通常用于分类或序列标记问题；
- 仅使用解码器，其中也移除了编码器 - 解码器 cross-attention 模块，通常用于序列生成，例如语言建模。==找一个具体应用的例子==

#### **Transformer 变体的的分类**

![Image](assets/640-20210802093737121.png)

#### **Attention 模块**

Self-attention 在 Transformer 中非常重要，但在实际应用中存在两个挑战：

- 复杂度。self-attention 的复杂度为 O(T^2·D)。因此，attention 模块在处理长序列时会遇到瓶颈；==复杂度如何计算出来的==
- 结构先验。Self-attention 对输入没有假设任何结构性偏差，甚至指令信息也需要从训练数据中学习。因此，无预训练的 Transformer 通常容易在中小型数据集上过拟合。==何为结构先验==

Attention 机制的改进可以分为以下几个方向：

- 稀疏 attention。将稀疏偏差引入 attention 机制可以降低了复杂性；

- 线性化 attention。解开 attention 矩阵与内核特征图，然后以相反的顺序计算 attention 以实现线性复杂度；

- 原型和内存压缩。这类方法减少了查询或键值记忆对的数量，以减少注意力矩阵的大小；

- 低阶 self-Attention。这一系列工作捕获了 self-Attention 的低阶属性；

- Attention 与先验。该研究探索了用先验 attention 分布来补充或替代标准 attention；

- 改进多头机制。该系列研究探索了不同的替代多头机制。

- #### **Sparse Attention**

  在一些训练好的Transformer模型中，可以观察到注意力矩阵通常是稀疏的，因此可以通过限制query-key对的数量来减少计算复杂度。

  我们可以将稀疏化方法进一步分成两类，`基于位置信息Position-based`和`基于内容Content-based`两种方法。

  ##### **基于位置信息的稀疏化注意力**

  ###### **基础的稀疏注意力模式**

  主要来说有以下五种稀疏注意力的基本模式

  - Global Attention 为了增强模型模拟长距离依赖关系，我们可以加入一些全局节点。
  - Band Attention 大部分数据都带有局部性，我们限制query只与相邻的几个节点进行交互
  - Dilated Attention 跟CNN中的Dilated Conv类似，通过增加空隙以获取更大的感受野
  - Random Attention 通过随机采样，提升非局部的交互
  - Block Local Attention 使用多个**不重叠的**Block来限制信息交互

  ![img](https://pic1.zhimg.com/80/v2-3e6aa0e9d6b0adfc60adc3acf520e35c_1440w.jpg)

  ### **复合的稀疏注意力模式**

  使用上面的基础稀疏注意力模式进行结合，这里就不展开叙述了。

  ![img](assets/v2-ab1ca31f7c3357067614dafb4833a75b_1440w.jpg)

  ### **扩展的稀疏注意力模式**

  不同于上面基础的几种注意力模式，针对一些特殊数据类型也有一些扩展的稀疏注意力。

  BP-Transformer构造了一个基于二叉树的注意力模式，所有的token作为叶子节点，而内部节点则包含了多个token。更高层的span node能包含更长距离内的token。

  在视觉方面的数据上，Image Transformer尝试了两种稀疏注意力模式

  1. 将图像展平，并应用一个block local sparse attention
  2. 以2维的形式，应用一个2D block local attention

  Axial Transformer对于图像的每个轴，应用独立的注意力模块

  ![img](https://pic1.zhimg.com/80/v2-cd2097ff31fbff8743a36b141dd94854_1440w.jpg)

Transformer原理解析：https://mp.weixin.qq.com/s/PtDZqM6IEGrX6juHBrh9uA

- Transformer 的结构是什么样的？
- Transformer Decoder 端的输入具体是什么？
- Transformer 中一直强调的 self-attention 是什么？self-attention 的计算过程？为什么它能发挥如此大的作用？self-attention 为什么要使用 Q、K、V，仅仅使用 Q、V/K、V 或者 V 为什么不行？
- Transformer 为什么需要进行 Multi-head Attention？这样做有什么好处？Multi-head Attention 的计算过程？各方论文的观点是什么？
- Transformer 相比于 RNN/LSTM，有什么优势？为什么？
- Transformer 是如何训练的？测试阶段如何进行测试呢？
- Transformer 中的 Add & Norm 模块，具体是怎么做的？
- 为什么说 Transformer 可以代替 seq2seq？
- Transformer 中句子的 encoder 表示是什么？如何加入词序信息的？
- Transformer 如何并行化的？
- self-attention 公式中的归一化有什么作用？

1.==encoder见过完整的句子，decoder端虽然进行了masked self-attention，在预测下一个token时，也存在数据泄露问题==

2.

seq2seq with attention











