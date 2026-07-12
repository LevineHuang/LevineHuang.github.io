GPT中训练的是单向语言模型，其实就是直接应用**Transformer Decoder**；

GPT Transformer 使用受限制的self-attention，其中每个token只能处理其左侧的上下文，decoder是不能获要预测的信息的。





RNN结构存在局限，通过Attention机制的引入，我们打破了RNN只能利用encoder最终单一向量结果的限制，从而使模型可以集中在所有对于下一个目标单词重要的输入信息上，使模型效果得到极大的改善。

这里关键的操作是计算encoder与decoder state之间的关联性的权重，得到Attention分布，从而对于当前输出位置得到比较重要的输入位置的权重，在预测输出时相应的会占较大的比重。

Seq2Seq中的Attention：https://zhuanlan.zhihu.com/p/47063917

