---
typora-root-url: ..\..
---

LP 中的预训练技术是一步一步如何发展到 Bert 模型的，从中可以很自然地看到 Bert 的思路是如何逐渐形成的，Bert 的历史沿革是什么，继承了什么，创新了什么，为什么效果那么好，主要原因是什么，以及为何说模型创新不算太大，为何说 Bert 是近年来 NLP 重大进展的集大成者。

#### 图像领域的预训练

![1543194956085](/assets/imgs/A06/pre-training.png)

上图展示了在图像领域进行预训练的过程。



BERT 只使用了 Transformer 的 encoder 部分，其下游任务也主要是适用于自然语言理解（NLU），对于类似文本摘要、机器翻译、对话应答生成等自然语言生成（NLG）任务显然是不太合适的。 





参考文献

https://mp.weixin.qq.com/s/FHDpx2cYYh9GZsa5nChi4g