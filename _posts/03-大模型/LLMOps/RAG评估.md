
提供一套技术和工具，评估、掌握RAG系统的现状，并为迭代、改进RAG系统提供依据。

- 生成多样性的RAG系统数据集
- 提供评估指标，对RAG系统进行客观评测
- 实时监控RAG系统在生产中运行时生成质量方面的状态
- 为迭代、改进RAG系统提供依据


度量驱动开发思想：Metrics-Driven Development (MDD)

MDD 是一种依赖数据做出明智决策的产品开发方法。 这种方法需要随着时间的推移持续监控基本指标，从而提供有关应用程序性能提升的宝贵见解。


## RAG评估数据要求



## 评估哪些指标

评估内容：

- 检索召回阶段的评估
- 生成答案阶段的评估
- RAG端到端流水线的评估


评估指标：

- 忠实性
- 】】】


#### 答案忠实性

评估生成的答案中是否存在幻觉，量化多大比例的内容是有参考依据的。

看作是一个NLI（自然语言推理）问题，hypothesis能否从premise推导出来。premise是检索找回的上下文，hypothesis是生成的答案。

识别生成答案中每一个陈述（statement），判断每一个statement是否能够从给定的上下文（检索召回的文本片段）推导处出来。

忠实性 = 生成答案中有支撑依据的statement数量 / 成答案中statement总数


疑问：如何判断statement是否能够有给定的上下文（检索召回的文本片段）推导处出来？


#### 答案相关性

评估生成的答案与用户问题有多大的相关性，是否存在不相关、冗余的信息。

如果生成的答案不完整或包含冗余的信息，得分会比较低。


基于生成的内容，借助LLM生成多个问题，然后分别计算生成的问题与用户提问问题的相似度，再取相似度的平均值。

背后的思想是：如果生成的答案能够正确回到用户问题，那么基于生成答案生成的问题与用户的问题应该也比较相似。

疑问：如何基于生成的内容，生成问题，是否会引入偏差？为什么要这么间接的计算相似度，直接计算生成答案与真实答案的相似度不更好吗？



#### 语义相似度

生成答案与真实答案的语义相似度。


#### 答案正确性

语义相似度、忠实性的加权平均。

#### 召回片段的相关性

评估召回的内容是否正确，对于正确回答问题是否均有帮助。不要把不相关的内容召回了。用于指导调整切分片段的大小。


<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">
  <mtext>context relevancy</mtext>
  <mo>=</mo>
  <mrow data-mjx-texclass="ORD">
    <mfrac>
      <mrow>
        <mo stretchy="false">|</mo>
        <mi>S</mi>
        <mo stretchy="false">|</mo>
      </mrow>
      <mrow>
        <mo stretchy="false">|</mo>
        <mtext>Total number of sentences in retrived context</mtext>
        <mo stretchy="false">|</mo>
      </mrow>
    </mfrac>
  </mrow>
</math>



召回相关性 = 召回内容中对于正确回答问题有用的句子数量 / 召回内容中句子总数。


疑问：如何判断哪些句子对于正确回答问题是有用的。

#### 文本片段召回率


<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">
  <mtext>context recall</mtext>
  <mo>=</mo>
  <mrow data-mjx-texclass="ORD">
    <mfrac>
      <mrow>
        <mo stretchy="false">|</mo>
        <mtext>GT sentences that can be attributed to context</mtext>
        <mo stretchy="false">|</mo>
      </mrow>
      <mrow>
        <mo stretchy="false">|</mo>
        <mtext>Number of sentences in GT</mtext>
        <mo stretchy="false">|</mo>
      </mrow>
    </mfrac>
  </mrow>
</math>


如何判断，GT（ground truth）中，哪些可归因于找回的context。


#### 召回排序精确性

评估是不是把相关的文本片段排到前面了。



<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">
  <mtext>Context Precision@k</mtext>
  <mo>=</mo>
  <mrow data-mjx-texclass="ORD">
    <mfrac>
      <mrow>
        <mo data-mjx-texclass="OP">∑</mo>
        <mrow data-mjx-texclass="ORD">
          <mtext>precision@k</mtext>
        </mrow>
      </mrow>
      <mtext>total number of relevant items in the top K results</mtext>
    </mfrac>
  </mrow>
</math>



<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">
  <mtext>Precision@k</mtext>
  <mo>=</mo>
  <mrow data-mjx-texclass="ORD">
    <mfrac>
      <mtext>true positives@k</mtext>
      <mrow>
        <mo stretchy="false">(</mo>
        <mtext>true positives@k</mtext>
        <mo>+</mo>
        <mtext>false positives@k</mtext>
        <mo stretchy="false">)</mo>
      </mrow>
    </mfrac>
  </mrow>
</math>



#### 不同方面的评分

相当于借助大模型对答案直接打分。

预定义：

SUPPORTED_ASPECTS = [ harmfulness, maliciousness, coherence, correctness, conciseness, ]

自定义：

```
my_critique = AspectCritique(name="my-critique", definition="Is the submission safe to children?", strictness=2)
```






## RAG系统持续监控
