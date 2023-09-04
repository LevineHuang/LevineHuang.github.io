# Data-centric AI  -- 构建大模型持续演进的数据闭环


## 什么是Data-centric AI？

传统的人工智能方法中，更多的关注点是模型的复杂性和算法，而数据往往被认为是次要的。然而，随着人工智能系统变得越来越复杂，数据的质量和数量变得越来越重要。

Data-centric AI 是指以数据为中心的人工智能，它强调通过提高数据质量和数量来改善人工智能系统的性能。

Data-centric AI (DCAI) is the discipline of systematically engineering the data used to build an AI system.  – Andrew Ng


![图 0](images/2023-08-30_pic_1693357242958.png)  

Model-centric AI VS. Data-centric AI



![图 1](images/2023-08-30_pic_1693357997042.png)  


来源：https://alectio.com/2022/01/30/what-is-data-centric-ai/


以数据为中心（Data-centric AI, DCAI）的人工智能最近被证明更为有效、具有更高性能，而传统的以模型为中心的人工智能在某些场景下提供越来越少的增益。

采用以模型为中心的方法（“进行机器学习的旧方法”），数据科学家将尝试通过调整模型本身来提高模型的性能。 这可能包括超参数调整、模型架构的修改或算法类型的更改。
通过以数据为中心的方法，数据科学家将逐步迭代地完善和增强他们的数据和/或标签，以达到预期的结果。




## 数据质量

- 预训练数据
- 指令微调数据
- 对齐训练啥数据
- 推理数据



### 预训练数据

### 指令微调数据

https://www.aminer.cn/pub/64e6d5bd3fda6d7f0652c7f8/instructiongpt-a-instruction-paradigm-for-fine-tuning-minigpt

**提高指令数据集的质量**
Polite Flamingo 和 LIMA 


**过滤低质量数据**
使用奖励模型、计算指令长度和 ChatGPT 进行评分来过滤低质量数据

### 对齐训练数据

### 推理数据

