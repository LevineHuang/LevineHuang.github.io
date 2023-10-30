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


## What Are the Data-Centric AI Concepts behind GPT Models?
Unpacking the data-centric AI techniques used in ChatGPT and GPT-4

参考：https://towardsdatascience.com/what-are-the-data-centric-ai-concepts-behind-gpt-models-a590071bb727

###  为什么说Data-centric AI使GPT模型取得巨大成功？

Why Data-centric AI Made GPT Models Successful


### 对于数据科学社区，从LLM发展浪潮中可以学到什么？


## 数据质量

- 预训练数据
- 指令微调数据
- 对齐训练啥数据
- 推理数据



## 预训练数据

## 指令微调数据

需要解决的问题：
- 如何自动构建高质量的SFT数据集？
- 如何评估、诊断已有SFT数据集的质量？

对齐的目的是什么？

对齐是一个非常活跃的研究领域。目前，研究界正在讨论如何更好地理解对齐的作用。在GPT-4的分析中，我们看到像RLHF这样的对齐技术的作用是让LLM更加可操纵和有趣，而不是教授模型新的信息。事实上，模型所拥有的大部分知识似乎都来自于预训练。

对齐的数据的要求是什么？如何获得高质量数据？

https://www.aminer.cn/pub/64e6d5bd3fda6d7f0652c7f8/instructiongpt-a-instruction-paradigm-for-fine-tuning-minigpt

**提高指令数据集的质量**
Polite Flamingo 和 LIMA

https://arxiv.org/pdf/2309.11235.pdf

INSTRUCTION TAGGING：构建更高多样性和复杂性的SFT数据集，有助于提升LLM的指令遵循能力
https://arxiv.org/pdf/2308.07074.pdf



SFT数据集的多样性和复杂性是指什么？

为什么SFT数据集的多样性和复杂性会影响LLM的效果？有什么影响和表现？

如何度量SFT数据集的多样性和复杂性？

如何构建更高多样性和复杂性的SFT数据集？

SFT数据集的多样性和复杂性对LLM效果的影响是怎样的？多样性和复杂性提升到什么程度收敛？

### Evol-Instruct

WizardLM: Empowering Large Language Models to
Follow Complex Instructions
https://arxiv.org/pdf/2304.12244.pdf


**过滤低质量数据**
使用奖励模型、计算指令长度和 ChatGPT 进行评分来过滤低质量数据

### self-RAG数据提炼

通过检索和自省来提高 LM 的质量和真实性，根据需要自适应地检索段落，并使用特殊标记（称为反思标记）生成和反思检索段落，而不是不分青红皂白地检索并包含固定数量的检索段落，无论检索是否必要，或者段落是否相关。
https://arxiv.org/pdf/2310.11511.pdf


### Table-GPT:理解表格数据，执行表格相关任务

语言模型在许多表格相关任务上仍然不够理想，这可能是由于它们主要是在一维自然语言文本上进行预训练的，而关系表格是二维对象。在本文中，作者提出了一个新的表格调整范式，继续使用来自真实表格的多样化表格任务合成训练数据，以提高语言模型理解表格和执行表格任务的能力。

实验表明，Table-GPT 模型在广泛的表格任务中表现出更好的表格理解能力，包括超出训练任务范围的未见任务，并且具有强大的泛化能力，能够以类似于 GPT-3.5 和 ChatGPT 的方式响应各种人类指令来执行新的表格任务。

### chat-Excel


LLM-DataEngine: An Iterative Refinement Approach for MLLM
### MLLM-DataEngine：一个自我指导、模型驱动的高质量微调数据生成引擎

利用生成的数据提升模型能力，同时又借助模型的反馈提高数据生成质量。



MLLM-DataEngine，是一个新颖的闭环系统，这个系统能够将数据生成、模型训练和评估3个环节连接起来。

在每个循环迭代中，MLLM-DataEngine 首先根据评估结果分析模型的弱点，然后生成适当的增量数据集以进行下一次训练迭代，并迭代地增强模型能力。与之前与基准测试分离的数据收集方法相比，MLLM-DataEngine 生成的数据在针对性、质量和准确性方面表现更好。

同时，该框架提出了一个自适应不良案例采样模块，该模块根据基准测试结果在每个增量数据集中调整不同类型数据的比率。

疑问：这种方法似乎是在不断的拟合测试集，相当于在猜测试集中的样本，然后生成一些模型判断错误情况下的样本，加到训练集中。如果换一个测试集，效果怎么样，是否降低了模型的泛化能力？

为了提高质量，通过GPT-4 来生成高质量的数据。由于prompt设计对数据生成结果至关重要，该框架提出了一种交互式prompt优化策略，它通过人类和 GPT 之间的多轮交互来优化prompt，从而大大提高了生成的数据的正确性。

【如果该方法好用，可以借助该方法来打造一个AI Agent呀，针对性的自动获取（爬取、生成等方式）模型提升所需的数据】

![](images/MLLM-DataEngine-1.png)

不同DataEngine的比较


## 使用强化的自训练方法进行语言建模

论文标题：Reinforced Self-Training (ReST) for Language Modeling
论文地址：https://arxiv.org/pdf/2308.08998.pdf


## 通过指令反向翻译进行自对齐
论文标题：Self-Alignment with Instruction Backtranslation
论文地址：https://arxiv.org/pdf/2308.06259.pdf

本文提出了一种可扩展的方法，通过用相应的指令自动标记人类编写的文本，来构建高质量的指令数据集，为微调更强大的指令遵循模型提供数据基础。在尽量减少人工参与的背景下，该方法为如何构建数据、筛选数据提供了一个非常有参考价值的思路。

该方法称为指令反向翻译（instruction backtranslation）。

核心流程：

- 使用少量种子数据(output, instruction)微调一个语言模型（种子模型）。
- 对于给定的网络文档预料，从中提取自包含的文本片段，通过种子模型生成对应指令提示，来构建大量候选训练样本(output, instruction)。
- 使用种子数据(instruction, output)微调第一代模型，并用来从候选训练样本中筛选出高质量的样本(instruction, output)，然后在第一代模型基础上微调出更强大的第二代模型。

![图 0](images/2023-08-23_pic_1692777993802.png)  


需要解决的问题：
1. 需要多少种子数据？不同任务，对种子数据有什么要求？
2. 在无标签文本预料上，如何通过种子模型生成指令提示？
3. 如何筛选高质量的样本？

最初的候选样本集并没有变化，只是模型微调演进后，不断地从中精选更高质量的(instruction, output)样本。

猜想：
1. 如果把精选出的更高质量的(instruction, output)样本翻转，得到(output, instruction)样本集，再去微调用于从无监督预料中生成质量的模型，效果会怎么样？

可能出现的情况是，生成的候选样本质量更好，后续的演进更快？

2. 在迭代一定轮数后，实现了一定程度的自对齐，然后加入人工数据的修正， 是不是修正的效率更高？

3. 该方法相对于自动直接通过提示词的方式从文档中抽取问答对(instruction, output)，微调模型，再打分筛选，再微调，效果有什么不同？本文方法相当于只有instruction是通过大模型针对文档中的文本片段生成的，而后者(instruction, output)都是通过大模型生成的。



在网页文档数据上，基于生成的Prompt，使用一个种子模型，生成大量的训练样本，并从中挑选出模型微调所需的高质量样本，对种子模型进行微调。
然后再次迭代。

目的在于解决微调样本人工标注的问题。

可疑问是：

1. 怎么知道需要哪方面的样本，才能更好的满足模型微调的需求呢，怎么构建Prompt？
2. 怎么知道应该挑选哪些样本？
3. 如果切换不同的种子模型，该方法是否仍然适用?
4. 迭代次数越多，模型效果越好吗？
5. 以前的思路是，借助一个更强的大模型，如GPT4，来生成微调样本，然后用于另一个模型的微调。现在相当于，种子模型合成微调样本，用于迭代自己。

为什么可以这样呢?

类比于人的能力提升，具有自我认知能力的画，知道自己哪些方面知识有欠缺或能力不足，自己去相应的资料学习或刻意的练习，从而不断提升自己。

那么，这里的关键在于：
1、知道自己哪些方面不足
2、知道应该怎么样去提升
3、有自我提升的意愿和执行力




### 对齐训练数据

### 推理数据

