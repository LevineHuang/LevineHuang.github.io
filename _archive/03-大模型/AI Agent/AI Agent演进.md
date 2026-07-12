---
title: "多智能体协作"
date: 2026-06-22
author: "黄绿君"
draft: false
---

https://github.com/ysymyth/awesome-language-agents

## 人类与AI协同的三种方式

![](images/人类-AI协同.png)

首先是「embedding」模式，你可以将其理解为我们通过与 AI 进行语言交流，使用提示词来设定目标，然后 AI 协助我们完成这些目标。

其次是「Copilot」模式，在这种模式下，人类和 AI 各自发挥作用。AI 介入到工作流程中，从提供建议到协助完成流程的各个阶段。

第三种模式是「Agent」模式，由人类设定目标并提供资源，这些资源通常是计算能力，然后监督结果。在这种情况下，Agent 承担了大部分工作。

参考资料：

清华大学周伯文：ChatGPT火爆揭示新一代协同与交互智能的高度重要性
https://finance.sina.com.cn/tech/roll/2023-02-10/doc-imyfeuvu2916305.shtml

AI 智能体与人类的未来协作方式、合作组织与生产空间
https://foresightnews.pro/article/detail/42197

## AI Agent

长期以来，自主智能体一直被视为实现人工通用智能（AGI）的一条很有前途的道路，能够通过自主规划和指令完成任务。

大型语言模型（LLM）取得了显著的成功，表明了它们在实现类人智能方面的潜力。许多研究将LLM用作创建自主智能体的核心协调器，旨在模仿类似人类的决策过程，从而为实现更复杂、更具适应性的人工智能系统提供途径。

沿着基于LLM的自主智能体的方向，人们设计了许多有前景的模型，重点是增强LLM的基本能力，如记忆和规划，使其能够刺激人类行动并熟练地承担一系列任务。

![图 1](images/2023-08-25_pic_1692948377084.png)

虽然表面大模型很火，但是全世界的大厂都暗暗在智能体发力，从智能体相关的论文发布情况可见一斑。

### 几种AI Agent框架

1. 框架1

![](images/LLM-powered-agent-system.png)

基于LLM驱动的Agents系统可以分为四个主要部分：记忆、规划、行动和使用工具。

来源：https://lilianweng.github.io/posts/2023-06-23-agent/

1. 框架2

![图 2](images/2023-08-25_pic_1692948408394.png)

框架的总体结构如上图所示，它由一个profile模块、一个内存模块、一个计划模块和一个执行模块组成。

- **表示agent属性的profile模块**
- **存储历史信息的记忆模块**
- **制定未来行动战略的规划模块**
- **执行规划决策的行动模块**

profiling模块的目的是识别Agent的角色。记忆和计划模块将Agent置于动态环境中，使其能够回忆过去的行为并计划未来的行动。行动模块负责将Agent的决策转化为特定的输出。

来源：
Wang L, Ma C, Feng X, et al. A Survey on Large Language Model based Autonomous Agents[J]. arXiv preprint arXiv:2308.11432, 2023.

3. 框架3

![](images/modelscope-agent.png)

来源：https://github.com/modelscope/modelscope-agent

论文概述：大型语言模型（LLMs）最近展示出了卓越的能力，能够理解人类意图、进行推理，并设计规划类似的行为。为了进一步释放LLMs在完成复杂任务方面的潜力，越来越多的趋势是构建代理框架，为LLMs（如ChatGPT）提供工具使用能力，以连接大规模的外部API。在这项工作中，我们介绍了ModelScope-Agent，这是一个面向实际应用的通用可定制代理框架，以开源LLMs作为控制器。它提供了一个用户友好的系统库，具有可定制的引擎设计，支持在多个开源LLMs上进行模型训练，同时以统一的方式实现与模型API和常用API的无缝集成。为了赋予LLMs工具使用能力，我们提出了一个全面的框架，涵盖了工具使用数据收集、工具检索、工具注册、内存控制、定制模型训练和实际应用的评估。最后，我们展示了基于ModelScope-Agent框架的ModelScope Community的真实世界智能助手ModelScopeGPT，它能够将开源LLMs与超过1000个公共AI模型以及ModelScope中的本地社区知识相连接。

ModelScope-Agent旨在帮助开发人员基于开源LLMs构建可定制的代理系统。整体系统架构如图1所示，包括开源LLMs作为控制器，一个工具使用模块和一个内存模块进行交互。在给定人类指令的情况下，代理，采用所选的LLM作为控制器，将自动规划任务，有选择地使用工具，利用内存中的知识，最终为用户提供有用的响应。

工具库
工具库用于配置和管理代理中使用的各种API集合。ModelScope-Agent可以支持广泛的常见API，如搜索API，以及ModelScope和HuggingFace中的NLP、CV、音频和多模态模型的AI模型API。每个工具API包括API名称、描述、参数和请求函数。用户可以轻松选择和配置库中的适当API来构建自己的代理。库中支持的默认API可以参考附录A.1。

由于工具库中包含大量的工具API，因此引入了一个工具检索模块，用于为每个指令提示推荐适当的API。具体而言，我们使用基于统一多语言文本嵌入API的密集向量检索方法6。我们使用文本嵌入API对API的文本描述和指令提示进行向量化处理。选择具有最高向量积分数的前3个最相关API供工具使用。因此，检索到的API的模式信息将与后续内存模块中的其他系统提示连接在一起，并发送给LLMs作为输入。借助连接的指令提示，LLMs将规划并生成API请求，由代理执行。代理然后将结果返回给LLMs以进行持续生成。

In automatic evaluation, we mainly focus on evaluating agent’s ability to generate accurate API request and the proper answers according to the API
calling results. Specifically, we use the action exactly match score (Action EM) which measures
whether the agent uses the correct API as the reference gold API, and the ROUGE-L score which measures the similarity between the generated response and the gold answer.

## AI Agent的演进

1. LLM作为一个工具

- 通过提示激活LLM，提取知识
- 使用外挂知识库增强自己能力

2. 使用工具

单向使用工具，多个工具组合起来完成复杂任务

插件，调用API。

借力。任务分解，找专业的人，做专业的事。

如何获得竞争力？
具有丰富的资源，
识别出最优质资源，并充分利用。

积累工具使用历史数据，指导工具演进，因为基于LLM的工具，给他一些few shot，它能工作得更好。

3. 制作工具

除了调用已有的工具，当没有可用的工具时，调用更强大的模型，生成工具，以后同类任务调用该工具。
调用已有的工具，完成同类任务，相较于大模型自己直接推理生成答案，稳定性更高、获得结果的成本更低。

- 开发常规软件
- 开发基于LLM的Agent（DemoGPT + langchain）

4. 群体智能

多个智能体之间相互协作（公共记忆）。智能体的所属范围可能是一个组织内或多个组织之间。

1，Lilian Weng提出的智能体框架尽管是里程碑事件，但把LLM放在中间位置存在误导性；
2，agents的目的是自动化完成实现复杂任务，但不一定仅局限仅依赖LLM，完全可以在其他部件采用其他方案，例如强化
3，我们目前对智能体的讨论容易默认在单一智能体的讨论语境中，但是多智能体协作其实才是智能体未来的主要使用场景
4，大型语言模型驱动的agents，很容易让我们形成一种路径依赖，就是过于依赖自然语言让agengts完成对复杂任务的解构与执行；

5，agents的可能形态，其实是八爪鱼，而不是一个人类；

- 从能耗节约的角度来看，如果局部能解决问题（例如组织的某个分支、国家的某个省市，很多事情当地更了解，更知道怎么处理，不一定都需要上报到一个中心点，有中心点来规划、调度解决，充分授权也是一种调度，还是中心化组织。），

最追求系统最优为目标，实现系统层级的自治。

当地时间9月18日，麻省理工学院计算机科学与人工智能实验室（CSAIL）的团队在其官网更新了一项研究：发现多个语言模型协同工作胜过单一模型，多个AI协作有助于提高大型语言模型的推理能力和事实准确性
https://www.csail.mit.edu/news/multi-ai-collaboration-helps-reasoning-and-factual-accuracy-large-language-models
https://composable-models.github.io/llm_debate/
https://arxiv.org/abs/2305.14325

5. 智能体与物理世界的交互（具身智能？）

- Agent与物理环境（无机环境、有机生物）
- Agent与物理环境中的人

http://www.aiwaves-agents.com/

6. Agent社区、市场

## 代表性的AI Agent示例

### Auto-GPT

#### 简单介绍

AutoGPT是一款开源人工智能应用程序，利用OpenAI的GPT-4语言模型创建完全自主和可定制的人工智能代理。

它于2023年3月30日由Toran Bruce Richards发行。Toran是一名游戏开发商，他创立了一家名为Significant Gravitas的游戏公司。

AutoGPT能够独立运行，你写下你的目标，AutoGPT为你完成剩下的工作。因此，AutoGPT正在从根本上改变人工智能与人类之间的互动。

#### 工作原理

![](images/AutoGPT.png)
来源：https://writesonic.com/blog/what-is-autogpt/

AutoGPT是如何工作的呢？

AutoGPT基于自主人工智能机制工作，人工智能系统创建不同的人工智能代理来满足特定任务，包括：

- **任务创建代理**：当您在AutoGPT上输入目标时，它是第一个与任务创建代理交互的AI代理。根据您的目标，它将创建一个任务列表，其中包含实现这些目标的步骤，并将其发送给优先级代理。
- **任务优先级排序代理**：在收到任务列表后，优先级排序AI代理在将其发送给执行代理之前，确保序列正确且具有逻辑意义。
- **任务执行代理**：完成优先级排序后，执行代理将完成一个又一个任务。这涉及到利用GPT-4、互联网和其他资源来获得结果。

上述代理也相互通信。因此，当执行代理完成所有任务，但结果不令人满意时，它可以与任务创建代理通信，以创建新的任务列表。这将成为三个代理之间的迭代循环，直到完成所有用户定义的目标。

人工智能代理的行为也显示在用户界面上，将其分为四组：**思考、推理、计划和评估**。

首先，人工智能代理在完成任务后分享想法。

然后是推理，它解释了为什么人工智能代理正在做它正在做的事情。

之后，系统提供完成任务的计划。

最后，该系统还提出了评估，允许人工智能代理纠正错误并克服任何限制。

通过共享这个计算流，AutoGPT可以深入了解它是如何在没有任何用户干预的情况下处理特定问题并克服这些问题的。

#### 使用案例

AutoGPT 代表了一种完全自动化的实现方式，试图抵达 AGI 的理想状态，即提出需求后机器人能够自动完成任务。

你可以设定一个目标。

例如：想用 100 美元创建一家创业公司，希望每个月能够获得 1000 美元的营收。然后 AutoGPT 会思考如何用 100 美元创建这样一家公司，会帮助你制定商业计划，它会不断地拆解任务、并决定如何执行任务。

例如，如果你想创建一家品牌营销公司，它会自动化注册公司、设计 logo 等一系列任务。

![](images/autogpt-demo.gif)

#### 局限性

毫无疑问，自主性为人工智能系统增加了一个新的发展维度。但目前AutoGPT还不够惩处，存在一些局限性和风险：

1. 使用成本太高

虽然功能令人惊叹，但AutoGPT的实用性可能会让你失望。由于AutoGPT使用昂贵的GPT-4模型，即使是小任务，每次任务完成的成本也可能很高。这主要是因为AutoGPT可以在特定任务的步骤中多次使用GPT-4。

此外，它并不实用，因为当输入相同时，它无法在不同的场景中复制输出。例如，如果你让模特在道路和草坪上寻找顶级跑鞋，它不会创建一个功能来复制草坪类别的过程；相反，它将从头开始。

2. 经常陷入循环

用户在使用AutoGPT时面临的最常见问题是它陷入了循环。如果这种情况持续了几分钟以上，很可能意味着你必须重新启动这个过程。之所以会出现这种情况，是因为AutoGPT依赖GPT-4来正确定义和分解任务。因此，这些结果不足以让AutoGPT采取任何行动。

3. 可能发生数据泄露

当人工智能模型通过访问您的系统和互联网自主运行时，您的数据可能会泄露。由于没有安全代理，这是一个问题，在使用AutoGPT时必须小心。

官网：https://autogpt.net/
GitHub地址：https://github.com/Significant-Gravitas/Auto-GPT
Auto-GPT Benchmarks：https://github.com/Significant-Gravitas/Auto-GPT-Benchmarks

### HugggingGPT

#### 提出初衷

解决不同领域和模态的AI任务是迈向人工智能的关键一步。虽然现在有大量的AI模型可以用于解决不同的领域和模态的问题，但是它们不能解决复杂的AI问题。

由于大模型(LLM)在语言理解、生成、交互和推理上展现出很强的能力，所以作者认为LLM可以充当一个控制器的作用来管理现有的AI模型以解决复杂的AI任务，并且语言可以成为一个通用的接口来启动AI处理这些任务。基于这个想法，作者提出HuggingGPT，一个框架用于连接不同的AI模型来解决AI任务。

HuggingGPT 与 AutoGPT 的不同之处在于，它可以调用不同的模型来完成更复杂的任务，从而提高了每个任务的精确度和准确率。然而，总体成本并没有降低太多。

**HuggingGPT有如下优势**：

- 使用LLM作为将请求路由到专家模型的接口，充分利用LLM的语言理解能力
- HuggingGPT不限于视觉任务，能处理任何模态和领域的任务
- HuggingGPT可以快速便捷地添加新的"专家"

#### 工作原理

![](images/HuggingGPT1.webp)

来源：Shen, Yongliang, et al. "Hugginggpt: Solving ai tasks with chatgpt and its friends in huggingface." arXiv preprint arXiv:2303.17580 (2023).

HuggingGPT是以ChatGPT为控制器、以 HuggingFace模型库中的专家模型为执行者的一个协作系统，其工作流为：任务规划、模型选择、任务执行和回答生成。

- 任务规划：获取用户请求，使用ChatGPT来将任务规划成不同的步骤
- 模型选择：根据Hugging Face中的函数描述选择模型，并用选中的模型执行AI任务
- 任务执行：使用第2步选择的模型执行的任务，总结成回答返回给ChatGPT
- 回答生成：使用ChatGPT融合所有模型的推理，生成回答返回给用户

#### 应用示例

![](images/HuggingGPT2.jpeg)

#### 局限性

1. 效率
   在每个回合中，HuggingGPT需要至少一次和LLM的交互。这些交互很大程度上增加了response的延迟，并且导致用户体验的下降。
2. 最大文本限制
   受限于LLM能接受的最大文本数量，HuggingGPT也面临着最大文本长度限制的问题。作者通过只追踪任务规划阶段的对话文本来减少文本。
3. 稳定性
   LM也许会不听指令
   专家模型也许会不受控

参考资源：

详细介绍各步骤的控制原理：https://zhuanlan.zhihu.com/p/619896296

### GPT4Tools

GPT4Tools: Teaching Large Language Model to Use Tools via Self-instruction

### ToolLLM

#### 提出背景

Tool use是语言模型更加高级的能力。Tool learning旨在释放大规模语言模型的能力，通过跟诸多API进行有效交互进而完成复杂任务。

目前被认为处于领先地位的大模型（例如chatgpt，GPT4等），虽然闭源，但是却有非常卓越的工具使用能力。

开源大模型执行高级任务的能力依旧有明显不足，例如遵循人类任务指令去调用外部工具（tool）。造成这种现象的原因是目前开源大模型的instruction tuning很大程度集中于基础语言任务而不是关于关于工具的使用。

### Gorilla LLM

Gorilla 是一种先进的大型语言模型 (LLM)，旨在与各种 API 有效交互，从而增强 LLM 在实际应用中的功能。

通过使用自我指导（Self-instruction）和检索（Retrieval ）技术，Gorilla 擅长选择和利用具有重叠和不断发展的功能的工具。

使用全面的 APIBench 数据集（包括 HuggingFace、TorchHub 和 TensorHub API）进行评估，Gorilla 在生成 API 调用方面超越了 GPT-4 的性能。

当与文档检索（Document retrieval）系统配合使用时，它展示了适应 API 文档变化的令人印象深刻的能力，增强了其输出的可靠性和适用性。

#### 工作原理

![](images/Gorilla1.png)

- 用户提示：用户提供自然语言提示，描述他们希望使用 API 实现的特定任务或目标。
- 检索（可选）：在检索模式下，Gorilla 使用文档检索器（例如 BM25 或 GPT-Index）从数据库中获取最新的 API 文档。 然后，该文档会与用户提示连接起来，并附有一条消息，指示 Gorilla 使用它作为参考。
- API 调用生成：Gorilla 处理用户提示（以及检索到的文档，如果适用）以生成满足用户任务或目标的适当 API 调用。 这是通过 Gorilla 经过微调的 LLaMA-7B 模型实现的，该模型专为 API 调用而设计。
- 输出：Gorilla 将生成的 API 调用返回给用户，然后可用于与所需的 API 进行交互并完成指定的任务。

TPTU: Task Planning and Tool Usage of Large Language Model-based AI Agents
https://cz5waila03cyo0tux1owpyofgoryroob.aminersz.cn/82/2C/80/822C8053CEF12BA489352B68AB3794EE.pdf

## 制作工具

利用LLM作为工具创建者，以生成满足不同任务要求的工具。

[84] T. Cai, X. Wang, T. Ma, X. Chen, and D. Zhou, “Large language models as tool makers,” arXiv
preprint arXiv:2305.17126, 2023.
[85] R. H. Lewis and J. Jiao, “Computegpt: A computational chat model for numerical problems,”
arXiv preprint arXiv:2305.06223, 2023.
[86] L. Gao, A. Madaan, S. Zhou, U. Alon, P. Liu, Y. Yang, J. Callan, and G. Neubig, “Pal: Programaided language models,” in International Conference on Machine Learning. PMLR, 2023, pp.
10 764–10 799.
[87] G. Wang, Y. Xie, Y. Jiang, A. Mandlekar, C. Xiao, Y. Zhu, L. Fan, and A. Anandkumar, “Voyager:
An open-ended embodied agent with large language models,” arXiv preprint arXiv:2305.16291,
2023.
[88] C. Qian, C. Han, Y. R. Fung, Y. Qin, Z. Liu, and H. Ji, “Creator: Disentangling abstract
and concrete reasonings of large language models through tool creation,” arXiv preprint
arXiv:2305.14318, 2023.
[89] Y. Cai, S. Mao, W. Wu, Z. Wang, Y. Liang, T. Ge, C. Wu, W. You, T. Song, Y. Xia et al.,
“Low-code llm: Visual programming over llms,” arXiv preprint arXiv:2304.08103, 2023.
[90] S. Arora, B. Yang, S. Eyuboglu, A. Narayan, A. Hojel, I. Trummer, and C. Ré, “Language
models enable simple systems for generating structured views of heterogeneous data lakes,”
arXiv preprint arXiv:2304.09433, 2023.
[91] W. Zhang, Y. Shen, W. Lu, and Y. Zhuang, “Data-copilot: Bridging billions of data and humans
with autonomous workflow,” arXiv preprint arXiv:2306.07209, 2023.

### Agent 思维克隆

思维克隆Agent可以实现人工智能能力的革命性飞跃。 第一次，代理人不仅会盲目地模仿人类行为，还会深入了解这些行为背后的潜在思维过程。 正如语言改变了人类的认知一样，教代理人用自然语言思考可以极大地扩展他们的推理、计划和一般智力。

考虑孩子们如何学习。 我们不只是向他们展示该怎么做，我们还会解释我们为什么以及如何做。 这允许他们抽象原则，转移到新情况。 思想克隆旨在将这种学徒学习带给人工智能。

通过从人们在行动时讲述自己想法的数据集中学习，代理人可以将低级行为与高级心理审议联系起来。 这可以允许整合强大的认知模型，如超越当今人工智能的长期规划、因果推理、想象力和目标设定。

我们已经知道，语言模型可以在狭窄的领域进行人类层面的推理。 思想克隆为将这种推理建立在物理行动世界中的基础提供了一条道路。 语言的组成结构将允许代理有效地探索大量的策略空间和心理模型来解决问题。

思维克隆还提供了与生俱来的透明度。 我们可以从字面上窥视人工智能的头脑，以了解其意图，诊断错误，并纠正不良思维。 这种内置的可解释性促进了安全性和对齐。

Github链接：https://github.com/ShengranHu/Thought-Cloning

### AutoCorp:自动化品牌营销公司

### MetaGPT:软件开发

http://www.aiwaves-agents.com/
https://github.com/aiwaves-cn/agents

- Agent + SOP
- Agent + Human

### GPTeam：基于Agents的自动化团队

### NexusGPT

"NexusGPT"，是由一名海外的独立开发者创建的，号称是世界上第一个AI自由职业者平台。

它整合了开源数据库中的各种AI原生数据内容，并拥有800多个具有特定技能的AI代理人。在这个平台上，你可以找到不同领域的专家，例如设计师、咨询顾问、销售代表等。

这些AI自由职业者是虚拟的角色，可以帮助人类完成各种任务。比如，在远程办公和外包平台上，雇主通常需要找到合适的人来完成任务。这个过程可能会涉及到繁琐的中介环节，但在未来，这个新的商业模式可能会更加成熟。

雇主可以随时在这个平台上选择一个AI自由职业者，因为AI的优势在于其稳定性。只要AI的风格符合你的需求，它就可以产生高质量的稳定输出。

### MindOS

产品地址：https://mindos.com/marketplace
文档地址：https://docs.mindos.com/overview/get-started

# 多智能体协作

单个AI Agent的局限性：

- 回答不稳定，尽管提供了相同的上下文和提示，但答案可能会显著不同。在某些情况下，模型可能会提供语法正确的但事实不正确的回答。
- 回答不完整，因为单个模型可能会提供片面的答案，没有进行协作思考，Multi-Agent可以带来更开放的答案，从多个角度考虑问题。

## Multi-Agent的协调潜力

multi-agent协作完成的任务有以下情形：

1. 多个Agent从不同视角，去完成同一个任务；
2. 多个Agent协作，去完成一个任务的不同子任务，或任务流程的不同环节。

在multi-agent环节中，Agent之间的交互方式可以分为以下两种：

- 互补性合作交互
- 对抗性互动促进进步

[](images/Agent之间协作方式.png)

**互补合作式multi-agent系统**
协作多智能体系统是实际应用中部署最广泛的模式。在这样的系统中，Agent评估其他Agent的需求和能力，并积极寻求
合作行动和与他们共享信息。这种方法产生了许多潜在的好处，包括提高任务效率、集体决策改进，以及解决单个智能体无法独立解决的复杂现实世界问题，最终实现协同互补的目标。在当前基于LLM的多智能体系统中，Agent之间的交流主要采用自然语言，这被认为是最自然、最人性化的互动形式。

    **无序合作**：当系统中有三个或三个以上的Agent时，每个Agent都可以自由地公开表达自己的观点和意见。他们可以提供反馈和建议，以修改与当前任务相关的反应。整个讨论过程不受控制，没有特定的顺序，也没有引入标准化的协作工作流程。

    一个潜在的解决方案是在multi-Agent系统中引入一个专门的协调Agent，负责整合和组织所有Agent的响应，从而更新最终答案。然而，整合大量反馈数据并提取有价值的见解对协调Agent来说是一个巨大的挑战。此外，多数表决也可以作为做出适当决策的有效方法。

    **有序合作**：当系统中的Agent遵守特定规则时，例如按顺序逐一发表意见，下游Agent只需关注上游的产出。这样，任务完成效率就会大大提高，整个讨论过程也会变得井然有序。

**对抗性互动促进式multi-agent系统**
研究人员越来越认识到，将博弈论中的概念引入系统有助于更稳健、更高效的行为。在竞争环境中，Agent可以通过动态互动快速调整策略，努力选择最有利或最合理的行动来应对其他Agent引起的变化。

### ChatLLM network

Agent之间如何通信？

#### 工作原理

![](images/Chat%20LLM-Forward-Process.png)
1、通过一个ChatLLM网络模型，以聚合其他模型的观点。首先设计了一个向前聚合机制，使对话式的大型语言模型能够考虑并综合每个实例模型的输入和输出(网络模型中同一层的多个Agent是无先后发言顺序的)，以获得最佳结果。

当一个领导者和许多员工需要解决一个问题时。每个员工可能对问题有一个独特的看法，注意到不同的角度并表达个人的想法，但最终一个领导者会考虑这些想法，并针对解决方案做出最终决策。如果没有考虑其他人的意见，这个决策就会显得武断和不完善。另一方面，有了来自多个模型的建议，领导者可以更好地评估形势，做出更正确的决策。

![](images/ChatLLM-Backpropagation-Process.png)
2、随后，使用一种语言为基础的反向传播机制，使模型可以从错误中学习，并通过反馈和更新思考过程来改善性能。

与现实生活中的场景类似，领导者能够比员工更早地拿到正确答案验证自己的输出。如果一个领导不正确，他或她会命令他的每个员工修改自己的想法。考虑到这些反馈，员工将更有效地提高相应的反应。

3、引入了一种 dropout 机制，以管理每个对话式语言模型的输入，从而防止信息过载。在多次迭代的前向和反向传播之后，所有模型在神经网络中协作，作为领导者或员工，从而提高整体性能。

类似地，如果一个领导者拥有太多的员工，他们可能难以处理所有员工的想法。同样，如果一个员工拥有太多的领导者，他们可能难以满足所有领导者的需求。因此，根据整个网络的结构，通过引入dropout机制，允许每个基于对话的语言模型随机接收来自其他模型数量有限的消息，从而确保总体输入控制在一定范围内。

实验中，第一层由三个 ChatGPT 组成，第二层由一个 ChatGPT 组成。

#### Agent之间协作方式

Agent之间通信模式比较单一，模型之间通过文本传输通信。
-- 前向：传输模型输出的结果和原始问题至下一层的模型中。
-- 反向：根据答案正确与否，回传对应的prompt。

同一层的多个Agent是无先后发言顺序的。

疑问：
网络中要学习的参数是什么？
每个节点都用到一个LLM模型，计算开销大，效率太低。

论文标题：ChatLLM Network: More brains, More intelligence
下载地址：https://arxiv.org/pdf/2304.12998.pdf

### Blind Judgement

#### 工作原理

一种基于 Transformer 的多智能体系统，用于模拟 2010-2016 年美国最高法院的司法裁决。

该多智能体系统由9个 GPT-2 模型组成，分别代表9位法官。每个单独的法官模型都使用对应法官大约在 2015 年撰写的意见构建的提示进行训练，提示的结构类似于 Python 字典。

系统接收到案件的主题，并将其传递给9个法官模型。然后，系统接收到9个来自法官模型的意见和对是否批准上诉的相应决定。然后将结果相加并返回多数投票。

![](images/Blind-judgement.png)

评测效果：

在 96 个未用于训练的真实案例中测试了该多智能体系统，系统预测真实世界最高法院的裁决具有比随机更好的准确性。

#### Agent之间协作方式

单个Agent做出自己的判断，将结果单向发送给结果汇总节点，进行多数投票决定最终结果。

论文标题：Blind Judgement: Agent-Based Supreme Court Modelling With GPT
下载地址：https://arxiv.org/pdf/2301.05327.pdf

### CAMEL

论文标题：CAMEL: Communicative Agents for "Mind" Exploration of Large Scale Language Model Society
GitHub地址：https://github.com/camel-ai/camel
产品官网：https://www.camel-ai.org/home

### 语言代理的认知架构

Cognitive Architectures for Language Agents

近期的努力已经将大型语言模型（LLMs）与外部资源（例如，互联网）或内部控制流（例如，提示链）结合起来，用于需要基础或推理的任务。然而，这些努力主要是零散的，缺乏一个系统性的框架来构建一个完全成熟的语言代理。为了解决这一挑战，我们借鉴了符号人工智能中代理设计的丰富历史，以开发一个新一代认知语言代理的蓝图。我们首先展示LLMs具有与产生系统相同的许多属性，以及改进它们的基础或推理的最新努力反映了围绕产生系统构建的认知架构的发展。然后，我们提出了语言代理的认知架构（CoALA），这是一个概念框架，用于将基于LLMs的推理、基础、学习和决策的多种方法系统化为框架中的语言代理的实例。最后，我们使用CoALA框架来突出显示差距并提出未来更有能力的语言代理的可行方向。

### ProAgent

ProAgent，这是一个新颖的框架，利用大型语言模型（LLMs）来创建一个主动的代理，具备预测队友即将做出的决策并为自己制定增强计划的能力。ProAgent在合作推理方面表现出色，具有动态调整行为以增强与队友协作努力的能力。此外，ProAgent框架具有很高的模块化性和可解释性，有助于无缝集成，以解决各种协调场景。

我们提出的ProAgent框架概述，包括协调任务工作流程（左侧）和ProAgent管道的内部细节（右侧）。ProAgent开始其操作，将初始状态转化为自然语言。一个大型语言模型（Planner）熟练地分析提供的语言状态，结合存储在内存中的历史信息。这个分析过程允许模型识别队友的意图，并相应地设计代理的高级技能。通过信念校正机制来验证预测的意图，该机制涉及将其与队友代理的实际行为进行比较。在技能失败的情况下，将召唤验证器来评估技能的前提条件，并为遇到的问题提供详细的解释。如果需要，ProAgent将进入重新计划循环，启动重新校准过程。另一方面，如果认为技能是可行的，控制器将进一步将其分解为多个在环境中执行的执行动作。

### AGENTS

![图 0](images/2023-09-28_pic_1695881941021.png)

### AgentVerse

https://github.com/OpenBMB/AgentVerse


## AutoGen

[AutoGen](./AutoGen.md)

## 与物理世界的交互

Language to Rewards for Robotic Skill Synthesis
Google DeepMind的研究论文

## 智能体与人的协作

### AgentSims

AgentSims: An Open-Source Sandbox for Large Language Model
Evaluation
http://demo.agentsims.com/

### AI 小镇

关于ai小镇类的agent如果作为一个客户端产品，开放给所有用户，先不考虑成本，真的每个用户有一个agent，抛开好奇心初始的驱动力后，这样的产品生命力在哪里，到底解决什么问题，

## 参考资料

LLM Powered Autonomous Agents
英文：https://lilianweng.github.io/posts/2023-06-23-agent/

中文：https://mp.weixin.qq.com/s/Q9IrNVSN_ol16Ckv7v_VMw
