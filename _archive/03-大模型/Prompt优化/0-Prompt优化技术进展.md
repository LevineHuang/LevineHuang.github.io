---
title: "从“手动炼丹”到“自我进化”：Prompt 优化技术演进路线梳理"
date: 2026-06-22
author: "黄绿君"
draft: false
tags: [prompt-engineering]
---

# 从“手动炼丹”到“自我进化”：Prompt 优化技术演进路线梳理


在大型语言模型（LLM）的各种应用中，Prompt（提示词）不仅是人机交互的入口，更是定义模型行为的核心“指令集”。然而，随着 Agent（智能体）系统日益复杂，依赖人工手写的静态 Prompt 已成为制约系统适应性和扩展性的瓶颈。

【就像传统机器学习领域的各种算法超参设置、特征的选择与衍生，以往依赖算法专家基于专业经验人工设置，后续发展进化出了自动机器学习(AutoML, Auto Machine Learning)、自动特征工程(Auto Feature engineer)以及机器学习 Pipeline 及其的自动搜索。

类似的，在深度学习技术发展后期，同样的出现了超参自动搜索、神经网络架构的自动搜索（NAS）。

如今，大模型 Prompt 也是需要多次调试，才能充分激活大模型在任务的潜力与表现。有无相似的方式实现自动优化呢？】

Prompt 优化（Prompt Optimization, PO）技术应运而生。它允许 Agent 通过精炼指令来自我进化，在不修改模型权重的前提下直接改变模型行为 。本文将基于最新的研究综述，梳理 Prompt 优化的技术演进路线，探讨从早期的搜索策略到如今的多智能体协同进化的核心变革。

## 第一阶段：搜索与迭代——将提示词设计视为搜索问题

早期的 Prompt 优化主要致力于解决一个问题：**如何在巨大的指令空间中找到那个“最优解”？** 这一阶段的研究将 Prompt 工程转化为一个离散搜索或优化问题。

### 1. 生成与筛选 (Generate & Select)

最直观的方法是暴力搜索。**APE (Automatic Prompt Engineer)** 提出了一种经典的流程：先生成大量的候选 Prompt，然后利用验证集对它们进行评分，最终筛选出表现最好的指令 `<alphaxiv-paper-citation title="APE Strategy" page="12" first="APE(Zhou et al., 2022)" last="selects the best." />`。这种方法虽然简单，但奠定了自动化 Prompt 搜索的基础。

### 2. 迭代式重写 (Iterative Refinement)

相比于盲目生成，更高效的方式是基于反馈进行修改。**ORPO** 引入了迭代机制，让模型根据前一轮输出的反馈，自己重写 Prompt，从而逐步逼近更优的表达 `<alphaxiv-paper-citation title="ORPO Strategy" page="12" first="ORPO(Yang et al., 2023)" last="on prior outputs." />`。为了避免优化过程偏离目标，**ADO** 引入了 DSP（Directional Stimulus Prompting），对迭代生成的 Prompt 施加语义约束，从而更精准地找到最优解 `<alphaxiv-paper-citation title="ADO Strategy" page="12" first="ADO(Lin et al., 2025a)" last="the optimal prompt." />`。

### 3. 策略搜索算法 (Strategic Search)

为了应对更复杂的任务，研究者引入了更高级的搜索算法。**PromptAgent** 将 Prompt 发现过程建模为**蒙特卡洛树搜索 (MCTS)**，从而能够策略性地探索指令空间 `<alphaxiv-paper-citation title="PromptAgent" page="12" first="PromptAgent(Wang et al., 2023d)" last="instruction space strategically" />`。

此外，进化算法也被引入其中。**PromptBreeder** 维护一个 Prompt 种群，通过变异和选择机制，不断进化出更有效的指令 `<alphaxiv-paper-citation title="Evolutionary PO" page="12" first="evolutionary approaches like" last="increasingly effective instructions." />`。为了解决长周期优化中的不稳定性，**REVOLVE** 通过追踪模型响应的轨迹并应用平滑更新，进一步稳定了这一过程 `<alphaxiv-paper-citation title="REVOLVE" page="12" first="REVOLVE(Zhang et al., 2024e)" last="applying smoothed updates." />`。

## 第二阶段：类梯度优化——文本层面的“反向传播”

随着研究的深入，学者们开始思考：如果神经网络可以通过梯度下降来优化权重，我们能否用类似的方式优化 Prompt？

这一阶段的核心思想是**“文本梯度” (Textual Gradients)**。**ProTeGi** 提出生成自然语言形式的“修正意见”，并将这些修正应用为对 Prompt 的编辑，这在概念上形成了梯度的文本模拟 `<alphaxiv-paper-citation title="ProTeGi" page="12" first="ProTeGi(Pryzant et al., 2023)" last="of gradient descent." />`。

这一思想在复杂工作流中得到了进一步扩展。**Trace**、**TextGrad** 和 **LLM-AutoDiff** 将整个工作流视为可微程序，将每个 Prompt 视为参数，通过反向传播自然语言形式的“梯度”来微调每一步的指令 `<alphaxiv-paper-citation title="Differentiable PO" page="13" first="Trace(Wang et al., 2023c)," last="refine every step." />`。这种方法让 Prompt 优化不再局限于单点，而是实现了端到端的系统级优化。

## 第三阶段：全自动闭环——摆脱人类依赖

为了实现真正的“自我进化”，Agent 必须摆脱对人类标签和外部数据的依赖。

**SPO (Self-Play Preference Optimization)** 将自主性推向了极致。它构建了一个完全自包含的闭环：模型生成自己的训练数据，并对自己的输出进行成对偏好比较，以此来精炼 Prompt `<alphaxiv-paper-citation title="SPO" page="12" first="SPO(Xiang et al., 2025)" last="human feedback." />`。这种方法消除了对外部标签数据或人类反馈的需求，展示了模型利用自身生成的数据进行持续进化的潜力。

同时，针对 Prompt 优化器可能出现的“简短偏见”和上下文丢失问题，**Agentic Context Engineering (ACE)** 将上下文视为不断积累策略的“剧本”，利用模块化的 Agent 过程对上下文进行增量更新 `<alphaxiv-paper-citation title="ACE" page="12" first="Agentic Context Engineering" last="online memory adaptation." />`。

## 第四阶段：多智能体与系统级协同进化

在现代 Agent 系统中，任务往往由多个 Agent 协作完成。Prompt 优化因此从“单点调优”演变为“多点协同”。

### 1. 工作流优化

**DSPy** 框架将整个 Agent 工作流表示为一个图（Graph），图中的子 Prompt 会为了一个全局目标而被联合调整 `<alphaxiv-paper-citation title="DSPy" page="13" first="DSPy represent an" last="a global objective" />`。这标志着优化对象从单一 Prompt 转向了复杂的计算图。

### 2. 角色与通信的协同

在协作场景下，不仅需要优化个体的 Prompt，还需要优化它们之间的交互。**MASS (Multi-Agent System Search)** 首先优化各个角色的 Prompt，然后进一步精炼 Agent 之间的通信模式 `<alphaxiv-paper-citation title="MASS" page="13" first="MASS)(Zhou et al.," last="communication patterns" />`。

更进一步，**MAS-ZERO** 能够动态地提议并修改角色 Prompt，为每个新问题组建一支高效的团队 `<alphaxiv-paper-citation title="MAS-ZERO" page="13" first="MAS-ZERO(Ke et al., 2025)" last="each new problem." />`。而 **EvoAgent** 和 **AgentSquare** 等进化系统，则将“Agent+Prompt”整体视为模块，利用变异和选择机制，自动发现比人工设计更优的专业化团队结构 `<alphaxiv-paper-citation title="Evolutionary Teams" page="13" first="EvoAgent(Yuan et al., 2024b)" last="hand-crafted designs." />`。

## 总结与未来展望

Prompt 优化的技术演进呈现出清晰的脉络：

1. **对象升级：** 从单一指令 -> 完整上下文 -> 计算图工作流 -> 多智能体社会。
2. **方法升级：** 从启发式搜索 -> 文本梯度反向传播 -> 自博弈与进化算法。
3. **自主性升级：** 从依赖人工验证 -> 依赖外部数据 -> 完全内生的自我进化。

未来，Prompt 优化通过将指令文本转化为可学习的组件，正在逐步模糊“训练”与“推理”的界限 `<alphaxiv-paper-citation title="Learnable Component" page="12" first="learnable component that" last="the agent’s experience." />`。我们可以预见，未来的 Agent 将不再拥有固定的 Prompt，而是携带一套自我进化的“基因”，在与环境的交互中实时重写自身的思维逻辑与协作方式。这不仅是 Prompt Engineering 的终结，更是 Agent 自主进化时代的开端。
