---
title: "Agent System 进化信号提取与进化梯度构建"
date: 2026-07-09
author: "黄绿君"
draft: false
summary: ""
tags: [self-evolving, memory]
categories: ["AI Agent"]
ShowToc: true
---
# 主动记忆：当 Agent 的记忆开始决定"何时开口"

## 引言

心理学里有一个不太被大众熟知、但对每个人日常生活极其重要的记忆分支，叫**前瞻记忆（prospective memory）**——不是"我记得昨天发生了什么"，而是"我记得等会儿要做什么"。这个概念最早由 Meacham 和 Leiman 在 1975 年的一次美国心理学会年会上提出，此后长期是记忆研究中被忽视的角落，直到上世纪90年代才逐渐形成独立的研究范式。

前瞻记忆的关键特征不是存储容量，而是**监控与激活的时机**：你必须在合适的情境线索出现时，把一个已经存好的意图重新拉回意识,并转化成行动，否则知道了也等于没记住。

*[Neither Layer Alone]([arxiv.org/abs/2606.04017](https://arxiv.org/abs/2606.04017))* 这篇讨论长运行 Agent 认识完整性的论文，直接把"前瞻记忆"当作了 Agent 长时记录自身意图状态的统一原语。过去两年 Agent 记忆研究的主线，其实一直是**回顾式记忆**（retrospective memory）——记住发生过什么、检索出来喂给模型；而 2026 年上半年这一批工作，正在把重心转向**前瞻式、主动式**的记忆机制——不只是"记得住"，而是知道"什么时候该把它翻出来影响下一步决策"。

新的探索方向--**主动记忆（proactive memory）**：Agent 的记忆系统不再只是一个被动响应查询的数据库，而是一个会自己判断"现在要不要说话"的策略。它与旧范式的边界很清楚——RAG 式记忆、MemGPT 式虚拟分页、Generative Agents 式的记忆流检索，核心问题都是"存什么、怎么检索"；而主动记忆问的是第三个问题："已经存好、也检索得到的信息，为什么这一刻没有真正影响 Agent 的行为？"

本文不覆盖纯粹的长上下文架构优化（如 KV cache 压缩、状态空间模型的记忆能力），也不覆盖多模态记忆，聚焦于**面向 long-horizon 任务执行的、文本层面的主动记忆机制设计**。

## Part A：三种"主动"——正交的设计模式

如果把"主动记忆"拆开看，会发现不同论文其实是在生命周期的三个不同环节上做"主动"：**写入时主动**（这段信息值不值得记）、**干预时主动**（记住的东西现在该不该说）、**结构上主动**（整个上下文该怎么重新组织）。三者正交，几乎没有论文同时做全，这本身就说明这是一个刚刚打开的设计空间。

### 模式一：写入时主动——不要一次性总结完就算了

**ProMem**（[Yang et al., 2026](https://arxiv.org/html/2601.04463)）是这个模式最干净的例子之一。作者的出发点是批评主流"总结式"记忆方法（Mem0、MemoryBank、MemGPT 一脉）存在两个根本缺陷：总结是"前瞻不足的"（ahead-of-time）,发生在任务尚未展开之前，因而是个不知道未来会问什么的盲目前馈过程；同时总结通常是"一次性的"（one-off），没有反馈校验环节，错误会在后续使用中不断累积。这两点直接借用了神经科学中的**递归加工理论**（recurrent processing theory, Lamme 2006）——大脑对视觉信号的"意识化"依赖一个从高级脑区回传低级脑区的反馈环，而不仅是前馈扫描。

ProMem 的机制分三步：先做一次快速的初始抽取（相当于前馈扫描）；再用向量相似度把抽取结果和原始对话逐轮对齐，把"覆盖不到"的轮次重新抽取一遍（补全）；最后进入核心的自问自答环节——针对每条候选记忆生成一个验证性问题（比如"用户喜欢苹果"会生成"用户为什么喜欢苹果"），让模型回头去原文里找证据,找不到就判定为幻觉直接丢弃,找到了就用证据重写这条记忆。

在 HaluMem 基准上，ProMem 的记忆完整度（memory integrity）达到 73.80%，而 Mem0、Memobase 等基线普遍卡在 41%-43% 区间；下游问答准确率达到 62.26%，超过此前的 SOTA 方法 LightMem。更值得注意的一个消融实验发现：去掉补全和验证两个模块后，模型会转向一种"保守策略"——记忆准确率反而最高，但完整度和问答准确率同时跌到最低，这提示我们，"少而精"和"完整"之间存在真实的权衡，而不是准确率的自由午餐。

批判性地看，ProMem 的代价是显而易见的：自问自答环节意味着数倍的 token 开销和推理延迟，论文自己也承认这是个需要后续用小模型摊薄成本的方向。这也是"写入时主动"这条路线的通病——想要抽取阶段更聪明，几乎必然要用更多推理去换。

### 模式二：干预时主动——真正的主角，"行为状态衰减"

如果说 ProMem 关心的是记忆"存得对不对"，那么 Meta AI 这篇 *Remember When It Matters: Proactive Memory Agent for Long-Horizon Agents*（[Wu et al., 2026](https://arxiv.org/html/2607.08716)）关心的是完全不同的第二个问题：**记忆已经存对了，为什么还是没用上？**

这篇论文提出了一个我认为是本轮最有辨识度的概念——**行为状态衰减（behavioral state decay）**：在长程任务执行中，任务要求、环境事实、此前的尝试、故障诊断、未完成的子目标等本该持续约束后续动作的信息，可能仍然躺在对话记录里，甚至仍在模型的上下文窗口内，却不再对下一步决策产生实际影响。作者特别强调，这和"上下文窗口不够大"是两回事——即便信息物理上还在窗口里，它也可能已经"死"了,不再进入决策回路。这个区分很关键，它把矛头从"存储/检索"问题挪到了"控制流"问题上。

**机制**：系统由一个不改动的 action agent 和一个独立运行的 memory agent 构成，后者按固定间隔（每 N 步）介入，走两阶段流程。第一阶段"记忆管理"：memory agent 通过 `memory_save_knowledge`、`memory_save_procedural`、`memory_update_status`、`memory_delete` 等工具调用来维护一个结构化记忆库（稳定事实 + 过程性经验 + 私有进度追踪，后者从不展示给 action agent）。第二阶段"干预决策"：只读这个记忆库和最近轨迹，判断是否要往下一次 action agent 调用里注入一条精炼提醒，或者选择保持沉默——**沉默本身是一个显式动作**，而不是默认状态。形式化地写，记忆库更新 $B_t \sim \pi_M^{\text{edit}}(\cdot \mid x, w_t, B_{t-1})$，干预决策 $i_t \sim \pi_M^{\text{intervene}}(\cdot \mid x, w_t, B_t)$，其中 $i_t \in \{\varnothing, \text{提醒文本}\}$。

**图示**：下面这张示意图展示了 action agent 与 memory agent 的双进程结构，以及记忆库内部两阶段的信息流。

**关键结果**：在 Terminal-Bench 2.0 上，Claude Sonnet 4.5 作为 action agent 时，加入这个记忆机制后 pass@1 从 37.6% 提升到 45.9%（+8.3 个百分点）；在 $\tau^2$-Bench 上从 55.0% 提升到 61.8%（+6.8 个百分点）。更能说明问题的是，换成能力更强的 Claude Opus 4.6 之后增益并没有消失，仍有 +2.4 和 +2.5 个百分点的提升——这排除了"只是在给弱模型擦屁股"的解释。消融实验里最有意思的对比是：把两阶段简化为"把整个记忆库都暴露给 action agent"（放弃干预选择），效果反而比完整方案差 2.8 个宏平均百分点；换成"每一步都强制注入提醒"，在部分指标上和完整方案打平，但在最依赖策略判断的 airline 场景上明显更差；换成通用生产级记忆层 Mem0 做检索，同样不如完整方案。这组消融共同指向一个结论：**记住是必要条件,但不充分;何时说、说不说,才是这套架构真正的增益来源。**

这篇论文最诚实的地方在于它自己的失败模式分析——qualitative analysis 里承认,记忆 agent 有时会"过度自信地给出一个推测性判断"或者"提出一个看似合理但没必要的担忧,导致额外的验证开销"。也就是说，proactive intervention 本身也会犯"过度主动"的错误，这和心理学里前瞻记忆监控的"认知负荷代价"是同构的问题——人类为了不错过意图,过度监控也会拖累当前任务表现。另外，触发机制目前只是固定步长间隔，论文明确把"更聪明的触发条件（例如工具报错后触发）"列为未解决的开放问题。

### 模式三：结构上主动——把上下文当工作台而不是日志

**AgentFold**（[Alibaba, 2025](https://arxiv.org/pdf/2510.24699)）处理的是网页信息检索类长程任务里的第三种主动性：既不是要不要记、也不是要不要说，而是**整段历史该如何被重新组织**。作者把标准 ReAct 式"全量累积历史"和固定式"每步总结"都视为反面案例——前者上下文线性增长直至饱和,后者对细节的丢失不可逆。他们提出的"folding"操作借鉴了人类认知中的**回溯性巩固**（retrospective consolidation）：把上下文当成一个可以被主动整理的工作台，而不是被动填满的流水日志。折叠操作分两种粒度——**颗粒化压缩**（保留关键细节的浅层压缩）和**深度整合**（把整个多步子任务抽象为一句结论）。

结果上，仅用监督微调（无需强化学习或继续预训练）训练出的 AgentFold-30B-A3B，在 BrowseComp 上达到 36.2%，BrowseComp-ZH 上达到 47.3%，超过参数量大得多的 DeepSeek-V3.1-671B-A37B 和 OpenAI o4-mini。更直观的是上下文长度曲线：ReAct 基线的 token 数随轮次近乎线性增长，而 AgentFold 在 100 轮对话后仍能把上下文维持在数千 token 的量级，呈亚线性增长。

AgentFold 解决的其实是"回顾式压缩"的效率问题，和前两种模式讨论的"该不该在这一刻发声"并不是同一个维度——它证明了结构化整理本身可以是一种主动行为,但并未涉及"在压缩之外要不要主动提醒"这层决策。三种模式合起来看,一个真正完整的长程 Agent 记忆系统理论上需要同时具备写入质量、干预时机、结构效率三种能力,而目前尚没有相关研究把三者统一在同一个系统里——这本身就是一个值得关注的空白。

## Part B：从固定策略到学出来的策略

### 案例延伸：当"何时说话"可以被训练出来

回到 *Remember When It Matters* 这篇论文,它其实还做了一件容易被忽略但意义更大的事——**证明干预时机本身是可学习的**。作者用 Claude Opus 4.6 提示式实现的 memory agent 蒸馏出轨迹,先做监督微调（SFT）教会 Qwen3.5-27B 基本的记忆库操作接口和干预/沉默的二元选择,再用 GRPO 针对性优化"什么时候该介入"这个校准问题。结果显示,一个未经训练的 27B 模型直接上手反而拖累表现（SETA 验证奖励从 0.709 降到 0.693）,SFT 把它拉回 0.720,GRPO 进一步推到 0.734；迁移到留出的 Terminal-Bench 2.0 上,pass@1 从 37.6% 提升到 41.1%。这说明干预策略不是简单的规则可以写死的,而是需要针对任务分布做校准的策略问题——这与下面要讲的 AgeMem 是同一条技术脉络的延伸。

### AgeMem：把全部记忆操作都变成可学的工具调用

**AgeMem**（Yu et al., [2026](https://arxiv.org/html/2601.01885)）把主动性推得更彻底：与其让人手写"什么时候该总结、什么时候该遗忘"的启发式规则,不如把**存储、检索、更新、总结、丢弃**这五种记忆操作全部暴露为 Agent policy 里可调用的工具动作,再用强化学习端到端训练整条链路。因为记忆动作的奖励天然稀疏且不连续（丢弃一条记忆的价值往往要好几步之后才能验证）,作者设计了三阶段渐进式训练——监督热身、任务级结果奖励的 RL、再到 step-wise GRPO 提供更密集的动作级别信用分配。

在五个长程基准上,AgeMem 全面超过强基线,更有意思的是学出来的策略呈现出一些"非显然"的行为模式：在上下文快填满**之前**就主动做中间结果总结,而不是等溢出了再补救；以及**有选择性地丢弃**语义上和已有记忆高度相似、边际信息量为零的记录。这两个行为都不是被显式编程进去的,而是策略在优化下游任务表现的过程中自己涌现出来的。

这条路线最大的隐忧是"学出来的遗忘"可能会删掉安全关键信息——目前没有机制约束模型不去遗忘那些低频但高风险的记录,这个问题在关注安全场景的 **MAGE** 框架（[2026](https://arxiv.org/pdf/2605.03228)）里得到了侧面呼应：MAGE 借鉴系统安全里"影子栈"（shadow stack）的思路,专门维护一条独立于主记忆、只服务于安全评估的"影子记忆",在每次动作执行前主动评估风险——本质上是在说,当记忆策略被赋予"自主决定记什么、忘什么"的权力后,至少需要一条不受这个策略支配的安全兜底通道。

### PASK：从任务内主动走向用户意图主动

前面讨论的都是"任务执行过程中"的主动性,**PASK**（[Xie et al., 2026](https://arxiv.org/abs/2604.08000)）把场景切换到了人机交互本身：Agent 能不能在用户还没开口提问之前,就从对话的隐含线索里推断出深层需求并主动行动？作者提出 DD-MM-PAS 范式（需求检测、记忆建模、主动 Agent 系统三部分闭环）,核心是一个混合式记忆结构——工作区记忆（workspace）、用户记忆（user）、全局记忆（global）三层分工,配合一个流式的 IntentFlow 模型做实时需求检测。论文自建了 LatentNeeds-Bench 基准,用真实、经用户同意收集的数据反复人工打磨而成。

一个值得记录的实验现象是:随着对话深度增加(以 4 轮为一个桶,累计到 57-60 轮),最强基线 Gemini-3-Flash 的平衡准确率从 85.6% 降到 70.8%,而 IntentFlow 能在所有区间维持 80% 以上——这其实是"行为状态衰减"在另一个场景下的翻版:不是任务执行状态衰减,而是**对用户意图的追踪能力随对话拉长而衰减**,主动记忆机制同样能缓解这个问题。这提示我们,行为状态衰减未必只是 agentic coding/tool-use 场景的特有病症,它更像是长程语言交互的一个通用症状。

### HiMem：让记忆自己进化,而不只是被动累积

**HiMem**（[Zhang et al., 2026](https://arxiv.org/abs/2601.06377)）从对话记忆的角度补上了另一块拼图——记忆不只是要被主动使用,还要能**主动自我修正**。它把记忆分成两层：细粒度的 Episode Memory（通过"话题感知的事件-意外双通道分割"策略切分对话边界）和抽象的 Note Memory（通过多阶段信息抽取管道构建稳定知识）,二者语义互联。其中最"主动"的部分是**冲突感知的记忆再巩固**（conflict-aware Memory Reconsolidation）——当检索结果和已有知识出现矛盾时,系统会主动回溯到具体的事件证据,修正或补充存量知识,而不是简单地覆盖或忽略冲突。论文的分析强调,这种自我修正带来的增益并非来自启发式重写,而是一个"检索失败→回查事件证据→针对性补充知识"的保守反馈环。消融显示,启用这个再巩固机制后 Note Memory 层面的表现提升了约 5.85%。

HiMem 的评测目前主要局限在单用户、纯文本的对话场景,论文自己也承认,真实世界的长期交互往往涉及多用户、多模态甚至多 Agent 之间记忆的交叉污染与传播,这些都还没有被系统性研究过。

## 开放问题

**1. 干预时机的校准,而非干预能力本身,才是真正的瓶颈。** 从 *Remember When It Matters* 的消融看,"记住"和"检索到"都不难,难的是判断这条记忆在此刻是否值得打断当前决策流。目前无论是提示式判断还是 GRPO 训练出的策略,都还会犯"过度主动"或"该说时沉默"的校准错误,而这类错误的代价（打断带来的延迟和注意力分散、沉默带来的重复失败）在不同任务里是不对称的,如何建立一个能感知这种不对称代价的统一评估框架,目前还没有先例。

**2. 学习出来的遗忘可能删除安全关键信息,而这个问题还没有令人满意的解法。** AgeMem 式的端到端记忆策略优化下游任务表现时,天然倾向于丢弃"看起来冗余"的记录,但冗余和安全关键之间不存在必然的语义边界。MAGE 式的独立影子记忆是一种绕开方案,但它假设安全相关信号可以提前被结构化识别,这在开放域场景里未必成立。

**3. 主动记忆的评测基准仍然碎片化,彼此难以横向比较。** SETA、Terminal-Bench 2.0、$\tau^2$-Bench、HaluMem、LongMemEval、LatentNeeds-Bench——这些基准分别侧重执行状态维护、对话记忆完整性、用户意图预测,几乎没有一个基准同时覆盖"写入质量""干预时机""结构效率"三个维度,这使得不同论文声称的增益很难被放在同一把尺子下比较。

**4. 三种"主动"模式（写入、干预、结构）目前是相互独立发展的,尚无统一架构。** 本文梳理的三条路线彼此正交,但一个真正成熟的长程 Agent 大概率需要同时具备这三种能力——现有工作里最接近综合的是 *Remember When It Matters*（写入+干预）和 AgentFold（结构+一定程度的写入判断）,但没有论文尝试把三者放进同一套训练闭环里联合优化,这既是工程复杂度的问题,也是credit assignment（该增益归功于哪个子模块）的理论难题。

**5. 从任务内代理到面向人的主动性,评价标准需要根本性转变。** PASK 提出的"预判用户需求"和 *Remember When It Matters* 的"维护执行状态"看似都是"proactive",但评价一个提醒是否恰当的标准完全不同——前者关乎用户体验中的打扰感与信任建立,后者关乎任务成功率这类硬指标。如何设计一套既能评估"对不对"、又能评估"是否让人感到被冒犯或被过度打扰"的复合指标,目前基本是空白。

**6. 开放权重模型上的可迁移性证据仍然初步。** *Remember When It Matters* 用 SFT+GRPO 训练 27B 模型只在同一个基准家族（SETA→Terminal-Bench）内验证了迁移效果,AgeMem 的训练与评测基准之间的分布差距也未被充分讨论。主动记忆策略是否能跨任务分布、跨领域迁移,而不需要针对每个新场景重新训练,仍然是一个开放问题。

## 附录：核心基准与系统一览


| 名称                       | 类型                                     | 代表性发现                                         |
| ---------------------------- | ------------------------------------------ | ---------------------------------------------------- |
| Terminal-Bench 2.0         | 命令行长程执行                           | 85 个任务；主动记忆干预下 Sonnet 4.5 提升 +8.3pp   |
| $\tau^2$-Bench             | 对话式工具调用（airline/retail/telecom） | 278 个任务；主动记忆干预下 Sonnet 4.5 提升 +6.8pp  |
| HaluMem                    | 记忆幻觉与完整性评测                     | ProMem 记忆完整度达 73.80%，显著超过 Mem0 等基线   |
| LongMemEval                | 长期交互问答                             | ProMem QA 准确率 69.57%，超过 SOTA 方法 LightMem   |
| LatentNeeds-Bench          | 用户隐性需求识别                         | IntentFlow 在对话深度增加时准确率保持 >80%         |
| SETA                       | 可执行终端任务集                         | 用于训练/验证开放权重记忆策略（AgeMem 迁移实验）   |
| BrowseComp / BrowseComp-ZH | 网页信息检索                             | AgentFold-30B 分别达到 36.2% / 47.3%，超越更大模型 |

## References

1. Meacham, J. A., & Leiman, B. (1975). *Remembering to perform future actions*. Paper presented at the American Psychological Association meeting.
2. Lamme, V. A. F. (2006). Towards a true neural stance on consciousness. *Trends in Cognitive Sciences*, 10(11), 494–501.
3. Park, J. S., et al. (2023). Generative Agents: Interactive Simulacra of Human Behavior. *UIST '23*. https://arxiv.org/abs/2304.03442
4. Packer, C., et al. (2023). MemGPT: Towards LLMs as Operating Systems. https://arxiv.org/abs/2310.08560
5. Shinn, N., et al. (2023). Reflexion: Language Agents with Verbal Reinforcement Learning.
6. Chhikara, P., et al. (2025). Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory. https://arxiv.org/abs/2504.19413
7. Wu, Y., et al. (2026). Remember When It Matters: Proactive Memory Agent for Long-Horizon Agents. https://arxiv.org/abs/2607.08716
8. Zhang, N., et al. (2026). HiMem: Hierarchical Long-Term Memory for LLM Long-Horizon Agents. https://arxiv.org/abs/2601.06377
9. Yang, C., et al. (2026). Beyond Static Summarization: Proactive Memory Extraction for LLM Agents. https://arxiv.org/abs/2601.04463
10. Yu, Y., et al. (2026). Agentic Memory: Learning Unified Long-Term and Short-Term Memory Management for Large Language Model Agents. https://arxiv.org/abs/2601.01885
11. Xie, Z., et al. (2026). PASK: Toward Intent-Aware Proactive Agents with Long-Term Memory. https://arxiv.org/abs/2604.08000
12. Zhu, R., et al. (2026). MAGE: Safeguarding LLM Agents against Long-Horizon Threats via Shadow Memory. https://arxiv.org/abs/2605.03228
13. Alibaba Tongyi Lab (2025). AgentFold: Long-Horizon Web Agents with Proactive Context Management. https://arxiv.org/abs/2510.24699
14. Zhihong Shen (2026). Neither Layer Alone: Epistemic Integrity Requires Hierarchical Joint Design for Long-Running AI Agents. https://arxiv.org/abs/2606.04017
15. Memory for Autonomous LLM Agents: Mechanisms, Evaluation, and Emerging Frontiers (2026). https://arxiv.org/abs/2603.07670

**Tags**: proactive memory, long-horizon agents, behavioral state decay, prospective memory, context management, agentic memory, reinforcement learning for memory policy
