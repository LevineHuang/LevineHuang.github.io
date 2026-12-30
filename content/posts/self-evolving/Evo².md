---
title: "Evo²：让改进 Agent 的模型，也在改进 Agent 的过程中成长"
date: 2026-11-02
draft: true
author: LevineHuang
---

# Evo²：让改进 Agent 的模型，也在改进 Agent 的过程中成长

## Google DeepMind 与伊利诺伊大学研究团队提出 Weight–Harness Co-Evolution 框架，将代码修改、执行反馈与模型训练接入同一个循环。实验显示，它能够提升 Agent 的任务表现，但“自我进化”的对象、收益来源与评测边界，需要分开理解。

一个 AI Agent 在任务中失败，问题未必出在模型“不够聪明”。它也可能没有找到正确的文件、把关键反馈挤出了上下文，或者在错误的时机结束了工作。对于这类系统，决定表现的不只是模型参数，还包括模型周围那套组织提示词、工具、上下文和执行流程的程序——Harness。

过去，提升 Agent 的两条路线往往分别推进：一条训练模型，使其获得更强的能力；另一条修改 Harness，让已有能力发挥得更好。Google DeepMind 与伊利诺伊大学厄巴纳—香槟分校的研究团队，在 2026 年 10 月 9 日发布的论文 **《Evo²: Evolving the Evolver through Weight-Harness Co-Evolution》** 中，尝试把两条路线接起来：模型修改 Harness，Harness 的实际执行结果又反过来训练这个负责修改的模型。

在论文报告的实验中，Evo² 在三个 coding benchmark 上均获得高于比较方法的成绩，并将框架扩展到 Memory 任务。更重要的概念变化是：改进不再只保存在 Agent 的程序里，也保存在“如何改进程序”的模型参数里。[研究概述](https://www.alphaxiv.org/abs/2610.13025v1?page=1)

不过，这并不是一个不受约束、自行改写所有组成部分的系统。Evo² 的主实验固定了执行任务的模型，只训练负责演化的模型，并围绕外部评测器提供的结果进行搜索。**它研究的是如何让“改进 Agent 的过程”变得更有效，而不是证明一个模型可以无条件地持续自我升级。**

---

## 一、真正被“进化”的，是执行系统与设计系统之间的关系

理解 Evo²，首先要区分三个对象。

**Task executor** 是实际完成任务的模型。例如，在 coding 任务中，它阅读代码、调用工具、生成修改，并在 Harness 安排的流程中工作。

**Harness** 是包裹 executor 的可执行程序，负责管理提示词、工具、上下文与控制流。它不是简单的一段 system prompt，而是决定 Agent 如何行动的运行结构。

**Evolver** 则负责检查和修改 Harness。Evo² 让同一个 evolver 模型承担两个角色：提出修改的 **Proposer**，以及分析修改效果的 **Reflector**。两个角色共享参数，只使用不同的角色提示。主实验中，executor 保持不变，训练更新发生在 evolver 上。[系统构成](https://www.alphaxiv.org/abs/2610.13025v1?page=4)

可以把它比作一支工程团队：executor 是上场工作的操作员，Harness 是工作台、工具布局与操作规程，evolver 是改造生产线的工程师。Evo² 不只是让工程师重新摆放工具，还让工程师从每次改造的成败中学习，下次提出更好的方案。

这个比喻也揭示了论文最重要的边界：**生产线上的操作员没有在主实验中接受同步训练。** 因此，最终任务成绩的提升，来自被更好的 evolver 找到的 Harness，而不是 executor 参数本身变强。

研究团队的核心设想是形成一个正反馈循环：更好的 evolver 找到更好的 Harness；Harness 修改及其执行结果产生新的训练经验；这些经验再训练出更好的 evolver。系统因而拥有两种积累：一种写进可执行代码，另一种写进指导未来搜索的模型权重。[共同演化](https://www.alphaxiv.org/abs/2610.13025v1?page=2)

## 二、不是“修改一次就结束”，而是提出、评测、反思、再修改

Evo² 的 Harness 搜索被组织成一棵树。每个节点保存一份 Harness 及其评测记录，节点之间的边记录从父版本到子版本的修改。系统不是只沿着一条代码修改路线前进，而是可以从已有节点出发，探索不同分支。

一次基本循环从抽取父 Harness 开始。Proposer 首先自主选择改进方向，生成一组文件修改，得到初始候选版本。这被称为 **Type A**：模型既要判断“应该改什么”，也要负责“把修改写出来”。

候选版本随后接受任务评测。Reflector 看到的不是只有一个总分，还包括候选源代码、相对父版本的修改、成绩变化，以及相关成功和失败的执行轨迹。它需要诊断这次修改试图实现什么机制、实际发生了什么，以及下一步是否值得继续调整。

Reflector 可以选择三种动作：

- **revise**：提出进一步修改的具体指令；
- **crossover**：建议引入其他分支发现的策略；
- **keep**：保留当前版本，不再追加修改。

如果需要修改，Proposer 再以 **Type B** 模式工作：不再自行决定大方向，而是把 Reflector 的指令落实为代码。修改后的 Harness 再次接受评测。[双角色搜索](https://www.alphaxiv.org/abs/2610.13025v1?page=5)

这种设计的重要性，在于区分了两种容易混在一起的能力：**发现改进机会的能力，以及把反馈准确落实为代码的能力。**

例如，作为一般性的工程类比，“执行轨迹说明某项关键信息被过早丢弃”和“正确修改管理上下文的代码”是两个不同问题。前者属于诊断，后者属于实现。Evo² 用两个角色提示将它们拆开，却通过共享参数把经验重新汇集到同一个模型中。

Reflector 也不是以解释是否流畅来获得奖励。论文把它的质量与后续结果绑定：Proposer 按照建议修改以后，Harness 的任务表现是否真的改善。这样，漂亮但无效的分析，不应与有效诊断得到相同的训练信号。

### Crossover：借用的是机制，不是机械拼接代码

树状搜索会产生不同分支，各自可能发现互补的改进。Evo² 为此维护一个策略库，记录已评测 Harness 中的机制、观察到的效果，以及当前候选是否已经具备该机制。

Reflector 可以选择一个 donor strategy，说明如何把它整合进当前 Harness；Proposer 再根据当前源代码适配实现。生成的版本必须重新评测，不能因为策略在另一条分支有效，就默认它在这里也有效。[跨分支整合](https://www.alphaxiv.org/abs/2610.13025v1?page=5)

这更接近工程上的“借鉴成熟设计”，而不是把两份程序直接拼接起来。一个机制是否有用，取决于它与现有流程、接口及其他机制是否兼容。Evo² 将这种整合本身也纳入搜索和学习。

## 三、EvoTIDE：把修改经历变成训练数据

如果只有上述搜索循环，Evo² 仍主要是一个 Harness 优化框架。使它成为 Weight–Harness Co-Evolution 的，是名为 **EvoTIDE** 的训练流程。

EvoTIDE 先利用收集到的演化轨迹进行 supervised fine-tuning（SFT），随后在继续搜索、继续采集经验的过程中，交错训练 Proposer 与 Reflector。

这里首先遇到一个实际问题：模型生成的修改轨迹不一定格式完整。一次有用的尝试，可能在最后一步出现无效工具调用；也可能已经在输出中描述了具体文件修改，却没有提交规定格式的编辑动作。

论文使用两种恢复机制：

**Edit extraction** 从记录的推理及聊天消息中提取具体修改，转换为所需动作格式。

**Prefix continuation** 则保留已经成功应用的编辑前缀，恢复对应的中间 Harness，再让模型继续生成，以重新完成失败的后半段。

恢复出的候选仍须通过应用、启动和任务评测检查，才能进入训练数据。这里的目标不是降低有效性标准，而是避免把“前面已经完成有效工作、最后格式出错”的轨迹整体丢弃。[轨迹恢复](https://www.alphaxiv.org/abs/2610.13025v1?page=6)

### 奖励看增量，而不是只看最终高分

Evo² 以外部任务表现的变化作为主要奖励。用论文的记号简化表示，Proposer 和 Reflector 的执行奖励分别为：

$$
r^{\mathrm{exec}}_P
=
\widehat{V}(h')-\widehat{V}(h),
\qquad
r^{\mathrm{exec}}_R
=
\widehat{V}(h_1)-\widehat{V}(h_0).
$$

其中，$\widehat{V}$ 是 Harness 的平均外部评测成绩。Proposer 的修改与修改前版本比较；Reflector 的干预则与初始候选比较。选择 keep 时，版本不变，因此执行奖励为零。[奖励设计](https://www.alphaxiv.org/abs/2610.13025v1?page=6)

这意味着系统关注的是“这一步带来了多少改善”，而不只是最终版本分数多高。对一个原本很强的 Harness 做出退步修改，不会因为最终成绩仍然较高就获得正向执行奖励。

无效格式、无法应用或启动的修改、无操作编辑及无效 crossover 指令会受到惩罚。论文还设置了一项机制执行检查：对于 Reflector 干预，只有执行轨迹包含新增机制确实运行的证据，正向收益才会被计入；否则收益置零。

这能减少把偶然成绩波动归因于未运行机制的情况，但它不等于严格证明某项机制造成了全部收益。机制实际运行，是因果解释所需的一部分证据，而不是完整的因果识别。

### 为什么训练时还要冻结一个模型副本？

Proposer 和 Reflector 相互影响。如果两个角色在评测过程中同时快速改变，一个建议获得更好结果，可能是建议本身更好，也可能只是负责落实建议的模型变强了。

EvoTIDE 在每轮训练开始时冻结一个模型快照，用它提供对方角色的行为：训练 Reflector 时，冻结副本充当实施建议的 Proposer；训练 Proposer 时，冻结副本提供 Type B 所需的 Reflector 指令。当前模型的两个角色交错更新，冻结副本在本轮保持不变，下一轮再刷新。[交错训练](https://www.alphaxiv.org/abs/2610.13025v1?page=7)

可以把它理解为给一轮训练设置一个相对稳定的“搭档”，减少评估对象和配合对象同时变化带来的混淆。

训练也不是只围绕最高分 Harness 展开。论文维护覆盖不同深度、不同表现的 parent pool，既保留强候选，也保留需要修复的较弱可执行候选，并为最初的 root Harness 留出固定抽样份额。这样，模型学习的不只是锦上添花，也包括修复退步和从早期版本开始改进。

## 四、结果：三个 coding benchmark 全面领先，但收益并不均匀

主实验以 Qwen3.8-27B 作为固定 executor，采用 FP8 服务与 greedy decoding。比较方法包括 SICA、DGM、HGM 和 GEA；这些 baseline 使用未训练的基础模型作为 evolver，Evo² 则使用经 EvoTIDE 训练的 evolver。[实验设置](https://www.alphaxiv.org/abs/2610.13025v1?page=8)

论文报告的各 benchmark 最优 Harness 的 held-out 成绩如下：

| Benchmark | Evo² | 最强 baseline | 领先幅度 |
|---|---:|---:|---:|
| Polyglot，Pass@1 | 82.1% | GEA，62.6% | 19.5 个百分点 |
| SWE-bench Verified，Resolved | 48.3% | HGM，41.0% | 7.3 个百分点 |
| LiveCodeBench，Pass@1 | 58.0% | HGM，56.0% | 2.0 个百分点 |

[Coding结果](https://www.alphaxiv.org/abs/2610.13025v1?page=8)

其中，Polyglot 上的差距最明显：

<!-- Bar Chart: Polyglot：各方法演化出的 Harness 表现 -->

三个 benchmark 不能简单合并成一个“能力分数”。它们对应不同任务及评测方式，而 Evo² 的领先幅度也从 2.0 到 19.5 个百分点不等。可以说论文报告了跨任务的一致领先，但不能说它在所有任务上带来了同等幅度的跃升。

此外，主表比较的是完整系统：搜索方式和 evolver 训练状态均有差异。仅凭主表，无法把全部领先归因于权重训练。

### 单独训练 evolver，收益有多大？

论文另设对照，固定搜索程序、executor 和父 Harness，仅比较 evolver 是否经过 EvoTIDE 训练。报告结果为：

- Polyglot：61.8% → 78.0%；
- SWE-bench Verified：46.0% → 51.0%；
- LoCoMo：47.2 → 56.5；
- LongMemEval：57.1% → 67.7%。

这比主表更直接地支持“训练 evolver 有用”的判断。[权重训练对照](https://www.alphaxiv.org/abs/2610.13025v1?page=10)

不过，统计证据并非同样强。论文给出的 Polyglot 对照 $P$ 值为 $.001$，SWE-bench Verified 则为 $.086$。按常见的 $.05$ 阈值，后者尚不能据此称为统计显著。

表中还有一个小的报告不一致：Polyglot 从 61.8 到 78.0，按展示数值相减为 16.2 个百分点，而论文写作 16.3。现有正文没有解释这一差异，报道时应保留它，而不是替作者补出原因。

## 五、迁移测试：改进不只服务于原来的 benchmark

一个自动优化系统可能学到通用机制，也可能只是越来越适应搜索时见过的任务。论文通过跨 benchmark 迁移来区分这两种可能性。

研究团队将每种方法在一个 benchmark 上演化并选出的 Harness，直接放到另外两个 benchmark 上评测，不再进行演化。六个迁移方向中，Evo² 在五个方向取得最高成绩。

例如：

- SWE-bench Verified → Polyglot：72.4%；
- SWE-bench Verified → LiveCodeBench：53.0%；
- LiveCodeBench → Polyglot：74.0%；
- LiveCodeBench → SWE-bench Verified：43.0%。

唯一没有排名第一的是 Polyglot → LiveCodeBench：Evo² 为 44.0%，DGM 与 GEA 均为 45.0%。[跨任务迁移](https://www.alphaxiv.org/abs/2610.13025v1?page=9)

因此，准确的结论是“六个迁移方向中五个领先”，而不是“所有迁移测试均第一”。

迁移结果的价值在于，它表明被搜索到的 Harness 改进不完全依赖原始任务集合。但各 benchmark 仍需具备兼容的模型和工具接口；这不是一份 Harness 可以直接解决任意任务的证据。

### Memory 任务上的另一组检验

研究团队还将框架应用于 Memory Harness，在 LoCoMo 上进行演化，并把同一 Harness 直接迁移到 LongMemEval-S。

在 LoCoMo 上，Evo² 的 held-out F1 为 60.4，最强 baseline HGM 为 56.2。在未参与演化及选择的 LongMemEval-S 上，Evo² 的准确率为 71.5%，HGM 为 64.4%。论文还报告，各次 Evo² 搜索对应的 LongMemEval 结果介于 67.9% 与 73.9% 之间。[Memory结果](https://www.alphaxiv.org/abs/2610.13025v1?page=9)[Memory设置](https://www.alphaxiv.org/abs/2610.13025v1?page=10)

这支持的是同一套演化方法可以应用到 coding 之外，以及在一个 Memory 数据集上形成的 Harness 能迁移到另一个 Memory 数据集。它不意味着 coding Harness 已经无需适配地变成 Memory 系统：论文明确调整了可编辑 Harness 与任务 evaluator。

## 六、固定权重也能改进，但不能把 baseline 当成“进化前”

论文还用 GPT-5-mini 和 Claude Haiku 4.5 进行 proprietary-model 实验。在这部分，模型同时承担 executor、Proposer 和 Reflector，权重始终固定，因此测试的是双角色反思与 crossover 搜索，而不是完整的权重共同演化。

在一个包含 60 个任务的 SWE-bench Verified 子集上，结果为：

| 模型 | Evo² | 最强 baseline |
|---|---:|---:|
| GPT-5-mini | 48.3% | 24.4% |
| Claude Haiku 4.5 | 47.8% | 45.0% |

[固定权重实验](https://www.alphaxiv.org/abs/2610.13025v1?page=9)

GPT-5-mini 的差距很大，但其中的 24.4% 是 SICA 搜索后的结果，**不是论文表格明确标出的原始、未演化 Agent 成绩**。因此，严谨的表达是“Evo² 达到 48.3%，最强 baseline 为 24.4%”，不能直接改写为“同一个原始 Agent 从 24.4% 进化到 48.3%”。

这里还存在一个具体的选择规则差异：各 baseline 评测其排名最高的 Harness，Evo² 则报告两个最高排名 Harness 中结果更好的一个。论文进行了三次独立搜索并取平均，但这种最终选择机会的不对称，仍会影响对成绩差距的解释。

固定权重实验说明，Harness 搜索本身就能产生收益；它不能单独证明训练 evolver 所带来的增益。两项证据应分别看待。

## 七、“更省推理”不等于“整个研发过程更便宜”

论文另一个值得关注的结果是，最终 Harness 的任务表现提升，没有依赖更多部署期推理消耗。

在 LiveCodeBench 上，Evo² 的 Harness 平均每任务使用约 3.6K completion tokens、10.2 次 LLM 调用；HGM 和 DGM 使用约 6.6K—6.9K tokens、26—37 次调用，却获得较低准确率。在 Polyglot 上，Evo² 的 champion 相比未演化 Harness，也将每任务调用次数从 43 次降到 36 次，tokens 从约 4.0K 降到 3.6K。[推理成本](https://www.alphaxiv.org/abs/2610.13025v1?page=10)

这些数据支持一个重要判断：更好的 Harness 有时能让模型少做无效工作，而不是通过不断增加调用来换取成绩。

但成本必须分账。**最终 Harness 的推理成本**，不同于**找到它所需的搜索、任务评测、SFT 和 reinforcement learning 成本**。论文正文给出了前者的比较，却没有提供足以核算完整共同演化流程总成本的明细。

这类似于自动化设计找到了一台更省电的机器：机器运行更节能，不代表设计和试制过程也更便宜。要判断 Evo² 的实际经济收益，还需要知道搜索与训练投入，以及最终 Harness 会被重复使用多少次。

## 八、这项工作的真正推进，以及尚未回答的问题

Evo² 最有价值的推进，不是笼统地展示“Agent 会自我修改”，而是把修改过程中的经验变成训练 evolver 的材料。

一次失败编辑、一条有效诊断、一个可迁移策略，不再只属于某个 Harness 分支。它们可以进入共享模型参数，影响后续面对新 Harness 时的修改方式。研究由此将关注点从“如何找到一个更好的 Agent”，进一步移向“如何训练出一个更会改进 Agent 的模型”。

但论文提供的证据也有清晰边界。

首先，它依赖外部 evaluator。系统能自动提出和训练，并不意味着可以自动产生可靠的正确性标准。对于结果难以验证的任务，奖励如何定义、如何避免针对指标进行狭窄优化，仍是关键问题。

其次，主结果展示的是已探索预算内的收益，没有证明收益能够无限持续。完整迭代成本、不同随机条件下的稳定性，以及单独训练 Proposer 或 Reflector 与共享训练的差异，在现有正文中也没有得到足够细致的量化拆解。

最后，修改 Harness 会改变提示词、工具使用和控制流，而论文评测主要聚焦任务成绩及执行有效性。更高的 benchmark 分数不能替代权限控制、敏感信息处理和安全行为的专门测试。

这些问题并不抹去论文的贡献，而是界定了它目前证明到哪里：**在可评测任务上，Harness 搜索能为 evolver 提供有效训练经验；训练后的 evolver 能找到更强、并具有一定迁移性的 Harness。**

Evo² 所呈现的方向，是让 Agent 系统拥有两种记忆：代码记住已经找到的工作方法，模型权重记住寻找这些方法的经验。若这种经验能在更多任务、更长迭代周期和更透明的成本条件下保持有效，Agent 的改进过程就可能从反复试错，进一步走向可以训练、复用和积累的工程能力。

---

## 论文地址与引用

**论文：** *Evo²: Evolving the Evolver through Weight-Harness Co-Evolution*  
**作者：** Chejian Xu、Shujian Zhang、Wenxuan Zhou、John Lambert、Beck Chen、Bo Li、Andrew Hard、Rajiv Mathews  
**机构：** Google DeepMind；University of Illinois, Urbana-Champaign  
**版本：** arXiv:2610.13025v1，2026 年 10 月 9 日

- **arXiv：** 2610.13025
- **PDF：** 2610.13025
- **alphaXiv：** 2610.13025

**建议引用格式：**

Xu, C., Zhang, S., Zhou, W., Lambert, J., Chen, B., Li, B., Hard, A., & Mathews, R. (2026). *Evo²: Evolving the Evolver through Weight-Harness Co-Evolution*. arXiv preprint arXiv:2610.13025.

本文依据论文 v1 正文及其表格撰写；对实验设计、证据强度和应用边界的分析为报道中的解读，不是作者发言。