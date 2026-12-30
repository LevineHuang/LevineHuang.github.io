---
title: "从“存档轨迹”到“沉淀技能”：SKILLRL试图让LLM Agent把失败也变成可复用经验"
date: 2026-09-15
draft: true
author: LevineHuang
---

# 从“存档轨迹”到“沉淀技能”：SKILLRL试图让LLM Agent把失败也变成可复用经验

当一个人第一次学会在陌生厨房里煮蛋，真正留下来的通常不是“先向左走三步、打开第二个柜门”的完整录像，而是几条更抽象的经验：**先找到食材，再使用加热设备；确认状态变化后，立即把物品放到目标位置。**

最新预印本研究 **SKILLRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning**，试图把这种“从经历中抽取做事方法”的能力带给大语言模型（LLM）Agent。论文提出，许多现有 Agent 的 Memory 机制更像一个不断堆积的“行动录像仓库”：它们保存过往轨迹，却未必能把长、杂、充满试探与回退步骤的轨迹，压缩为能跨任务调用的 Skill。SKILLRL 的核心主张是：**经验的价值不在于完整复述，而在于形成高密度、可检索、可迭代的行动原则。** [Introduction](https://www.alphaxiv.org/abs/2602.08234?page=1)

论文作者来自北卡罗来纳大学教堂山分校、加州大学圣迭戈分校、NEC Laboratories America、加州大学伯克利分校和加州大学圣克鲁兹分校等机构。其团队以 Qwen2.5-7B-Instruct 为基础模型、OpenAI o3 为教师模型，在 ALFWorld、WebShop 及七项搜索增强问答任务上进行训练与评估。论文报告称，SKILLRL 在 ALFWorld 上达到 **89.9%** 平均成功率，在 WebShop 上达到 **72.7%**，并在搜索增强问答任务上取得 **47.1%** 平均分。[Main Results](https://www.alphaxiv.org/abs/2602.08234?page=5)

---

## Agent为什么需要“技能库”，而不只是“记忆库”？

LLM Agent 的一个基本困境是：它们可以在单次任务里做出复杂推理、调用工具、浏览网页或操纵环境，但每次任务结束后，获得的经验往往难以真正转化为下一次任务的能力。

传统做法通常把成功轨迹、失败轨迹或反思文本写入外部 Memory。在下一次相似任务中，系统检索相关内容，将其塞进 Prompt，作为 few-shot 示例或参考。这种方法直观，但有一个类似“把监控录像当操作手册”的问题：

- 一段完整轨迹包含大量环境观察、无关尝试、重复搜索和临时回退；
- 成功轨迹未必解释“为什么成功”；
- 失败轨迹更可能带来噪声，甚至让模型模仿错误的行动序列；
- 随着 Memory 增长，Prompt 会越来越长，检索和推理负担也会随之增加。

论文将这一问题概括为：原始轨迹中混杂了冗余和噪声，模型难以从中提炼真正关键的决策信息；仅靠压缩轨迹或检索旧解法，仍可能停留在“模仿过去答案”的层面。[Motivation](https://www.alphaxiv.org/abs/2602.08234?page=1)

这也是 SKILLRL 与 [Mem0](https://www.alphaxiv.org/abs/2504.19413)、[Memp](https://www.alphaxiv.org/abs/2508.06433)、[SimpleMem](https://www.alphaxiv.org/abs/2601.02553) 等 Memory 路线的主要分野之一。它不把 Memory 主要视为“历史记录”，而是将其重构为一个 **SKILLBANK**：里面存放的不是具体某次任务的完整过程，而是从大量成功与失败经验中提炼出的、包含“名称—原则—适用条件”的行动知识。

例如，在 ALFWorld 家务任务中，一项通用 Skill 可以是：

> “在未完成目标且仍有未探索区域时，对每个合理表面或容器只搜索一次，并优先探索未访问位置。”

对于 WebShop 网购任务，Skill 则可能是：

> “在确认商品大致匹配后，先选择精确的尺寸和颜色组合，再检查该 Variant 的实际价格。”

前者像是“系统性搜查”的通用行动准则，后者则是电商环境中专门避免“标价很低、选中规格后价格变化”的经验规则。论文在附录中给出的 Skill 样例，确实包含了“先验证、后购买”“Variant 价格检查”“避免重复搜索”等可执行规则。[WebShop Skills](https://www.alphaxiv.org/abs/2602.08234?page=16)

---

## SKILLRL的三段式机制：蒸馏、检索与递归进化

SKILLRL 的整体流程可以拆为三个环节：**从轨迹蒸馏 Skill、按层级组织 Skill、在强化学习中递归更新 Skill。**

```mermaid
flowchart LR
    A[Base Agent 与环境交互] --> B[收集成功与失败轨迹]
    B --> C[教师模型蒸馏]
    C --> D[通用 Skill]
    C --> E[任务专属 Skill]
    D --> F[SKILLBANK]
    E --> F
    F --> G[Cold-start SFT]
    G --> H[GRPO 强化学习]
    H --> I[验证集失败分析]
    I --> J[新增或修订 Skill]
    J --> F
```

### 1. 不只保留成功：把失败压缩成“反事实教训”

SKILLRL 的第一步，是让基础 Agent 在环境中 rollout，同时保存成功与失败轨迹。与只收藏“正确答案”的方法不同，作者认为失败轨迹能揭示成功案例难以提供的信息：决策究竟在哪一步偏离了正确路径、错误的前提是什么、应该采取什么替代动作，以及未来如何避免同类失误。[Skill Distillation](https://www.alphaxiv.org/abs/2602.08234?page=3)

不过，论文没有把失败的原始过程直接送回 Agent，而是让教师模型将其归纳为简洁的 failure lesson。也就是说，系统试图把“我在三个柜门之间来回打开、忘了先拿鸡蛋就去微波炉”的长轨迹，变为“目标物品尚未获取时，不应先访问状态改变设备”这样的规则。

这种处理方式有明显的工程直觉：把失败从“错误示例”转变为“错误边界说明”。它类似于飞行员训练中的事故复盘——真正有价值的不是逐秒播放事故录像，而是指出“在何种条件下不能执行某个动作，以及必须先满足什么前提”。

### 2. 两层SKILLBANK：通用策略与任务专属诀窍

作者将 SKILLBANK 分为两个层级：

- **General Skills**：跨任务类型都适用的策略，例如系统化探索、目标跟踪、状态确认、避免循环；
- **Task-Specific Skills**：特定任务类别的操作知识，例如 ALFWorld 中“先获取物品再加热”，或 WebShop 中“先选择 Variant 再核对价格”。

在推理阶段，所有通用 Skill 都会被加入上下文；任务专属 Skill 则根据任务描述与 Skill 的语义相似度，取 Top-$K$ 结果。论文实验设定中，$K=6$。[Skill Retrieval](https://www.alphaxiv.org/abs/2602.08234?page=3)

这种层级化设计的关键，是让 Agent 同时拥有“行为常识”和“场景窍门”。如果把 Agent 比作新入职员工，那么 General Skills 相当于“先确认任务目标、检查前置条件、避免无效重复”的职业规范；Task-Specific Skills 则更接近“这个系统里的报销单必须先填部门代码”“这个网页必须先选型号才会显示实际价格”的本地经验。

作者报告，Skill 蒸馏可相较原始轨迹实现约 **10—20 倍 token 压缩**；在实际 Prompt 长度评测中，SKILLRL 的平均上下文小于 1,300 tokens，而原始 Memory 基线平均约为 1,450 tokens，约减少 **10.3%**。[Skill Compression](https://www.alphaxiv.org/abs/2602.08234?page=4) [Context Efficiency](https://www.alphaxiv.org/abs/2602.08234?page=7)

这里需要注意两层数字的含义并不相同：10—20 倍是作者对“Skill 相比原始轨迹”的压缩描述；10.3% 则是特定实验条件下最终 Prompt 长度的平均降幅。后者更能反映端到端推理时实际可见的上下文节省。

### 3. Skill不能只给模型看，还要先教会它“怎么用”

SKILLRL 的第三个要点，是 **Cold-start SFT**。论文指出，直接把 Skill 放进 Prompt，并不等于基础模型自然会使用它。模型可能忽略规则、机械复述规则，或无法把抽象原则映射到当前行动。

因此，作者先让教师模型生成带有 Skill 引用的推理与行动轨迹，再对基础模型进行 supervised fine-tuning。此后，经过 SFT 的模型才进入以 [DeepSeekMath](https://www.alphaxiv.org/abs/2402.03300) 中提出的 GRPO 思路为基础的强化学习阶段。论文使用的核心思想是：对同一任务采样一组候选轨迹，以组内相对回报构造优势项，再推动策略倾向于成功轨迹。[Cold Start](https://www.alphaxiv.org/abs/2602.08234?page=4)

在消融实验中，移除 Cold-start SFT 后，ALFWorld 成功率从 89.9% 降至 65.2%，WebShop 从 72.7% 降至 46.5%。按论文的实验结果看，这一阶段不是锦上添花，而是 Skill 能否被策略真正“内化为行动习惯”的关键桥梁。[Ablations](https://www.alphaxiv.org/abs/2602.08234?page=7)

### 4. 递归进化：让失败驱动SKILLBANK扩容

SKILLRL 最具“自我进化”色彩的部分，是在训练过程中持续分析验证集失败案例。当某一任务类别的成功率低于阈值 $\delta$ 时，系统收集这一类别的失败轨迹，经教师模型分析后新增 Skill 或修订旧 Skill。论文的设置中，验证每 5 个训练 step 进行一次，更新阈值为 0.4。[Hyperparameters](https://www.alphaxiv.org/abs/2602.08234?page=14)

作者报告，ALFWorld 实验的初始 Skill 库有 55 条 Skill，其中包括 12 条通用 Skill 和 43 条任务专属 Skill；训练至第 150 step 时，Skill 总数增长至 100 条，其中任务专属 Skill 从 43 条增至 80 条，通用 Skill 从 12 条增至 20 条。[Skill Growth](https://www.alphaxiv.org/abs/2602.08234?page=7)

这可以理解为一种“带复盘机制的训练手册”：不是一开始就写完一本操作指南，而是在 Agent 每遇到一类稳定失败时，补充或修订相应条目。论文的贡献不只在于有一个 Memory 库，而在于试图让这个库与策略模型同步更新。

---

## 结果如何：在两类交互环境中超过对照方法

论文主要报告了两组 Agent 环境实验：ALFWorld 的文本化家务操作，以及 WebShop 的网页购物任务。

在 ALFWorld 上，SKILLRL 的总体成功率为 **89.9%**；在 WebShop 上，平均得分为 **85.2**，平均成功率为 **72.7%**。作为比较，作者列出的 vanilla GRPO 在两个环境上的对应结果为 **77.6%** 与 **66.1%**；SimpleMem+GRPO 为 **62.5%** 与 **46.9%**。[Performance Table](https://www.alphaxiv.org/abs/2602.08234?page=6)

<!-- Bar Chart: ALFWorld平均成功率对比 -->

从同一张实验表中，SKILLRL 的优势并非均匀分布。在 ALFWorld 的复杂子任务中，SKILLRL 在 Cool 和 Pick2 任务上的成功率分别为 **95.5%** 和 **87.5%**，而 GRPO 分别为 **72.5%** 和 **64.7%**。论文将这些任务视为更依赖多步规划与状态跟踪的场景。[ALFWorld Results](https://www.alphaxiv.org/abs/2602.08234?page=6) [ALFWorld Results](https://www.alphaxiv.org/abs/2602.08234?page=6)

在搜索增强问答上，SKILLRL 在 NQ、TriviaQA、PopQA、HotpotQA、2Wiki、MuSiQue 和 Bamboogle 七项任务上的平均结果是 **47.1%**。其中，Bamboogle 为 **73.8%**，明显高于表中 EvolveR 的 **54.4%** 和 Search-R1 的 **36.8%**。[Search QA Results](https://www.alphaxiv.org/abs/2602.08234?page=7) [Search QA Results](https://www.alphaxiv.org/abs/2602.08234?page=7)

这些结果支持了论文的一个中心判断：当任务不是“一步问答”，而是涉及搜索、约束核验、状态变化、跨步骤规划时，Skill 的作用不只是补充信息，而是为 Agent 提供一种更稳定的行动结构。

---

## 消融实验揭示：真正重要的不是“存了多少”，而是“怎么抽象、怎么使用、怎么更新”

论文的消融实验尤其值得关注，因为它将 SKILLRL 的增益拆解为几个相对独立的因素：

| 配置 | ALFWorld | WebShop | 说明 |
|---|---:|---:|---|
| SKILLRL 完整方法 | 89.9% | 72.7% | 完整的层级 Skill、Cold-start SFT 与动态进化机制。[Ablation Table](https://www.alphaxiv.org/abs/2602.08234?page=7) |
| 去除层级结构 | 76.8% | 61.4% | 只保留任务专属 Skill，性能显著下降。[Ablation Table](https://www.alphaxiv.org/abs/2602.08234?page=7) |
| 用原始轨迹替代 Skill 库 | 61.7% | 50.2% | 支持“抽象 Skill 优于直接塞入原始经验”的论点。[Ablation Table](https://www.alphaxiv.org/abs/2602.08234?page=7) |
| 去除 Cold-start SFT | 65.2% | 46.5% | 表明模型需要被显式教会如何调用与执行 Skill。[Ablation Table](https://www.alphaxiv.org/abs/2602.08234?page=7) |
| 去除动态进化 | 84.4% | 70.3% | 递归更新带来额外收益，但幅度低于 Skill 抽象与 SFT。[Ablation Table](https://www.alphaxiv.org/abs/2602.08234?page=7) |

这张表给出了比“总体最好成绩”更具体的信号。

首先，直接把原始轨迹作为上下文替代品时，ALFWorld 从 89.9% 降至 61.7%。这意味着论文的主要收益并不只是“模型看到了更多过去经验”，而更可能来自经验的**表示形式改变**：从故事化、时间序列化的行动记录，变为规则化、条件化的行为知识。

其次，移除 Cold-start SFT 的影响甚至比取消动态进化更大。这说明对 Agent 来说，“有 Skill”与“会用 Skill”是两件不同的事。一个系统即使拥有完善的操作指南，如果执行者没有受过如何阅读、如何在实时场景中调用指南的训练，指南本身未必能带来预期增益。

最后，动态进化的提升相对较小但稳定：ALFWorld 增加 5.5 个百分点、WebShop 增加 2.4 个百分点。这也使得论文的叙事更具层次：**Skill abstraction 和 Skill utilization 是基础能力，recursive evolution 是后续强化机制。**

---

## 论文的重要性：把Agent学习的单位，从“轨迹”推进到“程序性知识”

SKILLRL 的价值不在于发明了“让模型记忆过去”这一方向，而在于它明确提出了一个更细的学习单位：**Skill 不是一段经验，也不是一个固定提示词，而是带有适用条件的程序性知识。**

这与近年来 Agent 研究中的一个共同趋势相呼应。无论是 [Search-R1](https://www.alphaxiv.org/abs/2503.09516)、[ZeroSearch](https://www.alphaxiv.org/abs/2505.04588) 所代表的搜索能力强化，还是 [MemRL](https://www.alphaxiv.org/abs/2601.03192)、[EvolveR](https://www.alphaxiv.org/abs/2510.16079) 所代表的自演化 Memory 路线，问题都在从“如何让模型完成一次任务”转向“如何让它在连续任务中积累可迁移的能力”。

SKILLRL 给出的回答是：应当把经验从 episodic memory——“某次我做了什么”——推进为更接近 procedural memory 的形式——“遇到什么条件时，应采用什么策略”。

如果这一方向成立，未来的 Agent 训练可能不再主要依赖越来越长的 Context Window 或越来越庞大的轨迹库，而会更加重视以下问题：

1. **Skill 的粒度如何确定？**  
   太宽泛的 Skill 缺乏可操作性，太细的 Skill 又可能退化为重新存储轨迹。

2. **Skill 是否能跨环境迁移？**  
   论文中的 ALFWorld 与 WebShop 都是结构化评测环境。真正困难的问题是：一个在模拟家务、网页购物中学习到的“目标拆解”“条件核验”“失败恢复”原则，能否稳定迁移到真实浏览器、企业流程或开放网络任务？

3. **SkillBANK 如何避免膨胀和矛盾？**  
   论文展示了 Skill 数从 55 增至 100，但更长期的递归更新会带来重复、冲突、过时规则乃至错误归纳。如何让 Skill 库像软件代码库一样具备版本控制、冲突检测、合并与淘汰机制，将成为后续系统必须面对的问题。

4. **教师模型是否成为能力上限的一部分？**  
   SKILLRL 使用 o3 进行 Skill 蒸馏和合成 SFT 数据生成。因而，最终性能的一部分很可能依赖教师模型识别失败模式、提炼规则和生成演示轨迹的质量。论文验证了完整 pipeline 的有效性，但尚未充分分离“递归 Skill 机制本身”的收益与“高能力教师模型提供的数据质量”的收益。

---

## 需要审慎解读的地方：强结果不等于已解决开放世界Agent学习

这项研究的结果具有吸引力，但其证据范围也相当明确。

其一，核心实验集中在 ALFWorld、WebShop 和固定的搜索问答基准。这些环境虽具挑战性，却仍具备可控任务格式、清晰奖励信号和较稳定的动作空间。论文使用的训练奖励在交互环境中为二元任务成功信号，即 $R_i \in \{0,1\}$。[Policy Optimization](https://www.alphaxiv.org/abs/2602.08234?page=4) 在更开放、更模糊、难以自动验证的真实工作流中，Skill 发现和失败归因会困难得多。

其二，论文声称动态进化能避免局部最优并提高性能上限，但当前证据主要来自有限步数内的训练曲线。作者报告，在 ALFWorld 验证集上，带有 Skill evolution 的版本在 60 个训练 step 内超过 80% 成功率，而不带演化的基线约在 90 个 step 才达到更低峰值。[Evolution Dynamics](https://www.alphaxiv.org/abs/2602.08234?page=8) 这支持“更快收敛”的观察，但并不能直接证明系统在长期开放式学习中不会形成冗余或错误的规则累积。

其三，研究的完整训练成本并不低。论文称，每个实验约需 30 小时墙钟时间，包括 3 小时轨迹收集、0.5 小时 Skill 蒸馏、2 小时 Cold-start SFT 与 24 小时 RL 训练，计算资源为 8 张 NVIDIA H100 80GB GPU。[Compute Resources](https://www.alphaxiv.org/abs/2602.08234?page=14) 这意味着“更高效的推理上下文”与“更低成本的端到端训练”不是同一件事：SKILLRL 在推理时减少了 Prompt 负担，但训练阶段依然是一个资源密集型 pipeline。

---

## 结语：Agent真正需要的，可能不是更长的回忆，而是更好的复盘能力

SKILLRL 试图解决的，是 Agent 长期学习中的一个核心错位：系统保存的往往是“发生过什么”，而真正应该传递的是“下次怎样做得更好”。

它将成功经验转化为可复用策略，也将失败经验转化为带边界条件的反面规则；它让 Skill 不仅能被检索，还通过 Cold-start SFT 进入策略学习；它再让验证失败反过来驱动 SkillBANK 更新。这个闭环可以概括为：

> **经历产生规则，规则指导行动，行动暴露新失败，新失败再改写规则。**

对 LLM Agent 而言，这比单纯扩大 Memory 更接近一种“可训练的复盘机制”。它未必已经解决开放世界中的持续学习问题，但至少清晰地提出了一个值得进一步验证的方向：未来更强的 Agent，或许不只是拥有更长的上下文和更多的历史记录，而是能够将经历转写成越来越精炼、越来越可靠的行动技能。

---

**论文地址：** 2602.08234  

**引用：** Peng Xia, Jianwen Chen, Hanyang Wang, Jiaqi Liu, Kaide Zeng, Yu Wang, Siwei Han, Yiyang Zhou, Xujiang Zhao, Haifeng Chen, Zeyu Zheng, Cihang Xie, Cihang Xie, Huaxiu Yao. *SKILLRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning*. arXiv:2602.08234, 2026.