---
title: "经验如何变成能力：Experience-Driven Agent Skill Evolution 的四代演化"
date: 2026-09-14
draft: true
author: LevineHuang
---

# 经验如何变成能力：Experience-Driven Agent Skill Evolution 的四代演化

*2026 年 9 月*

---

## 引言

1999 年，Sutton、Precup 和 Singh 在 *Between MDPs and semi-MDPs* 里提出 **options**：把一段可复用的行为序列连同它的启动条件和终止条件打包成一个可调用的对象。二十多年后，这个思想在大模型 Agent 身上以一种出人意料的朴素形式复活了——不是策略网络，而是一个文件夹，里面放着一份 Markdown 文档、几个脚本、一段说明"什么时候该用我"的 frontmatter。2023 年的 Voyager 把它叫做 skill library，2025 年 10 月 Anthropic 把它规范化为 `SKILL.md`，到 2026 年，它已经是 Agent 领域最活跃的一条研究线。

本文讨论的核心概念是：

> **Experience-Driven Agent Skill Evolution**：在不更新模型参数的前提下，通过反复执行任务、分析成功与失败的执行轨迹（trajectory），自动地发现、撰写与修订一组模块化的 Skill 文档，使 Agent 在同类任务上的表现随迭代单调改进。

它和几个相邻概念的边界值得先划清楚。**它不是 prompt 优化**：GEPA 这类方法优化的是喂给模型的那段指令本身，而 Skill 是一个有名字、有触发条件、可被独立检索和复用的文件系统模块，粒度和生命周期都不同。**它不是 memory**：ReasoningBank、Mem0 这类系统存的是"发生过什么"（情景性、按需检索），Skill 存的是"该怎么做"（程序性、条件触发）。**它不是微调**：全过程零参数更新，产出物是可审计、可 diff、可跨模型搬运的纯文本。**它也不是 Harness 优化**：AutoHarness、Meta-Harness、HarnessX 那条线动的是 Agent 系统的脚手架（工具集、工作流、上下文管理），而 Skill evolution 通常把 Harness 固定住，只动 Skill 这一层。

本文不覆盖三个相邻方向：Skill 的检索与路由（SkillRet、SkillRouter 那一支）、Skill 生态的安全与供应链治理（`SoK: Agentic Skills` 记录了 ClawHavoc 事件中近 1,200 个恶意 Skill 渗透进某主流 Agent 市场的案例，值得单开一篇）、以及把 Skill 用 RL 内化回模型参数的路线（SkillRL、Skill0）。理由是这三者各自的问题结构和本文主线正交——本文只问一件事：**经验应该被沉淀到哪一层，以什么形式保存**。

这个问题就是全文的隐藏主线。你会看到四代方法沿着同一个方向在往上爬：从保留轨迹，到保留技能，到保留"关于技能的知识"，再到把"策展能力"本身学进参数。

---

## 一、把问题拆开：经验驱动的技能进化有四个子问题

在看具体系统之前，先建立一个坐标系。几乎所有现有框架都共享同一个外层循环——**rollout → 分析 → 提议修改 → 验收**——差异集中在四个位置：

**S1｜提议什么（What to propose）**
从轨迹里能提取出什么样的修改信号？是只看失败（failure-driven），还是成功与失败并重？是让一个 Proposer 串行地读轨迹，还是派一队 sub-agent 并行分析？

**S2｜怎么改（How to edit）**
是整篇重写，还是有界的增量编辑（add / delete / replace）？一次改一个 Skill，还是一次改一批？编辑的顺序会不会影响最终结果？

**S3｜怎么验收（How to gate）**
接受一次修改的标准是什么？held-out 验证集分数严格提升？还是靠后续任务的表现做延迟评估？被拒绝的修改去了哪里？

**S4｜学到的东西存哪（Where knowledge lives）**
这是最容易被忽略、也是本文认为最关键的一维。优化过程中产生的诊断、根因分析、失败模式识别——这些"关于技能的知识"，在迭代之间被保留了吗？还是每一轮都散落在优化历史里，下一轮重新推导一遍？

前三个子问题是 2026 年上半年的主战场，第四个子问题定义了下半年的新前沿。下面按代际推进。

---

## 二、第一代：Skill 作为可读文档

**Skill 的规范化形态**是这一切的起点。2025 年 10 月，Anthropic 在 *Equipping agents for the real world with agent skills* 中把 Skill 定义为一个文件系统目录：一份 `SKILL.md` 承载完整的程序性指令与适用条件，YAML frontmatter 里放一个唯一的 name 和一句"何时使用"的描述，旁边可以挂脚本和其他资源。

机制上最关键的设计是 **progressive disclosure**：Agent 平时只加载 frontmatter 那一两行描述，判断相关时才读入全文。这让一个 Skill 库可以做得很大而不撑爆上下文。`SoK: Agentic Skills`（[Jiang et al. 2026](https://arxiv.org/abs/2602.20867)）把这条路径归纳为七种设计模式中的 P1（metadata-driven progressive disclosure），并把它与 P2（code-as-skill，代表系统是 Voyager、CodeAct、SWE-agent）区分开——前者是自然语言 + 元数据，后者是可执行代码，确定性更强但需要沙箱、对 API 变更更脆。

这套格式迅速成为社区事实标准。后续几乎所有 Skill evolution 工作——SkillOS、Trace2Skill、WikiSkill——都直接沿用 `SKILL.md` 的形态，只在研究设置上做简化（SkillOS 把每个 Skill 简化成单个 Markdown 文件）。

代价是显而易见的：这一代 Skill 全靠手写。[Li et al. 2026](https://arxiv.org/abs/2602.12670)（SkillsBench）、[Liang et al. 2026](https://arxiv.org/abs/2603.04448)（SkillNet）都指出，手工撰写要求作者预先想清楚 Agent 会需要哪些程序性知识——而这恰恰是最难预判的部分。更麻烦的是，`SoK` 综述给出的 benchmark 证据显示：**精心策展的 Skill 能显著提升 Agent 成功率，而自动生成的低质量 Skill 反而会拉低它**。质量不是锦上添花，是生死线。

这就是自动化的动机：如果 Skill 是 Agent 的适应层，那它应该被"训练"出来，而不是被"写"出来。

---

## 三、第二代：Skill 作为可优化的文本参数

2026 年 3 至 5 月密集出现的三个框架——EvoSkill、Trace2Skill、SkillOpt——共享一个隐喻：**把 Skill 文档当作参数，把轨迹分析当作梯度，把验证集当作损失函数**。它们在 S1/S2/S3 上给出了三种不同答案。

### EvoSkill：失败驱动 + Pareto 前沿

**EvoSkill 用失败分析来驱动 Skill 的发现与精炼。** 出自 [Alzubi et al. 2026](https://arxiv.org/abs/2603.02766)（Sentient / Virginia Tech，2026 年 3 月）。

机制上，它由三个协作的 LLM Agent 构成：Executor 跑任务，Proposer 诊断失败并生成高层次的 Skill 提议，Skill-Builder 把提议物化成带触发元数据和辅助脚本的结构化 Skill 目录。系统维护一个 Agent program 的 **Pareto 前沿**，每轮从前沿上选一个程序、收集其失败、基于文本反馈和历史数据生成提议、构建候选 Skill，只有在 held-out 验证集上带来提升的才被保留。

作者强调的是抽象层级的选择：不直接优化 prompt 或代码，而是优化"Skill"这个中间层。报告的结果包括 OfficeQA 上最多 +7.3 个百分点的 exact-match 提升、SealQA 上 +12.1 个百分点，以及一个更有意思的发现——在 SealQA 上发现的 Skill 能零样本迁移并改善 BrowseComp 上的表现。

它在 S4 上的做法是"累积一份历史提议及其评估结果的清单"（这也是 WikiSkill 对它的归类）。这份清单是流水账式的：记录了做过什么、结果如何，但没有对这些记录做二次整理和归纳。当迭代轮数增加、失败模式开始交叉时，Proposer 面对的是一堆未经消化的历史条目。

### Trace2Skill：并行 patch 提议与层次归并

**Trace2Skill 反对"顺序编辑"这个默认假设。** 出自 [Ni et al. 2026](https://arxiv.org/abs/2603.25158)（阿里，2026 年 3 月首版，6 月更新至 v5）。

它的论点很锋利：现有方法要么把 trajectory-local 的教训存起来等待检索（知识被打散在一个巨大的 memory 集合里），要么随着新轨迹到来串行地编辑 Skill——而串行编辑意味着**后面的 Skill 内容依赖于前面更新的顺序**。人类专家不是这么工作的；专家会先广泛阅读一批案例，抽象出反复出现的模式，然后写一份紧凑的、跨案例可复用的流程。

机制是三阶段流水线：(1) 冻结 Agent 跑出一批带标注的成功/失败轨迹；(2) 派出并行的分析 sub-agent 提议 trajectory 级别的 skill patch——错误分析员 $\mathcal{A}^-$ 检查失败轨迹、对照 ground truth、验证修复方案，成功分析员 $\mathcal{A}^+$ 从成功执行中提炼可复用模式；(3) 把所有 patch 层次化地归并进一份统一、无冲突的 Skill 目录。

形式上，如果记轨迹池为 $\mathcal{T}$，patch 提议是一个 many-to-one 的归纳过程：

$$
s^{*} \leftarrow \mathrm{Merge}\Big(\{\,p_i \mid p_i \sim \mathcal{A}^{\pm}(\tau_i),\ \tau_i \in \mathcal{T}\,\}\Big)
$$

而不是 $s_{k} \leftarrow \mathrm{Edit}(s_{k-1}, \tau_k)$ 那样的链式递推。这一步换掉的正是顺序依赖。

结果相当惊人：Qwen3.5-35B 在自己的轨迹上进化出的 Skill，让 Qwen3.5-122B 在 WikiTableQuestions 上提升了最多 57.65 个绝对百分点。作者还报告 Trace2Skill 优于顺序 Skill 编辑和 ReasoningBank 式的检索型记忆，并把反复出现的失败与绕行方案压缩成 SoP（标准作业程序）。

一个作者自己点出的结论值得记住：**patch 的价值是组合性的**——整体聚合多个相互作用的 patch，效果优于挑选单个"最佳" patch。这意味着 Skill 优化不是一个可以贪心分解的问题。但并行归并也付出了代价：它把"一次进化"做成了一个重量级的批处理，而不是可以随新轨迹持续滴灌的在线过程。

### SkillOpt：把深度学习优化器的整套语汇搬进文本空间

**SkillOpt 最彻底地把 Skill 优化形式化为一个受控的优化循环。** 出自 [Yang et al. 2026](https://arxiv.org/abs/2605.23904)（2026 年 5 月）。

它的类比是逐项对应的：Skill 文档 ↔ 参数，轨迹导出的编辑方向 ↔ 梯度，编辑预算 ↔ 学习率，held-out 选择集 ↔ 验证集。具体地说，目标模型带着当前 Skill 执行任务，一个更强的 frontier optimizer 模型把轨迹批次转换成有界的 add / delete / replace 结构化编辑，候选 Skill 在 held-out 集上评估，**只有严格提升才被接受**。

三个机制细节撑起了"受控"这个词：

- **文本学习率预算**：限制单次编辑的语义跳跃幅度，避免大步长导致的不稳定更新；
- **rejected-edit buffer**：被拒绝的编辑不是丢弃，而是作为负反馈进入后续优化步骤，防止系统重复提出同样无效或有害的建议；
- **epoch-wise slow/meta update**：以 epoch 为粒度做一次慢速的元更新。

论文报告的覆盖面是这批工作里最广的：六个 benchmark、七个目标模型、三种执行 harness（直接对话、Codex、Claude Code），在全部 52 个 (model, benchmark, harness) 组合上取得最佳或并列最佳，且部署时不增加任何推理期的额外模型调用。

不过"最佳或并列最佳"这个表述本身需要小心解读——并列最佳在统计显著性检验下可以包含差距不小的方法。而且 SkillOpt 依赖一个比目标模型更强的 frontier optimizer 来提议编辑，这在成本结构上并不中立：它把"进化"的智力成本外包给了一个更贵的模型，因此"零推理期开销"只对部署阶段成立。

### 这一代的共同盲点

三者的分工现在清楚了：EvoSkill 在 S1 上押注失败驱动并用 Pareto 前沿管理搜索，Trace2Skill 在 S2 上用并行归并消除顺序依赖，SkillOpt 在 S3 上把验收门做到了最严格。

但它们在 S4 上给出的答案是同一个——**没有答案**。用 WikiSkill 作者的话说：这些方法都没有把"学到了什么"维护成一个独立的、可演化的知识表示。EvoSkill 有历史清单，SkillOpt 有 rejected-edit buffer，Trace2Skill 有中间 patch，但这些都是优化过程的副产物，格式各异、散落各处，不能被系统性地组织、交叉引用和复用。

换个角度说：这一代方法让 Skill 本身在进化，却没让"对这个领域的理解"在进化。每一轮迭代的 Proposer 都在某种程度上重新发现上一轮已经发现过的东西。

---

## 四、第三代：把"学到的东西"独立成一层

### 一个来自 RAG 之争的思想跳板

2026 年 4 月 4 日，Andrej Karpathy 发了一个 GitHub Gist，标题只有两个词：**LLM Wiki**。它不是工具、不是包、甚至不是脚本，用他自己的话说是"一份 idea file，设计出来是给你复制粘贴进自己的 LLM Agent 的"。几天之内它拿到了千万级浏览和数千 star，开发者社区一度宣布"RAG 已死"。

核心主张是**编译优于检索**：与其在每次查询时从原始文档里重新检索、重新推导，不如让 LLM 把原始材料**一次性编译**成一个持久的、结构化的、互相链接的 Markdown wiki，之后所有查询都指向 wiki 而非原始来源。Karpathy 的措辞是，wiki 是一个"持久的、复利式增长的产物"（a persistent, compounding artifact）——原始来源像源代码，wiki 像编译产物，你不会每次运行程序都重新编译一遍。他还把这条线一路追溯到 Vannevar Bush 1945 年的 Memex：一个带有关联轨迹的私人知识库，Bush 当年无法解决的问题是"谁来维护它"，而 LLM 恰好补上了这个位置。

这个 Gist 和 Agent Skill 看似无关，但它提供了第二代方法缺失的那个概念：**在原始经验和可执行程序之间，应该有一个专门用来沉淀理解的中间层。**

### WikiSkill：三层知识架构

**WikiSkill 让 Skill 与一个持久知识库协同进化。** 出自 [Tang et al. 2026](https://arxiv.org/abs/2608.27454)（Google Research / Virginia Tech，2026 年 8 月 27 日）。

它把 Agent 的工作区切成三层：

```
workspace/
├── raw/              # Raw Layer —— 不可变的完整执行轨迹
├── wiki/             # Wiki Layer —— 跨迭代累积的结构化知识
│   ├── patterns/     #   每个失败模式或成功策略一个 md 文件
│   ├── index.md      #   目录
│   ├── logs.md       #   演化日志（Wiki Maintainer 维护）
│   └── skill-impact.md  # 提案影响追踪（外层 harness 程序化写入）
└── skills/           # Skill Layer —— 当前生效的程序性指令
    └── <skill>/
        ├── SKILL.md
        └── PURPOSE.md   # 回指催生它的 Wiki patterns
```

系统状态是一个二元组 $(S_k, W_k)$：$S_k$ 是当前生效的 Skill 集合，$W_k$ 是持久知识库。从 $(S_0, W_0) = (\emptyset, \emptyset)$ 出发，每轮迭代跑四个组件：

$$
\begin{aligned}
\tau_i &\sim \pi(x_i; S_{k-1}) &&\text{Inference Agent 用当前 Skill 跑 rollout}\\
W'_k &\leftarrow \mathcal{M}_{\text{WM}}(W_{k-1}, \mathcal{T}_{\text{sample},k}) &&\text{Wiki Maintainer 把轨迹固化进 Wiki}\\
P_k &\leftarrow \mathcal{M}_{\text{P}}(W'_k, S_{k-1}, \mathcal{T}_{\text{train},k}) &&\text{Skill Proposer 提出一个原子提案}\\
S_k &\leftarrow \begin{cases} S'_k & \text{if } \mathcal{R}(\mathcal{T}_{\text{val},k}) > \mathcal{R}_{\text{best}}\\ S_{k-1} & \text{otherwise}\end{cases} &&\text{验证门控与回滚}
\end{aligned}
$$

关键的非对称性在最后一步：**Skill 会被回滚，Wiki 永远不会。** 无论提案是否被接受，Wiki 都会累积——而且外层 harness 会程序化地把提案元数据、目标 Skill 名、修改的 unified diff、验证分数和最终接受/拒绝结果追加进 `skill-impact.md`。这给 Skill Proposer 提供了一份客观的、ground-truth 的干预审计轨迹：哪些改法试过了，哪些被否了，哪些错误在反复出现。

还有一个反直觉的设计：**训练 rollout 期间，Inference Agent 被禁止访问 Wiki Layer**。原因见下面的消融。

### 案例：一个被拒绝的提案如何催生下一个被接受的提案

论文在 ALFWorld 上用 Qwen-3.6-27B 给了一个可追溯的例子，值得完整复述，因为它把"持久知识"的作用讲得比任何统计数字都清楚：

- **Iteration 0**：Wiki Maintainer 识别出一种基础的循环行为，写进 `take-examine-move-loop.md`。Skill Proposer 提出 `goal-directed-action`，在验证集上没能带来提升，**被拒绝**。但 `skill-impact.md` 保留了这次提案的 diff 和拒绝结果。
- **Iteration 1**：Proposer 读到这份审计轨迹，改换思路，创建 `break-repetition-loop`，里面写了一条具体的动作规则——*Never Return an Item to Its Origin Location*。**被接受**。
- 随着新的循环变体在后续 rollout 中出现，Wiki Maintainer 累积了 `multi-operation-loop.md`。
- **Iteration 4**：Proposer 基于这些累积的 pattern 和新轨迹进一步细化该 Skill，加入 *Each Operation Type ONCE Per Item*。

一次失败没有被浪费，它变成了下一次成功的前提条件。这正是第二代方法做不到的——在那里，被拒绝的提案要么被丢弃，要么以未经组织的形式堆在历史里。

### 关键结果

主实验覆盖五个 benchmark（LiveMathematicianBench、SealQA、SpreadsheetBench、OfficeQA、ALFWorld）和五个模型（Qwen-3.5-4B/9B、Qwen-3.6-27B、Gemma-4-31B、Gemini-3.5-Flash），所有方法均从空 Skill 集起步，每种方法跑三次完整进化流程取平均，显著性用 1,000 次 paired bootstrap 检验（$p<0.05$）。

相对各模型上最强的竞争方法，WikiSkill 的平均提升分别为 3.3 / 5.1 / 10.0 / 5.8 / 12.0 个百分点。绝对数字上最扎眼的几个：Gemini-3.5-Flash 在 LiveMath 上从 33.0% 到 72.6%，在 SpreadSheet 上从 50.5% 到 76.6%；Qwen-3.6-27B 在 ALFWorld 上从 52.8% 到 77.6%。

两个更有信息量的规律：

**其一，Skill 进化与模型 scaling 是互补的，不是替代关系。** Qwen 家族内，WikiSkill 的平均增益随规模递增：4B +12.3，9B +17.5，27B +23.9。SpreadSheet 上这个趋势尤其陡：+6.5 / +9.3 / +40.9。同时，进化出的 Skill 又能补偿相当大的规模差距——Qwen-3.5-9B 带 WikiSkill 达到 47.4%，超过无 Skill 的 Qwen-3.6-27B（39.4%）。

**其二，增益在数据集之间差异巨大。** LiveMath 上五个模型的增益在 20.6 到 39.6 点之间，而 OfficeQA 对 Qwen-3.5-4B 甚至是轻微负增益。作者的轨迹分析给出的解释是：长上下文文档检索任务里，小模型会被冗长的文档上下文带偏，无法执行 Skill 里详细的多步搜索指令，转而退回默认的阅读行为。

### 消融：Wiki 的作用到底在哪里

这是全文最干净的一组证据。固定 Gemini-3.5-Flash，独立改变 Inference Agent 和 Skill Proposer 对 Wiki 的访问权：

| Inference Agent 访问 Wiki | Skill Proposer 访问 Wiki | 平均分 |
|---|---|---|
| —（无 Skill 基线） | — | 40.4 |
| 是 | 否 | 45.3 |
| 否 | 否 | 48.7 |
| 是 | 是 | 60.9 |
| **否** | **是**（默认配置） | **63.7** |

两个读数：

给 Skill Proposer 开放 Wiki，平均分从 48.7 到 63.7，**+15.0 个点**——这是 WikiSkill 全部增益的主要来源。没有跨迭代累积的知识，Proposer 无力解决复杂的失败模式。

而给 Inference Agent 开放 Wiki 反而有害：63.7 降到 60.9，LiveMath 上从 72.6 掉到 64.8。作者的假设是，当 Inference Agent 同时能看到 Skill 和 Wiki，部分解题知识会直接从 Wiki 获得而非从 Skill 获得，导致产生的轨迹对 Skill 开发的信息量下降。这是一个关于**训练信号纯度**的发现：进化循环需要 rollout 忠实反映"只有 Skill 时 Agent 会怎么做"，否则你优化的就不是你要部署的那个东西。这个假设论文并未直接验证（比如通过对比两种配置下 Skill 内容的差异），目前仍停留在解释层面。

### 迁移：Skill 发现与 Skill 执行是两种不同的能力

跨模型迁移实验是这篇论文最有理论意味的部分。把一个模型进化出的 Skill 注入另一个模型：

- Qwen-3.6-27B 的 Skill 让 Qwen-3.5-9B 在 SpreadSheet 上达到 50.5%，而后者自进化的 Skill 只有 33.6%，无 Skill 是 24.3%。
- 小模型也能教大模型：Qwen-3.5-4B 的 Skill 让 Gemma-4-31B 在 LiveMath 上达到 73.1%，在 ALFWorld 上 66.9%，均高于 Gemma 自进化的结果（56.7% / 64.4%）。
- OfficeQA 上出现了最干净的分离：Qwen-3.5-4B 的 Skill 让它自己从 30.2% 降到 28.5%，却把 Qwen-3.6-27B 从 42.1% 提到 52.9%。

作者的结论是：自进化范式默认把两种能力混为一谈——**从经验中发现有用的程序性知识**，和**在推理时有效地执行这些知识**。它们可以解耦，而且不必由同一个模型承担。

负迁移同样有信息量。Qwen-3.5-4B 的 SpreadSheet Skill 把 Gemini-3.5-Flash 从 50.5% 打到 18.1%。误差分析给出两个原因：4B 模型编码的是低层次的绕行方案（单行 Python 命令、字符串转换规则），帮小模型避开执行失败，却限制了强模型使用端到端脚本；以及碎片化的诊断流程引入冗余工具调用，在任务完成前就耗尽了交互预算。**Skill 的可迁移性取决于它捕获的是通用流程还是模型特异的补丁**——而当前框架无法在写入时区分这两者。

### 作者承认的局限

论文的 Limitations 一节相当诚实，四条都指向真问题：全流程直接把 Skill 注入 prompt，因而没有评估 Skill 检索与触发（Skill 数量增长后这会变成主要瓶颈）；验证门要求严格提升，排除了那些短期中性、长期有益的提案；Wiki 持续累积却**没有自动剪枝机制**，长周期运行下必然膨胀；benchmark 不包含跨越数百个环境动作的超长任务。

---

## 五、一条平行路线：把策展能力学进参数

以上四代都是纯外部化的——所有知识都在文件里，模型参数一动不动。**SkillOS 走的是另一条路：把"如何策展 Skill"这件事本身训练进一个模型。**

出自 [Ouyang et al. 2026](https://arxiv.org/abs/2605.06614)（Google Cloud AI Research / UIUC / MIT，2026 年 5 月 7 日）。

它的问题设定是 **streaming**：任务 $x_1, x_2, \dots, x_T$ 顺序到达，Agent 必须在看到未来任务之前解决当前任务。系统由两部分组成：一个**冻结的 agent executor** $\pi_{\mathcal{L}}$，用 BM25 从外部 SkillRepo 检索相关 Skill 来解题；一个**可训练的 skill curator** $\pi_{\mathcal{S}}$，在每个任务结束后观察轨迹、自判正确性和相关 Skill，生成一串结构化的策展操作：

$$
c_t = (u_t^1, \dots, u_t^{M_t}) \sim \pi_{\mathcal{S}}(\cdot \mid \xi_t, \mathbb{1}_{\xi_t}, \tilde{\mathcal{S}}_t), \quad u_t^m \in \{\texttt{insert\_skill}, \texttt{update\_skill}, \texttt{delete\_skill}\}
$$

每个操作是一次函数调用，像操作系统的文件 I/O 一样作用在 SkillRepo 上。

训练 curator 的核心困难是**反馈既间接又延迟**——一次策展决策的好坏只在未来相关任务上才显现。SkillOS 的两个设计正是冲着这个来的：

**分组任务流。** 用 Gemini-2.5-Pro 给每个任务标注 skill 相关属性（如"代数""傅立叶变换"），按属性相似度把数据集切成 $M$ 个组，组内任务有非平凡的技能依赖。每个训练实例是一整个组，SkillRepo 从空开始，前面任务的经验导出的 Skill 由后面的相关任务来检验。这比此前只做短程适应的工作提供了长得多的进化轨迹和密得多的反馈。

**复合奖励。**

$$
r = \underbrace{r^{\text{task}}}_{\text{任务结果}} + \lambda_{\mathrm{f}}\underbrace{r^{\text{fc}}}_{\text{函数调用有效性}} + \lambda_{\mathrm{u}}\underbrace{r^{\text{cnt}}}_{\text{内容质量}} + \lambda_{\mathrm{c}}\underbrace{r^{\text{comp}}}_{\text{压缩率}}
$$

其中 $r^{\text{task}}$ 只统计组内第 2 个任务之后的平均成功率（第一个任务用的是空 Repo，与策展无关）；$r^{\text{comp}} = \frac{1}{|G|}\sum_i (1 - |\mathcal{S}_i|/|\chi_i|)$ 用 Skill 长度与 curator 输入上下文长度之比来惩罚"照抄轨迹"的行为；$r^{\text{cnt}}$ 由外部 judge（Qwen3-32B）打分。优化用 GRPO，丢掉 KL 项以鼓励探索。

结果：相比最强基线，最多 +9.8% 的相对性能提升和 -6.0% 的交互步数。ALFWorld 上，Qwen3-8B executor 配 SkillOS curator 的平均成功率 61.2%，高于 ReasoningBank（55.7%）、MemP（49.7%）和未训练的 SkillOS-base（53.1%）。最值得注意的一点是：**一个 8B 的训练过的 curator，直接用作 curator 时优于 Gemini-2.5-Pro**。策展显然是一种可以被专门训练、并且不完全依赖通用能力的技能。定性分析还显示，SkillRepo 里的 Skill 随时间演化出更丰富的内部结构和更高层次的 meta-skill。

它的局限作者也标得很清楚：检索机制是固定的 BM25（Skill 规模变大后这是明显的瓶颈）；Skill 表示被简化成单个 Markdown 文件；executor 全程冻结，因此没有探索 executor 与 curator 协同进化的情形。

这条路线与 WikiSkill 的取舍是对称的：SkillOS 把元知识压进参数，换来的是零外部状态、推理时轻量、curator 可跨 executor 和跨领域复用；付出的是不可审计——你无法 diff 一个 curator 的策展直觉，也无法把它的"理解"交给人类专家 review。WikiSkill 把元知识放在文件里，可读、可审计、可回滚，代价是 Wiki 会无限膨胀且需要一个足够强的 Proposer 来消费它。

---

## 六、横向对比

| 维度 | EvoSkill | Trace2Skill | SkillOpt | WikiSkill | SkillOS |
|---|---|---|---|---|---|
| 提议信号（S1） | 失败驱动 | 成功+失败双分析员，并行 | 轨迹批次，frontier optimizer | Wiki pattern + 按需读轨迹（ReAct） | 单轨迹 + 自判正确性 |
| 编辑方式（S2） | 提议→物化为 Skill 目录 | 并行 patch → 层次归并 | 有界 add/delete/replace | 原子提案，单 Skill 增量 patch | insert/update/delete 函数调用 |
| 验收（S3） | held-out 验证集保留 | 批处理整体聚合 | 严格提升门 + rejected-edit buffer | 严格提升门 + 回滚 | 后续任务表现（延迟、隐式） |
| 知识沉淀（S4） | 历史提议清单 | 中间 patch（不持久） | rejected-edit buffer | **独立持久 Wiki Layer** | **模型参数（RL）** |
| 参数更新 | 无 | 无 | 无 | 无 | 有（curator，GRPO） |
| 主要成本 | 多 Agent 循环 | 重量级批处理 | 依赖更强的 optimizer 模型 | Wiki 无限增长 | RL 训练成本 |

一个观察：从左到右，**"被保留的东西"的抽象层级在稳步上升**——从单次提议的结果，到跨轨迹归纳的 patch，到被否决的方向，到组织化的领域理解，最后到策展策略本身。这条轴比"谁的分数高"更能说明这个领域在往哪走。

---

## 七、我的几点判断

**外部化与参数化不是竞争关系，而是要分层。** WikiSkill 和 SkillOS 看起来在解同一个问题，实际上处理的是不同时间尺度的知识。Wiki 里的 pattern 是领域特异、快速变化的（"这个 spreadsheet 环境里 openpyxl 的某个坑"），适合放在可 diff 的文件里；而"什么时候该合并两个 Skill、什么时候该删掉一个过时的"是跨领域的、缓慢变化的元策略，适合固化进参数。目前没有工作把两者组合起来，我认为这是最明显的空白。

**"技能发现 ≠ 技能执行"这个发现被低估了。** WikiSkill 的迁移实验事实上给出了一个部署范式：用一个模型（甚至是小模型）离线进化 Skill，用另一个模型在线执行。这对成本结构的含义是巨大的——但它也意味着当前所有"自进化"的评测都有一个混淆：你测到的到底是进化算法的质量，还是这个模型恰好擅长执行自己写的东西？

**验证门是这个领域最保守也最脆弱的一环。** 三个第二代框架和 WikiSkill 都采用"严格提升才接受"。这个准则保证了单调性，但它在结构上排除了所有需要两步才能兑现的改动——而复杂 Skill 的重构几乎必然是两步的。SkillOS 的延迟奖励是唯一一个绕开了这个限制的设计，但它把评估信号变得更嘈杂了。这里的取舍目前没有好的答案。

**几乎所有实验都在"从空集出发、单一领域、十轮以内"的设定下完成。** WikiSkill 的接受更新按迭代分组统计，早期（0–1 轮）占 39%–52%，说明大部分收益在前两轮就兑现了。这与真实部署场景——一个已有几十个人写 Skill 的库、持续几个月的在线流量——差距不小。当前证据对"长周期复利"的支持是间接的。

---

## 八、Future Challenges

1. **Wiki 的遗忘机制。** WikiSkill 自己承认缺少剪枝。但剪枝比听起来难得多：一条被记录了三次的失败模式，在环境升级后可能已经不成立，而你没有任何信号能区分"仍然有效但最近没触发"和"已经过时"。RL 里的经验回放可以按 TD error 优先级淘汰，文本 Wiki 里没有对应的量。这需要某种主动验证机制——定期用新 rollout 去证伪旧 pattern——而这会显著抬高进化成本。

2. **验收准则的时序信用分配。** 严格提升门排除中性提案，延迟奖励信号嘈杂。真正需要的是能判断"这次改动是否为后续改动创造了条件"的准则，这本质上是一个跨迭代的信用分配问题。困难在于反事实不可得：你无法同时运行接受和拒绝两条分支来对比，而重跑整个进化流程的成本是线性放大的。

3. **Skill 检索被系统性地回避了。** WikiSkill 和 SkillOpt 都直接把 Skill 全文注入 prompt，明确理由是"消除检索失败作为混淆变量"。这在研究上是干净的，但它让全部现有结论都只在"Skill 数量少到能全部塞进上下文"的前提下成立。一旦库规模达到几十上百个，progressive disclosure 的描述质量就会成为主导因素——而进化框架目前完全不优化 frontmatter 的 description。

4. **区分通用流程与模型特异补丁。** 负迁移的根因是 Skill 里混杂了两类内容，但写入时没有任何机制标注它们。可能的方向是在进化循环里加入跨模型验证，但这会让每次提案的评估成本乘以模型数量；更省的做法是让 Proposer 显式标注"这条规则是为了绕开 X 模型的某个执行缺陷"，可这要求 Proposer 具备关于执行者能力边界的自知，而这正是它最缺的。

5. **在线适应与单轨迹内学习。** 现有框架都是 episodic 的：跑完一批、分析、更新、再跑。WikiSkill 把"在单次超长 rollout 内部精炼程序性知识"列为未来方向。难点在于此时没有 held-out 验证集可用——你正在执行的那个任务就是唯一的样本，任何改动都无法在使用前被检验。

6. **evaluation 的可比性。** 这批工作的 benchmark 交集很小（SealQA、ALFWorld、SpreadsheetBench 算是公共部分），初始 Skill 集、rollout 预算、optimizer 模型强度各不相同。WikiSkill 在附录里专门分析了各框架的 optimizer API 调用复杂度，这是个好开端，但整个领域缺少一个"给定同等计算预算"的标准化比较协议。在这之前，跨论文的分数对比只能当作弱证据。

7. **人机协同的写入接口。** 现实中的 Skill 库不会是纯自动生成的——工程师会手写关键流程，进化系统在其上增量修改。一旦引入人工编辑，就出现了合并冲突、意图覆盖、以及"系统把人写的约束优化掉了"这类问题。目前没有任何工作处理这个场景，但它几乎肯定是落地时遇到的第一个问题。

8. **安全面随进化放大。** `SoK: Agentic Skills` 记录的 ClawHavoc 事件说明 Skill 本身就是一条攻击面。自进化系统把这个问题放大了：如果 Wiki Maintainer 从一条被污染的轨迹里提炼出一个 pattern，这个 pattern 会持久化、会被后续所有提案引用，且**永远不会被回滚**。持久性在这里从优点变成了风险。

---

## Appendix：本文涉及的 Benchmark

| 名称 | 领域 | 在本文中的出处 |
|---|---|---|
| LiveMathematicianBench | 数学推理（含证明草稿） | WikiSkill 主实验，增益最稳定的数据集 |
| SealQA | 网页搜索 | WikiSkill / EvoSkill 共用；EvoSkill 在此发现的 Skill 可零样本迁移至 BrowseComp |
| SpreadsheetBench | 电子表格操作 | WikiSkill 增益最大（Qwen-27B +40.9），也是负迁移最严重的场景 |
| OfficeQA | 长上下文文档问答 | 唯一出现小模型负增益的数据集 |
| ALFWorld | 交互式具身任务 | WikiSkill 案例研究与 SkillOS 主实验共用 |
| WikiTableQuestions | 表格问答 | Trace2Skill 报告最多 +57.65 点 |
| WebShop | 网购交互 | SkillOS 评测指标之一 |

---

## Citation

> 本文为技术综述整理，所有实验数字与方法描述均来自下列原始论文，转述如有偏差以原文为准。

**References**

1. Sutton, R. S., Precup, D., Singh, S. (1999). *Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning.* Artificial Intelligence 112(1–2), 181–211.
2. Zhang, B., Lazuka, K., Murag, M. (2025). *Equipping agents for the real world with agent skills.* Anthropic Engineering Blog, October 2025. https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills
3. Anthropic (2026). *A complete guide to building skills for Claude.* https://claude.com/blog/complete-guide-to-building-skills-for-claude
4. Jiang, Y., Li, D., Deng, H., Ma, B., Wang, X., Wang, Q., Yu, G. (2026). *SoK: Agentic Skills — Beyond Tool Use in LLM Agents.* arXiv:2602.20867. https://arxiv.org/abs/2602.20867
5. Li, X., Liu, Y., Chen, W., et al. (2026). *SkillsBench: Benchmarking how well agent skills work across diverse tasks.* arXiv:2602.12670. https://arxiv.org/abs/2602.12670
6. Liang, Y., Zhong, R., Xu, H., et al. (2026). *SkillNet: Create, evaluate, and connect AI skills.* arXiv:2603.04448. https://arxiv.org/abs/2603.04448
7. Alzubi, S., Provenzano, N., Bingham, J., Chen, W., Vu, T. (2026). *EvoSkill: Automated Skill Discovery for Multi-Agent Systems.* arXiv:2603.02766. https://arxiv.org/abs/2603.02766
8. Ni, J., Liu, Y., Liu, X., Sun, Y., Zhou, M., Cheng, P., Wang, D., Zhao, E., Jiang, X., Jiang, G. (2026). *Trace2Skill: Distill Trajectory-Local Lessons into Transferable Agent Skills.* arXiv:2603.25158. https://arxiv.org/abs/2603.25158
9. Yang, Y., Gong, Z., Huang, W., et al. (2026). *SkillOpt: Executive Strategy for Self-Evolving Agent Skills.* arXiv:2605.23904. https://arxiv.org/abs/2605.23904
10. Ouyang, S., Yan, J., Chen, Y., Han, R., Wang, Z., Dalvi Mishra, B., Meng, R., Li, C.-L., Jiao, Y., Zha, K., Shen, M., Tirumalashetty, V., Lee, G., Han, J., Pfister, T., Lee, C.-Y. (2026). *SkillOS: Learning Skill Curation for Self-Evolving Agents.* arXiv:2605.06614. https://arxiv.org/abs/2605.06614
11. Tang, L., Rashtchian, C., Ferng, C.-S., Tomkins, A., Juan, D.-C., Vu, T. (2026). *WikiSkill: Compiling Agent Experience into Persistent Knowledge for Skill Evolution.* arXiv:2608.27454. https://arxiv.org/abs/2608.27454
12. Karpathy, A. (2026). *LLM Wiki.* GitHub Gist, April 2026. https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f
13. Agrawal, L. A., Tan, S., Soylu, D., et al. (2026). *GEPA: Reflective prompt evolution can outperform reinforcement learning.* ICLR 2026. https://openreview.net/forum?id=RQm2KQTM5r
14. Ouyang, S., Yan, J., Hsu, I-H., et al. (2026). *ReasoningBank: Scaling agent self-evolving with reasoning memory.* ICLR 2026. https://openreview.net/forum?id=jL7fwchScm
15. Yao, S., Zhao, J., Yu, D., et al. (2023). *ReAct: Synergizing reasoning and acting in language models.* arXiv:2210.03629.
16. Shao, Z., et al. (2024). *DeepSeekMath: Pushing the limits of mathematical reasoning in open language models.* arXiv:2402.03300.（GRPO 的出处，SkillOS 采用）
17. Ma, Z., Zhang, B., Zhang, J., et al. (2024). *SpreadsheetBench: Towards challenging real world spreadsheet manipulation.* NeurIPS 2024 D&B Track.
18. Shridhar, M., et al. (2021). *ALFWorld: Aligning text and embodied environments for interactive learning.* ICLR 2021.
19. Lu, Z., Yao, Z., Wu, J., et al. (2026). *Skill0: In-context agentic reinforcement learning for skill internalization.* arXiv:2604.02268.
20. Chen, T., Lu, S., Zhao, K., et al. (2026). *HarnessX: A composable, adaptive, and evolvable agent harness foundry.* arXiv:2606.14249.

---

**Tags**: `agent-skills` `self-evolving-agents` `procedural-memory` `experience-driven-learning` `skill-evolution` `wikiskill`
