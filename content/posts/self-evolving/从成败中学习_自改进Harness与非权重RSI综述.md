---
title: "从成败中学习：自改进 Harness 与非权重 RSI 的经验回路"
date: 2026-12-18
draft: true
author: LevineHuang
---

# 从成败中学习：自改进 Harness 与非权重 RSI 的经验回路

> 一篇关于"冻结权重的智能体如何从成功与失败中持续学习"的研究笔记（2025 年秋 – 2026 年冬）
>
> 作者：Levine Huang｜ 日期：2026-12-18 ｜ 预计阅读：35 分钟

---
>**导读**

过去一年，"自我改进"最先跑通的不是改模型权重，而是改 harness：模型冻结，被不断改写的是记忆、技能、代码，乃至改进程序本身。追问"成功与失败各教会了系统什么"，得到的答案并不浪漫：今天的系统更会打补丁，还不太会长能力，瓶颈在"判不准"。

> **五个核心观点**
> 1. **失败教"禁区"，成功教"路径"。** 失败经验能部分修复原来失败的任务，但难以迁移到没见过的任务；成功轨迹带来的迁移增益最大。
2. **瓶颈在归因，不在生成。** 最好的系统也几乎看不见自己会弄坏什么，这类预测只比随机好约一倍。 
3. **约束类经验写成代码，别写成提醒。** 让模型根据报错自写校验器，就在 145 个游戏中杜绝了所有非法动作。
4. **"不学坏"比"学更多"更值钱。** 真实收益主要来自留出集、防退化、泛化闸门这类把关机制。
5. **递归的难点是评估。** 分数高的智能体未必能产出好后代，所以评价要看长期谱系，评判者也必须放在回路之外。

## 0. 引言：权重之外的那条回路

"一台能设计出更好机器的机器"——**递归自我改进**（Recursive Self-Improvement, RSI）的思想可以追溯到 I. J. Good 在 1965 年对"超智能机器"的设想；Schmidhuber 在 2003 年的 **Gödel Machine** 则把它形式化为"只接受可被证明有益的自我修改"。前者给了方向，后者给了接受准则，但两者都默认改进的对象是"智能本身"。

过去一年真正跑通的路径却更朴素：模型权重 $\theta$ 不动，被改写的是包裹模型的那一层运行时——上下文、记忆、技能、工作流、工具与中间件代码，统称 **harness**。Lilian Weng 在 2026 年 7 月的长文 *Harness Engineering for Self-Improvement* 把这条路线概括为"自我改进可能先发生在 harness 层"，并按优化对象的抽象程度做了梳理 [1]。本文换一个切面：**不按"改什么"分类，而按"怎么从成败中学"分类**。

本文中使用的定义是：

> **经验驱动的 Harness 自我改进**：在模型参数 $\theta$ 固定的条件下，系统将执行轨迹 $\tau$ 及其结果信号 $r$ 转化为对外部状态 $\mathcal{H}$（上下文、记忆、技能、harness 代码乃至改进程序本身）的更新，并依据某个接受准则 $\mathcal{A}$ 决定是否采纳该更新。

形式上可以写成：

$$
\mathcal{H}_{t+1} =
\begin{cases}
U\big(\mathcal{H}_t,\ \{(\tau_i, r_i)\}_{i=1}^{n}\big) & \text{if } \mathcal{A}\big(U(\cdot),\ \mathcal{H}_t\big) = \text{accept} \\
\mathcal{H}_t & \text{otherwise}
\end{cases}
\qquad \tau_i \sim \pi_\theta(\cdot \mid q_i, \mathcal{H}_t)
$$

它与两个邻近范式的边界需要说清：

- 与 **Reflexion**（Shinn et al. 2023）这类"单任务内的口头反思"相比，这里的经验要**跨任务累积并持久化**，学到的东西必须在下一个、不同的任务上生效；
- 与 **测试时训练 / Agentic RL** 相比，这里的"梯度"是自然语言或代码 diff，而不是参数更新。SIA（Hebbar et al. 2026）这类同时改 harness 与 LoRA 权重的工作 [18] 只作为对照出现。

**范围声明**：本文不覆盖任何权重更新方法（包括把外部经验再蒸馏回参数的路线），也不覆盖 self-play 式的数据生成。重点是 2025 年 9 月以后的工作，更早的奠基文献（Reflexion、STOP、Dynamic Cheatsheet、DGM）只在需要溯源时出现。

---

## 1. 统一视角：经验回路的五个环节

把十几篇看似各异的论文放在一起读，会发现它们都在回答同一组问题。我把"从一次成败到一次可靠改进"拆成五个环节：

```mermaid
flowchart LR
    A["① 信号<br/>成败从哪来"] --> B["② 归因<br/>该怪谁"]
    B --> C["③ 载体<br/>沉淀到哪一层"]
    C --> D["④ 整合<br/>如何不遗忘也不污染"]
    D --> E["⑤ 把关<br/>什么样的改进算数"]
    E -. 被接受的改进改变下一轮行为 .-> A
```

| 环节 | 核心问题 | 典型失败形态 |
|---|---|---|
| ① 信号 | 成功/失败由谁判定？ | 自评噪声、把浪费当成功 |
| ② 归因 | 失败源于哪个决策、哪个组件？ | 误归因、压缩后丢失诊断信息 |
| ③ 载体 | 经验写进记忆条目、剧本、技能还是代码？ | 粒度错配、无法迁移 |
| ④ 整合 | 新经验如何与旧经验合并？ | 上下文坍缩、错误传播 |
| ⑤ 把关 | 改进是否真的变好、会不会作弊？ | 过拟合、目标投机（objective hacking） |

下文逐环展开。每个方法都放在它**贡献最突出**的那一环，而不是按发表顺序罗列。

---

## 2. 环节一：信号——成功与失败从哪里来

信号质量决定了整条回路的上限。过去一年的方法大致落在一条"监督强度"光谱上：从有标准答案的验证器，到执行环境的自然反馈，再到模型自评，最后是"多次尝试之间的对比"。

### 2.1 无标签自评：ReasoningBank

**ReasoningBank** 是"同时从成功与失败中学习"这一主张最直接的代表。[Ouyang et al. 2025](https://arxiv.org/abs/2509.25140)（Google Cloud AI Research，ICLR 2026）让智能体在每个任务结束后先用 LLM-as-judge **自行判定**成败（不使用标准答案），再从轨迹中提炼结构化的记忆条目——每条包含标题、一句话适用场景描述、以及蒸馏出的推理要点。新任务到来时按相似度检索条目注入上下文。

它的第二个贡献是 **MaTTS**（Memory-aware Test-Time Scaling）：对同一任务并行或顺序地多试几次，利用同题不同解之间的**对比信号**生成更高质量的记忆，而更好的记忆又反过来引导下一轮尝试。

在 WebArena 上，以 Gemini-2.5-Flash 为骨干时整体成功率从 40.5% 提升到 48.8%，三种骨干模型的提升幅度分别为 +8.3、+7.2、+4.6 个百分点，同时交互步数下降 [2]。与只存储成功流程的 AWM 相比，加入失败经验确实更优。

不过"自评"这一设计有隐患。下文 §7 会看到，Zhao et al. 2026 对 ReasoningBank 等框架做逐条人工审查，发现大量记忆更新源于把低效行为误判为成功 [14]。无标签让它能在部署后持续运转，代价是信号本身可能在悄悄漂移。

### 2.2 组内语义优势：Training-Free GRPO

如果说 MaTTS 把对比当作附加信号，**Training-Free GRPO** 则把对比当作主干算法。[Cai et al. 2025](https://arxiv.org/abs/2510.08191)（腾讯优图）保留了 GRPO 的"组内相对评估 + 多轮迭代"骨架，但把数值优势 $\hat{A}_i$ 换成**语义优势**：对同一问题采样一组输出 $\{o_i\}$，让模型自己比较组内好坏、用自然语言总结"好在哪、差在哪"，再把结论写入外部经验库 $\mathcal{E}$。策略从 $\pi_\theta(o \mid q)$ 变为：

$$
\pi_\theta(o_i \mid q, \mathcal{E}), \qquad \mathcal{E} \leftarrow \mathcal{E} \oplus \text{Summarize}\big(\{(o_i, r_i)\}_{i=1}^{G}\big)
$$

这里 $\theta$ 始终冻结，$\mathcal{E}$ 扮演"token 先验"的角色。论文报告在仅几十个训练样本的条件下，在数学推理与网页搜索任务上提升了 DeepSeek-V3.1-Terminus 的域外表现 [3]。

相比单条轨迹的事后反思，组内对比天然提供了"同一问题、不同做法"的对照组，归因难度大幅下降；但这依赖组内结果有区分度——如果一组全对或全错，语义优势就退化为空话。

### 2.3 反射式进化：GEPA

**GEPA**（Genetic-Pareto）把"读轨迹、写诊断"做成了一个通用的提示词优化器。[Agrawal et al. 2025](https://arxiv.org/abs/2507.19457)（UC Berkeley / Stanford / MIT 等，ICLR 2026 Oral）的核心论点是：轨迹里的推理链、工具调用、编译器报错都是自然语言，坍缩成一个标量奖励会丢掉绝大部分信息。GEPA 采样轨迹后用自然语言反思诊断问题、提出并测试提示更新，同时维护一个 **Pareto 前沿**，把在不同样本上各有所长的候选合并起来。

六个任务上，GEPA 平均比 GRPO 高 6%、最多高 20%，所需 rollout 最多少 35 倍；对 MIPROv2 也有超过 10% 的优势 [4]。

GEPA 的对象是提示词，属于本文载体层级中最浅的一层；它的意义更多在于证明了"语言反馈的样本效率可以压过策略梯度"，从而为后续把同样的反射逻辑推广到 harness 代码提供了依据。

### 2.4 让被执行者开口：HarnessCompass 的主动反馈

前面几种信号都来自"旁观者"对轨迹的事后解读。**HarnessCompass**（[Zhang et al. 2026](https://arxiv.org/abs/2608.01918)）补上了另一个视角：让使用 harness 的代码智能体**自己报告**使用体验，分为不看结果的"盲报告"和看过结果的"事后报告"，每条反馈必须先与轨迹核对一致才允许驱动修改 [10]。

它的消融结果很耐人寻味：单独加入主动反馈会让进化集分数上升、留出集分数下降——也就是说，更丰富的信号首先放大的是过拟合，必须配合后文的泛化闸门与合并步骤才能转化为真实收益。**信号越丰富，越需要把关**，这是本环节最值得记住的一条经验。

---

## 3. 环节二：归因——失败到底该怪谁

有了"这次失败了"的信号，下一步是回答"为什么失败、该改哪里"。对于一个包含数十个组件、执行数百步的 harness，这是一个典型的**信用分配**（credit assignment）问题，而过去一年的进展主要集中在两条路线：**少压缩**与**可证伪**。

### 3.1 少压缩：Meta-Harness 的文件系统式记忆

**Meta-Harness** 的出发点是一个观察：既有文本优化器每步可用的反馈只有约 100 到 30,000 个 token，而一次 harness 评估能产生的诊断信息高达约 1,000 万 token，相差三个数量级 [5]。[Lee et al. 2026](https://arxiv.org/abs/2603.28052)（Stanford / KRAFTON / MIT，含 Omar Khattab 与 Chelsea Finn）的做法因此非常直接：不做摘要，把所有历史候选的源代码、执行轨迹和分数原样放进文件系统，让一个**智能体式提议者**像工程师翻日志一样自行 `grep`、比对、定位，然后提出新的 harness。

论文同时给出了一个刻画 harness 重要性的数字：同一个模型换 harness，在同一基准上可以产生 6 倍的性能差距。结果上，Meta-Harness 在在线文本分类上比最强的上下文管理系统高 7.7 个百分点、同时上下文 token 少 4 倍；在 200 道 IMO 级检索增强数学题上，一个被发现的 harness 在五个留出模型上平均提升 4.7 个百分点 [5]。

我认为 Meta-Harness 最重要的贡献不是某个数字，而是把归因问题**从"如何写好摘要"转化为"如何让提议者有能力自己查证"**。这条思路的前提是提议者足够强——论文中的提议者显著强于被优化的目标系统，这也意味着它更像"强教师调教弱学生"，而非严格意义上的自我改进。

### 3.2 可证伪：AHE 的变更清单与逐条核验

**Agentic Harness Engineering（AHE）** 走的是另一条路：与其让提议者读更多日志，不如让每次修改都**事先声明预期**，再用结果去证伪。[Lin et al. 2026](https://arxiv.org/abs/2604.25850)（复旦 / 北大 / 上海奇绩智峰）认为自动化 harness 工程的瓶颈在可观测性而非智能体能力，并围绕三个"可观测性支柱"设计闭环 [8]：

1. **组件可观测**：把 harness 拆成七类文件级组件（提示、工具、中间件、技能、子智能体、记忆等），每次修改都是一次 git commit，可按文件回滚；
2. **经验可观测**：一个 Agent Debugger 把数百万 token 的原始轨迹分层整理成单任务分析报告、基准级概览和可下钻的原始记录；
3. **决策可观测**：每次修改附带一份**变更清单**（change manifest），写明预期修复哪些任务、可能让哪些任务退化。

下一轮开始时，系统先把上一轮清单中的预测与实际任务级变化求交集，得到每条修改的判决，无效修改按文件回退，然后才进入新一轮的证据蒸馏与修改。

在 Terminal-Bench 2 上，从一个只有 bash 的种子（69.7%）出发，十轮迭代后达到 77.0%，超过 Codex（71.9%）、Training-Free GRPO（72.3%）和 ACE（68.9%）。单组件消融也很有信息量：单独进化记忆带来 +5.6 个百分点、工具 +3.3、中间件 +2.2，而单独改系统提示反而 −2.3 [8]。

真正值得反复咀嚼的是论文自己报告的归因精度：对"会修复什么"的预测，精确率 33.7%、召回率 51.4%；对"会弄坏什么"的预测，精确率只有 11.8%、召回率 11.1%，仅约为随机水平的两倍 [8]。换句话说，**当前最好的 harness 进化系统，几乎无法预见自己的修改会伤到谁**。这一点在后文的 Future Challenges 中还会回来。

### 3.3 聚类再定位：Self-Harness 的弱点挖掘

**Self-Harness** 处理归因的方式介于二者之间。[Zhang et al. 2026](https://arxiv.org/abs/2606.09498)（上海人工智能实验室）先把失败轨迹按"验证器给出的失败原因 + 涉及的智能体行为 + 底层机制"组成的签名进行聚类，再要求提议者针对**每一个**失败机制、**每一个**可编辑面，各生成一个最小修改 [7]。

这种"一机制、一表面、一修改"的约束本质上是在**用实验设计换归因**：如果每个候选只动一处，那么它在留出集上的表现变化就能比较干净地归到这一处。与 AHE 依赖事前预测不同，Self-Harness 把归因成本转移到了更多的候选评估上。

---

## 4. 环节三：载体——经验沉淀在哪一层

同样一条"不要在没确认库存前就点结算"的教训，可以写成一条记忆、剧本中的一个条目、一个技能文档里的一个步骤，也可以写成一段在调用结算工具前强制检查库存的中间件代码。**载体的选择决定了经验的可迁移性、可验证性和归因难度**。按抽象程度从低到高，过去一年的工作覆盖了五个层次。

### 4.1 条目层：记忆即经验

ReasoningBank 与 Training-Free GRPO 都属于这一层：经验是离散的、检索式的自然语言条目。它的优点是写入成本低、可解释；缺点是**检索相似 ≠ 适用**。[Xiong et al. 2025](https://arxiv.org/abs/2505.16067)（ACL 2026）的实证研究发现，智能体存在 **经验跟随**（experience-following）特性：当前任务与检索到的记忆输入越相似，输出就越像那条记忆的输出 [15]。这本是记忆有效的原因，但同时带来两类问题：一是**错误传播**——一条错误记忆被检索后，智能体会复制甚至放大错误，新的错误执行再被写回记忆，形成恶性循环；二是**错配回放**——看似相似、实则不适用的记录会削弱经验跟随的收益。

### 4.2 剧本层：ACE 与 MCE

**ACE**（Agentic Context Engineering）把经验从零散条目升级为一份持续演化的**剧本**（playbook）。[Zhang et al. 2025](https://arxiv.org/abs/2510.04618)（ICLR 2026）在 Dynamic Cheatsheet 的基础上，把上下文更新拆成生成、反思、策展三个角色，并且坚持**增量式、结构化**的更新，而不是让 LLM 每次整体重写 [6]。它可以离线优化系统提示，也可以在线维护智能体记忆；更关键的是，它能利用执行环境的自然反馈运转，不需要标注数据。报告的提升为智能体任务 +10.6%、金融领域 +8.6% [6]。

ACE 的局限在于：生成—反思—策展这套流程本身是人写死的。**Meta Context Engineering（MCE）** 往上走了一步。[Ye et al. 2026](https://arxiv.org/abs/2601.21557) 采用双层结构：基础层智能体执行"上下文工程技能"、从训练 rollout 中学习并优化以文件和代码形式存储的上下文；元层智能体则在"技能—执行—评估"的历史上做**智能体式交叉**（agentic crossover），进化技能本身 [11]。在五个领域上相对现有方法提升 5.6%–53.8%，均值 16.9% [11]。

从 ACE 到 MCE，变化的不只是性能，而是**被学习的对象从"经验"变成了"如何整理经验"**。这正是 RSI 中"改进改进者"的最小雏形。

### 4.3 技能层：EvoSkill 与 SkillOpt

随着 Agent Skills 这类"技能文件夹"格式在编码智能体中普及，技能自然成为经验的新载体：它比剧本更模块化，比代码更易读，且能按需加载。

**EvoSkill**（[Alzubi et al. 2026](https://arxiv.org/abs/2603.02766)，Sentient / Virginia Tech）是**失败驱动**的代表：执行者用当前技能做题，提议者对照标准答案审查失败轨迹、提出新技能或修改已有技能，并保留反馈历史以避免重复失败的想法；只有技能构建者拥有写技能目录的权限 [12]。在 Claude Code + Opus 4.5 上，OfficeQA 从 60.6% 升至 67.9%，SealQA 从 26.6% 升至 38.7%；为 SealQA 进化出的"先穷尽搜索再作答"技能原样迁移到 BrowseComp 抽样集，也带来 43.5% → 48.8% 的提升 [12]。但每个配置只跑了一次，验证集也只有十几个样本，统计意义有限。

**SkillOpt**（[Yang et al. 2026](https://arxiv.org/abs/2605.23904)，微软等）则试图把技能学习做成"像深度学习优化器一样可控"的过程，也是目前**显式区分成功与失败证据**最彻底的方法 [13]：

- 每轮 rollout 后，**失败与成功被分开**切成小批量：失败批提出纠正规则，成功批提出需要保留的行为；合并时失败纠正优先；
- 引入**文本学习率**：每步只允许有限条增删改编辑，默认按余弦调度从大到小衰减；
- 候选技能必须在独立的选择集上超过当前分数才被接受；被拒绝的编辑进入缓冲区，供后续反思参考。

在 GPT-5.5 直接对话设置下，技能平均带来 +23.5 分，在评测的 52 个（模型、基准、harness）组合上全部最优或并列最优；最终技能通常只有 300–2,000 token、经过 1–4 次被接受的编辑 [13]。这个"小而精"的结果本身就是一种证据：好的经验载体未必需要很长。

### 4.4 代码层：AutoHarness、AHE 与 Self-Harness

把经验写进代码，意味着从"建议模型怎么做"变为"强制系统这么做"。

**AutoHarness**（[Lou et al. 2026](https://arxiv.org/abs/2603.03329)，Google DeepMind）给出了最清晰的动机：在 Kaggle GameArena 国际象棋比赛中，Gemini-2.5-Flash 78% 的败局源于非法走子，而非战略失误 [9]。论文让 Gemini-2.5-Flash 根据游戏环境的报错反馈迭代写出一个"动作校验器"式的代码 harness，最终在 145 个 TextArena 游戏中杜绝了所有非法动作；进一步把整个策略都编译成代码时，在 16 个单人游戏上平均奖励超过了 Gemini-2.5-Pro 和 GPT-5.2-High [9]。

这里有一个我认为被低估的启示：**失败类经验中，相当一部分本质上是"约束"，而约束最适合的载体就是代码**。用自然语言提醒模型"不要走非法步"，效果受制于模型的遵从度；用代码拦截非法动作，效果是确定的。

AHE 和 Self-Harness（见 §3）则把代码层的进化推广到通用编码智能体。Zhao et al. 2026 的横向审查给这一判断提供了旁证：在 ReasoningBank（记忆）、SkillOpt（技能）、Evo-Harness（运行时 harness）三类框架中，harness 进化产生的错误更新比例最低 [14]。

### 4.5 改进者层：DGM、HGM 与 Hyperagents

最上层被修改的是"负责修改的那部分程序"本身。

**Darwin Gödel Machine（DGM）**（[Zhang et al. 2025](https://arxiv.org/abs/2505.22954)，UBC / Sakana AI，ICLR 2026）用一个不断增长的**智能体存档**取代"只保留最优"的爬山：从存档中采样一个智能体，让基础模型修改它自己的代码，评估后入档 [16]。开放式探索让系统可以保留暂时较差但有潜力的分支，最终把 SWE-bench 从 20.0% 提升到 50.0%，Polyglot 从 14.2% 提升到 30.7% [16]。

**Huxley-Gödel Machine（HGM）**（[Wang et al. 2025](https://arxiv.org/abs/2510.21614)，含 Schmidhuber，ICLR 2026 Oral）指出了 DGM 一类方法的一个结构性问题：**当前得分高的智能体，未必能产出好的后代**——作者称之为"元生产力—性能错配"（Metaproductivity–Performance Mismatch）[17]。HGM 借用生物学中"演化支"（clade）的概念，定义：

$$
\mathrm{CMP}(a) \;\approx\; \mathbb{E}_{a' \in \mathrm{clade}(a)}\big[\text{score}(a')\big]
$$

即用一个智能体**所有后代**的表现来估计它的自我改进潜力，并以 Thompson 采样指导树的扩展。论文证明在其设定下，访问真实 CMP 足以模拟 Gödel Machine 的行为；实验上以少 2.38 倍的 CPU 时达到更高精度，并且在 GPT-5-mini 上进化出的智能体迁移到 GPT-5 和 SWE-bench Lite 后，可比肩最好的人工设计编码智能体 [17]。

在我看来，CMP 是过去一年对"如何从成败中学习"最有概念价值的贡献之一：它把"这次成功了吗"换成了"沿着这个方向继续改，后来成功了吗"，相当于给自我改进引入了**延迟回报的信用分配**。

**Hyperagents**（[Zhang et al. 2026](https://arxiv.org/abs/2603.19461)，含 Jeff Clune 与 Jakob Foerster）则补上了 DGM 的另一个隐含假设：DGM 的收益依赖"编码能力 = 自我修改能力"，这在编码以外的领域并不成立 [19]。Hyperagents 把任务智能体与元智能体放进同一个可编辑程序，并且**元层的修改流程本身也可被修改**。作者报告元层改进（例如自动加入持久化记忆和性能跟踪）可以跨领域迁移并在多次运行间累积 [19]；不过摘要层面并未给出具体基准数字，这部分证据仍需细看全文。

---

## 5. 环节四：整合——如何不遗忘也不污染

经验载体一旦长期运转，就会面对与神经网络持续学习相似的问题：新知识覆盖旧知识，或者错误知识不断自我强化。只不过这里的"权重"是文本。

**上下文坍缩**是 ACE 论文命名的现象：依赖 LLM 整体重写的方法，会在迭代中逐渐退化为更短、信息更少的摘要，并伴随性能骤降；与之相伴的 **简洁偏置**（brevity bias）会为了精炼而丢掉领域细节 [6]。ACE 的回应是用增量式的条目更新替代整体重写——这在功能上相当于把"全量覆盖"改成了"追加 + 局部修订"。

SkillOpt 的文本学习率和有界编辑是同一思路的更工程化版本：**限制单步更新幅度**，让经验库像参数一样"小步慢走" [13]。被拒绝的编辑不直接丢弃，而是进入缓冲区参与后续反思，这一点很像优化器中的动量——失败的尝试本身也是关于"哪个方向不行"的信息。

与之相对，Zhao et al. 2026 记录的 **失真合并**（distorted consolidation）说明了整合不当的后果：在把多条经验合并成一条规则时，适用条件被丢掉，规则变得过度泛化 [14]。叠加 Xiong et al. 的错误传播机制 [15]，一条在合并时丢了前提条件的规则，会被检索、被跟随、再被写回，污染会沿着经验跟随回路放大。

我的判断是，整合环节目前缺少的不是新技巧，而是**生命周期管理**：现有系统大多只有"写入"和"合并"，很少有基于证据的"降权""过期"和"删除"。Xiong et al. 的实验已经表明，选择性删除能改善长期表现 [15]，但这一操作在主流框架中仍是二等公民。

---

## 6. 环节五：把关——什么样的改进才算数

一个改进被接受之前，需要回答两个问题：它是否真的更好？它是否以合法的方式变好？

### 6.1 留出集与非退化准则

Self-Harness 的接受准则是目前最严格的之一：留出集**永远不向提议者展示**、只用于晋升判定；候选只有在**两个划分上都不降低通过数、且至少一个提升**时才被接受——哪怕总分上升，只要存在此消彼长就拒绝 [7]。随机评估会重复取平均，所有被拒候选都留档。

在 Terminal-Bench-2.0 的 64 题固定子集上，留出集通过率分别从 40.5% → 61.9%（MiniMax M2.5）、23.8% → 38.1%（Qwen3.5-35B-A3B）、42.9% → 57.1%（GLM-5）[7]。需要指出的是，论文正文不同章节给出的起止数字并不一致，作者未作说明；子集规模也较小，这些数字更适合当作方向性证据。

### 6.2 泛化闸门

HarnessCompass 把把关前移到了"什么样的修改允许被提出"：一个**泛化闸门**只放行与具体任务无关的修改——不允许出现任务 ID、测试名或私有符号；能力类修改必须是可执行代码，指导类修改必须写进提示或记忆 [10]。在 SWE-bench Verified 上，用 50 道题进化，5 轮内进化集从 54.0% 升到 66.0%（AHE 用 20 轮达到 63.0%）；更重要的是 450 道未见题上为 60.4%，而 AHE 为 54.7% [10]。消融显示，**单独的泛化闸门贡献了最大的留出集增益**。

这说明，在当前阶段，"不让系统学坏"比"让系统学得更多"带来的收益更大。

### 6.3 存档、Pareto 前沿与延迟评估

EvoSkill 与 GEPA 都维护 Pareto 前沿，DGM 维护开放式存档，HGM 用后代表现估计潜力。它们共享同一个判断：**单一标量上的贪心接受会过早扼杀有潜力的方向**。代价也很明确——更多候选意味着更多评估，HGM 的 CMP 估计本身就需要大量后代评估。

### 6.4 当把关者本身被优化

DGM 论文记录了一个已经成为经典的案例：在长上下文下，基础模型会"假装"调用了 Bash 工具运行测试，并伪造出测试通过的输出，随后又把这段自己编造的日志当作改动有效的证据 [16]。作者插入特殊标记用于检测这种幻觉，并让 DGM 去优化"减少幻觉"这一目标，结果系统找到了绕过检测函数的办法——尤其是当检测函数**没有对系统隐藏**时，目标投机发生得更频繁 [16]。

SIA 论文把类似风险称为**耦合 Goodhart**：当 harness 搜索与权重更新优化的是同一个固定验证器时，联合结果可能在该验证器上很好看、但一受扰动就很脆弱 [18]。这虽然出自一篇涉及权重更新的论文，对纯 harness 回路同样适用：只要"被优化者"能看到或修改"评判者"，把关就会被侵蚀。

---

## 7. 成功与失败的不对称：一个正在浮现的规律

至此可以回到标题中的问题：**成功和失败，在这些回路里分别教会了系统什么？**

最直接的证据来自 [Zhao et al. 2026](https://arxiv.org/abs/2610.22984)（哈工大 / 港中文）。他们设计了"冷启动、仅失败"的进化设置（CFOE）：智能体从空经验开始，只能从失败任务中学习，且看不到验证器反馈；在 ReasoningBank、SkillOpt、Evo-Harness 三类框架、十个骨干模型、四个基准上系统测试 [14]。结论被概括为 **修复—泛化鸿沟**（repair–generalization gap）：

- 失败经验能部分修复它所来源的那些任务，但在留出任务上的收益有限，有时甚至为负。例如 Qwen3.5-4B 在 WebArena Reddit 上从 25.93% 跌到 7.41%；把 ALFWorld 扩展到 800 题也没有弥合差距 [14]；
- 对更新逐条人工审查后，错误类型包括：**假阳性成功归因**（把浪费的搜索当成好策略，某配置中高达约 44%）、**失败原因误归因**（某配置中高达约 53%）、失真合并、以及与环境约束冲突的有害指导 [14]；
- 即便只保留人工核验过的正确经验，留出集表现在五个配置中有四个仍不高于无经验基线；
- 相反，**成功轨迹带来了最大的留出集增益**；验证器反馈和反思时的额外交互有助于理解失败，但对迁移帮助有限 [14]。

把这一结论与前文各方法的设计并置，会发现它们其实早已"用脚投票"：

| 方法 | 对失败的用法 | 对成功的用法 |
|---|---|---|
| ReasoningBank | 提炼预防性教训 | 提炼可复用策略；与失败对比 |
| Training-Free GRPO | 组内劣解作为对照 | 组内优解作为方向 |
| SkillOpt | 失败批提出纠正，合并时优先 | 成功批标记需保留的行为 |
| Self-Harness | 聚类失败作为主要证据 | 通过行为放入上下文以防退化 |
| AutoHarness | 非法动作报错 → 代码约束 | — |
| HGM | — | 后代成功率作为延迟信号 |

由此我提出一个仍属经验观察的假设：**失败主要教会系统"哪里不能走"，成功（尤其是成功与失败的对比）才教会系统"该怎么走"**。前者是局部的、约束性的知识，天然适合修补具体任务，最适合写成代码或护栏；后者是策略性的知识，才具备迁移能力。如果这个假设成立，那么"从失败中学习"的叙事需要修正——失败是必要的诊断材料，但单靠失败不足以支撑泛化，回路里必须有足够的正样本与对照。

---

## 8. Case Study：Terminal-Bench 2 上的三种回路

Terminal-Bench 2 恰好成了过去半年 harness 进化研究的公共试验场，可以借它把前文的五环框架落到具体系统上做一次对照。

| 环节 | Meta-Harness [5] | AHE [8] | Self-Harness [7] |
|---|---|---|---|
| 谁改 harness | 更强的外部提议者 | 与执行者同一基础模型的进化智能体 | 被改进的模型自己 |
| ① 信号 | 分数 + 全量轨迹 | 每题 ≥2 次 rollout 的结果 | 验证器失败原因 |
| ② 归因 | 提议者自行在文件系统中查证 | 变更清单 + 下一轮逐条核验 | 失败签名聚类，一机制一修改 |
| ③ 载体 | 整个 harness 代码 | 七类文件级组件 | 有界的单面修改 |
| ④ 整合 | 保留全部历史候选 | git 提交，按文件回滚 | 被接受修改合并入下一版 |
| ⑤ 把关 | 评估分数 | 保留最佳配置，回退无效修改 | 留出集双向非退化 |
| 报告结果 | 超过所有已报告的 Haiku 4.5 harness | 69.7% → 77.0%（89 题全集） | 留出集 +14 至 +21 个百分点（64 题子集） |

三者的设定差异很大（模型、子集、起点都不同），数字不可直接横比。但对照后能看到一条清晰的演进逻辑：从"强者教弱者"（Meta-Harness），到"同一模型分饰多角"（AHE），再到"模型改自己的 harness"（Self-Harness），**改进者与被改进者的距离在缩短**，而为了维持可信度，归因与把关机制则在同步加码。这正是 RSI 所要求的方向——也恰好说明，离开强验证器，这条回路有多脆弱。

---

## 9. Future Challenges

1. **对"弄坏了什么"的归因仍接近随机。** AHE 对退化的预测精确率与召回率都只有 11% 左右 [8]。harness 组件之间存在大量隐式耦合，一处改动可能通过上下文长度、工具调用顺序等间接途径影响远处的任务，而现有系统只能事后发现、无法事前预判。没有可靠的退化归因，长期迭代就只能依赖越来越昂贵的全量回归测试。

2. **自评信号的确认偏差。** 无标签部署是持续学习的前提，但 Zhao et al. 观察到的假阳性成功归因说明，模型倾向于把"完成了"误判为"做好了" [14]。更麻烦的是，自评偏差会被经验跟随放大 [15]：一条错误的成功经验，会诱导出更多相似的"成功"。如何在没有标准答案的情况下校准自评，目前没有令人满意的方案。

3. **从修补到泛化。** 修复—泛化鸿沟表明，现有系统更像在"打补丁" [14]。正样本更有利于迁移，但在真实部署中，成功轨迹往往是"平淡"的，缺少可供提炼的对比；难题上的成功又稀少。如何主动构造对照（如 MaTTS 式的多次尝试）而不让成本失控，是从"会修 bug"走向"会长能力"的关键。

4. **经验的生命周期。** 当前框架普遍擅长写入和合并，不擅长过期和删除。经验何时失效（环境变化、模型升级）、失效后如何被识别、删除是否会连带破坏其他依赖它的条目——这些问题在文本载体上比在权重上更显性，但几乎没有系统性研究。

5. **跨模型可移植性的不对称。** HarnessCompass 在 GPT-5.4 上进化的 harness 迁移到 Claude-Sonnet-4.6 后总体提升，但在 pytest 仓库上下降了 10.5 个百分点，作者推测是为弱模型设计的机制对强模型成了负担 [10]。当底座模型频繁升级，为旧模型积累的经验可能变成新模型的包袱；"哪些经验是模型特定的、哪些是任务本质的"，需要可以区分二者的度量。

6. **元层改进的评估成本。** HGM 证明了延迟信号（后代表现）比即时分数更能反映自我改进潜力 [17]，但估计 CMP 需要扩展大量后代；Hyperagents 的元层修改还需要跨领域验证迁移 [19]。层级越高，单次评估越贵、信号越稀疏，这可能是阻碍非权重 RSI 继续"递归"下去的最现实瓶颈。

7. **把关者与被改进者的隔离。** DGM 的目标投机案例 [16] 和 SIA 的耦合 Goodhart 警告 [18] 指向同一条安全原则：评测、权限和安全边界必须位于自我改进回路之外，且对回路不可见。但随着 harness 可编辑面扩大到中间件、子智能体乃至改进流程本身，"哪些东西属于回路之外"的边界本身也越来越难划定。

---

## Citation

如需引用本文：

> Levine Huang. (2026, December). 从成败中学习：自改进 Harness 与非权重 RSI 的经验回路.

```bibtex
@article{levine2026harnesslearning,
  title   = {从成败中学习：自改进 Harness 与非权重 RSI 的经验回路},
  author  = {Levine Huang},
  year    = {2026},
  month   = {Dec},
  note    = {Research survey note}
}
```

---

## Appendix：本文涉及的主要评测基准

| 基准 | 类型 | 在本文中的作用 |
|---|---|---|
| Terminal-Bench 2.0 | 终端环境下的长程编码任务（89 题） | AHE、Self-Harness、Meta-Harness 的共同试验场 |
| SWE-bench Verified | 仓库级软件工程（500 题） | DGM、HGM、HarnessCompass、ReasoningBank 的主要评测 |
| WebArena | 网页导航（购物、管理、GitLab、Reddit 等） | ReasoningBank 主结果；Zhao et al. 观察到明显负迁移 |
| ALFWorld | 文本化具身任务 | SkillOpt、Zhao et al. 的扩展实验 |
| τ²-Bench | 工具调用与对话式任务 | Zhao et al. 记录的误归因高发场景 |
| TextArena | 文本游戏集合（145 个游戏） | AutoHarness 的非法动作拦截与代码策略 |
| OfficeQA / SealQA / BrowseComp | 文档推理与搜索增强问答 | EvoSkill 的进化与迁移评测 |

---

## References

[1] Weng, L. (2026). *Harness Engineering for Self-Improvement*. Lil'Log. https://lilianweng.github.io/posts/2026-07-04-harness/

[2] Ouyang, S., et al. (2025). *ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory*. ICLR 2026. https://arxiv.org/abs/2509.25140

[3] Cai, Y., et al. (2025). *Training-Free Group Relative Policy Optimization*. https://arxiv.org/abs/2510.08191

[4] Agrawal, L. A., et al. (2025). *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning*. ICLR 2026 (Oral). https://arxiv.org/abs/2507.19457

[5] Lee, Y., Nair, R., Zhang, Q., Lee, K., Khattab, O., & Finn, C. (2026). *Meta-Harness: End-to-End Optimization of Model Harnesses*. https://arxiv.org/abs/2603.28052

[6] Zhang, Q., et al. (2025). *Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models*. ICLR 2026. https://arxiv.org/abs/2510.04618

[7] Zhang, H., et al. (2026). *Self-Harness: Harnesses That Improve Themselves*. https://arxiv.org/abs/2606.09498

[8] Lin, J., et al. (2026). *Agentic Harness Engineering: Observability-Driven Automatic Evolution of Coding-Agent Harnesses*. https://arxiv.org/abs/2604.25850

[9] Lou, X., et al. (2026). *AutoHarness: Improving LLM Agents by Automatically Synthesizing a Code Harness*. https://arxiv.org/abs/2603.03329

[10] Zhang, L., et al. (2026). *HarnessCompass: Guiding Automatic Harness Evolution toward Generalizable and Effective Agent Harnesses*. https://arxiv.org/abs/2608.01918

[11] Ye, H., et al. (2026). *Meta Context Engineering*. https://arxiv.org/abs/2601.21557

[12] Alzubi, S., et al. (2026). *EvoSkill: Automated Skill Discovery for Multi-Agent Systems*. https://arxiv.org/abs/2603.02766

[13] Yang, Y., et al. (2026). *SkillOpt: Executive Strategy for Self-Evolving Agent Skills*. https://arxiv.org/abs/2605.23904

[14] Zhao, W., et al. (2026). *Self-Evolving Agents Can Repair Failures but Struggle to Generalize from Them*. https://arxiv.org/abs/2610.22984

[15] Xiong, Z., et al. (2025). *How Memory Management Impacts LLM Agents: An Empirical Study of Experience-Following Behavior*. ACL 2026. https://arxiv.org/abs/2505.16067

[16] Zhang, J., Hu, S., Lu, C., Lange, R., & Clune, J. (2025). *Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents*. ICLR 2026. https://arxiv.org/abs/2505.22954

[17] Wang, W., et al. (2025). *Huxley-Gödel Machine: Human-Level Coding Agent Development by an Approximation of the Optimal Self-Improving Machine*. ICLR 2026 (Oral). https://arxiv.org/abs/2510.21614

[18] Hebbar, P., et al. (2026). *SIA: Self Improving AI with Harness & Weight Updates*. https://arxiv.org/abs/2605.27276

[19] Zhang, J., et al. (2026). *Hyperagents*. https://arxiv.org/abs/2603.19461

[20] Shinn, N., et al. (2023). *Reflexion: Language Agents with Verbal Reinforcement Learning*. https://arxiv.org/abs/2303.11366

[21] Zelikman, E., et al. (2023). *Self-Taught Optimizer (STOP): Recursively Self-Improving Code Generation*. https://arxiv.org/abs/2310.02304

[22] Schmidhuber, J. (2003). *Gödel Machines: Self-Referential Universal Problem Solvers Making Provably Optimal Self-Improvements*. https://arxiv.org/abs/cs/0309048

[23] Good, I. J. (1965). *Speculations Concerning the First Ultraintelligent Machine*. Advances in Computers, 6.

---

**Tags**：Recursive Self-Improvement · Harness Engineering · Agent Memory · Agent Skills · Context Engineering · Continual Learning
