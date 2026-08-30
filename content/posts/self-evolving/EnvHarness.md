---
draft: true
tags: [harness-engineering, environment-awareness]
---


# EnvHarness：给静态世界装上“训练场改造器”，让 Agent 学会在自身弱点上迭代

**当大模型 Agent 的能力开始由“读了多少文本”转向“在多少环境中摸爬滚打”时，一个关键瓶颈正在浮现：环境本身太死板。**
最新论文 *EnvHarness: Awakening Static Worlds for Agent Learning* 提出，与其不断从零生成新的训练环境，不如为已有环境加上一层可编程的外部“改造器”——在不触碰原始环境代码和验证器的前提下，按 Agent 当下暴露的弱点，动态改变任务起点、交互规则和任务链路。

这项工作的核心比喻很直观：过去，人们会给一个冻结的语言模型外挂工具、记忆、执行循环，使其从“会说话的模型”变成能完成任务的 Agent；如今，EnvHarness 试图把同样的思路用于 Agent 的另一侧——**不改 Agent 的大脑，也不重建世界，而是在世界与 Agent 的接口处安装一套可插拔的训练装置。** [EnvHarness 概念](https://www.alphaxiv.org/abs/2608.19880?page=2)

这不是简单的“增加任务数量”，而是一种把环境改造成**会针对学习者出题的训练场**的方法。论文作者称，配套的自动化系统 EnvRigger 会**观察 Agent 成功与失败的执行轨迹，诊断其具体薄弱环节，生成环境改造组件，再通过新的 rollout 验证这些组件是否既能让 Agent 学到缺失能力、又不至于把任务变成不可解**。 [EnvRigger 工作流](https://www.alphaxiv.org/abs/2608.19880?page=3)

---

## 一、问题不只是“环境不够多”，而是“环境不会因人施教”

LLM Agent 的训练越来越依赖交互环境：网页、代码仓库、办公软件、具身任务空间等。环境负责呈现任务、维护状态、响应动作，并在最后给出是否成功的判定。问题在于，真实可用的训练环境往往由人工制作，开发成本高，因此大多是静态的：无论面对初学者还是高手，它都以同一种方式运行。 [静态环境瓶颈](https://www.alphaxiv.org/abs/2608.19880?page=2)

这种静态性带来两重损失：

1. **缺少针对性。** 一个 Agent 可能不是不会写代码，而是习惯在没有运行测试的情况下直接提交补丁；也可能不是不会浏览网页，而是在长观察文本中遗漏关键约束。固定任务很难稳定地把训练压力施加在这些具体缺口上。
2. **容易学完即饱和。** 当 Agent 已经能解决现有任务，重复在相同环境中采样，得到的往往只是重复经验，而不是新的能力边界。

过去的应对路线通常是“生成更多环境”，例如让模型模拟环境、生成新的任务实例，甚至合成完整的工具与世界。这类路线包括 [GenEnv](https://www.alphaxiv.org/abs/2512.19682)、[EnvGen](https://www.alphaxiv.org/abs/2403.12014)、[Agent-World](https://www.alphaxiv.org/abs/2604.18292) 等。它们的共同愿景是扩大可供 Agent 训练的世界供给。

但 EnvHarness 的作者认为，“造世界”有两个结构性问题：

- **高度领域特化。** 为网页 Agent 写的环境生成管线，通常难以直接迁移到软件工程或办公自动化任务。
- **验证成本高且可能失真。** 如果环境状态转移和成功判定也由 LLM 生成或模拟，模型幻觉可能污染任务逻辑或验证信号。论文将这种风险概括为 transition hallucination 与 evaluation drift：世界本身和评分器都可能悄悄偏离原始任务定义。 [与生成式环境对比](https://www.alphaxiv.org/abs/2608.19880?page=20)

EnvHarness 选择了一条更保守、也更工程化的路线：**保留原环境的“物理定律”和裁判，不去伪造一个新世界；只在交互入口处重写训练条件。**

如果把原始 benchmark 看作一座经过认证的考试大楼，那么传统环境生成像是另建一座新楼，连考题、门禁和判卷系统都得重新做；EnvHarness 则是在原楼里加设不同入口、限制某些通道、调整考场起始位置，或把两场考试串成一场长考。大楼的承重结构和判卷规则仍然不变。

---

## 二、EnvHarness 改的是什么：不改环境内核，只改交互接口

论文将一个环境形式化为：

$$
E=(S,A,O,T,R,s_0)

$$

其中，$S$ 是状态空间，$A$ 是动作空间，$O$ 是观察空间，$T$ 是状态转移函数，$R$ 是由验证器给出的奖励或评价，$s_0$ 是初始状态。

EnvHarness 对环境施加一个外部变换 $w$：

$$
E' = w(E)

$$

关键在于，$w$ 不应直接篡改底层 simulator 或环境实现，而是在标准交互接口——如 `reset()`、`step(action)`、`observe()`——的边界实施改造。作者强调，这使得原有的 ground-truth 评估逻辑得以保留：最终任务仍由原始、可信的验证器评分。 [形式化定义](https://www.alphaxiv.org/abs/2608.19880?page=4)

![[Pasted image 20260823120856.png]]

论文提出了三类基础组件。

### 1. Stage：改写起跑线

Stage 在 `reset()` 时改变任务初始条件。
例如，在“把干净杯子放到桌上”的任务中，原始环境可能把杯子放在显眼位置；Stage 可以把杯子藏进抽屉，迫使 Agent 先展示空间搜索能力。

它的作用不是把任务换成另一题，而是将原来任务中被忽略的子能力——搜索、定位、准备步骤——放到前台。

### 2. Contract：改写交互契约

Contract 对动作、观察或状态转移施加约束。
它可以截断过长观察文本，考察 Agent 在部分可观测条件下的表现；也可以限制某类动作、要求满足某个前置条件，或阻断无效的重复动作循环。

论文给出一个软件工程例子：若 Agent 修复代码后企图直接提交、却没有运行测试，Contract 会拒绝该提交，并要求先执行测试套件。这样，原本可能被 Agent 跳过的“验证修复”步骤，就变成任务可继续推进的必要条件。 [验证驱动约束](https://www.alphaxiv.org/abs/2608.19880?page=12)

### 3. Chain：把短任务串成长任务

Chain 将多个基础环境按顺序连接成一个扩展 episode。
它试图训练的是长程目标保持能力：Agent 不仅要完成前半段任务，还要在状态转换后继续完成后续目标。

这个设计颇像把短跑训练改成接力赛。短跑可以测试瞬时执行力，接力赛则会暴露“完成一段后是否丢失全局目标”的问题。

三种组件可叠加，但其组合**不可交换**：先隐藏物品、再截断观察，与先截断观察、再初始化隐藏物品，最终产生的环境可能不同。换言之，EnvHarness 不是一组彼此独立的开关，而更像一层有顺序的中间件栈。 [组件组合](https://www.alphaxiv.org/abs/2608.19880?page=6)

---

## 三、EnvRigger：不是盲目加难度，而是诊断后“对症出题”

EnvHarness 的组件本身是 policy-agnostic 的：一个 Contract 可以被不同 Agent 使用。但**该使用哪个组件、参数设为多少、以什么顺序叠加**，必须取决于具体任务和当前 Agent 的行为。

论文将这一过程写为：

$$
E' = H(E,t;\pi)
= (w_k \circ w_{k-1} \circ \cdots \circ w_1)(E)

$$

其中，$t$ 是任务，$\pi$ 是待改进的 policy。目标不是检查模型权重，而是把 policy 当作黑箱，仅根据它实际执行出来的轨迹设计训练环境。 [任务—策略条件化](https://www.alphaxiv.org/abs/2608.19880?page=6)

负责这一过程的是 EnvRigger。其工作流可概括为四步：

```mermaid
flowchart LR
  A[Observe<br/>收集轨迹] --> B[Diagnose<br/>定位行为缺陷]
  B --> C[Write<br/>生成 Harness 组件]
  C --> D[Validate<br/>新轨迹验证]
  D -->|有效且仍可解| E[接受环境]
  D -->|无效或过难| C
```

- **Observe：** 在基础任务上运行 Agent，收集成功和失败轨迹。
- **Diagnose：** 识别系统性行为问题，例如重复动作、长观察解析失败、误解工具约束。
- **Write：** 生成针对这些问题的 Stage、Contract 或其他组件。
- **Validate：** 用新的 rollout 检验改造后的环境是否确实提供合适的学习信号；失败候选会被丢弃或修改。 [四阶段流程](https://www.alphaxiv.org/abs/2608.19880?page=6)

值得注意的是，这里的“适应”不等于一味提高难度。论文明确指出：当 policy 很弱时，改造方向可以是拆分步骤、降低复杂度、提供脚手架；当 policy 已经完美通过时，才应提高要求，避免环境过于宽松。 [诊断方向](https://www.alphaxiv.org/abs/2608.19880?page=6)

这使 EnvHarness 更接近一种**自动化课程设计器**。它并非要求 Agent 一次跨越能力鸿沟，而是试图找到“刚好能暴露问题、又不会让学习完全失去反馈”的训练台阶。

[最近发展区机制](_archive/03-大模型/AI_Agent/0.1.5.2.1-最近发展区_v4.md)

---

## 四、实验：五类 benchmark 上的收益，不只体现在成功率

论文在五个 benchmark、四类任务域中测试了方法：

- 文本化具身任务：[ALFWorld](https://www.alphaxiv.org/abs/2010.03768)
- Web 交互：WebArena
- 软件工程：SWE-bench Verified
- 办公自动化：OfficeQA、[SpreadsheetBench](https://www.alphaxiv.org/abs/2406.14991)

在主要的 skill-based learning 设置中，作者让 EnvRigger 产生定制环境，再从 Agent 在这些环境中的轨迹提取技能，方式沿用 [ReasoningBank](https://www.alphaxiv.org/abs/2509.25140) 的思路；然后将携带技能的 Agent 评测于严格分离的 held-out 测试实例。不同方法使用相同的种子实例、环境数量、技能提取流程和 policy 模型，以尽量隔离“环境来源”带来的影响。 [实验设置](https://www.alphaxiv.org/abs/2608.19880?page=8)

### 主结果：原始环境常常不够，甚至可能把 Agent 带偏

在 [ALFWorld](https://www.alphaxiv.org/abs/2010.03768) 上，EnvHarness 训练出的技能使平均成绩从原始环境技能的 62.4 提升至 68.3；在分布外任务上，成绩从 61.4 提升至 70.4，绝对增加 9.0 个点。 [ALFWorld 结果](https://www.alphaxiv.org/abs/2608.19880?page=9)

在 SWE-bench Verified 上，成功率从原始环境技能的 49.88% 提升至 52.58%；平均执行步数则从 55.01 降至 49.61。也就是说，模型不仅多解决了问题，而且少走了弯路。相较不使用技能的 47.67% 成功率、53.58 平均步数，EnvHarness 同时改善了效果与效率。 [SWE-bench 结果](https://www.alphaxiv.org/abs/2608.19880?page=9)

<!-- Bar Chart: SWE-bench Verified：不同环境来源训练出的技能效果 -->

该结果的解释很有启发性：原始环境并不天然是优质训练数据。论文发现，在 SpreadsheetBench 中，直接从未改造环境抽取的技能，其 Pass@1 从无技能时的 46.44 降至 45.88；这说明重复经历既有任务可能沉淀出冗余甚至次优的策略。相比之下，EnvHarness 的 Pass@1 为 49.15。 [SpreadsheetBench 结果](https://www.alphaxiv.org/abs/2608.19880?page=9)

### 对比专用生成器：统一接口并不意味着性能妥协

作者将 EnvHarness 与适用于特定领域的环境生成方法进行比较。

- 在 [ALFWorld](https://www.alphaxiv.org/abs/2010.03768) 上，EnvHarness 的平均分为 68.3，超过 [GenEnv](https://www.alphaxiv.org/abs/2512.19682) 的 62.6；在 OOD 部分则是 70.4 对 61.9。
- 在 SWE-bench Verified 上，EnvHarness 的成功率为 52.58，高于 [SWE-Gym](https://www.alphaxiv.org/abs/2412.21139) 相关的 SWE-smith 基线所给出的 50.12，并且每个 episode 少用约 5.1 个执行步骤。 [跨域比较](https://www.alphaxiv.org/abs/2608.19880?page=9)

这组比较支持了论文的中心判断：**对当前学习者的能力边界进行定向塑形，可能比无条件地扩充环境数量更有效。**

---

## 五、环境越多，为什么 EnvHarness 没有更快“学平”？

环境规模扩张是该文一个重要卖点。作者在 SWE-bench Verified 上，将训练环境数量扩展到 300 个，并保持 policy、环境预算、技能提取与检索协议一致。

结果显示：

- EnvHarness 路线从 47.67% 上升至 54.79%，累计提高 7.12 个点；
- 原始环境扩展到同等预算后为 52.13%；
- 生成环境路线为 50.37%。 [环境规模扩展](https://www.alphaxiv.org/abs/2608.19880?page=11)

<!-- Bar Chart: 300 个训练环境预算下的 SWE-bench Verified 成功率 -->

这里真正的差别不是“谁拥有更多题目”，而是“谁在每一轮都根据 Agent 已学会什么、还没学会什么来安排下一批题目”。论文称，EnvHarness 会针对已经积累技能的 policy 继续合成下一批环境，因此环境和 Agent 形成持续共同演化；而两个对照组的环境批次独立于学习者状态。 [共同演化机制](https://www.alphaxiv.org/abs/2608.19880?page=11)

这类似于健身训练中“每周固定做同一套动作”与“教练依据上一周表现调整负重、动作范围和组合”的差别。两者都在增加训练量，但只有后者在追踪能力边界。

---

## 六、对强化学习也有效，但收益并非无条件普适

论文还测试了在线 RL：使用 Qwen3-8B-base 作为 policy，通过 [DeepSeekMath](https://www.alphaxiv.org/abs/2402.03300) 中提出的 GRPO 进行优化，在 [ALFWorld](https://www.alphaxiv.org/abs/2010.03768) 与 WebShop 环境中对比直接训练于原始环境和训练于 EnvHarness 环境的效果。 [RL 设置](https://www.alphaxiv.org/abs/2608.19880?page=10)

结果是：


| 任务                            | 原始环境训练 | EnvHarness 环境训练 |                                                               变化 |
| --------------------------------- | -------------: | --------------------: | -------------------------------------------------------------------: |
| ALFWorld In-Distribution 成功率 |         81.4 |                87.9 |  +6.5 点[RL 结果](https://www.alphaxiv.org/abs/2608.19880?page=10) |
| ALFWorld OOD 成功率             |         89.6 |                88.8 | −0.8 点[RL 结果](https://www.alphaxiv.org/abs/2608.19880?page=10) |
| WebShop 得分                    |         75.6 |                79.2 |  +3.6 点[RL 结果](https://www.alphaxiv.org/abs/2608.19880?page=10) |
| WebShop 成功率                  |         66.0 |                67.4 |  +1.4 点[RL 结果](https://www.alphaxiv.org/abs/2608.19880?page=10) |

结果显示，EnvHarness 提供的不只是“更适合提炼 skill 的离线轨迹”，也能作为在线 policy 优化的训练信号。不过，ALFWorld 的 OOD 指标出现小幅回落，意味着定向塑形并不自动保证所有泛化维度同步提升。作者将其描述为轻微权衡，而不是全面胜出。 [RL 权衡](https://www.alphaxiv.org/abs/2608.19880?page=10)

这是理解该技术时不能略过的一点：**如果环境的定制目标过于贴近当前 policy 的短期缺陷，训练过程可能更擅长补洞，却未必总能提升最远距离的分布外泛化。**

---

## 七、Chain 的价值：成功率之外，训练 Agent 不要“做完一件事就忘”

Chain 组件单独训练出的技能，在 SWE-bench Verified 上并未带来最高成功率：其成功率为 49.63，略低于原始环境技能的 49.88。但它把平均执行步数从 53.58 显著压缩至 41.96。
当 Chain 技能与 Stage/Contract 技能结合后，成功率达到 54.30，平均步数为 43.12，形成论文中这一组实验的最佳综合表现。 [长时程任务](https://www.alphaxiv.org/abs/2608.19880?page=10)

作者的解释是，Chain 的训练条件更严格：Agent 必须连续完成两个子任务，才算成功。这优先锻炼了长期目标保持，未必最大化短任务成功率；而与针对局部行为缺陷的 Stage/Contract 技能结合后，两类能力形成互补。 [Chain 分析](https://www.alphaxiv.org/abs/2608.19880?page=11)

这为 Agent 训练提出了一个不同于单一 benchmark 分数的视角：一个高质量训练环境，可能不是立刻让 Agent “多答对几题”，而是让它在更少无效操作中完成任务、在跨阶段任务中保持目标，以及避免结束一段操作后重新迷失。

---

## 八、跨模型测试：弱模型和强模型都受益，但受益方式不同

在 SWE-bench Verified 的跨模型测试中，作者比较了 Gemini 3.1 Flash-Lite、Qwen3.6 27B、Gemini 3.5 Flash 和 Claude Sonnet 4.6。EnvHarness 技能在四种 policy 上都超过从原始环境提取的技能，绝对提升范围为 2.7 至 3.7 个点。 [跨模型结论](https://www.alphaxiv.org/abs/2608.19880?page=11)

具体而言：


| Policy                | 无技能 SR | 原始环境技能 SR |                                                EnvHarness 技能 SR |
| ----------------------- | ----------: | ----------------: | ------------------------------------------------------------------: |
| Gemini 3.1 Flash-Lite |      30.7 |            36.8 | 40.0[跨模型表格](https://www.alphaxiv.org/abs/2608.19880?page=34) |
| Qwen3.6 27B           |      41.0 |            48.4 | 52.1[跨模型表格](https://www.alphaxiv.org/abs/2608.19880?page=34) |
| Gemini 3.5 Flash      |      47.7 |            49.9 | 52.6[跨模型表格](https://www.alphaxiv.org/abs/2608.19880?page=34) |
| Claude Sonnet 4.6     |      67.2 |            69.2 | 72.4[跨模型表格](https://www.alphaxiv.org/abs/2608.19880?page=34) |

这组数据说明，EnvHarness 的机制并非只适用于某一特定强度的模型。论文的观察是：模型强弱主要改变的是“被诊断出的缺陷内容”，而不是这个诊断—改造循环是否仍然适用。较弱模型从任何技能中获得的相对增益更大，但 EnvHarness 对所有测试模型都提供了额外收益。 [能力差异](https://www.alphaxiv.org/abs/2608.19880?page=12)

---

## 九、成本与限制：它不是“零代价地把所有世界变聪明”

作为一篇强调工程可落地性的工作，EnvHarness 对成本的讨论值得重视。

在 ALFWorld 上，EnvHarness 的设计 token 用量为 146 万，明显高于 [GenEnv](https://www.alphaxiv.org/abs/2512.19682) 的 3.8 万；但 rollout token 才是总成本主体，EnvHarness 的总量约 2.28 亿，而 GenEnv 为约 6420 万。作者指出，两者的 rollout 性质不同：EnvHarness 在真实环境中执行，而 GenEnv 使用 LLM 模拟，因此不能把 token 账面数字简单等同于同一种资源消耗。 [Token 成本](https://www.alphaxiv.org/abs/2608.19880?page=35)

在 WebArena 上，EnvHarness 总 token 消耗约 1.373 亿，与 [Safe and Scalable Web Agent Learning via Recreated Websites](https://www.alphaxiv.org/abs/2603.10505) 所代表的 VeriEnv 基线约 1.378 亿基本相当。作者据此主张，其相对收益并非主要来自比可比真实环境方案“花更多预算”。 [可比成本](https://www.alphaxiv.org/abs/2608.19880?page=35)

更本质的限制有三项。

### 1. 依赖可重置的 Gym 风格环境

Stage 需要将环境恢复到指定初始状态，Chain 需要在子任务之间回到已知状态。因此，EnvHarness 假设环境具备可恢复的 `reset/step` 接口。对真实用户账户、不可撤销的邮件发送、实际下单，或无法复原环境的物理机器人任务，这一前提可能不成立。 [可重置接口限制](https://www.alphaxiv.org/abs/2608.19880?page=41)

### 2. Chain 目前只能串行拼接

Chain 的验证优势来自“每一段各自有可信验证器，最终把判定合取起来”。但这也限制了它：它难以表达有分支、共享中间状态或语义耦合的复杂工作流。要支持这些组合，不仅需要更丰富的控制流，还需要判断子任务是否语义兼容，并为整体目标提供新的验证器。 [Chain 限制](https://www.alphaxiv.org/abs/2608.19880?page=41)

### 3. 当前主要面向文本交互

论文目前假定动作和观察以文本形式表达。扩展到视觉 GUI、复杂网页视觉状态或具身机器人，不只是把输入从文字换成图像那么简单：如何精确指定状态、怎样验证某个视觉或物理状态被正确改造，都会成为新的系统问题。 [多模态方向](https://www.alphaxiv.org/abs/2608.19880?page=41)

---

## 十、小结：环境工程可能成为 Agent 能力扩展的下一层基础设施

EnvHarness 的重要性，不在于它宣称找到了唯一正确的环境生成方案，而在于它改变了问题的表述。

此前的主流直觉是：为了训练 Agent，需要持续生成更多任务、更多世界、更多模拟器。EnvHarness 的回答是：**已有世界并非只能原样使用；只要保留它们可靠的验证机制，就可以通过接口层重构它们对 Agent 呈现挑战的方式。**

这把环境设计从“创作新世界”部分转化为“为旧世界编排新的训练压力”。其价值尤其在于三个方面：

- 对 benchmark 维护者而言，它减少了反复重写底层环境和验证器的需求；
- 对 Agent 训练者而言，它提供了一种围绕当前模型缺陷构建课程的机制；
- 对评估可靠性而言，它尽可能保住了原始环境最稀缺的资产：经过人工建立和验证的评分逻辑。

论文并没有证明 EnvHarness 已经解决了环境供给问题。它仍依赖可重置环境、仍有设计 rollout 成本，且定制化训练与最远距离泛化之间可能存在张力。但它提出了一个有现实穿透力的工程方向：**未来 Agent 不一定只靠越来越大的模型或越来越多的合成任务成长，也可能靠一个能够持续调整训练场地的“环境操作系统”成长。**

从这个角度看，EnvHarness 不是给静态环境加了几条规则，而是在尝试让环境第一次拥有“因材施教”的能力。
