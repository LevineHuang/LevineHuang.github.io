---
draft: true
tags:
  - harness-engineering
date: 2026-08-14T13:03:00
---

# Harness Engineering：当"模型外面那层壳"成为一等优化对象

*技术综述 · 2026 年 8 月*

---

## 1. 引言

**溯源。** 把"围绕模型的那套东西"当作可优化对象，这个想法不是 2026 年才有的。2022–2023 年的思维链、自洽性采样、最小到最多提示（least-to-most）已经在做同一件事的原始版本：不动权重，只改推理时的组织方式。真正的转折点是 2023 年末的 DSPy——它第一次把"提示"从手写字符串降格为编译器的中间产物 [2]。此后三年，这层壳被反复重命名：scaffold、pipeline、agent-computer interface、context management system，直到 2026 年上半年，社区大体收敛到一个词：**harness**。

**定义。** 本文采用如下定义：**harness 是环绕一个固定语言模型的、可执行的外部结构，它决定模型在每一步看到什么、能调用什么、输出如何被解析与校验、以及控制流如何随反馈演进；它的参数不是权重，而是代码。** 这个定义的关键在最后半句——harness 的可优化性来自它是代码，因此它可被搜索、被 diff、被版本管理、被另一个模型改写。

**与旧范式划界。** 与 prompt engineering 的区别在于状态与执行：提示工程优化的是一次调用的输入串，harness 优化的是一个带状态、带工具、带验证回路的程序。与微调/蒸馏的区别在于修改对象：前者改模型，后者改模型所处的环境。与 agent framework（LangChain 之类）的区别在于是否闭环：框架是给人用的搭建工具，harness engineering 强调的是"用评测信号自动改进这套搭建结果"。

**范围声明。** 本文覆盖：harness 效应的测量、harness 的自动构造与搜索、以及针对 harness 能力本身的评测。本文不覆盖：单纯的 RL 后训练与蒸馏（只在与 test-time 迁移形成对照时提及）、多智能体通信协议设计、以及 agent 安全对齐（这条线独立且已足够大，见 [11]）。文中所有数字均来自所引论文的公开版本，未做二次换算。

---

## 2. 先测量：这层壳到底有多重

在讨论"怎么优化 harness"之前，值得先问一句：**==它值得优化吗？==2026 年上半年有三项工作分别从分类、测量和统计三个角度回答了这个问题。

### 2.1 把 code 认定为 agent 的操作基底

**一句话**：这份综述主张，代码不再只是 agent 的输出物，而是 agent 系统的操作基底（operational substrate）。

**归属**：[Ning et al., 2026](https://arxiv.org/abs/2605.18747)，*Code as Agent Harness: Toward Executable, Verifiable, and Stateful Agent Systems*。

**机制**：作者组织了一套三层分类法——harness interface（代码如何把 agent 连接到推理、行动与环境建模）、harness mechanisms（规划、记忆、工具使用，以及反馈驱动的控制与优化）、scaling the harness（从单 agent 扩展到多 agent 的共享代码制品、评审与验证）。核心论点是：程序把模型输出转换成可执行、可检视、有状态的结构，于是"推理变得可执行、行动变得可编程、环境状态变得可观测"。

**关键结果**：这是一份覆盖 197 篇文献、由 42 位作者共同完成的综述，配套维护了一个开源论文清单库。

**评论**：综述的价值在于命名而非发现——它把散落在 code-as-action、program-aided reasoning、tool learning 三条线上的工作收进同一个框架。代价是分类法本身缺乏可证伪性：几乎任何 agent 系统都能被塞进"三层"中的某一层，这使得它更适合做入门地图，而不适合作为比较不同 harness 优劣的标尺。

### 2.2 同一个模型，换个Harness就换个名次

**一句话**：Harness-Bench 把"模型–harness 配对"作为报告能力的最小单位，而不是模型本身。

**归属**：[Yao et al., 2026](https://arxiv.org/abs/2605.27922)，*Harness-Bench: Measuring Harness Effects across Models in Realistic Agent Workflows*（北京大学、Qiyuan Tech）。

**机制**：在共享的任务环境、预算与评测协议下，让多种代表性 harness 配置跨多个模型后端运行，同时保留每种 harness 原生的执行行为——这一点很关键，因为把 harness 标准化到"公平"往往正好抹掉了要研究的变量。

**关键结果**：106 个沙箱化离线任务，5194 条执行轨迹；**在完成率、过程质量、效率与失败模式四个维度上，模型–harness 配对之间存在显著差异**。作者据此建议：agent 能力应当在配置层面报告，而非归因于基座模型。

**评论**：106 个任务、离线沙箱，规模仍偏小，且"realistic"的判定依赖人工评审，难以排除任务构造与某类 harness 的耦合。但结论方向与下一项工作独立吻合，这让我倾向于相信效应本身是真的。

### 2.3 方差分解：壳的方差是模型方差的 7.8 倍

**一句话**：一篇立场论文提出"约束瓶颈论"（Binding Constraint Thesis）——**在长程任务上，harness 配置对性能方差的贡献超过模型选择。**

**归属**：[Zhang et al., 2026](https://arxiv.org/abs/2605.23950)，*Stop Comparing LLM Agents Without Disclosing the Harness*。

**机制**：作者给出一个控制论形式化，把 harness 视为闭环动力系统的控制器、把 LLM 视为它所调度的随机策略，并据此解释**为什么微小的 harness 改动能产生超过换模型的性能位移**。配套提出了披露标准与方差分解协议。

**关键结果**：在受控实验中，harness 方差平均 18.48 pp²，模型方差平均 2.37 pp²，比值 7.80×。

**评论**：7.80× 这个数字的说服力高度依赖于"哪些 harness 被纳入对比池"——如果池子里包含明显劣质的配置，方差自然被拉大。作者也承认这是位置论文而非完整测量。不过它提出的实践建议（排行榜必须披露 harness 规格）几乎没有成本，我认为应该被当作默认要求执行。

> 三项工作的共同含义：**"GPT-X 比 Claude-Y 强 1.7 个点"这类陈述在未披露 harness 的情况下不构成一个可复现的命题。** 这是本文后续所有内容的前提。

---

## 3. 优化的抽象阶梯

如果 harness 值得优化，下一个问题是：==优化什么？==过去三年的答案沿着一条清晰的抽象阶梯向上爬——从字符串，到程序，到搜索程序的程序。

```mermaid
graph TD
    L1["L1 · 提示与示例<br/>可编译的字符串<br/>DSPy / MIPROv2"] --> L2
    L2["L2 · 反思式文本优化<br/>用自然语言反馈代替标量梯度<br/>GEPA"] --> L3
    L3["L3 · 交互界面<br/>为模型而非人设计的接口<br/>SWE-agent ACI"] --> L4
    L4["L4 · harness 代码本身<br/>把整套系统当作搜索空间<br/>ADAS / Meta-Harness"] --> L5
    L5["L5 · 元评测<br/>把'改 harness 的能力'当作模型能力<br/>HarnessOpt-Bench / Evo-Bench"]
```

*图 1：harness 优化的五级抽象阶梯。每上升一级，被优化对象的表达能力更强、搜索空间更大、评测成本也更高。*

### L1 · 把提示编译掉：DSPy

**一句话**：DSPy 把 LM 流水线写成声明式模块，再针对任务指标把提示或示例"编译"出来。

**归属**：[Khattab et al., 2023](https://arxiv.org/abs/2310.03714)，*DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines*。

**机制**：开发者声明签名（signature，形如 `question -> answer`）与模块（如 `ChainOfThought`），编译器（teleprompter）在给定指标 $\mathcal{M}$ 下搜索每个模块的提示与少样本示例，等价于求解

$$\pi^\star = \arg\max_{\pi \in \Pi} \; \mathbb{E}_{(x,y)\sim \mathcal{D}_{\text{val}}}\big[\mathcal{M}(f_\pi(x),\, y)\big]$$

其中 $\Pi$ 被限制在"提示串 × 示例集"这个相对低维的空间内。

**关键结果**：DSPy 的核心贡献不在某个具体数字，而在把"提示写得好不好"这件事从人的手艺变成一个有目标函数的搜索问题。它的编译器谱系（BootstrapFewShot → MIPROv2 → GEPA）后来成了整条线的事实标准接口。

**评论**：把搜索空间限制在提示与示例上，好处是搜索便宜、失败可控；限制也正在这里——它无法发明新的控制流。当任务的瓶颈是"该不该调用一次验证器"而不是"该怎么措辞"时，L1 层的优化器无能为力。

### L2 · 用语言当梯度：GEPA

与 L1 用标量指标做黑箱搜索不同，GEPA 换掉了反馈的载体本身。

**一句话**：GEPA 让模型阅读自己的执行轨迹，用自然语言诊断问题、提出并测试提示修改，再在自身尝试的 Pareto 前沿上合并互补经验。

**归属**：[Agrawal et al., 2025](https://arxiv.org/abs/2507.19457)，*GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning*（ICLR 2026 Oral）。

**机制**：采样系统级轨迹（推理、工具调用、工具输出），做自然语言反思，生成候选提示，在验证集上评分并维护 Pareto 前沿以避免单指标塌缩。

**关键结果**：在四项任务上平均超过 GRPO 10%、最高 20%，同时 rollout 数量最多少 35 倍；相比当时最强的提示优化器 MIPROv2，在两个 LLM 上高出 10% 以上。

**评论**：35× 的 rollout 效率提升是这篇工作最硬的部分，但它成立的前提是任务能产生**信息量足够的文本轨迹**。在奖励极稀疏、轨迹几乎没有可读诊断信号的场景（比如只有最终二元通过/失败的长程任务），"语言比标量富含信息"这个假设本身就不再成立。

### L3 · 接口即杠杆：SWE-agent

前两层都在优化"说什么"。SWE-agent 指出，"能做什么、怎么看到结果"同样是一个可设计的变量。

**一句话**：为语言模型而非人类设计的 agent-computer interface（ACI），本身就能显著改变编码 agent 的表现。

**归属**：[Yang et al., 2024](https://arxiv.org/abs/2405.15793)，*SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering*（普林斯顿）。

**机制**：ACI 提供了一组为 LM 定制的工具：带窗口的文件查看器、`find_file`/`search` 导航、在应用编辑前先跑 flake8 的 `edit` 工具、以及测试执行。设计原则是"护栏 + 每一步给出简洁具体的反馈"，而不是把人用的 Linux shell 直接扔给模型。

**关键结果**：在 SWE-bench 上取得当时 SOTA 的 12.5% pass@1。

**评论**：真正被后续工作反复引用的不是这个数字（它很快被刷过去了），而是那个"linter 前置"的细节——把一次可能失败的编辑变成一次确定性的拒绝。这已经是 AI4AI 三年后所说的"deterministic offloading"的雏形，只是当时还没有名字。

### L4 · 把 harness 代码当作搜索空间

到这一层，被优化的对象不再是流水线的某个槽位，而是整份代码。

#### ADAS：元 agent 编写 agent

**一句话**：ADAS 把 agentic system 视为代码定义的制品，由一个元 agent 在不断增长的档案库上迭代地"编程出更好的 agent"。

**归属**：[Hu, Lu & Clune, 2024/2025](https://arxiv.org/abs/2408.08435)，*Automated Design of Agentic Systems*。

**机制**：Meta Agent Search——元 agent 依据历史发现档案生成新 agent 代码，新 agent 在任务上被测试，成功者进入档案，档案再反哺下一轮生成。作者的论证是：因为编程语言图灵完备，这个空间原则上包含任意 agentic system，包括新的提示、工具使用与工作流。

**关键结果**：在编码、科学、数学多个域上超过当时的手工设计 agent；更值得注意的是，被发明出的 agent 在跨域、跨模型迁移后仍保持优势。

**评论**：图灵完备性论证在理论上漂亮，在工程上几乎不起作用——搜索空间无限大意味着先验（档案里已有什么）决定一切。ADAS 真正的贡献是把"档案 + 迭代"这个进化式骨架固定下来；它没有解决的是评估成本，每个候选都要跑完整评测，这在 2026 年成了下一批工作的主攻方向。

#### Meta-Harness：给 proposer 完整的历史现场

**一句话**：Meta-Harness 是一个搜索 harness 代码的外层循环，它让 agentic proposer 通过文件系统访问所有先前候选的源码、分数与执行轨迹。

**归属**：[Lee et al., 2026](https://arxiv.org/abs/2603.28052)，*Meta-Harness: End-to-End Optimization of Model Harnesses*（Stanford / MIT，作者含 Omar Khattab、Chelsea Finn）。

**机制**：与 ADAS 及各类文本优化器的关键差异在于**反馈不被压缩**。作者的诊断是，既有文本优化器把执行反馈过度压缩成一小段摘要；Meta-Harness 反其道而行，把诊断与提案的权力完全交给 coding agent 自己——由它决定查看哪些历史制品、修哪个失败模式、以及做局部编辑还是大改重写。

**关键结果**：在线文本分类上，比一个 SOTA 上下文管理系统高 7.7 个点，同时上下文 token 用量少 4 倍；检索增强数学推理上，单个被发现的 harness 在 200 道 IMO 级题目上、跨五个留出模型平均提升 4.7 个点；agentic coding 上，发现的 harness 在 TerminalBench-2 上超过最好的手工基线。

**评论**："少用 4 倍 token 还高 7.7 个点"是这批工作里最漂亮的一条结果，因为它同时改善了两个通常此消彼长的量。但把整个历史现场暴露给 proposer 也意味着搜索过程的成本随迭代轮次线性膨胀，而论文报告的搜索预算与最终 harness 的复杂度之间的关系并未充分展开——这正是 L5 层评测想要标准化的东西。

### L5 · 把"改 harness"本身当作一项模型能力

**一句话**：如果 harness 优化是 AI 系统改进自己的主要路径，那么"能不能优化 harness"本身就是一项应当被基准化的模型能力。

**归属**：[Ursekar et al., 2026](https://arxiv.org/abs/2608.06301)（HarnessOpt-Bench，Scale AI）与 [Evo-Bench, 2026](https://arxiv.org/abs/2608.09096)（RUC-AIBox）。

**机制**：HarnessOpt-Bench 面向"昂贵且随机的评测"这一现实约束，衡量端到端的 harness 优化。Evo-Bench 则给每个 evolver 相同的最小 CodeAct 起点、固定的 policy model、以及 20 轮迭代 / 1000 步 / 48 小时的统一预算，覆盖 Search、Office、General 三个域共 608 个"harness 敏感"任务，并用敏感度分层切分保证跨套件泛化。

**关键结果**：Evo-Bench 上九个受测模型全部超过种子 harness，最强一次运行在 Overall Score 上取得 +16.6 的绝对提升；但所有模型仍落后于最佳人工工程 harness。

**评论**："全部超过种子，但都追不上人类最佳"这个结果我认为是目前最诚实的现状描述。它同时否定了两种叙事：既不是"自动 harness 工程还不 work"，也不是"人类调 harness 的工作已经被取代"。真正需要警惕的是任务筛选——Evo-Bench 明确挑选了"harness 敏感"的任务，这在方法上是必要的（否则信号被淹没），但也意味着 +16.6 这个数字不能外推到一般任务分布。

---

## 4. Case Study：当强模型给弱模型造壳

前面五层都在问"如何把一个系统改得更好"。2026 年 8 月的一篇论文换了个问法：**如果造壳的和用壳的不是同一个模型呢？**

**一句话**：Strong-to-weak scaffolding——一个更强的 builder 模型为一个固定的、更弱的 target 模型构造推理时 harness，全程不更新 target 的任何参数。

**归属**：[Qian et al., 2026](https://arxiv.org/abs/2608.12307)，*AI4AI at Test-Time: Strong-to-Weak Capability Transfer via Harnesses*（Salesforce AI Research、UIUC）。

**机制**。builder 被放进一个现成的 agentic coding 平台（Cursor / Claude Code / GPT Codex）内，拿到一个初始工作区和 5% 的验证切片，反复构造并精修 scaffold；最终 scaffold 在隐藏测试集上评测。形式上，builder 在 scaffold 空间 $\mathcal{S}$ 上求解

$$s^\star = \arg\max_{s\in\mathcal{S}} \; \mathrm{Acc}\big(\mathcal{H}_s(\text{target}),\, \mathcal{T}\big)$$

但由于测试集 $\mathcal{T}$ 不可见，实际能优化的只有验证集代理。任务是四个 Theory-of-Mind 基准合并的 3900 题隐藏集（BigToM 1200 / Hi-ToM 1200 / MMToM-QA 600 / MuMA-ToM 900），验证切片 195 题；实验共 72 次运行，覆盖 3 个平台 × 11 种 builder 配置 × 3 次重复。

**关键结果**（target 固定为 GPT-5.4-mini，无 scaffold 基线 0.488）：

| 指标 | 数值 |
|---|---|
| 全部 57 次 scaffold 运行的平均 | 0.763（+0.275） |
| 最佳单次（GPT-5.5 on GPT Codex） | 0.912（+0.423，相对 87%） |
| 人工设计 harness（UserHarness）参考 | 0.939 |
| 无 scaffold 的更强模型 GPT-5.4 | 0.619 |
| 超过基线的运行占比 | 100% |

有几个二阶发现比头条数字更有信息量：

- **确定性外包是主要机制。** 把答案完全交给代码或规则处理的比例（determinism fraction）与最终准确率的相关系数 $r = 0.72$；而 scaffold 代码行数与准确率只有 $r \approx 0.22$。写更多代码没用，写对地方的代码才有用。
- **验证预算不是瓶颈，builder 的假设质量才是。** builder 平均只跑 4.9 次验证（中位数 5），最佳验证分与最终全集准确率几乎一一对应（$r=0.96$，平均乐观偏差仅 0.021），但验证次数与最终成绩基本无关（$r=0.17$）。
- **builder 的推理预算是单调杠杆。** 固定 Opus-4.7 为 builder，只调推理档位，池化后从 low 的 0.711 单调升到 extra-high 的 0.856（Spearman $\rho = 0.77$；extra-high vs. high 置换检验 $p=0.013$）。
- **平台效应是二阶的。** 匹配对比下，从中立平台 Cursor 换到同厂原生平台平均只变化 +0.013（8 组中 5 组占优，$p=0.484$）。有意思的是它与推理预算存在交互：Opus-4.7 在低推理档下 Claude Code 反而落后 Cursor 0.034，只有在推理档提高后原生平台的优势才显现。
- **"余量律"。** 同一个 builder 给弱 target（GPT-5.4-mini，基线 0.488）平均提升 +0.262，给强 target（Gemini-3.5-flash，基线 0.761）只有 +0.110；单次运行的实现增益与余量（1 − 基线准确率）相关系数 $r=0.75$。在强 target 已经做得很好的 Hi-ToM 与 MuMA-ToM 上，scaffold 甚至造成 −0.04 与 −0.02 的**倒退**。
- **item 级别上确实是修复而非重排。** 最佳 scaffold 修好了 1717 道原本答错的题，只弄坏 105 道原本答对的（McNemar $\chi^2 \gg 10^4$，$p<10^{-4}$）；最强的 8 个 scaffold 平均修复 83% 的基线错误、破坏 7% 的基线正确项。

**技术分布**也值得单列，因为它揭示了"有效 scaffold"的实际长相远比论文标题朴素：

| 技术 | 出现率 |
|---|---|
| 输出格式强制 | 100% |
| 贪心解码 / 温度控制 | 98% |
| 按基准路由 | 95% |
| 强制 CoT | 79% |
| 极性 / 否定逻辑 | 79% |
| 确定性求解器 | 54% |
| 少样本示例 | 21% |
| 验证 / 仲裁 pass | 12% |
| 自洽性投票 | 5% |

几乎所有 scaffold 都在做同一件低调的事：把输出解析稳住、把温度关掉、按题型分流。而区分强弱的是另一批需要真正读懂任务的技术——极性逻辑（+0.09）、结构化抽取（+0.06）、混合回退（+0.04）与确定性求解。

**评论**。这篇论文最诚实的一点，是作者自己承认 BigToM 上的 1.00 准确率来自"benchmark 结构被编译成规则"，并明确表态不认为这算作弊——在只给验证切片的固定设定下，发现可编译结构本身就是 builder 能力的一部分。这个立场可以辩，但把它摆到台面上是对的。我更关心的是三个未被回答的问题：其一，ToM 基准是程序化生成的，其可编译性显著高于真实任务，+0.42 这个增益无法外推；其二，"deterministic solver 策略方差最大"（最宽设定的重复极差达 0.201）意味着这套方法的期望收益与尾部风险同源，一个逻辑 bug 就能让上千题崩掉；其三，全部实验只有一个能力域，作者也在讨论中承认需要在符号结构、模糊性、开放性混合比例不同的基准族上重测。

值得单独记一笔的是自搭 scaffold 的对照组：GPT-5.4-mini 给自己造壳也能拿到 +0.17 到 +0.22。**弱模型自己就能挖出一部分可编译结构，强 builder 解锁的是高性能区间，而不是全部增益。** 这条结果削弱了"必须有更强模型"的叙事，也让 harness 自演化在成本受限场景下变得现实。

---

## 5. 从这批工作里读出的三条判断

第一，**harness engineering 正在从"提升手段"变成"评测协议问题"**。当 harness 方差是模型方差的数倍时，任何不披露 harness 的模型对比都退化成了噪声比较。这不是学术洁癖，而是工程决策的输入质量问题。

第二，**"可编译性"（compilability）正在成为一个比"难度"更有用的任务属性**。AI4AI 给出的每基准 determinism fraction——BigToM ≈ 0.94、Hi-ToM ≈ 0.51、MMToM ≈ 0.44、MuMA ≈ 0.36——实际上是一张"这个任务有多少能被搬进代码"的地图。我猜想这个量在未来会被独立测量，并成为决定"该投模型能力还是该投 harness 工程"的调度信号。

第三，**收益上限由余量决定，这意味着 harness 工程的最佳投放点是弱模型与新任务，而不是最强模型与成熟任务**。余量律（$r=0.75$）和强 target 上的负增益是同一枚硬币的两面。把 harness 加到已经做得很好的地方，期望值可能是负的。

---

## 6. Future Challenges

1. **可编译性的先验判定。** 目前只能在跑完实验后回算 determinism fraction。难点在于，判断"这个子任务能否被确定性代码覆盖"本身需要理解任务结构，而这正是我们想要外包给模型的那部分工作——存在循环依赖。一个可行的中间路线是用小验证切片上的 ablation 做廉价估计，但这尚无系统研究。

2. **区分结构发现与基准利用。** AI4AI 在 BigToM 上把准确率推到 1.00，作者主张这是能力而非作弊。但在真实部署中，"利用了训练/验证分布的偶然规律"与"发现了可复用的任务结构"后果截然不同：前者在分布漂移下会静默崩溃。目前没有任何评测协议能把这两者分开，因为区分它们需要一个不在评测集内的分布，而构造这样的分布本身就是开放问题。

3. **确定性外包的尾部风险管理。** 收益最高的策略（写求解器）恰好方差最大——单个逻辑错误可以在千题级基准上造成数十分的位移。这不是靠多跑几次就能解决的：验证切片只有 195 题，一个只在长尾触发的规则错误在验证上完全不可见。需要的是针对 harness 代码的形式化检查或属性测试，而这条线目前几乎空白。

4. **搜索成本的可预算化。** Meta-Harness 把全部历史现场暴露给 proposer，效果好但成本随轮次膨胀；HarnessOpt-Bench 明确把"昂贵且随机的评测"写进问题设定。难点在于评测噪声与搜索信号同阶：当单次评测的标准差接近候选间的真实差距时，多花预算既可能是在搜索，也可能只是在采样噪声。

5. **无回归的 harness 演进。** 强 target 上出现的负增益（Hi-ToM −0.04、MuMA −0.02）说明改进不是单调的。多轮自演化会累积这类局部回归，而现有的验证协议只看聚合分数，看不到"哪些原本正确的行为被破坏了"。需要 item 级别的回归门禁，但这与"评测昂贵"直接冲突。

6. **跨域迁移的真实边界。** ADAS 报告了跨域跨模型迁移仍保持优势，Meta-Harness 报告单个 harness 在五个留出模型上平均 +4.7。但这些都是在相近任务族内的迁移。当 harness 编码了大量任务特定结构时（AI4AI 的 scaffold 显然如此），迁移应当失败——目前没有工作系统刻画"多少任务特定性会换来多少迁移损失"这条权衡曲线。

7. **人在回路的位置。** Evo-Bench 的结果是所有模型都超过种子 harness、但都追不上最佳人工 harness。这个差距具体来自哪里——是长程规划、是领域先验、还是人愿意为一个边缘 case 写 50 行特判——目前只有定性猜测。在这个差距被拆解之前，"自动 harness 工程能否取代人工"这个问题无法被有意义地回答。

---

## 7. Appendix：harness 相关基准与工具速查

| 名称 | 定位 | 规模 / 关键设定 | 代表性发现 |
|---|---|---|---|
| [Harness-Bench](https://arxiv.org/abs/2605.27922) | 测量 harness 配置效应 | 106 个沙箱任务，5194 条轨迹 | 能力应在模型–harness 配对层面报告 |
| [HarnessOpt-Bench](https://arxiv.org/abs/2608.06301) | 评测 LLM 做 harness 优化的能力 | 端到端、昂贵且随机的评测设定 | Scale AI，2026-08 |
| [Evo-Bench](https://arxiv.org/abs/2608.09096) | 评测 harness 自演化能力 | 608 个 harness 敏感任务，20 轮 / 1000 步 / 48h 统一预算 | 9/9 模型超种子，最强 +16.6；仍不及人工最佳 |
| [Meta-Harness](https://github.com/stanford-iris-lab/meta-harness) | harness 代码搜索系统 | 文件系统暴露历史候选/分数/轨迹 | 分类 +7.7 分且 token 少 4× |
| [DSPy](https://arxiv.org/abs/2310.03714) | 声明式 LM 流水线编译 | 签名 + 模块 + teleprompter | 提示优化的事实标准接口 |
| [GEPA](https://github.com/gepa-ai/gepa) | 反思式提示/代码优化器 | Pareto 前沿合并 | 胜 GRPO 10%，rollout 少 35× |
| [SWE-agent](https://arxiv.org/abs/2405.15793) | 为 LM 设计的 ACI | 窗口化文件视图、linter 前置编辑 | SWE-bench 12.5% pass@1（2024 SOTA） |
| ToM 基准族 | AI4AI 的测试平台 | BigToM / Hi-ToM / MMToM-QA / MuMA-ToM，合计 3900 题 | 可编译性从 0.94 递减到 0.36 |

---

## 引用本文

```
Harness Engineering：当"模型外面那层壳"成为一等优化对象. 黄绿君, 2026-08-14.
```

```bibtex
@misc{harness_engineering_survey_2026,
  title  = {Harness Engineering: When the Shell Around the Model Becomes a First-Class Optimization Target},
  author = {Levine Huang},
  year   = {2026},
  month  = {August},
  note   = {Technical survey}
}
```

---

## References

1. Qian, C., Zhao, W., Yang, L., Wang, H., Qiu, J., Ji, H., Savarese, S., Wang, H., & Heinecke, S. (2026). *AI4AI at Test-Time: Strong-to-Weak Capability Transfer via Harnesses.* arXiv:2608.12307. https://arxiv.org/abs/2608.12307
2. Khattab, O., et al. (2023). *DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines.* arXiv:2310.03714. https://arxiv.org/abs/2310.03714
3. Yang, J., et al. (2024). *SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering.* arXiv:2405.15793. https://arxiv.org/abs/2405.15793
4. Hu, S., Lu, C., & Clune, J. (2024/2025). *Automated Design of Agentic Systems.* arXiv:2408.08435. https://arxiv.org/abs/2408.08435
5. Lee, Y., Nair, R., Zhang, Q., Lee, K., Khattab, O., & Finn, C. (2026). *Meta-Harness: End-to-End Optimization of Model Harnesses.* arXiv:2603.28052. https://arxiv.org/abs/2603.28052
6. Agrawal, L. A., Khattab, O., et al. (2025). *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning.* arXiv:2507.19457（ICLR 2026 Oral）. https://arxiv.org/abs/2507.19457
7. Ning, X., et al. (2026). *Code as Agent Harness: Toward Executable, Verifiable, and Stateful Agent Systems.* arXiv:2605.18747. https://arxiv.org/abs/2605.18747
8. Yao, Y., et al. (2026). *Harness-Bench: Measuring Harness Effects across Models in Realistic Agent Workflows.* arXiv:2605.27922. https://arxiv.org/abs/2605.27922
9. Zhang, Y., et al. (2026). *Stop Comparing LLM Agents Without Disclosing the Harness.* arXiv:2605.23950. https://arxiv.org/abs/2605.23950
10. Ursekar, V., Shanker, A., Maurya, Y., Yasser, S., Kalmath, V. S., Chatrath, V., & Xue, Y. (2026). *HarnessOpt-Bench: Evaluating LLMs at Harness Optimization.* arXiv:2608.06301. https://arxiv.org/abs/2608.06301
11. *Auditing Agent Harness Safety.* (2026). arXiv:2605.14271. https://arxiv.org/abs/2605.14271
12. *Evo-Bench: Can Language Models Improve Agent Harness?* (2026). arXiv:2608.09096. https://arxiv.org/abs/2608.09096

---

**Tags**: harness engineering · automated scaffold construction · test-time capability transfer · agent evaluation · deterministic offloading · LLM 系统设计

## 相关笔记

- [[content/posts/self-evolving/harness-engineering-科普|harness-engineering-科普]]
