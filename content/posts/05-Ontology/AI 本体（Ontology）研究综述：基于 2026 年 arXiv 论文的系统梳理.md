---
title: "AI 本体（Ontology）研究综述：基于 2026 年 arXiv 论文的系统梳理"
date: 2026-10-06
draft: true
author: LevineHuang
---

# AI 本体（Ontology）研究综述：基于 2026 年 arXiv 论文的系统梳理

Oct 6, 2026 · @Levine

## TL;DR

- **研究进展**：2026 年 arXiv 上的 AI 本体研究集中在四个方向——LLM 驱动的本体构建与对齐、本体约束的推理、面向 Agent 的本体层、以及推理机校验的评测。重心正从“让 LLM 建本体”转向“让本体约束 Agent”。
- **核心突破**：本体学习的瓶颈被重新定位为本体结构而非模型规模；本体的价值被量化为“补模型之不知”（逆参数知识效应）；本体以 MCP 工具形式按需访问，效果显著优于静态注入；本体首次在验证集闸门下实现可审计的自我进化。
- **开放问题**：嵌入空间与层级结构的表示错配、建模质量缺少金标准、注入前无法可靠估计模型已知什么、本体可能“因模型而异”、输出侧校验依赖不可靠的文本→公理翻译。
- **演进趋势**：本体服务化与协议化、规划优先的人在环路生成、按模型先验自适应注入、从输入约束走向闭环耦合，以及评测走向统一基准。

## 引言与方法

**本体**（Ontology）在计算机科学中指对某一领域概念、关系与约束的显式、形式化描述，通常以描述逻辑（Description Logic）为语义基础、以 OWL/RDF 为载体。过去二十年，它主要服务于数据集成和语义网；2023 年起，大模型让“自动建本体”和“用本体约束大模型”同时变得可行，这个老领域重新热闹起来。

本文所说的**AI 本体研究**，指 2026 年 arXiv 上围绕“本体 × 大模型 / Agent”的工作，包括两个方向：用 LLM 构建、扩展、对齐本体（LLM for Ontology），以及用本体约束、检索、校验 LLM 与 Agent 的行为（Ontology for LLM）。它与传统知识图谱嵌入、纯符号推理机优化等方向相邻，本文只在必要处带过。

**检索与纳入方式**：以 arXiv 为主源，检索词覆盖 ontology learning、ontology generation、ontology matching、OWL reasoning、ontology-grounded、neuro-symbolic、ontology agent 等；时间窗为 2026 年 1 月至 10 月初。纳入标准是：2026 年首次提交，或 2026 年发布了实质修订并被 2026 年会议录用（如 EACL 2026、WWW 2026）。少数同期发表在 ESWC/AAMAS 研讨会或期刊、未上 arXiv 的工作，只作为背景补充并单独标注。最终纳入 13 篇核心 arXiv 论文，另有约 6 项同期非 arXiv 工作作为背景。

需要提前说明两点局限：一是 arXiv 预印本未经同行评审，多数结论仍需复现；二是检索依赖关键词，必然遗漏以“语义层”“上下文工程”等其他名义发表的相关工作。

## 研究地图

&#91;embedded content: 2026 年 arXiv 本体论文分类 · 13 篇核心论文\]

13 篇核心论文中，近一半落在构建与学习方向；但真正引入新问题和新范式的，是右侧数量更少的 Agent 本体层工作。以下四节按图中从左到右的顺序展开，评测作为底座放在最后。

## 进展一：LLM 驱动的本体构建、学习与对齐

这是 2026 年论文数量最多的方向。一年下来，它的主问题从“LLM 能不能建本体”变成了“失败到底卡在哪里”，而答案出乎许多人意料：卡在本体的结构，而不是模型的规模。

### 1.1 基础设施与大规模诊断

**OntoLearner** 是今年本体学习方向最重要的基础设施工作。[Babaei Giglou et al.（2026）](https://arxiv.org/abs/2607.01977)发布了 180 个机器可读本体，覆盖 22 个领域，并为本体学习的三项核心任务（术语分类、层级发现、非层级关系抽取）提供了统一的训练、验证、测试划分。在此基础上，作者评测了 22 个检索模型和 12 个 LLM。

结论可以概括为一句话：失败模式随本体复杂度增长，而不随模型大小或架构变化。作者认为瓶颈在于模型编码知识的方式与本体组织知识的方式存在结构性错配。一个直观的证据是：在 Gene Ontology 上，嵌入模型能识别“细胞迁移”“细胞运动”彼此相关，却编码不出 is-a 关系所需的方向性，组合标签越密集，向量空间越拥挤（[论文第 5.4 节](https://arxiv.org/pdf/2607.01977)）。

同一团队随后做了控制变量实验。[Babaei Giglou, Auer & D'Souza（2026）](https://papers.cool/arxiv/2608.31118)在统一的检索、提示和解码设置下比较了 13 个模型：在 Qwen3.5 稠密模型系列内，参数增大主要提升精确率而非召回率，收益集中在 9B 到 27B 之间；27B 稠密模型在术语分类上胜过大得多的稀疏模型，而更大的 MoE 模型在层级发现上最强；非层级关系抽取在所有规模下都很难。规模不是选型的充分依据。

### 1.2 从“一次生成”到“多 Agent 分工”

**多 Agent 本体生成**把单次提示拆成有产物交接的角色流水线。[Talukder, Mridul & Seneviratne（2026）](https://arxiv.org/abs/2604.23090)在保险合同上先建立单 Agent 基线，总结出三类失败：不遵循本体设计模式、结构冗余、迭代修复无效。随后他们把构建拆成领域专家、经理、编码员、质检员四个角色。结果显示结构质量显著提升，可查询性只是小幅改善，而增益主要来自“前置规划”这一步。

评测本身值得留意：结构质量由一组异构 LLM 裁判打分，可用性则用能力问题（Competency Questions, CQ）转成 SPARQL 来检验。用 LLM 评 LLM 生成的本体，是这一方向普遍存在、尚未解决的循环依赖。同期 ESWC 研讨会上的 [MASEO](https://ceur-ws.org/Vol-4246/llms4kgoe-7.pdf) 走得更远，加入了语法修复 Agent 和基于 OOPS! 工具的建模陷阱检查 Agent，并让每个 Agent 把操作记录写进本体术语的注释里，以便追溯。

### 1.3 需求驱动：能力问题成为接口

能力问题是本体工程里描述“这个本体要能回答什么”的传统工具。2026 年，它从文档变成了 LLM 流水线的输入接口。

**OntoExtend** 解决的是扩展而非新建。[OntoExtend（2026）](https://arxiv.org/abs/2607.17963)以新的能力问题为需求，先从已有本体中检索相关元素，再让 LLM 生成缺失的片段，从而复用而非重造已有概念。作者自述，此前的扩展方法在高度专业化的领域容易给出浅层或错误建议，需要人工修复。

**IDEA2** 关注人机协作。[Watkiss-Leek et al.（2026）](https://arxiv.org/abs/2604.01344)让 LLM 充当需求引导 Agent、领域专家充当校验者，通过协作平台迭代打磨能力问题。与之互补，[Alharbi, Tamma, Payne & de Berardinis（2026）](https://papers.cool/arxiv/2604.16258)提出了一组量化指标，比较不同 LLM 生成的能力问题在可读性、相关性和结构复杂度上的差异，发现各模型的生成风格因用例而异。

### 1.4 本体对齐：LLM 只在“拿不准”时出场

**LLM 作为对齐预言机**体现了一种克制的用法。[Lushnei et al.（EACL 2026）](https://arxiv.org/abs/2508.08500)在成熟的对齐系统 LogMap 基础上，只把高不确定性的候选映射交给 LLM 验证，其余仍由传统方法处理。这一方案在 OAEI 2025 的 bio-ml 赛道总排名第二。[GenOM（Song et al.，2026 年修订并被 World Wide Web 期刊录用）](https://arxiv.org/abs/2508.10703)则先让 LLM 为概念生成文字定义，再用嵌入检索候选、用精确匹配工具提高精度。

这两项工作在时间上横跨 2025–2026，严格说不是 2026 年首次提交；但它们代表的“传统系统为主、LLM 只处理难例”的路线，在今年得到了正式会议的认可。我认为这比“端到端让 LLM 对齐”更可能先进入生产环境，因为它的成本和错误都是可控的。

## 进展二：本体约束的检索与推理

这一方向回答的问题是：本体能否让 LLM 的推理更可靠？2026 年的论文给出了两层答案：LLM 在本体上的形式推理仍有明显短板；而把本体当作“外部校验器”，比指望模型“学会推理”更现实。

### 2.1 LLM 能在本体上做严格推理吗

**OWL 证明生成**把“会推理”拆成了可检验的步骤。[Large Language Model for OWL Proofs（WWW 2026）](https://arxiv.org/abs/2601.12444)构建了自动化的数据集与评测框架，把完整证明拆为三步：抽取相关公理、化简、用自然语言解释，并另设一项任务判断前提是否完备。在主流推理模型上，他们发现：一些模型整体表现不错，但在复杂案例上仍然受限；决定表现的主要是逻辑复杂度，而不是表达形式（形式逻辑还是自然语言）；输入中的噪声和缺失会显著拉低表现。

第二点值得多想一层：如果瓶颈在逻辑复杂度而不在表示形式，那么“把本体翻译成自然语言喂给模型”并不能绕过推理难度。这与第一节 OntoLearner “失败随结构复杂度增长”的结论相互印证。

### 2.2 本体作为校验器

既然模型推理不可完全信任，另一条路是让符号系统来把关。这一思路的直接前身是 [Vsevolodovna & Monti（2025）](https://arxiv.org/abs/2504.07640)：用一个轻量分类器把 LLM 的陈述映射成 OWL 可表达的逻辑形式，交给 HermiT 推理机检查一致性，发现矛盾后生成解释反馈给 LLM，迭代修正。

2026 年，这条路线开始进入专业领域。[Labre（2026）](https://arxiv.org/abs/2602.17826)提出用数学领域本体引导神经符号推理，针对的是高风险专业领域中幻觉、脆弱性和缺乏形式依据这三类问题。在企业 Agent 场景中，[Luong Tuan & Sanyal（2026）](https://arxiv.org/abs/2604.00555)把本体对输出的检验形式化为：一个回答 a 合规，当且仅当本体不蕴涵它的否定：

$$
\mathrm{valid}(a, \mathcal{O}) \iff \mathcal{O} \not\models \neg a
$$

他们同时坦承，这一机制尚未实现：把自由文本可靠地翻译成 OWL 公理，本身就是一个容易出错的环节。换句话说，“本体校验 LLM”依赖“LLM 翻译成本体语言”，校验链条的最薄弱一环恰好又落回了模型身上。

### 2.3 小结

本节的论文共同指向一个判断：本体最可靠的用法不是让模型“内化”它，而是把它放在模型之外，作为检索的组织者、查询的编译器或输出的校验器。这也解释了为什么下一节中，面向 Agent 的工作几乎都把本体做成了外部服务。

## 进展三：面向 Agent 的本体层

2026 年最具新意的工作出现在这里。本体的使用者从“人或单个模型”变成了“一群调用工具的 Agent”，研究对象也随之从“本体内容”转向“本体如何被暴露、被耦合、被修订”。

### 3.1 企业 Agent 的三层本体与耦合成熟度

**三层企业本体**给出了迄今最完整的企业 Agent 本体形式化。[Luong Tuan & Sanyal（2026）](https://arxiv.org/abs/2604.00555)把企业本体定义为角色、领域、交互三层：

$$
\mathcal{O} = \langle \mathcal{R}, \mathcal{D}, \mathcal{I} \rangle
$$

其中角色层描述决策模式、关注指标与审批权限，领域层描述概念、指标健康区间与监管约束，交互层描述交接、审批链与升级路径。论文还提出了 L0–L5 六级耦合成熟度：从不注入任何本体，到仅注入上下文、按本体过滤可用工具、在执行中设审批闸门、校验输出，直至输入、过程、输出全闭环并从经验中演化。作者把现状概括为**非对称耦合**：企业系统普遍约束 Agent 的输入，却不检查输出。

他们在五个受监管行业、三个模型上做了 1,800 次对照实验。注入本体后，指标准确性与角色一致性在三个模型上都显著提升（p < .001，Kendall's W 在 .46–.64 之间）。更有意思的是**逆参数知识效应**：越南本地银行和保险领域的提升（+.29、+.28）约为英语领域（+.12）的两倍；而对“综合成本率”这类教科书概念，注入本体反而让术语准确度从 .81 降到 .50。

这项工作的局限同样清楚。评分全部由 LLM 裁判完成，尚未与领域专家对齐；对照组 RAG 使用的是从同一份本体蓝图中精选的文本块，在多数指标上与本体注入打平，只有角色一致性显示出稳定优势。

### 3.2 自进化本体层

**EvoOntology** 代表了另一种思路：本体不是写好再用，而是在 Agent 使用中持续生长。[Chong, Zhang, Fan & Du（2026）](https://arxiv.org/abs/2609.15779)把本体拆成内容层、模式层和工具层，记为

$$
L_t = (S_t, \Gamma_t, R_t)
$$

并封装成 MCP 服务器，让数据 Agent 通过 browse 与 resolve 两个工具按需查询。构建 Agent 先用探测查询把候选概念锚定到真实数据上；演化 Agent 再从历史轨迹中归因失败，每次只修改一层，只有在验证集上的提升达到阈值 τ 才接受修改：

$$
L_{t+1} = \begin{cases} L_t' & \text{if } \phi(L_t', V; m) - \phi(L_t, V; m) \ge \tau \\ L_t & \text{otherwise} \end{cases}
$$

在 DDR-Bench（10-K 财报研究）上，它让六个模型的轨迹级准确率平均提升 17.8 个点；而把同样内容作为静态语义层塞进提示词，在 Claude Sonnet 5 上反而下降 15.0 个点。BIRD 上的执行准确率平均提升 7.4 个点，单任务 token 消耗从 52.6K 降到 42.0K。消融实验显示，去掉验收闸门损失最大（-11.2 个点），工具层修改贡献了 57% 的累计增益。

跨模型实验揭示了一个此前很少被讨论的问题：为某个模型进化出的本体，换给另一个模型使用，性能至少下降 6.6 个点；不同模型进化出的术语集，两两重合度不超过 0.62。本体开始“因模型而异”。

### 3.3 Agent 之间的本体：互操作层

当 Agent 需要跨组织协作时，本体还承担“共同语言”的角色。这部分工作在 arXiv 上还不多，主要出现在标准化渠道：IETF 草案 [Ontology-based Semantic Interaction for Internet of Agents](https://datatracker.ietf.org/doc/draft-zhang-dmsc-ioa-semantic-interaction/)（2026 年 2 月至 4 月迭代了三版）为 Agent 间交互定义了能力、意图、任务、上下文等最小本体类，以 JSON-LD 序列化，并给出异构本体的协商与对齐规则；草案明确指出，A2A 等协议虽定义了 Agent 卡片和任务对象，却没有共同本体和语义兼容规则。生物医学领域也出现了用 MCP 暴露本体查询服务（OLS）、让多 Agent 以本体术语为锚做数据整理的实践（[bioRxiv 预印本，2026](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC13484675/)）。

把这三类工作放在一起看，我的判断是：本体在 Agent 体系中正在从“知识”变为“协议”。它被 MCP 暴露、被成熟度模型分级、被验证集闸门治理，这些都是工程接口的特征，而不再是知识库的特征。

## 进展四：评测、基准与质量保障

2026 年评测工作的共同主题，是摆脱“用 LLM 评 LLM”的循环。最有代表性的做法，是让答案由本体和推理机“按构造保证正确”，而不是由人工或模型标注。

**推理机校验的基准生成**是这一思路的典型。[Ontology-Grounded, Reasoner-Verified Benchmarks（2026 年 10 月）](https://arxiv.org/abs/2610.00682)提出了一条四阶段流水线，可以从任何公理足够丰富的 OWL 2 本体自动生成多选题基准：正确答案由本体蕴涵保证，干扰项同样经推理机检验，再把描述逻辑表达式转写成通顺的自然语言。作者在 Pizza（教学）、PMDco（材料科学）和 Disease Ontology（生物医学）三个本体上做了验证。他们指出的风险很到位：如果用 LLM 生成基准，就可能把被测模型本身的推理缺陷写进标准答案。

下表汇总了 2026 年 arXiv 上与本体能力评测相关的主要资源：

| 资源 | 测什么 | 规模 | 答案如何保证 |
| --- | --- | --- | --- |
| [OntoLearner](https://arxiv.org/abs/2607.01977) | 术语分类、层级发现、非层级关系抽取 | 180 个本体，22 个领域 | 来自已有本体的金标准 |
| [OWL 证明基准](https://arxiv.org/abs/2601.12444) | 公理抽取、化简、解释、前提完备性 | 自动构建 | 描述逻辑推理 |
| [推理机校验的多选基准](https://arxiv.org/abs/2610.00682) | 领域本体上的逻辑推理 | 3 个验证本体，可扩展到任意 OWL 2 本体 | 推理机按构造验证 |
| [CQ 特征指标](https://papers.cool/arxiv/2604.16258) | LLM 生成的能力问题的可读性、相关性、复杂度 | 跨领域用例 | 量化指标，非正确性 |

与之形成对照的是，本体“生成质量”的评测仍然严重依赖 LLM 裁判。第一节的多 Agent 生成工作用异构 LLM 裁判评估结构质量；三层企业本体的实验也全部采用 LLM 打分。推理类任务已经找到了不依赖模型的金标准，而建模类任务还没有。

社区层面，LLMs4OL 挑战赛已办到第三届，2026 年的研讨会将于 10 月 25–26 日在 ISWC 期间举行（[参赛论文示例](https://www.eurecom.edu/en/node/4941547)）。同期 [Li, Garijo & Poveda 的系统综述](https://semantic-web-journal.net/content/large-language-models-ontology-engineering-systematic-literature-review-1)（期刊审稿中）对 36 篇论文的梳理也得出同样判断：任务定义、数据集和指标缺乏统一，是阻碍比较的首要因素。

## 核心突破：2026 年真正改变了什么

把四个方向的进展压缩成判断，我认为 2026 年有五个值得记住的突破。前两个是“认知上的修正”，后三个是“方法上的新范式”。

1. **瓶颈被重新定位**：本体学习的难点不在模型规模，而在本体结构。OntoLearner 在 180 个本体上的大规模实验、Qwen 系列的控制变量实验和 OWL 证明基准，从三个角度得出了一致结论：失败随本体复杂度和逻辑复杂度增长，换更大的模型收益有限。这改变了研究投入的方向，从“换模型”转向“改表示”。
2. **本体的价值被量化为“补模型之不知”**：逆参数知识效应表明，本体在模型训练语料覆盖薄弱的地方最有用，在模型已熟知的概念上反而可能有害。这给“注入什么”提供了一个可检验的原则，也意味着对中文、越南语等非英语的本地监管与行业知识，本体的边际价值更高。
3. **本体从“上下文”变为“工具”**：EvoOntology 用同一份语义内容做了对照，作为 MCP 工具按需查询时平均提升 17.8 个点，作为静态提示词注入时在部分模型上反而下降 15.0 个点。决定效果的不仅是本体里有什么，还有它如何被 Agent 访问。
4. **本体可以在受控条件下自我进化**：从 Agent 轨迹中归因失败、每次只改一层、过验证集闸门才接受，这套流程让“自动修改本体”第一次有了可审计的形式。多 Agent 生成工作中把操作记录写入本体注释的做法，也是在补同一块“可追溯”的短板。
5. **推理评测有了不依赖 LLM 的金标准**：由推理机按构造验证答案的基准生成方法，让本体推理评测摆脱了“用模型标注、再用模型评测”的循环。

相比之下，“LLM 只处理对齐中的难例”这类工作也取得了竞赛名次，但它更像是成熟工程实践的确认，而非范式上的突破。

## 关键开放问题

1. **表示错配如何弥合**：OntoLearner 指出，嵌入空间无法编码 is-a 关系的方向性，组合标签越密，向量越拥挤。这不是换更大模型能解决的问题，可能需要层级感知的表示（如双曲嵌入或结构化编码器），但目前尚无在大规模本体上被验证的方案。
2. **建模质量缺少金标准**：推理任务已有推理机兜底，但“这个本体建得好不好”仍主要靠 LLM 裁判和少量专家评审。能力问题转 SPARQL 只能测“能不能答”，测不了“概念划分是否合理”。在建模评测找到不依赖模型的度量之前，生成方法之间的比较都带着循环依赖。
3. **“注入什么”需要先估计“模型知道什么”**：逆参数知识效应给出了原则，却没给出方法。要按概念估计模型的先验覆盖度，本身就是一个未解决的问题；而估计错了，注入就会从帮助变成干扰。
4. **本体的可移植性**：EvoOntology 的跨模型实验显示，为一个模型进化出的本体换给另一个模型会掉分。若最优本体与具体模型绑定，“单一事实来源”这一本体的初衷就会受到挑战。可能需要把“人读的业务语义”和“机器用的访问接口”分开版本化。
5. **输出侧校验的翻译瓶颈**：用推理机检查 LLM 输出，需要先把自由文本翻译成 OWL 公理；这一步由 LLM 完成，校验链条最薄弱的一环又回到了模型身上。如何让翻译本身可验证，目前没有好的答案。
6. **自进化的治理**：验证集闸门能防止性能回退，却无法回答一次本体修改是否违反了业务语义，或谁应为由此导致的 Agent 失误负责。自动演化与人工审批如何分工，学术界和产业界都还没有成形的方案。
7. **复现与外部效度**：本文纳入的论文多为预印本；企业 Agent 实验依赖单一平台，数据 Agent 实验集中在少数公开基准上。这些结论在其他平台、语言和更脏的真实数据上能否成立，有待独立复现。

## 未来演进趋势

以下判断基于 2026 年论文的走向外推，属于有依据的预测，而非已被证实的结论。

1. **本体服务化、协议化**：本体会越来越多地以 MCP 服务、Agent 间交互规范的形式出现，而不是以一份 OWL 文件的形式交付。EvoOntology 的工具层和 IETF 互联网 Agent 草案是两个早期信号。届时“本体工程”的一大块工作会变成接口设计：暴露哪些查询、按什么粒度返回、如何做版本兼容。
2. **规划优先、人在环路的生成流水线**：多 Agent 生成的增益主要来自前置规划，专家参与能力问题的迭代被证明可行。可以预期，下一代工具会把“需求（能力问题）→ 规划 → 生成 → 推理机与陷阱检查 → 专家确认”做成标准流水线，LLM 负责草稿和修复，人负责概念边界。
3. **按模型先验自适应注入**：在逆参数知识效应之后，“注入全部本体”会被“只注入模型大概率不知道的部分”取代。这需要把模型知识探测和本体检索结合起来，可能成为本体与大模型交叉的新子方向。
4. **耦合从输入侧走向闭环**：目前大多数系统停留在“约束输入”，下一步是过程中的审批闸门与输出侧校验，最终形成“约束输入—监控过程—校验输出—从经验演化”的闭环。突破口很可能在受限领域，比如指标口径、合规条款这类易于形式化的子集，而不是通用自然语言。
5. **本体与模型共同演化**：如果最优本体确实因模型而异，可能出现一种分层结构：底层是人工审定、模型无关的核心本体；上层是针对特定模型或 Agent 自动演化出的访问视图。学术界已开始讨论“数据—本体—Agent”协同演化的框架。
6. **评测走向“推理机兜底 + 统一基准”**：随着 OntoLearner 这类基础设施普及，以及推理机校验基准生成方法的成熟，本体方向有望拥有类似 BIRD、SWE-bench 那样被广泛采用的基准，论文之间终于可以直接比较。

我对其中第 4 点最有把握，对第 5 点最不确定：后者取决于“本体因模型而异”这一现象在更多实验中能否复现。

## 参考文献

### 核心 arXiv 论文（2026）

1. Babaei Giglou, H., D'Souza, J., Aioanei, A., Mihindukulasooriya, N. & Auer, S. (2026). [OntoLearner: A Modular Python Library for Ontology Learning with Large Language Models](https://arxiv.org/abs/2607.01977). arXiv:2607.01977.
2. Babaei Giglou, H., Auer, S. & D'Souza, J. (2026). [When Does Bigger Help? A Controlled Study of LLM Scale for Ontology Learning](https://papers.cool/arxiv/2608.31118). arXiv:2608.31118.
3. Talukder, A., Mridul, M. A. & Seneviratne, O. (2026). [Towards Automated Ontology Generation from Unstructured Text: A Multi-Agent LLM Approach](https://arxiv.org/abs/2604.23090). arXiv:2604.23090.
4. [OntoExtend: A Framework for Requirement-driven and Scalable Ontology Extension with LLMs](https://arxiv.org/abs/2607.17963) (2026). arXiv:2607.17963.
5. Watkiss-Leek, E. et al. (2026). [IDEA2: Expert-in-the-loop Competency Question Elicitation for Collaborative Ontology Engineering](https://arxiv.org/abs/2604.01344). arXiv:2604.01344.
6. Alharbi, R., Tamma, V., Payne, T. R. & de Berardinis, J. (2026). [Characterising LLM-Generated Competency Questions](https://papers.cool/arxiv/2604.16258). arXiv:2604.16258.
7. Lushnei, S., Shumskyi, D., Shykula, S., Jiménez-Ruiz, E. & d'Avila Garcez, A. (2026). [Large Language Models as Oracles for Ontology Alignment](https://arxiv.org/abs/2508.08500). EACL 2026；arXiv:2508.08500v2（2026 年 2 月修订）.
8. Song, Y. et al. (2026). [GenOM: Ontology Matching with Description Generation and Large Language Models](https://arxiv.org/abs/2508.10703). World Wide Web（录用）；arXiv:2508.10703（2026 年修订）.
9. [Large Language Model for OWL Proofs](https://arxiv.org/abs/2601.12444) (2026). WWW 2026；arXiv:2601.12444.
10. Labre, M. (2026). [Ontology-Guided Neuro-Symbolic Inference: Grounding Language Models with Mathematical Domain Knowledge](https://arxiv.org/abs/2602.17826). arXiv:2602.17826.
11. Luong Tuan, T. & Sanyal, A. (2026). [Ontology-Constrained Neural Reasoning in Enterprise Agentic Systems](https://arxiv.org/abs/2604.00555). arXiv:2604.00555.
12. Chong, M., Zhang, S., Fan, J. & Du, X. (2026). [EvoOntology: A Self-Evolving Ontology Layer for Data Agents](https://arxiv.org/abs/2609.15779). arXiv:2609.15779.
13. [Ontology-Grounded, Reasoner-Verified Benchmarks for Evaluating LLM Reasoning in Scientific AI](https://arxiv.org/abs/2610.00682) (2026). arXiv:2610.00682.

### 背景与非 arXiv 工作

14. Vsevolodovna, R. I. M. & Monti, M. (2025). [Enhancing Large Language Models through Neuro-Symbolic Integration and Ontological Reasoning](https://arxiv.org/abs/2504.07640). arXiv:2504.07640.
15. [MASEO: A Multi-Agent System for Explainable Ontology Generation](https://ceur-ws.org/Vol-4246/llms4kgoe-7.pdf) (2026). LLM4KGOE @ ESWC 2026.
16. Li, J., Garijo, D. & Poveda, M. (2026). [Large Language Models for Ontology Engineering: A Systematic Literature Review](https://semantic-web-journal.net/content/large-language-models-ontology-engineering-systematic-literature-review-1). Semantic Web Journal（审稿中）.
17. Zhang, L., Wang, S., Li, Y. & Yang, H. (2026). [Ontology-based Semantic Interaction for Internet of Agents](https://datatracker.ietf.org/doc/draft-zhang-dmsc-ioa-semantic-interaction/). IETF Internet-Draft.
18. [AI Semantics for Biomedical Data Integration](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC13484675/) (2026). bioRxiv.
19. Lisena, P. et al. (2026). [LettRAGraph at LLMs4OL 2026](https://www.eurecom.edu/en/node/4941547). LLMs4OL @ ISWC 2026.

关键词：本体学习、本体对齐、OWL 推理、神经符号、Agent、语义层
