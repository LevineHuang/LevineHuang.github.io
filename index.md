# Vault Index - 全库目录

> 导航第一入口。检索前先读这里，比全库搜索更快更省。
> 共 633 篇笔记：`_archive/` 591 篇（私有知识库）+ `content/posts/` 42 篇（已发布博客）。
> 生成于 2026-08-29，由 `/obsidian-init` 自动编目。新增笔记时同步追加对应行。

**范围说明**：本目录只收录 `_archive/` 与 `content/posts/`。以下已按 `_CLAUDE.md` 的 Do Not Touch 规则排除：
`.agents/`（609 个 skill 定义文件）、`_posts的副本/`（130 篇 Jekyll 时代备份）、`public/`、`themes/`、`resources/`。

**歧义链接说明**：全库有 23 个重名 basename（共 59 个文件），这些条目使用「双方括号 + 完整路径 + 竖线 + 显示名」的形式以保证唯一解析。

---

## content/posts/ - 已发布博客（42 篇，公开）

> 推送 `master` 会触发 GitHub Actions 部署。改动此目录前先确认。

### `content/posts/self-evolving/` - 自进化智能体系列（当前主力写作项目，35 篇）

- [[1-SkillOS]] - SkillOS 让 AI 智能体突破一次性问题解决者角色实现持续自我进化 (date: 2026-06-22, draft: false)
- [[2-SkillOpt]] - 微软文本空间优化器 SkillOpt 为冻结智能体训练外挂大脑，52 项评测夺冠 (date: 2026-07-11, draft: false)
- [[3-MOSS]] - MOSS 系统让智能体改写自身"基因"，突破文本层进化天花板 (date: 2026-06-22, draft: false)
- [[4_harnessX]] - HarnessX 让 AI 智能体自我进化的运行时框架，平均性能提升 14.5%
- [[20260710-harness]] - Lilian Weng 关于递归自我提升与 harness engineering 的综述 (date: 2026-07-12, draft: false)
- [[20260711-AgentLoop]] - Agent Loop 生成-执行-观察核心循环的工程设计模式解析 (date: 2026-07-12, draft: false)
- [[20260712-Agent环境感知]] - AI Agent 如何在运行时感知物理世界与信息系统拓扑 (date: 2026-07-09, draft: false)
- [[20260815-DeepSeek_Harness_1_能自己拆自己的机器]] - 从软件卸载残留问题类比讲解 DeepSeek Harness 插件内核设计
- [[20260815-DeepSeek_Harness_1_cordis-kernel-deep-dive]] - 拆解 DeepSeek Harness 底下 Cordis 插件内核的技术深挖
- [[20260815-DeepSeek_Harness_2_一个不会失忆的助手]] - DeepSeek Harness 为何把过程而非结果当作真相来记录
- [[20260815-DeepSeek_Harness_2_session-log-deep-dive]] - DeepSeek Harness 会话事件流与 Trajectory 记录机制深挖
- [[20260815-DeepSeek_Harness_3_该给它多大的自由度]] - 用管理新人的比喻讲解 AI agent 四种运行模式 (date: 2026-08-17)
- [[20260815-DeepSeek_Harness_3_runtime-modes-deep-dive]] - 四种 runtime mode 的设计取舍：模型该有多大自由度
- [[20260815-DeepSeek_Harness_4_模型每一步都在失忆]] - 大模型本身无记忆，谁决定它每次能看到什么上下文
- [[20260815-DeepSeek_Harness_4_loop-engineering-deep-dive]] - DeepSeek Harness 的上下文与循环工程，从 ReAct 讲起
- [[agent-skill-quality-assessment-evolution]] - Agent Skill 质量评估技术演进：效能增益、测试充分性、安全信任三条主线
- [[Anthropic如何设计构建与迭代优化Skill与meta-skill]] - Anthropic Agent Skills 的渐进式披露设计原则与三层加载结构
- [[EnvHarness]] - EnvHarness 给静态训练环境装上可编程改造器，让 Agent 在自身弱点上迭代
- [[harness-engineering-survey]] - Harness Engineering 技术综述：模型外面那层壳如何成为一等优化对象
- [[harness-engineering-科普]] - 科普 Harness Engineering，49 分学生两天靠换考场考到 91 分的案例
- [[Hermes-agent演进路线]] - Hermes Agent 项目迭代演进深度解析 (date: 2026-06-22, draft: false)
- [[llm-as-a-judge-technical-evolution]] - LLM-as-a-Judge 演进综述，从 BLEU/ROUGE 到位置/冗长/自我偏爱偏差
- [[llm-as-a-verifier-technical-evolution]] - LLM-as-a-Verifier 演进综述，从判别式打分头到生成式验证
- [[Openclaw 演进路线]] - OpenClaw 迭代演进深度解析，一个周末 hack 引爆 AI Agent 基础设施 (date: 2026-06-22, draft: false)
- [[proactive-memory-long-horizon-agents]] - 主动记忆 (prospective memory) 如何决定 Agent 何时主动开口 (date: 2026-07-09, draft: false)
- [[SkillLifeCycle]] - Claude Skill 生命周期管理，技能市场 20 天暴涨 18.5 倍现象解析 (date: 2026-07-09, draft: false)
- [[Skill经济]] - OpenClaw Skill 经济深度解析，184 家创业公司的产品逻辑与商业策略 (date: 2026-06-22, draft: false)
- [[从“打分器”到“审计员”：HarnessEval-W 试图让世界模型评测给出可追溯的理由]] - HarnessEval-W 代理化评测流水线，为世界模型评测给出可追溯理由
- [[进化驱动力构建]] - AI Agent 系统进化信号提取与进化梯度构建，聚焦信度分配难题 (date: 2026-07-09, draft: false)
- [[企业私有Skill管理中心产品调研报告]] - 企业私有 Skill 管理中心市场全景与六类产品对比 (date: 2026-06-19, draft: true)
- [[为企业打造私有的Skill管理中心（完整修订版）]] - 基于 SkillOps 理念的企业级私有 Skill 管理中心全生命周期方案 (date: 2026-06-19, draft: true)
- [[确定性卸载-技术综述]] - 确定性卸载 (deterministic offloading) 技术综述，工具使用与程序化推理
- [[确定性卸载-科普长文]] - 科普语言模型如何把不可靠的认知工作外包给外部工具
- [[外部化-硅基智能进化的动力学机制]] - 外部化研究笔记，认知工件如何驱动智能持续进化 (date: 2026-07-09, draft: true)
- [[外部化II-从书写系统到脑机接口]] - 外部化系列之二，从书写系统到脑机接口的生物智能增强史 (date: 2026-07-10, draft: false)
- [[自进化智能体的自进化机制-研究进展与演进趋势]] - 自进化机制按代际梳理，从 Voyager 到自指式代码修改

### `content/posts/06-OPC/` - 一人公司工作流（3 篇）

- [[canva-4人团队撑起2.5亿用户AI客服]] - Canva 用 4 人 ML 团队支撑 2.5 亿用户客服，多智能体架构做到 80% 自动化
- [[OPC-Claude-Code-Codex-best-workflow]] - 用 AI 编程工具跑通一人公司 (OPC) 完整工作流的五条流水线体系
- [[OPC-Claude-Code-Codex-best-workflow_v1.1]] - 同上 v1.1 修订版

### `content/posts/产业洞察/` - 产业分析（2 篇 md）

- [[从WRC2026看机器人产业发展]] - 2026 世界机器人大会产业洞察，基于展会官方预告的分析
- [[中国机器人产业集群深度洞察报告]] - 中国机器人产业集群趋势与区域布局，信号驱动代表性建库方法论

### `content/posts/health/` - 健康（1 篇）

- [[为什么越想睡，大脑越清醒？失眠有时不是睡眠出了问题，而是清醒系统没有关闭]] - 失眠源于任务、警觉与睡眠系统未完成状态切换 (date: 2026-08-17, draft: false)

---

## _archive/03-大模型/ - 大模型研究（145 篇，全库最活跃）

### `_archive/03-大模型/AI_Agent/` - 智能体研究（92 篇，核心区）

**自我进化与经验学习**
- [[0_Self-Adapting Language Models]] - MIT SEAL 框架，让 LLM 像学生自学一样生成笔记并自我更新参数
- [[0_机器学习自动化]] - Meta AIRA-dojo 框架，为智能体在机器学习自动化任务中提供工具箱
- [[0.1-2211.08234-构建AI Agent行为原型库]] - 华为诺亚方舟为通用智能体构建可重用经验骨骼的框架解读
- [[0.1.1-AI Agent行为原型库]] - 面向 LLM 智能体的动态行为原型库 (DBPL) 构建与应用方案
- [[0.1.2-AI Agent失败轨迹反思机制]] - 让智能体从失败中反思并生成纠正性启发知识的机制解析
- [[0.1.3-EvolveR]] - EvolveR 框架让智能体从经验中持续进化，打破"操作性失忆"
- [[0.1.4-通过合成经验学习]] - Meta DreamGym 框架用合成经验数据降低智能体强化学习训练成本
- [[0.1.5.0-Multi-Agent Evolve]] - UIUC 联合 NVIDIA 的 MAE 框架，无监督左右互搏提升推理
- [[0.1.5.1-Agent0]] - Agent0 框架通过"工具化左右互搏"实现零数据自我进化
- [[0.1.5.1.1-Agent0-演进-商业机会]] - 梳理"零数据自我进化"作为预训练、SFT 之后第三范式的路线
- [[0.1.5.1.2-智能进化范式]] - 从人类教育到 Agent0，解构自我博弈范式的底层结构与熵减规律
- [[0.1.5.1.3-]] - 拆解智能进化方程式中"生成器与课程"的辩证关系公式
- [[0.1.5.1.3-后图灵测试]] - 提出后图灵测试时代下课程生成复杂度等智能评估新指标
- [[0.1.5.2-最近发展区]] - 从最近发展区到 AI 课程学习的跨学科机理研究（认知甜蜜点）
- [[0.1.5.2.1-最近发展区_v2]] - 认知甜蜜点论文编辑打磨版，构建生物与 AI 学习最优区间机理
- [[0.1.5.2.1-最近发展区_v3]] - 认知甜蜜点论文同行评审意见及修改定稿
- [[0.1.5.2.1-最近发展区_v4]] - "熵调谐"作为认知甜蜜点通用学习机制的最终定稿论文
- [[3.11-自进化智能体综述-译文]] - 《自进化智能体综述：通往通用人工智能之路》论文译文
- [[3.11.1-EvoAgentX综述]] - 连接基础模型与终身智能体系统的自我进化 AI 智能体综述
- [[3.11.1_2505.08364]] - 自适应难度课程学习与专家引导自我重构提升 LLM 推理能力
- [[3.11.2-多智能体进化]] - UIUC 与 NVIDIA 的 MAE 框架，GAN 式对抗升级为三方协同
- [[3.11.2.1-多智能体进化-演进]] - 梳理从 GAN 到 MAE 的 AI 自我进化范式演进全景报告
- [[3.13_2508.16153_AgentFly]] - Memento 框架无需微调 LLM，凭经验记忆实现智能体持续学习
- [[3.14-AgentEvolver]] - 阿里 AgentEvolver 框架，让智能体摆脱人工标注数据依赖实现自我进化
- [[7.0-OpenSkill]] - OpenSkill 框架让智能体在开放世界无监督自我进化，摆脱标准答案
- [[稀缺性感知强化学习]] - MIT 与 NUS 提出"稀缺性感知"强化学习应对探索崩溃问题

**记忆机制**
- [[2.1.1-MemAgent]] - 字节跳动与清华 MemAgent，让大模型拥有动态笔记式长上下文记忆
- [[2.1.2-MemAgent投资备忘录]] - 对 MemAgent 技术商业化潜力的投资价值评估备忘录
- [[2.2-MemOS全文翻译]] - 《MemOS：面向 AI 系统的记忆操作系统》论文全文中文翻译
- [[2.3-MecAct]] - "记忆即行动"新框架，让 AI 主动管理长时程任务的上下文记忆
- [[2.4_MeMSkill]] - 南洋理工等提出让 AI 自主学习并进化记忆管理技能的框架
- [[2.4.1_AutoMem]] - 斯坦福 AutoMem，仅优化记忆管理即让 32B 模型追平顶级商业大模型
- [[2.4.2_Mi-Memory]] - 小米 Darwin 团队 Mi-Memory，面向个人 AI 的全生命周期记忆架构
- [[2.4.3_EvolveMem]] - EvolveMem 让智能体长期记忆系统的检索机制自我迭代进化
- [[2.4.4_Mem-Gallery]] - Mem-Gallery 多模态长期对话记忆基准，评测 13 种记忆机制
- [[2.4.5_MemSystem]] - 上海交大等对 12 个主流智能体记忆系统的系统性大评测
- [[3.12-2502.12110-AMem]] - Agentic Memory 论文解读，为大模型装配自进化的智能记忆系统
- [[MemGPT]] - 仅有标题，无正文内容

**智能体架构自动设计与搜索**
- [[3.1-alphaevolve]] - 谷歌 AlphaEvolve 用 LLM + 进化算法自主进化代码，破解 56 年数学难题
- [[3.3-ADAS 智能体自动设计]] - ICLR2025 论文，元智能体搜索自动化设计智能体系统
- [[3.3.1-AFLOW]] - AFLOW 框架让大模型自主设计并进化最佳 Agentic 工作流
- [[3.4-Agentic-workflow 进化]] - SEW 自进化智能体工作流框架，用于自动代码生成任务
- [[3.5-多智能体架构搜索]] - 通过智能体超级网络进行多智能体架构自动搜索
- [[3.5.1-AgentSquare]] - 清华 AgentSquare，模块化设计空间中自动搜索 LLM 智能体架构
- [[3.5.2-AOP 多智能体协作]] - 港科大与阿里"代理导向规划"(AOP) 多智能体协作框架解读
- [[3.6-SwarmAgentic]] - SwarmAgentic 借鉴群体智能，实现智能体系统全自动生成
- [[3.7-AgentSwift]] - 清华等 AgentSwift，价值引导的层次化搜索设计智能体
- [[3.8_2507.18074v1_AlphaMoment]] - 上海交大等 ASI-ARCH，实现 AI 自主科研的"AlphaGo 时刻"
- [[3.2-字节 AMIE]] - 字节跳动 Aime 多智能体框架，打造动态应变的智能体团队
- [[Agentic NN]] - 慕尼黑大学"智能体神经网络"，让多个 Agent 协同像大脑一样自我进化
- [[Self-Taught Optimizer (STOP)]] - 仅有 frontmatter，无正文内容

**未知的未知 / 认知边界**
- [[1.1-Known unknowns unknown unknowns]] - 已知未知与未知未知：智能群体去中心化控制的概念与挑战
- [[1.2-Identifying Unknown Unknowns]] - 微软与斯坦福提出主动发现 AI 认知盲区的框架
- [[1.3-Pessimism About Unknown Unknowns Inspires Conservatism]] - 牛津与 DeepMind 提出"悲观主义"应对未知之未知
- [[1.4-Into the Unknown Unknowns]] - 斯坦福 Co-STORM 系统，通过智能体对话揭示人类知识盲区
- [[2.0.1-1201.6583-AI 的自我觉醒]] - 不依赖外部奖励，智能体通过内在动机 (Empowerment) 自发解决任务

**环境与上下文工程**
- [[2.0-AI Agent环境模拟器]] - 从 OpenAI Gym 到 AI Agent 世界模拟器环境框架的演进
- [[AgentWorld]] - Agent 与环境、Agent 与 Agent 通过事件套接字交互的简要笔记
- [[4.1-Context Engineering综述]] - 面向大型语言模型的上下文工程综述论文中文翻译
- [[4.1.1-PPT]] - 面向大型语言模型的上下文工程教程 PPT 大纲
- [[4.1.1-PPT copy]] - 上述 PPT 大纲的副本
- [[4.2-Context-Engineering2.0]] - "上下文工程 2.0"重新定义人机交互历史与未来的论文解读

**综述、评估与应用**
- [[综述]] - 《基于大语言模型的自主智能体综述》论文翻译
- [[AI Agent综述-v2-个人批注版]] - 《基于大语言模型的自主智能体综述》个人批注版
- [[DR Agent综述]] - 《深度研究代理：系统性研究与路线图》论文翻译
- [[DR综述1]] - 《深度研究综合综述：系统、方法与应用》论文翻译
- [[AI Agent评估]] - AI Agent 评估的重要价值与评估维度笔记
- [[AI Agent演进]] - 人类与 AI 协同的三种模式 (embedding/Copilot/Agent) 及多智能体协作
- [[AI智能体思考vs.行动]] - 研究挑战"深度思考优于行动"范式，探讨扩展测试时交互
- [[fusion-beats-frontier-解读]] - 解读多个二流模型融合战胜单一前沿模型的智能涌现机制
- [[8_Low-Latency-Agent-Serving]] - PASTE 框架通过预判执行降低智能体等待延迟，提速 43%
- [[6.1-IoA]] - "智能体互联网"(IoA) 框架，构建万物智能协作新基础设施
- [[5.1_旅行规划]] - VAIAGE 多智能体旅行规划系统深度解析
- [[DeepRare]] - DeepRare AI Agent 系统破解罕见病诊断难题
- [[DeepRare商业化潜力分析]] - DeepRare 技术范式的商业化应用场景与投资逻辑分析
- [[3.10-chatgpt-agent]] - OpenAI 推出 ChatGPT agent，融合深度研究与操作员能力
- [[01.宏观视角-AI生产力、生产关系、生产要素]] - 从进化视角看个人到超级个体、组织到超级组织的演变
- [[0.01-演进趋势 1]] - AI Agent"四位一体"演进趋势与产业布局深度分析报告
- [[0.01-演进趋势 2]] - 2025 年 11 月报告更新清单，指出能动性对齐已从理论变工程现实
- [[0.01-演进趋势3]] - AI Agent 四位一体、能动性对齐与产业终局 2025 深度分析版

**工具、框架与产品**
- [[AGENTS开源框架]] - 不同 Agent 开源框架的比较笔记
- [[AI Agent 产品介绍]] - VoiceFlow、GenWorlds 等 AI Agent 产品介绍笔记
- [[Agent商业化]] - Agent 商业化数据洞见与 Agent Store 相关笔记
- [[资料清单]] - 大模型工具使用相关论文资料清单 (Gorilla、ToolLLM 等)
- [[RAG系统]] - self-RAG 数据提炼及上下文压缩提升 RAG 准确率笔记
- [[RASA]] - Rasa 开源对话机器人框架介绍
- [[Humanoid Agent]] - Humanoid Agent 项目链接笔记
- [[AutoGen]] - 仅有 frontmatter，无正文内容
- [[1.agent项目]] - 仅有 frontmatter，无正文内容
- [[_archive/03-大模型/AI_Agent/test|test]] - 测试笔记，OpenAI Gym 与环境模拟器大纲草稿（重名，需路径限定）
- [[_archive/03-大模型/AI_Agent/未来的AI Agent|未来的AI Agent]] - 斯坦福报告审计 AI 代理对美国劳动力自动化与增强潜力（重名）

### `_archive/03-大模型/AutoOrg/` - 自治组织 / Vibe Coding（12 篇）

- [[1.0_Project Vend-AI 自主经营自动售货小店]] - Anthropic Project Vend 研究，测试 Claude 自主经营售货店译文
- [[1.0.1-再理解 vibe coding]] - 介绍 Karpathy 提出"vibe coding"概念的缘起与社区讨论
- [[1.0.2-从英语视角理解 vibe coding 中的 vibe]] - 从英语词源角度解析"vibe"一词的语义与语用
- [[1.0.3-从vibe coding到 vibe management]] - 从 vibe coding 概念延伸到 vibe management 的探讨
- [[1.0.3.1-海岛民宿 Vibe Spec 落地方案]] - 海岛民宿 Vibe Spec 的战略、空间、运营、技术落地方案
- [[1.0.3.2-海岛民族智能经营技术方案]] - 基于 Vibe Coding + AI Agent 联盟的民宿智能经营工程级技术方案
- [[1.1_vending-bench全文翻译]] - Andon Labs《Vending-Bench》论文全文翻译，测试智能体长期连贯性
- [[1.1.1_从风险投资视角看 Project Vend]] - 从 VC 视角看 Project Vend，自主代理作为下一代劳动力的早期 MVP
- [[1.1.2-从vending-bench 谈自治组织与人在回路外模式]] - 从 Vending-Bench 访谈整理自治组织与人类回路外 AI 安全议题
- [[1.1.2.1-AI原生公司_从“用AI做事”到“让AI经营公司”]] - 剪存文章，探讨从 AI 工具到 AI 自主经营公司的转变
- [[1.1.2.2-自治组织与人在回路外]] - 从个体智能到自主有机体，探讨 AI 原生公司与人在回路外的可能性
- [[1.1.3-从VC视角看Vending-Bench的核心洞见]] - VC 视角解读 Vending-Bench 揭示的 AI Agent 现实差距

### `_archive/03-大模型/LLM_reasoning/` - 推理能力研究（8 篇）

- [[1_Apple思维幻象]] - Apple 研究揭示大模型面对越难问题越"懒惰"的思维幻象现象
- [[2505.15134]] - UIUC 提出"熵最小化"方法，无标注数据实现大模型自我进化推理提升
- [[2505.19590]] - 伯克利 INTUITOR 方法，让大模型摆脱外部奖励实现自我反思学习
- [[2506.06395]] - AIRI 等研究，仅凭"自信心"信号提升大模型推理能力的方法
- [[2506.17219]] - 揭示无监督强化学习 (RLIF) 训练大模型推理的双刃剑效应与局限
- [[2507.16806_超越二元奖励]] - MIT 提出 RLCR 框架，训练语言模型坦诚推理自身不确定性
- [[随机奖励]] - 华盛顿大学研究揭示随机甚至错误奖励反而能提升大模型数学能力
- [[_archive/03-大模型/LLM_reasoning/大模型自我进化|大模型自我进化]] - MIT SEAL 框架，让大模型通过自我反思持续更新权重（重名）

### `_archive/03-大模型/benchmarks/` - 基准测试（2 篇）

- [[AppWorld]] - AppWorld 基准，模拟数字应用生态系统测试智能体工具筛选与推理
- [[BFCL-v3]] - 伯克利函数调用排行榜第 3 版，评测大模型工具调用精确性

### `_archive/03-大模型/Prompt优化/` - 提示词优化（1 篇）

- [[0-Prompt优化技术进展]] - 梳理 Prompt 优化技术从手动炼丹到自我进化的演进路线

### `_archive/03-大模型/大模型原理本质/` - 原理与产品（28 篇）

- [[大模型本质]] - 引用 Karl Friston 自由能原理与主动推断对 AI 的时代意义讨论
- [[大模型中的关键技术]] - 人类反馈强化学习 (RLHF) 在大模型训练中的作用介绍
- [[大模型发展]] - Chameleon 插拔式组合推理框架增强大型语言模型能力
- [[大模型调研]] - 微软 New Bing 相关应用场景与产品调研笔记
- [[大模型业界进展资讯]] - 大模型行业动态资讯汇总要求与 ChatPDF 产品架构分析
- [[大模型个性化服务]] - 大模型个性化服务相关图示笔记
- [[多模态大模型]] - 大模型从单模态到多模态、全模态发展态势笔记
- [[GPT-4]] - GPT-4 模型基本介绍
- [[GPT-4大模型+工业制造]] - GPT-4 在工业制造经营管理、生产控制等场景应用分析
- [[LLaMA]] - LLaMA2 开源内容及对大模型产业链企业策略影响分析
- [[Alpaca]] - Alpaca 微调流程介绍，基于 LLaMA 低成本指令微调模型
- [[FreeWilly2]] - Stability AI 开源 FreeWilly2 登顶开源大模型排行榜介绍
- [[DeepSpeed Chat]] - DeepSpeed Chat 一键式 RLHF 训练框架，加速降本千亿大模型训练
- [[ChatGLM]] - 仅有 frontmatter，无正文内容
- [[ClossalChat]] - 仅有 frontmatter，无正文内容
- [[chatGPT插件系统]] - 全面介绍 ChatGPT 插件系统及 OpenAI 的 AI 生态构建
- [[ChatPDF产品]] - ChatPDF 产品简介、原理与应用场景笔记
- [[ChatGPT+KG]] - AI 2.0 时代企业知识管理痛点与知识图谱结合新范式
- [[New Bing应用示例]] - New Bing 结合微软财报进行金融分析的应用示例
- [[详细讲解AutoGPT]] - 深入介绍 AutoGPT 自主 AI 代理的原理与工作方式
- [[AI创作工具]] - Midjourney、Riffusion 等新一代 AI 创作生产力工具介绍
- [[01-医疗行业大模型]] - AI + 医疗行业大模型应用场景及院前中后全流程介绍
- [[知识中台]] - 知识大脑汇报思路，梳理大模型技术原理与企业应用场景
- [[知识大脑]] - 知识采集、沉淀、应用及知识中台子产品划分建设目标
- [[如何使用基于embeddings检索来解决GPT无法处理长文本和最新数据的问题]] - embeddings 检索增强 GPT 处理长文本与最新数据能力
- [[如何借助ChatGPT构建自己的第二大脑]] - ChatGPT 对内容创作者、翻译者等职业带来的影响与机遇
- [[prompt技巧]] - 提升 ChatGPT 提示效果的 11 个技巧
- [[_archive/03-大模型/大模型原理本质/prompt|prompt]] - 数字序列规律预测的 prompt 示例（重名，需路径限定）

### `_archive/03-大模型/应用/` - 应用（1 篇）

- [[1.1-TaxoAdapt构建多维分类体系]] - TaxoAdapt 框架，用 LLM 动态构建演进的多维科研文献分类体系

### `_archive/03-大模型/` 根目录（2 篇）

- [[政策对比]] - 人才引进奖励、税收、落户、入学等政策的结构化对比整理
- [[_archive/03-大模型/AI|AI]] - 空文件（0 字节）

---

## _archive/AI开放创新平台/ - AI 平台建设与竞品调研（126 篇）

> 本区大量文件在三个目录下重名（根目录 / `分布式训练竞品调研/` / `分布式训练竞品调研-v2/`），
> 全部使用完整路径链接。v2 为较新版本。

### `_archive/AI开放创新平台/` 根目录 - 平台规划与深入调研（35 篇）

- [[_archive/AI开放创新平台/思路|思路]] - 企业 AI 平台建设书籍的详细章节大纲草稿
- [[_archive/AI开放创新平台/目录|目录]] - AI 开放创新平台架构与实践书籍的目录大纲
- [[_archive/AI开放创新平台/AI中台|AI中台]] - 讨论建设企业 AI 中台的动因与背景
- [[_archive/AI开放创新平台/AI中台案例|AI中台案例]] - AI 平台功能范围与应覆盖的模型生命周期讨论
- [[_archive/AI开放创新平台/AI框架|AI框架]] - 主流训练/推理 AI 框架与 IDC 机器学习平台市场报告
- [[_archive/AI开放创新平台/AI部署|AI部署]] - 生产环境模型部署提纲：TF-Serving、Cortex 等
- [[_archive/AI开放创新平台/训练结构|训练结构]] - 训练平台整体结构：任务管理、资源管理、工作流
- [[_archive/AI开放创新平台/NAS科学研究最佳实践|NAS科学研究最佳实践]] - 神经架构搜索 (NAS) 最佳实践清单
- [[_archive/AI开放创新平台/百度AI开放平台|百度AI开放平台]] - 国内外 AI 开放平台概览，聚焦百度能力
- [[_archive/AI开放创新平台/百度AI开放平台-v1|百度AI开放平台-v1]] - 百度 AI 开放平台技术能力（语音、视觉、NLP 等）概览
- [[_archive/AI开放创新平台/分布式训练调研报告|分布式训练调研报告]] - 国内外分布式训练产品清单调研报告
- [[_archive/AI开放创新平台/分布式训练调研报告-v2|分布式训练调研报告-v2]] - 分布式训练竞品与产品功能拆解调研报告 v2
- [[_archive/AI开放创新平台/分布式训练-技术分享v2|分布式训练-技术分享v2]] - 分布式训练背景与数据/模型并行介绍 v2
- [[_archive/AI开放创新平台/分布式训练产品调研-竞品清单_v2|分布式训练产品调研-竞品清单_v2（根目录版）]] - 分布式训练平台竞品清单与状态评级
- [[_archive/AI开放创新平台/DAS深入调研|DAS深入调研]] - 京东 DAS 平台训练任务创建流程深入调研
- [[_archive/AI开放创新平台/Google AI Platform|Google AI Platform（根目录版）]] - Google AI Platform 自定义容器分布式训练调研
- [[_archive/AI开放创新平台/Google AI Platform深入调研|Google AI Platform深入调研]] - Google AI Platform 分布式训练深入调研
- [[_archive/AI开放创新平台/Lambda深入调研|Lambda深入调研]] - 某 Lambda 平台数据集存储与训练任务创建深入调研
- [[_archive/AI开放创新平台/UCloud深入调研|UCloud深入调研]] - UCloud 控制台镜像打包与分布式训练流程深入调研
- [[_archive/AI开放创新平台/UCloud AI训练服务平台|UCloud AI训练服务平台（根目录版）]] - UCloud AI Train 对 TensorFlow/MXNet 分布式训练的支持
- [[_archive/AI开放创新平台/ModelArts|ModelArts]] - 华为 ModelArts 训练作业创建与配置
- [[_archive/AI开放创新平台/PAI|PAI]] - 阿里 PAI-DLC 云原生深度学习训练平台架构概览
- [[_archive/AI开放创新平台/Seldon Core|Seldon Core（根目录版）]] - Seldon Core 是在 Kubernetes 上部署模型的开放平台
- [[_archive/AI开放创新平台/阿里机器学习平台PAI|阿里机器学习平台PAI（根目录版）]] - PAI-DLC Dashboard 使用与 Arena 命令行任务提交
- [[_archive/AI开放创新平台/百度飞浆|百度飞浆（根目录版）]] - PaddlePaddle Fluid 分布式同步/异步训练 API
- [[_archive/AI开放创新平台/百度机器学习BML|百度机器学习BML（根目录版）]] - 百度 BML 全生命周期 AI 平台与作业管理流程
- [[_archive/AI开放创新平台/华为AI开发平台ModelArts|华为AI开发平台ModelArts（根目录版）]] - ModelArts 通过 MoXing 框架实现训练加速
- [[_archive/AI开放创新平台/华为云容器实例CCI|华为云容器实例CCI（根目录版）]] - 华为云 CCI 无服务器容器运行 TF Job 分布式训练
- [[_archive/AI开放创新平台/美团云深度学习平台|美团云深度学习平台（根目录版）]] - 美团云基于 PS 的多 GPU TensorFlow 训练实现
- [[_archive/AI开放创新平台/腾讯智能钛机器学习平台|腾讯智能钛机器学习平台（根目录版）]] - 腾讯 TI-ONE SDK 分布式 TensorFlow/PyTorch 训练
- [[_archive/AI开放创新平台/微软Azure机器学习平台|微软Azure机器学习平台（根目录版）]] - Azure ML SDK 的 Horovod 与参数服务器分布式训练
- [[_archive/AI开放创新平台/小米生态云深度学习平台|小米生态云深度学习平台（根目录版）]] - 小米 Cloud-ML 分布式 TensorFlow 训练配置
- [[_archive/AI开放创新平台/亚马逊Deeplearning AMI|亚马逊Deeplearning AMI（根目录版）]] - AWS Deep Learning AMI 与 Chainer 多 GPU 训练
- [[_archive/AI开放创新平台/亚马逊SageMaker|亚马逊SageMaker（根目录版）]] - Amazon SageMaker 托管式训练与部署流程
- [[_archive/AI开放创新平台/Untitled|Untitled（AI开放创新平台）]] - 模型管理、复用与存储取舍的截图草稿

### `_archive/AI开放创新平台/AI分布式训练/` - 分布式训练主线（19 篇）

- [[AI分布式训练方案]] - 分布式训练测试、同步/异步模式与评测计划的会议纪要
- [[分布式训练-汇报]] - 面向大模型的分布式训练平台建设简报
- [[分布式训练-技术分享]] - 分布式训练背景、数据并行与模型并行概念介绍
- [[分布式训练基础]] - MPI、BytePS、NCCL 与分布式训练通信机制笔记
- [[分布式学习技术趋势]] - 分布式机器学习平台技术趋势：并行、通信、弹性调度
- [[分布式训练产品化方案]] - 分布式训练平台的产品设计（架构、原型）
- [[分布式训练评测实验设计]] - 分布式训练正确性、扩展性、稳定性的基准实验设计
- [[分布式模型训练功能清单及初步解决方案]] - 合作团队提出的分布式训练功能需求与支持状态
- [[分布式框架介绍]] - Angel 分布式 ML 框架与模型切分笔记，以图为主
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练产品调研-竞品清单_v2|分布式训练产品调研-竞品清单_v2（AI分布式训练版）]] - 国内外分布式训练平台竞品清单 v2
- [[分布式训练产品调研-竞品清单]] - 国内外分布式训练平台竞品清单
- [[Horovod]] - Horovod 分布式深度学习框架与 Ring-Allreduce 算法介绍
- [[Kubeflow]] - Kubeflow 作为 Kubernetes 上机器学习平台的概览
- [[RAPIDS]] - NVIDIA RAPIDS GPU 加速数据科学库的研究问题与笔记
- [[TensorRT]] - TensorRT 作为深度学习推理优化器的简要笔记
- [[Angel-Graph]] - Angel-Graph 与 MindSpore 对比笔记，以截图为主
- [[阿里云分布式训练]] - 阿里云分布式训练、飞天 AI 加速器与 FastGPU 笔记
- [[智源大会]] - 智源 (BAAI) 大会截图合集，无文字内容

### `_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研/` - 竞品调研 v1（13 篇）

- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研/UCloud AI训练服务平台|UCloud AI训练服务平台（v1）]] - UCloud AI Train 优劣势与 PS/Worker 部署模式
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研/阿里机器学习平台PAI|阿里机器学习平台PAI（v1）]] - PAI-DLC 架构、性能基准与待解问题
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研/百度飞浆|百度飞浆（v1）]] - PaddlePaddle Fluid 分布式同步/异步训练与待解问题
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研/百度机器学习BML|百度机器学习BML（v1）]] - BML 作业创建与模型管理流程笔记及待解问题
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研/华为AI开发平台ModelArts|华为AI开发平台ModelArts（v1）]] - ModelArts MoXing 加速框架与 PyCharm ToolKit 用法
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研/华为云容器实例CCI|华为云容器实例CCI（v1）]] - CCI 优劣势、TF Job 用法与产品化思考
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研/京东DAS平台|京东DAS平台（v1）]] - DAS 平台 TensorFlow/PyTorch/XGBoost 分布式训练模式
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研/美团云深度学习平台|美团云深度学习平台（v1）]] - 美团云 PS 通信与基于队列的 worker 同步
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研/腾讯智能钛机器学习平台|腾讯智能钛机器学习平台（v1）]] - TI SDK Estimator/Session 用法与优劣势
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研/微软Azure机器学习平台|微软Azure机器学习平台（v1）]] - Azure 基于 Horovod 与参数服务器的分布式训练方法
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研/小米生态云深度学习平台|小米生态云深度学习平台（v1）]] - 小米 Cloud-ML 通过 DISTRIBUTED_CONFIG 配置分布式训练
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研/亚马逊Deeplearning AMI|亚马逊Deeplearning AMI（v1）]] - AWS DLAMI 基于 Chainer 的多 GPU 训练流程
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研/分布式训练产品调研-竞品清单_v2|分布式训练产品调研-竞品清单_v2（v1目录版）]] - 竞品对比表，含调研详细度评级

### `_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研-v2/` - 竞品调研 v2（16 篇）

- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研-v2/Google AI Platform|Google AI Platform（v2）]] - Google AI Platform 自定义容器分布式训练调研
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研-v2/Seldon Core|Seldon Core（v2）]] - Seldon Core 是在 Kubernetes 上部署模型的开放平台
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研-v2/UCloud AI|UCloud AI]] - UCloud AI Train 的 PS/Worker 混合部署分布式训练
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研-v2/阿里机器学习平台PAI|阿里机器学习平台PAI（v2）]] - PAI-DLC 分布式训练平台与 Dashboard 用法
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研-v2/百度飞浆|百度飞浆（v2）]] - PaddlePaddle Fluid 同步与异步分布式训练 API
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研-v2/百度机器学习BML|百度机器学习BML（v2）]] - 百度 BML 全生命周期 AI 开发平台与集群训练
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研-v2/华为AI开发平台ModelArts|华为AI开发平台ModelArts（v2）]] - ModelArts 软硬件算法协同优化与 MoXing 训练加速
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研-v2/华为云容器实例CCI|华为云容器实例CCI（v2）]] - 华为云 CCI 无服务器容器实例用于分布式训练
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研-v2/京东DAS平台|京东DAS平台（v2）]] - JD DAS 平台支持 TensorFlow/PyTorch/XGBoost 分布式训练
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研-v2/美团云深度学习平台|美团云深度学习平台（v2）]] - 美团云多 GPU TensorFlow 分布式训练实现
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研-v2/腾讯智能钛机器学习平台|腾讯智能钛机器学习平台（v2）]] - 腾讯 TI-ONE SDK 通过 Estimators 做分布式训练
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研-v2/微软Azure机器学习平台|微软Azure机器学习平台（v2）]] - Azure ML SDK 经由 Horovod 与参数服务器分布式训练
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研-v2/小米生态云深度学习平台|小米生态云深度学习平台（v2）]] - 小米 Cloud-ML 分布式 TensorFlow 训练配置
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研-v2/亚马逊Deeplearning AMI|亚马逊Deeplearning AMI（v2）]] - AWS Deep Learning AMI 与 Chainer 多 GPU 训练
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研-v2/亚马逊SageMaker|亚马逊SageMaker（v2）]] - Amazon SageMaker 全托管 ML 训练与部署流程
- [[_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研-v2/分布式训练产品调研-竞品清单_v2|分布式训练产品调研-竞品清单_v2（v2目录版）]] - 各分布式训练平台竞品清单与对比

### `_archive/AI开放创新平台/MLOps/` - MLOps 工具链（15 篇）

- [[MLOps]] - MLOps 作为统一 ML 开发与运维的工程文化概述
- [[MLOps工具]] - MLOps 工具清单：MLFlow、SageMaker Studio、Kubeflow、DVC、TFX 等
- [[MLOps之模型服务]] - BentoML 框架用于服务、管理与部署 ML 模型
- [[MLOps之数据版本管理工具]] - DAGsHub 与 DVC 的数据/模型版本控制与实验追踪
- [[MLflow原理]] - MLflow 的 Tracking、Projects、Models 组件解析
- [[mlflow环境搭建]] - 基于 MinIO 与 MySQL 后端搭建 MLflow server 指南
- [[kubeflow]] - Kubeflow 的历史、组件与 Kubernetes 上的 ML 流水线编排
- [[KServe]] - KServe 云原生模型推理服务平台概览
- [[datarobot]] - MLOps 自动化：模型创建、部署、监控与生命周期管理
- [[ORMB]] - ormb 模型打包工具与 Harbor webhook 持续部署
- [[TFX]] - 无可读内容
- [[模型格式]] - 模型格式转换 (ONNX、TensorRT、TFLite) 与部署前模型压缩
- [[模型管理]] - 机器学习模型生命周期管理系统 (如 Gallery) 笔记
- [[模型监控]] - 部署后模型的数据漂移检测与处理
- [[智能双路质检]] - 保险销售场景的智能双录合规质检产品说明

### `_archive/AI开放创新平台/AI创作/` - AI 创作（4 篇）

- [[AI创作大纲]] - AI 创作领域大纲：绘画、图像、音乐、视频、写作及相关平台
- [[AI创作技术]] - AI 艺术生成方法概览：GAN、风格迁移 CNN、生成式 RNN 工具
- [[AI创作素材]] - AI 生成艺术、GAN 作品与知名创意 AI 项目的参考素材
- [[AI诗歌创作]] - Deep-Speare 生成莎士比亚风格诗歌的系统笔记

### `_archive/AI开放创新平台/百度BML平台/` - 百度 BML 使用（5 篇）

- [[Notebook开发训练与模型发布]] - BML Notebook 中训练模型的保存与版本化后再发布
- [[模型仓库]] - BML 模型仓库的统一模型管理与部署
- [[在线服务部署]] - 从 BML 模型仓库部署为在线预测服务的指南
- [[资源计费]] - BML 在线服务部署的公有云计费开通与充值指南
- [[预置模型调参]] - 无可读内容

### `_archive/AI开放创新平台/` 其他专题（15 篇）

- [[AI可解释性]] - ML/MLOps 可解释性提纲，引用 DataRobot Explainable AI
- [[NLP平台]] - Cohere 公司简介，由 Transformer 论文合著者 Aidan Gomez 创立
- [[字节Klever]] - 字节跳动 Klever/Clever 机器学习平台及其 OCI 组件概览
- [[鹏城云脑]] - 鹏城云脑平台的单张图片引用，文字极少
- [[AI芯片]] - AI 芯片出口管制与清华天机芯用于 AGI 研究的笔记
- [[AI算法市场产品]] - 华为云 AI 市场 ModelHub 与数据集市场功能说明
- [[算法经济]] - AI 算法市场与算法经济概念，电商式交易模型
- [[AI药物研发]] - AI 药物研发背景与标准新药研发流程阶段概览
- [[AI医疗]] - AI 在医疗中的应用：影像诊断、药物研发、临床治疗
- [[AI医疗大纲]] - 医学影像技术、成像设备类型与图像模态大纲
- [[2018-12-29-AI-Assisted_Care_01]] - 斯坦福基于计算机视觉的医护人员手部卫生追踪博文
- [[概述]] - 国家 AI 开放创新平台政策与建设指引概述
- [[大模型]] - 大模型主题图片合集，无实质文字内容
- [[2021年技术趋势]] - Gartner 2021 十大战略技术趋势总结（行为互联网等）
- [[联邦学习]] - 联邦学习安全评测与平台（腾讯、字节、天冕）笔记
- [[数据标注]] - 数据标注挑战与 SageMaker Ground Truth 自动标注质控
- [[DVC]] - DVC 数据版本控制工具，用于可复现的 ML 数据/模型版本化
- [[数据版本管理]] - 数据版本控制工具如何改进 ML 项目工作流
- [[邬贺铨院士]] - 邬贺铨院士关于边缘计算架构的十个关键问题总结
- [[智能客服系统方案]] - 智能客服系统架构：知识库问答与槽位填充式对话

---

## _archive/ 技术基础类（143 篇）

### `_archive/A04-Deep-Learning/` - 深度学习（54 篇）

**框架与工程**
- [[_2018-11-07-A_GPU_Devices_Manager_to_Choice_Freest_GPU]] - 多卡集群中自动选择空闲 GPU 的衡量指标（显存、功率）
- [[2018-11-06-Using_GPU_in_Deep_Learning]] - TensorFlow 中指定 GPU 设备与分配显存的方法
- [[2018-01-01-Methods-of-Reading-Data-in-TensorFlow]] - TensorFlow 三种数据读取方式：预加载、Feeding、从文件读取
- [[_2018-11-16-TensorFlow_Serving]] - 无可读内容
- [[_2018-11-16-Model_InterChange_Format_PMML_MLeap]] - 训练好的模型对象在不同场景/框架间传递的问题
- [[_2018-11-21-TensorFlow_on_Kubernetes_Archetecture]] - TensorFlow on Kubernetes 架构与实践参考链接
- [[2018-11-07-Large_Distributed_Model_Training_01]] - 大规模分布式模型训练背景，海量数据分析需求
- [[2018-11-07-Large_Distributed_Model_Training_02]] - TensorFlow 分布式模型训练原理，数据并行提升吞吐率
- [[weixin_2018-11-07-Large_Distributed_Model_Training]] - 上文的微信公众号版本
- [[weixin_2018-11-07-Large_Distributed_Model_Training_02]] - 上文 02 的微信公众号版本
- [[Dataset]] - PyTorch 中 Dataset 与 DataLoader 的数据加载方式（位于 `Pytorch/` 子目录）
- [[keras_api]] - Keras 构建模型、可视化网络结构及网格搜索调参方法
- [[Keras之00-入门介绍]] - Keras 高层神经网络库入门介绍
- [[Keras之01-用MNIST数据集训练一个DNN]] - 用 Keras 在 MNIST 上训练 DNN 的代码
- [[Keras之03-用MNIST数据集训练一个CNN]] - 用 Keras 在 MNIST 上训练 CNN 的代码
- [[Keras之04-用Cifar10数据集训练一个CNN]] - 用 Keras 在 Cifar10 上训练 CNN 及数据集介绍
- [[multilayer_perception]] - 基于 TensorFlow 实现多层感知器 (MLP) 示例代码

**AutoML / NAS**
- [[_2018-12-20-自动学习]] - AutoML 自动机器学习概念与问卷式笔记
- [[_2019-04-12-AutoML初探]] - 无可读内容
- [[_2019-04-12-AutoML初探 (copy)]] - AutoML 定义：将机器学习端到端处理过程自动化
- [[_2019-04-12-AutoML初探 (copy) (copy)]] - 无可读内容
- [[2019-04-08-NAS综述]] - 神经网络架构搜索 (NAS) 综述论文翻译

**模型与理论**
- [[Transformer原理]] - Transformer 中 Self Attention 机制原理，BERT 成功关键
- [[Transformer综述]] - Vanilla Transformer 结构：编解码器、多头 self-attention、FFN
- [[Transformer decoder应用]] - GPT 基于 Transformer Decoder 的单向语言模型训练原理
- [[注意力机制]] - 注意力机制在 NLP/CV/语音任务中的应用原理
- [[DL之05-RNN]] - 循环神经网络 (RNN) 基本介绍与原理
- [[LSTM]] - LSTM 应用于序列分类，window 选择方式及 word embedding
- [[RNN应用总结]] - RNN 在时间序列回归预测中的模型演进与解决过程
- [[word2vec]] - 词向量 CBOW 与 Skip-Gram 模型原理
- [[卷积神经网络(CNN)]] - 卷积神经网络简介及与普通神经网络的区别
- [[深入理解卷积神经网络(CNN)]] - 深入理解 CNN 的简介及原理
- [[自编码器]] - 自编码器数学定义及欠完备自编码器等类型介绍
- [[Batch Normalization]] - Batch Normalization 原理，解决 Internal Covariate Shift
- [[深度学习中的Normalization]] - Normalization 背景与 Batch/Layer/Weight/Cosine Norm 总结
- [[深度学习中的池化方法总结]] - 池化方法定义、原理、类型及最新替代方案
- [[深度学习中的池化方式总结]] - 同上主题的另一版本
- [[深度学习中的卷积方式总结]] - 卷积方式总结，承接 CNN 架构演进系列
- [[深度学习中的激活函数总结(一)]] - 激活函数发展史与 Bengio 对激活函数的定义
- [[深度学习中的损失函数总结]] - 无可读内容
- [[深度学习中的优化方式总结]] - 无可读内容
- [[过拟合]] - 防止模型过拟合的六种方法：数据增强、early stopping 等
- [[01-迁移学习]] - 迁移学习定义，训练集与测试集领域不同时的机器学习方法
- [[02-深度学习中的Data Augmentation方法和代码实现]] - 防止过拟合的数据增强方法及代码实现
- [[adboost_gradient_boost]] - AdaBoost 原理与 Gradient Boosting 基于梯度的损失函数优势
- [[GAN演讲报告总结-Ian Goodfellow NIPS 2016]] - Ian Goodfellow NIPS 2016 生成式模型演讲总结

**应用与专题**
- [[目标检测_YOLO]] - 目标检测候选区域生成方法回顾，滑动窗口原理
- [[基于图的异常检测综述]] - 图结构中异常检测综述，静态图异常实体识别任务
- [[网络表示学习研究进展]] - 网络表示学习与社交网络传播特征（六度分隔、三度影响）
- [[时间序列模型研究进展]] - 时间序列分类需求场景及 FCN 模型基线介绍
- [[空间索引原理与应用]] - 空间索引原理，解决地理位置附近 POI 查询问题
- [[2020最新研究进展]] - 2020 年深度学习/AI 最新研究进展参考链接列表
- [[大纲]] - 深度学习笔记大纲，涵盖分布式模型训练与服务
- [[_archive/A04-Deep-Learning/思维模型|思维模型（论文阅读模板）]] - 论文阅读笔记模板：研究目标、方法、结果、讨论、小结（重名）

### `_archive/A06-NLP/` - 自然语言处理（25 篇）

- [[NLP]] - 深度学习方法对 NLP 领域发展的推动作用
- [[NLP-checkpoint]] - 同上主题的 Jupyter checkpoint 副本（位于 `.ipynb_checkpoints/`）
- [[深度学习NLP重大进展与趋势]] - NLP 中多任务学习与迁移学习趋势
- [[_2018-11-26-BERT_GOOGLE]] - BERT 模型发展历史沿革及预训练技术演进
- [[_2019-03-28-pretrained-models-on-NLP]] - 预训练语言模型概述及迁移学习在 NLP 中的应用
- [[_2019-03-28-word-embedding]] - 词嵌入数学定义：单射且结构保存的映射
- [[L2]] - 词义理解，引用 Firth"通过词的搭配了解词义"（位于 `cs224n/`）
- [[doc2vec原理]] - Doc2Vec 原理，word2vec 的拓展，获得文档向量表达
- [[FastText]] - FastText 将句子编码为嵌入向量，skipgram 与 cbow 模式
- [[2018-07-19-text-similarity-algorithm-bm25]] - BM25 算法原理：基于 Query 语素解析对文档评分
- [[文本相似度-bm25算法原理]] - BM25 算法原理，Query 语素与文档相关性评分
- [[文本相似度算法]] - 文本相似度算法汇总：编辑距离、BM25、TF-IDF、LSI 等
- [[基于TF-IDF的文本相似度]] - 基于 TF-IDF 计算文本相似度的处理流程
- [[语义相似度]] - 语义相似度计算在搜索、feeds、机器翻译中的应用
- [[Lucene 相似度评分算法(similarity)]] - ES/Lucene 基于布尔模型与实用评分函数的相似度评分
- [[主题模型]] - 主题模型概述，发现文档抽象主题的统计模型
- [[潜在语义索引(LSI)]] - 潜在语义索引原理，基于奇异值分解 (SVD)
- [[概率潜在语义索引(PLSI)]] - PLSI 概述及相对 LSI 的改进
- [[隐含狄利克雷分布(LDA)]] - LDA 模型精度评估：困惑度与主题相干性
- [[命名实体识别]] - 命名实体识别 (NER) 定义及在 NLP 任务中的基础作用
- [[实体对齐]] - 实体对齐 (Entity Alignment) 定义及在知识库中的应用
- [[关键词提取]] - FastTextRank 及 rake-nltk 关键词提取算法介绍
- [[文本分类]] - 命名实体识别准确度评价指标：准确率、召回率、f 值
- [[图模型]] - NLP 图模型系列参考文献：EM 算法、HMM、CRF
- [[英文文本挖掘数据预处理流程总结]] - 英文与中文文本挖掘预处理方法区别总结

### `_archive/A05-CV/` - 计算机视觉（21 篇）

- [[2018-10-21-Introduction_to_Computer_Vision]] - 计算机视觉的定义、研究目标、挑战及应用场景概述
- [[计算机视觉基础]] - 计算机视觉基础：数字图像处理、图像特征及描述
- [[计算机视觉最新进展与趋势]] - 图像分类、目标检测、语义分割、实例分割大纲
- [[2018-10-22-cv-cnn-01]] - CNN 架构演进（一）：LeNet、AlexNet、ZF-Net、VGG-Net
- [[2018-10-23-cv-cnn-02]] - CNN 架构演进（二）：Inception 家族网络
- [[2018-10-24-cv-cnn-03]] - CNN 架构演进（三）：ResNet 家族网络与泛逼近定理
- [[2018-10-25-cv-cnn-04]] - CNN 架构演进（四）：SqueezeNet、MobileNet v1/v2、ShuffleNet
- [[CNN网络架构演进(五)]] - 深度卷积神经网络 14 种设计模式参考链接
- [[CV中的注意力机制]] - CV 注意力机制：SEnet、CBAM、GSoP-Net、AA-Net、ECA-Net
- [[2018-11-14-Paper_Notes_YOLO]] - YOLO 目标检测原理笔记，候选区域生成方法回顾
- [[_2018-11-26-Paper_Notes_SSD]] - SSD 目标检测框架基本概念：feature map cell、default box
- [[SPP-Net]] - SPP-Net 参考链接
- [[深度学习的目标检测技术演进]] - 目标检测基础研究方向及定义
- [[目标检测的目标函数演进]] - 目标检测目标函数演进：Smooth L1 Loss 到 CIoU Loss
- [[图像分类]] - 图像分类种类：通用图像分类、细粒度图像分类
- [[图像特征处理]] - 图像特征定义及图像分类中提取的特征类型
- [[人脸识别]] - 人脸检测框架设计中 anchor 位置、尺寸及匹配策略问题
- [[Python图像处理PIL各模块详细介绍]] - PIL 图像处理各模块介绍外部链接
- [[_2018-11-25_AI_Applications_in_Satelite_&_Remote_Sensing_Images]] - AI 在卫星及无人机遥感影像分析中的应用
- [[三维视觉]] - 三维视觉技术定义，利用深度相机识别深度及运动跟踪（位于 `视觉产业与应用/`）
- [[_archive/A05-CV/视觉产业与应用/Untitled|Untitled（视觉产业与应用）]] - AI 视觉产业生态整合，芯片与光学器件厂商合作趋势（重名）

### `_archive/A03-Machine-Learning/` - 机器学习（9 篇）

- [[2018-11-11-Gradient-Descent]] - 梯度下降算法基本概念，梯度的数学定义
- [[_2018-11-19-Feature_Selection]] - sklearn 特征选择方法参考链接
- [[_2018-11-20-Sklearn_Pipeline]] - sklearn Pipeline 机制原理，封装数据处理与特征工程流程
- [[XGBoost]] - 无可读内容
- [[从不同角度看机器学习的几种方式]] - 离线学习 (offline) 与在线学习 (online) 的对比
- [[非平衡数据处理]] - 类不平衡问题定义及在分类训练中的影响
- [[IV和WOE详解]] - IV (Information Value) 在逻辑回归/决策树自变量筛选中的用途
- [[风控模型评价指标]] - 风控模型评价指标，含 ROC 曲线与 AUC 介绍
- [[销量预测]] - 基于相似性的短生命周期产品需求预测方法

### `_archive/A01-Math/` - 数学与概率（8 篇）

- [[headline]] - 概率统计思维大纲：不确定性、概率分布、描述/推断统计、假设检验
- [[probabilistic_thinking_0]] - 概率统计思维随笔，引用拉普拉斯等关于概率决策的名言
- [[probabilistic_thinking_common_probability_distribution_1]] - 无可读内容
- [[2017-02-28-kernel_density_estimation(KDE)]] - 核密度估计原理，参数估计与非参数估计方法
- [[高斯过程回归]] - 高斯过程模型特点：无参数、可处理高维空间、结合贝叶斯推断
- [[交叉熵损失函数]] - 二分类与多分类交叉熵损失函数的定义、原理与应用场景
- [[线性代数]] - 行列式的几何本质与矩阵乘法的运动本质
- [[Raft]] - Raft 共识算法的 leader 单点故障、选举可用性问题及 Lipschitz 连续性笔记

### `_archive/A02-Python/` - Python（7 篇）

- [[Python基础]] - Python 对象浅拷贝问题、argparse 中 action=store_true 用法
- [[Python中的多线程、多进程与协程]] - 无可读内容
- [[Python中的日志管理]] - 无可读内容
- [[Python中的异常处理]] - 无可读内容
- [[2016-11-30-python_package_management]] - Python 第三方库安装方式（源码、pip 等）及常见问题
- [[pandas]] - Numpy/Pandas 显示参数设置及 groupby 分组数据获取技巧
- [[git]] - git ls-files 结合 .gitignore 批量清理已跟踪但应忽略文件的命令

### `_archive/B01-BigData/` - 大数据与 Scala（6 篇）

- [[Hadoop核心原理]] - 无可读内容
- [[Spark核心原理]] - 无可读内容
- [[Scala高级类型]] - Scala 类型系统总结：类、特质、元组、函数类型等
- [[Scala中的枚举scala.Enumeration]] - Scala 标准类库 Enumeration 实现枚举的方法
- [[Case Class与模式匹配]] - Scala 模式匹配入门示例代码
- [[类型参数-协变与逆变]] - Scala 协变与逆变定义及类型通配符介绍

### `_archive/` 其他技术小类（13 篇）

- [[GAN应用]] - GAN 图像修补应用，DeepCreamPy 去除马赛克重建图像（`A07-GAN/`）
- [[强化学习概述]] - 强化学习基础大纲：HMM、MDP、值函数、动态规划求解（`A08-Reinforcement-Learning/`）
- [[readme]] - 地学知识图谱、地理空间智能与位置智能相关国家基金项目（`A09-KG/地学知识图谱/`）
- [[K8S]] - 分布式训练多个 Pod 挂载用户个人云盘笔记（`B02-K8S/`）
- [[patent]] - 基于视频大模型的生产线优化及大模型知识推理准确性提升构想（`B03-IDEA/`）
- [[Linux常用命令]] - 验证 NVIDIA 显卡、查看 Linux 发行版本及 GCC 版本的常用命令（`系统/`）
- [[socket通信]] - HTTP 协议特点：短连接、应用级接口、传输速度慢等（`系统/`）
- [[VPN]] - shadowsocks VPN 安装过程及 systemd 服务配置（`系统/`）
- [[集成电路]] - IC 设计产业图谱系统性构建，细分隐性与支撑性环节（`芯片/`）
- [[集成电路-2]] - IC 产业图谱迭代，从全生命周期与数据驱动视角深化（`芯片/`）
- [[搜索推荐]] - 推荐引擎工作原理，利用信息过滤技术进行个性化推荐（`搜索推荐/`）
- [[推荐系统评价]] - 推荐系统评价的复杂性及算法与技术架构的综合考量（`搜索推荐/`）
- [[无监督学习发展史]] - Hinton 关于无监督学习必要性的观点及 LLE 到 t-SNE 的演进（`无监督学习/`）

> 注：`_archive/A01-Patent/`、`Cognitive-Methodology/`、`AutoML-Tutorials/`、`Awesome-MLOps-Chinese/`、
> `How-to-Learn-Tensorflow2.x-Chinese/`、`Strategy-of-Middle-Platform/` 目录存在但不含任何 md 文件。

---

## _archive/LLMOps/ - 大模型工程与运维（22 篇）

- [[LLMOps平台建设方法]] - 百模大战背景下 MLOps/LMOps 平台工具获得资本青睐的原因分析
- [[LMOps平台建设]] - 轻量级 LMOps 平台建设策略，客户侧私有化部署与版本管理问题
- [[LLMOps产品调研]] - LLMOps 产品调研方法与 Agenta 等平台的公司、产品、商业模式分析
- [[开源LLMOps工具]] - 开源 LLMOps 工具汇总及 Data Centric AI Workshop 与 DCBench 资源
- [[LLM应用落地方法1]] - 人类-AI 合作理论 (HAIC) 与 LLM 商业化落地方法论
- [[LLM应用落地方法2]] - 构建 LLMOps 平台的工具与基于 LLM 构建应用的流程及局限
- [[LLMs评估]] - LLM 评估角度：理解/推理/生成、多语言、事实性、鲁棒性等
- [[RAG评估]] - RAG 系统评估技术与工具，度量驱动开发思想 (MDD)
- [[大模型的事实性问题及应对策略]] - 大模型事实性问题定义、风险、成因、评估与提升策略提纲
- [[大模型微调]] - LLM 监督微调 (SFT) 方法综述，OpenAI InstructGPT 等对齐研究
- [[OpenAI Fine-Tuning GUI]] - OpenAI 微调任务创建、管理与数据管理的 GUI 操作说明
- [[Data-centric AI]] - Data-centric AI 概念，强调通过提高数据质量和数量改善 AI 系统
- [[Data-centric AI-1-构建微调数据]] - 大模型持续演进数据闭环中指令微调数据的构建方法
- [[DCAI-1-预训练数据质量]] - 预训练数据质量评估方法：困惑度、错误 L2 范数和记忆化
- [[DCAI-2-微调数据质量]] - 指令数据构建三类方法：人工标注、NLP 数据集转化、文本自动生成
- [[大模型数据服务产品]] - 星尘数据等大模型数据服务产品的金字塔式数据结构方案
- [[大数据数据标注]] - 指令微调阶段 QA 问答数据接入的数据格式样例与标注要求
- [[Langflow]] - LangChain 可视化编排工具 Langflow 的原型构建功能介绍
- [[可视化编排产品]] - FastGPT、ZelniAI、FlowiseAI、Langflow 等可视化编排产品列表
- [[模型市场]] - HuggingFace Enterprise Hub 与 ModelScope 模型市场介绍
- [[字节-火山方舟大模型服务平台]] - 火山方舟大模型服务平台的产品优势、模型广场与体验
- [[dailynotes]] - 关于新中枢多 Agent 知识库、QQ 问答召回与数据质量的工作笔记

## _archive/book/ - 书稿与出版（21 篇）

### `_archive/book/01-深渊之上/` - 哲学科幻长篇（4 篇）
- [[深渊之上_v1.0]] - 《深渊之上：智性的最后跃迁》Kindle 简介与正文 v1.0
- [[深渊之上_v1.1]] - 同上 v1.1
- [[深渊之上_v1.2]] - 同上 v1.2（最新版本）
- [[v1.1 修改建议]] - 《深渊之上》全书系统性编辑修改建议报告

### `_archive/book/02-认知的尽头/` - 哲学随笔（3 篇）
- [[认知的尽头-v1.0]] - 《认知的尽头》穿越语言、意识与真相的幻象之旅
- [[认知的尽头-v1.1]] - 《认知的尽头》电子书基础信息、书名简介与标签设计 v1.1
- [[kindle上架流程]] - Amazon Kindle (KDP) 电子书上架流程详细步骤指南

### `_archive/book/06-时间之环/` - 科幻小说（4 篇）
- [[时间之环大纲-v1.0]] - 《时间之环》大纲 v1.0，南太平洋环形粒子实验设施接收未来信号
- [[时间之环大纲-v1.1]] - 同上大纲 v1.1
- [[时间之环-v1.1]] - 《时间之环》第一部"时间裂隙"正文 v1.1
- [[_archive/book/06-时间之环/prompt|prompt（时间之环）]] - 第三部 13-18 章详细剧情梗概创作提示词（重名）

### `_archive/book/Keras深度学习入门与应用实践/` - 技术书稿（4 篇）
- [[_archive/book/Keras深度学习入门与应用实践/大纲-Keras深度学习入门与应用实践|大纲-Keras深度学习入门与应用实践（子目录版）]] - 全书章节大纲（重名）
- [[人工智能在医疗健康行业的应用]] - 深度学习在医学影像、电子病历、基因组学等医疗领域应用
- [[人工智能在医学影像领域的应用]] - 深度学习在医学影像领域应用场景与开源数据集介绍
- [[深度学习在医学影像中的应用]] - 深度卷积神经网络在医学影像疾病诊断特征提取中的应用综述

### `_archive/book/` 其他（6 篇）
- [[_archive/book/大纲-Keras深度学习入门与应用实践|大纲-Keras深度学习入门与应用实践（顶层版）]] - 面向目标读者定位分析的书籍大纲（重名）
- [[AutoML原理、系统与应用]] - AutoML 定义、知识体系、应用领域概览
- [[深度学习入门、进阶应用实践与AI产品化、商业化]] - 从基础数学到 AutoML、分布式训练的全书大纲
- [[深度智能]] - 《深度智能：世界模型与语言模型中的认知跃迁》封面与上架方案（`03-深度智能/`）
- [[借鉴“人-货-场-数”模型，重构文旅新生态]] - 借鉴新零售人货场理论重构文旅产业生态（`04-文旅产业平台/`）
- [[接口演进]] - 从生物智能到人工智能的知识传承革命框架（`05-接口演进/`）

## _archive/09-科技少年报/ - 少儿科普写作（29 篇）

> 把前沿论文改写成青少年可读的科普稿，与 `_archive/03-大模型/` 的研究笔记一一对应。

- [[0.01-ReMe]] - 科普 ReMe 记忆术，让 AI 机器人像人一样吃一堑长一智的"错题本"
- [[0.1-低秩学习]] - 科普低秩学习 (LoRA)，给 AI 大脑贴"便利贴"式高效微调
- [[0.1.1-预训练微调基础概念]] - 预训练（通识教育）与微调（术业有专攻）基础概念导读
- [[0_2506.12594]] - 科普大语言模型与自主智能体如何重塑"深度研究"领域
- [[0_2506.18096]] - 科普自主规划与迭代式工具调用打造更强 AI 深度研究智能体
- [[0_2506.20430]] - 科普 DeepRare 智能体用可追溯推理链破解罕见病诊断难题
- [[0_2506.21329]] - 科普主动推理与新一代架构打造自主科学发现"AI 科学家"
- [[0_MemAgent]] - 科普字节跳动与清华 MemAgent 用强化学习解决大模型长文遗忘症
- [[1_2505.15134]] - 科普"熵最小化"无需额外数据大幅提升大模型复杂推理能力
- [[1_2506.06395]] - 科普 AI 自我信心与强化学习提升大模型推理准确率
- [[1_2506.17219]] - 科普仅凭 AI 内部反馈提升数学推理能力及其"自信陷阱"
- [[2.1-DeepRetrieval]] - 科普用强化学习与大语言模型升级搜索引擎的 DeepRetrieval
- [[2.2-DeepNote]] - 科普"侦探笔记"迭代式探索提升大模型复杂问答准确性
- [[2.3-ReSearch]] - 科普融合强化学习与外部搜索让大模型边思考边上网
- [[2.4-SearchR1]] - 科普 SEARCH-R1 用强化学习训练大模型自主上网查资料
- [[2.5-R1-Searcher]] - 科普用强化学习提升 AI 自主搜索与解决问题能力
- [[2.6-R1-Searcher++]] - 科普强化学习教大语言模型动态获取知识
- [[3.1_2505.08364_课程学习]] - 科普课程学习两大"神功"让 AI 变身超级解题高手
- [[3.2_2506.06632课程学习]] - 科普大语言模型从简单到复杂循序渐进的课程学习训练法
- [[3.11.2-]] - 科普模型自己出题、自己作答、自己批改的自我博弈"铁三角"机制
- [[3.11.3-EvolveR]] - 科普 EvolveR 让 AI 像人类一样从自己经验中不断成长
- [[4-context-engineering]] - 科普"语境工程学"让 AI 真正理解上下文
- [[5.1_2505.10922_AI旅行规划]] - 科普 AI 特工团队（多智能体）协作完成个性化旅行规划
- [[6-VLA]] - 科普 Physical Intelligence 机器人用"错题本"式方法学会叠衣服做咖啡
- [[AI Agent的思考与进化]] - 科普智能体神经网络与文本反向传播打造自我进化 AI 团队
- [[LLM内部奖励]] - 科普"直觉导师"(INTUITOR) 仅凭内在自信心学会自主推理
- [[反思RL中的训练信号]] - 科普给 AI"乱"发奖励反而在数学解题上变聪明的现象
- [[_archive/09-科技少年报/大模型自我进化|大模型自我进化（科普版）]] - 科普 MIT SEAL 让 AI 自己"划重点""做练习题"（重名）
- [[_archive/09-科技少年报/未来的AI Agent|未来的AI Agent（科普版）]] - 科普斯坦福研究探讨未来 AI 智能体如何改变人类工作（重名）

---

## _archive/ 商业、行业与个人（105 篇）

### `_archive/08-投资项目发现/` - 开源项目投资简报（11 篇，2026 年新增）

> 全部为 2026 年 5-6 月的开源 AI Agent 项目尽调简报，文件名内嵌日期即数据基准日。

- [[1.0-skills-manage-1]] - skills-manage 全景简报，AI 技能管理桌面工具
- [[hermes-agent_panorama_2026-05-24]] - Hermes Agent 全景简报，成熟期开源 agent 框架
- [[hermes-agent_v0.15.0_2026-05-28]] - Hermes Agent v0.15.0 深度解读，架构重构提速
- [[hermes-agent_v0.16.0_2026-06-05]] - Hermes Agent v0.16.0 深度解读，桌面应用化
- [[hermes-webui_v0.51.74_2026-05-16]] - Hermes WebUI 版本演进深度解读，项目量级跃升
- [[openclaw_2026.5.12_2026-05-15]] - OpenClaw 2026.5.12 正式版深度解读
- [[openclaw_v2026.5.16-beta.2_2026-05-16]] - OpenClaw Beta 轨道版本深度解读
- [[AstrBot_panorama_2026-06-07]] - AstrBot 开源 IM 群聊 AI 工作站全景简报
- [[nanobot_panorama_2026-06-07]] - nanobot 开源轻量 AI Agent 项目全景简报
- [[opensquilla_panorama_2026-06-07]] - OpenSquilla 全景简报，agent runtime / gateway
- [[zeroclaw_panorama_2026-06-08]] - ZeroClaw 轻量级 6MB 二进制 AI 个人助手全景简报

### `_archive/01-车企数智化/` - 汽车行业数字化（12 篇）

- [[车企数字化转型]] - 车企数字化转型各子领域链接索引（生产/研发/营销/服务）
- [[车企生产数字化]] - 生产数字化解决制造方式无法满足客户个性化需求的问题
- [[车企产品数字化]] - 仅有标签，无正文内容
- [[车企服务数字化]] - 仅有标签，无正文内容
- [[车企研发数字化]] - 空文件（0 字节）
- [[车企营销数字化]] - 仅有标签，无正文内容
- [[个性化定制-案例]] - 上汽大通 C2B、威马 C2M 等车企个性化定制案例
- [[决策智能]] - 基于事件网和数字孪生的企业决策智能模型
- [[企业数智化发展需求新趋势]] - 复杂环境下企业数智化标准化与灵活配置并重的新趋势
- [[企业数字化转型的驱动力]] - 数字化转型作为企业高质量发展内生动力的价值驱动理论
- [[如何挖掘数据要素的潜在价值]] - 数据作为新型生产要素的特点与价值释放路径
- [[汽车工业发展史]] - 1956 年中国第一辆解放牌汽车下线，开启汽车工业历史

### `_archive/B03-商业化/` - 商业化与内容变现（14 篇）

- [[AI生产力工具课程大纲]] - AI 生产力工具课程认知篇与实战篇大纲（`01-AI生产力工具课程打造/`）
- [[如何打造AI生产力工具课程]] - 课程内容形式、目标受众及付费价值的思考（同上目录）
- [[使用GPT进行行业调研]] - 用 GPT4 结合麦肯锡方法论快速洞察行业的步骤（`工具使用/`）
- [[生命3.0]] - 《生命 3.0》科幻书籍简介及同类推荐书单
- [[AIGC+医药]] - AIGC 在医药行业应用的关键词整理提示词与草稿（`AIGC-文章.md/`）
- [[AIGC+影视]] - AIGC 在影视行业应用和前景文章草稿（`AIGC-文章.md/`）
- [[AIGC新药研究]] - AIGC 在新药研究中的应用与前景文章草稿（`AIGC-文章.md/`）
- [[金融大模型]] - 大模型在金融领域应用场景与价值分析（`AIGC-文章.md/`）
- [[认知思维局限]] - 认知思维局限导致财富困境的分析文章草稿（`AIGC-文章.md/`）
- [[思考的艺术]] - 读书笔记式文章，推荐《思考的艺术》一书（`AIGC-文章.md/`）
- [[阅读]] - 不同年龄心境下通过阅读遇见更好自己的文章草稿（`AIGC-文章.md/`）
- [[过不紧绷松弛的人生]] - 关于自我和解、松弛生活方式的散文（`AIGC-文章.md/`）
- [[_archive/B03-商业化/AIGC-文章.md/test|test（AIGC-文章）]] - 《了凡四训》命运与因果读后感文章（重名）

> 注意：`AIGC-文章.md` 是一个**目录**（名字带 `.md` 后缀），不是文件。直接读取该路径会报错。

### `_archive/00-Meta/` - 方法论与个人成长（12 篇）

- [[如何写作变现]] - 通过 AI 科技和人文写作构建个人品牌与变现路径
- [[_2018-12-02-复利思维]] - 打造个人产品体系，围绕主题写作产生复利效应
- [[如何看懂一个行业]] - 判断产业链运转逻辑与产业机会是否成熟的框架
- [[如何建站]] - 使用 Jekyll 搭建博客并发布到 GitHub Pages 的步骤
- [[principles]] - 精简高效生活工作原则：文件、邮箱、账号管理
- [[穷查理宝典]] - 巴菲特股票价值投资观点与查理芒格逆向思维笔记
- [[阅读清单]] - 人物传记类书单
- [[_2018-11-30-Competition_Score_Medel]] - 企业竞争力评分模型：企业得分乘以行业系数
- [[_2018-11-20-Future_Trend]] - 未来不确定性增加，教育孩子应拥抱未知
- [[_2018-12-31_208-to-2019]] - 2018 年总结与 2019 年健康、家庭、学习、事业目标
- [[_2018-11-19-Spring]] - 青春感悟诗文与友情随笔
- [[2018-11-18-Autumn]] - 秋日感想散文

### `_archive/C01-Life/` - 生活与育儿（15 篇，personal，读取前请先确认）

- [[全脑养育]] - 《全脑教养法》读书笔记，人际神经生物学与儿童思维培养
- [[双向养育]] - 双向养育育儿理念与宝宝语录记录
- [[双向养育(01)]] - 孩子成长阶段观察与双向养育感悟
- [[双向养育(02)]] - 双向养育之家庭无条件接纳与责任感培养
- [[和孩子一起成长，是最好的教养]] - 育儿书籍笔记，父母自我成长与孩子教养的关系
- [[幸福，也可以很简单]] - 与孩子约定星星奖励制度的育儿生活记录
- [[父亲节关于父亲的随想]] - 关于父亲节与父亲的个人随想
- [[儿童节祝福]] - 给孩子的儿童节祝福语草稿
- [[儿童故事]] - 《小狮子和小兔子的友谊》儿童演讲比赛故事稿
- [[火星旅行]] - 儿童向火星旅行科幻小故事
- [[火星漫画]] - 火星主题系列漫画故事梗概列表
- [[假如]] - 《我变成了一粒种子》儿童微小说
- [[梦]] - 2021 年 5 月 21 日梦境记录
- [[3月运势文章-chatGPT]] - ChatGPT 生成的 3 月十二星座运势文章
- [[_archive/C01-Life/思维模型|思维模型（职场）]] - 职场成功十大思维模型，含成功螺旋模型（重名）

### `_archive/D01-Trends/` - 政策与区域趋势（5 篇）

- [[国家新一代人工智能创新发展试验区]] - 国家新一代 AI 创新发展试验区增至 12 个的政策解读
- [[AI研究院]] - 国内外 AI 研究院及人工智能发展趋势概述
- [[5G+医疗]] - 5G 网络特性及其在医院信息化向数字化转型中的应用
- [[促进区域消费中心建设发展研究]] - 发改委消费司区域消费中心建设课题研究要点
- [[江西省数字经济发展三年行动计划（2020-2022年）]] - 江西省数字经济发展三年行动计划总体目标

### `_archive/FinTech/` - 金融风控（5 篇）

- [[score_card]] - 信用风险评分卡模型开发流程
- [[信贷风险成因]] - 信贷风险成因分析框架，含经济环境等维度
- [[信贷业务常用风险指标]] - 逾期天数 DPD、逾期期数 bucket 等信贷风险指标定义
- [[智能催收]] - 科大讯飞、腾讯云智能催收相关笔记
- [[贷后催收]] - 贷后催收策略笔记（位于 `imgs/`）

### `_archive/robo-advisor/` - 智能投顾（4 篇）

- [[智能投顾概述]] - 智能投顾行业规模增长预测与投资决策理念概述
- [[智能投顾知识体系]] - 智能投顾知识体系大纲：资产配置模型与机器学习应用
- [[智能投顾的金融理论模型]] - 空文件（0 字节）
- [[智能投顾与量化投资]] - 空文件（0 字节）

### `_archive/02-数字化工厂/` - 智能制造（4 篇）

- [[数字化工厂]] - 数字化工厂概念、架构、核心技术与建设内容框架
- [[灯塔工厂]] - 灯塔工厂相关参考资料链接汇总
- [[智能工厂评估模型]] - 智能工厂评估模型参考资料链接
- [[智能工程案例]] - 工信部智能工厂案例集 21 个标杆工厂介绍链接

### `_archive/02-增长/` - 汽车市场数据（5 篇）

- [[机动车保有量数据]] - 2022 年全国机动车与汽车保有量统计数据
- [[汽车月度销量数据]] - 2022 年 11 月及全年汽车产销数据统计
- [[长城汽车产品战略]] - 长城汽车产品战略标签笔记
- [[汽车市场总体需求趋势]] - 空文件（0 字节）
- [[汽车消费者需求特征]] - 空文件（0 字节）

### `_archive/P01-ApprePaintings/` - 名画赏析（7 篇）

- [[000-Seven-01-芦苇-深度解读]] - 画作《芦苇》光影与时间流逝主题深度解读
- [[000-Seven-01-芦苇-诗意欣赏]] - 画作《芦苇》诗意欣赏文章
- [[001-梵高-01-向日葵]] - 梵高《向日葵》生命之火与存在之问深度解读
- [[001-梵高-01-向日葵-1-诗意欣赏]] - 梵高《向日葵》诗意欣赏，生命张力与孤独主题
- [[001-梵高-02-夜间咖啡馆]] - 梵高《夜间咖啡馆》灵魂放逐与存在荒谬解读
- [[001-梵高-03-红色葡萄园]] - 梵高《红色葡萄园》生命脉搏与色彩交织解读
- [[002-惠斯勒-01-母亲的肖像]] - 惠斯勒《母亲的肖像》静谧与永恒主题解读

### `_archive/` 其他小类（11 篇）

- [[1-Palantir的Ontology究竟是什么]] - Palantir 本体论作为组织动态数字孪生的核心元素解析（`05-本体论/`）
- [[2-本体论-1]] - 本体论驱动的 AI 战略与 Agent 落地，企业数字化转型范式革命（`05-本体论/`）
- [[知识管理]] - 信息与知识的区别，基于 ChatGPT 构建知识应用系统的优势（`04-知识管理/`）
- [[输出驱动的知识构建之路_202508]] - 以输出驱动学习，围绕 MLOps/NLP/LLM 等方向的实践梳理（`00-个人IP/`）
- [[我的专利申请记_202508]] - 个人专利申请历程回顾，从被动吸收到主动创造（`00-个人IP/`）
- [[个人自媒体矩阵]] - 使用 skill 将文章发布到微信公众号的操作命令记录（`00-个人IP/`）
- [[bp]] - 嗯噢哇文旅智能体本体论技术商业计划书要点（`00-APP/Enn/`）
- [[反思]] - 文旅企业智能能力建设成效的战略反思 PPT 结构稿（`00-APP/Enn/`）
- [[OJ]] - 轮盘删除游戏算法题目描述（`00-Seven/`）
- [[2022-11-12-vs code中辅助写作的插件]] - VS Code 辅助写作插件推荐：图片粘贴与标题编号（`生产力工具/`）
- [[AI LeaderBoard]] - 视觉常识推理 VCR 任务简介与排行榜进展（`_archive/` 根）
- [[_archive/Untitled|Untitled（_archive 根）]] - 仅含图片截图，无文字内容（重名）

---

## Vault 操作面 - Projects / People / Tasks / Daily

`/obsidian-init` 生成时这些目录尚不存在，此处随首次使用同步追加。

### `Projects/`（2 篇）

- [[Projects/自进化智能体写作连载]] - `content/posts/self-evolving/` 写作连载的项目笔记（2026-08-30 由 `/obsidian-project` 创建）
- [[Projects/开源 Agent 项目投资跟踪]] - `_archive/08-投资项目发现/` 尽调简报的项目笔记，status: stalled（2026-08-30 由 `/obsidian-project` 创建）

### `Daily/`（1 篇）

- [[Daily/2026-08-30]] - vault 第一篇日记（2026-08-30 由 `/obsidian-daily` 首次创建该目录）

---

## 附录

### 重名 basename 清单（23 个，共 59 个文件）

以下 basename 在库中出现多次，引用时必须使用完整路径，否则 Obsidian 会解析到错误的文件：

`Google AI Platform` · `Seldon Core` · `UCloud AI训练服务平台` · `阿里机器学习平台PAI` · `百度飞浆` ·
`百度机器学习BML` · `华为AI开发平台ModelArts` · `华为云容器实例CCI` · `京东DAS平台` · `美团云深度学习平台` ·
`腾讯智能钛机器学习平台` · `微软Azure机器学习平台` · `小米生态云深度学习平台` · `亚马逊Deeplearning AMI` ·
`亚马逊SageMaker` · `分布式训练产品调研-竞品清单_v2` · `大纲-Keras深度学习入门与应用实践` ·
`大模型自我进化` · `未来的AI Agent` · `思维模型` · `prompt` · `test` · `Untitled`

### 空文件 / 无正文清单

0 字节：`03-大模型/AI.md` · `01-车企数智化/车企研发数字化.md` · `02-增长/汽车市场总体需求趋势.md` ·
`02-增长/汽车消费者需求特征.md` · `robo-advisor/智能投顾的金融理论模型.md` · `robo-advisor/智能投顾与量化投资.md`

仅有 frontmatter 或标题：`AI_Agent/MemGPT.md` · `AI_Agent/AutoGen.md` · `AI_Agent/1.agent项目.md` ·
`AI_Agent/Self-Taught Optimizer (STOP).md` · `大模型原理本质/ChatGLM.md` · `大模型原理本质/ClossalChat.md` ·
`MLOps/TFX.md` · `百度BML平台/预置模型调参.md` 等（详见各分区标注）

### 未收录范围

`.agents/`（609）· `_posts的副本/`（130）· `public/` · `themes/` · `resources/` · `_includes/` · `archetypes/`
