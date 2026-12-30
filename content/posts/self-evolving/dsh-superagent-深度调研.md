---
title: "把 Agent 从会话里解放出来：DeepSeek Super-agent 与 dsh-superagent 深度调研"
date: 2026-11-01
type: survey-essay
draft: true
ai-first: true
tags: [survey-essay, super-agent, deepseek-harness, proactive-agent, multi-agent, agent-security]
sources:
  - https://mp.weixin.qq.com/s/zoS7GlReWPhfCjENGxXCdg
  - https://github.com/deepseek-ai/dsh-superagent-prototype
relations:
  relates_to: ["[[Research/Web/2026-11-01 - dsh-superagent-prototype]]"]
---

## For future agent

这是 2026-11-01 写成的综述长文，主题是 DeepSeek Harness 团队的 Super-agent 架构及其开源原型 `dsh-superagent-prototype`（commit `6337fc8`）。一手材料是设计长文原文、仓库 docs、prompts 和源码；我读了代码，但没有部署运行，也没有跑它的测试。文中所有「按读图估算」和「我的计算」都是本文的推导，不是官方数据。项目发布仅一天，star 数和第三方评价会很快过时。

---

> **摘要**：Super-agent 把 Agent 从「人手动维护的单个会话」变成「常驻、事件驱动、同时推进多项工作的系统」。公开材料其实包含两样不同的东西：一篇五模块的架构长文，和一个 1.5 万行的单仓库原型。本文的核心判断是：长文讲的是调度，原型真正值得读的却是授权；官方实验能支持「把分工从提示词挪到系统层」这一结论，不能支持「Super-agent 让代码写得更好」；而授权模型最薄弱的地方，恰恰是它最常被称赞的订阅直通。

## 1. 从注意力说起

1971 年，Herbert Simon 指出信息消耗的是接收者的注意力，信息越丰富，注意力越贫乏 [Simon 1971](https://en.wikipedia.org/wiki/Attention_economy)。1999 年，Eric Horvitz 在 [Principles of Mixed-Initiative User Interfaces](https://erichorvitz.com/uiact.htm) 中讨论了自动化服务如何与人协作，其中包括让系统建模用户注意力、权衡推迟行动的代价。Agent 领域把这条线重新捡起来，是最近两年的事：LangChain 的 Harrison Chase 在 [2025 年 1 月](https://www.langchain.com/blog/introducing-ambient-agents)提出 **ambient agent**，指响应环境信号、只在必要时才要人介入的 Agent。

**Super-agent** 是 [DeepSeek Harness 团队 2026 年 10 月 31 日](https://mp.weixin.qq.com/s/zoS7GlReWPhfCjENGxXCdg)给这条线上的一类系统起的名字。本文采用如下定义：

> Super-agent 是一种把会话降级为内部实现细节的 Agent 系统架构：常驻的路由层统一承接人类交互与环境事件，隔离的执行层并发推进多项工作，对用户始终呈现为同一个持续在线的协作者。

它与邻近概念的界线在于解决的问题不同。Agent Team 和 orchestrator-worker 处理的是**一个任务内部**的拆解，Super-agent 处理的是**多个任务之间**的关联与分派。原文的动机是一个观察：一个人通常只能同时跟进 3 到 5 个活跃 Session，于是单任务的上限取决于模型，多任务的上限取决于人。这个数字是团队的经验观察，并非测量结果，但它给出了全文的优化目标。

本文覆盖长文的五个模块、原型实现、实验和安全，不覆盖 DeepSeek Harness 运行时本身（Cordis 内核、Session 日志和运行模式，库内已有[[content/posts/self-evolving/20260815-DeepSeek_Harness_1_cordis-kernel-deep-dive|拆解]]），也不评价 DeepSeek 模型能力。我读过代码，但没有部署，所以本文不含任何真实运行数据。

### 这篇文章的走向

本文选用层级递进的骨架，隐藏逻辑线是**从「怎么调度」走到「凭什么可以」**：先看长文的架构设计（第 2 节），再用原型代码验证它落地了多少（第 3 节），然后重读实验（第 4 节），最后进入长文自己也认为未解决的安全问题（第 5 节）。

## 2. 架构：五个模块与它们的系统学渊源

长文明确说没有提出新理论，而是把计算机系统的经典思想用到 Agent 上。这个定位很诚实，也给了读者一种阅读方法：每个模块都可以问，它借来的那个思想的前提，在 LLM 系统里还成立吗？

```mermaid
flowchart LR
  subgraph ENV[环境事件]
    IM[IM 群聊] & GH[GitHub 评论与 CI] & MAIL[邮件与日程]
  end
  ENV --> F{程序层过滤<br/>Fast Path}
  F -->|丢弃| X[记录]
  F -->|已订阅 Thread| W
  F -->|候选事件| R[Router<br/>常驻 Session<br/>Slow Path]
  R -->|创建并订阅| W[Worker 1..N<br/>隔离 Session]
  W -->|汇报状态与结果| R
  R -->|统一对外回复| ENV
  DOG[Watchdog Session<br/>定时驱动] -.巡检.-> R & W
```

*图 1：长文描述的整体结构。本文依据原文第 2 至 6 节重绘，Watchdog 等部分在开源原型中并不存在，见第 3.4 节。*

### 2.1 双层架构：连续性与吞吐量的拆分

**双层架构**要化解的矛盾是：所有事件进一个 Session，上下文最连续但吞吐最低；每个事件开一个 Session，吞吐最高但结果割裂，还会有多个会话各自回复用户。[DeepSeek Harness 团队 2026](https://mp.weixin.qq.com/s/zoS7GlReWPhfCjENGxXCdg) 的做法是把这两个目标拆到两层：Router 充当全局序点、协调点和记忆，只交互和分派，可用轻量模型，甚至可以不配 Bash；Worker 上下文隔离，挂全部工具，用最强模型，内部还可以再开 Subagent 或 Agent Team，这些对 Router 透明。

与之最接近的是 [Anthropic 2025 年的多 Agent 研究系统](https://www.anthropic.com/engineering/multi-agent-research-system)。它同样是 orchestrator-worker，内部评测上比单 Agent 好 90.2%，代价是约 15 倍于普通对话的 Token。但它的 lead 要规划任务并综合结果，推理负担很重。Super-agent 的 Router 恰好相反，长文认为它比想象中简单。

这个架构也直接面对 [Cognition 2025 年的 Don't Build Multi-Agents](https://cognition.com/blog/dont-build-multi-agents)。该文的核心论点是行动携带隐含决策，并行写入者之间的隐含决策会相互冲突。Cognition 在 [2026 年 4 月的后续文章](https://cognition.com/blog/multi-agents-working)里修正了立场，但保留了内核：写入保持单线程，额外的 Agent 提供智能而非行动。两者看上去对立，其实没有正面冲突，因为 Super-agent 并行的是**彼此独立的工作项**，而不是同一项工作的不同部分。所以这条路能否成立，取决于任务之间是否真的独立。长文把两个 Worker 撞上同一 PR 的情况交给共同订阅后的自行发现，这是一个尚未被证明的乐观假设。

[Claude Code Agent Teams](https://code.claude.com/docs/en/agent-teams) 提供了另一个对照：teammate 可以直接互发消息，用户也能直接和任一 teammate 对话，这正是 Super-agent 刻意不做的。长文也承认，如果约束一个 Agent Team 的主会话只对外交互和分派，它也可以算双层架构。可见双层架构的本质不是一种新拓扑，而是一条纪律：**主会话不准亲自干活**。

### 2.2 事件驱动：两级过滤与订阅直通

**两级过滤**借鉴 Fast Path / Slow Path：程序层按来源、群组、白名单做确定性准入，语义层才让模型按提示词写成的策略判断。接着**订阅直通**把同样的分层用到路由上：Router 只负责 Thread 的首个事件，后续事件由程序直发已订阅的 Worker；订阅是多对多的。

这一层的同行做法差异很大，也最能看出各家的取向：

- [OpenAI Symphony](https://github.com/openai/symphony) 轮询 issue tracker，为每个 issue 建隔离工作区并跑一个 coding agent。它把路由问题消解了：工作单是人预先写好的结构化对象，不需要从噪音中识别意图。规范中用 `WORKFLOW.md` 把策略版本化放进仓库，并把审批和沙箱策略留给实现方。
- [Cursor Automations](https://cursor.com/blog/automations)（2026 年 3 月）按定时或事件触发，每次在云沙箱里拉起一个 Agent，靠 memory 工具跨次学习。它没有常驻的全局路由者，连续性最弱，但系统也最简单。
- [OpenClaw](https://github.com/openclaw/openclaw) 面向个人助手，早期的 heartbeat 已迁移为普通的[定时 automation 任务](https://docs.openclaw.ai/gateway/heartbeat)，就这份文档描述的机制而言，主动性来自定时检查，而不是对事件做语义准入。
- [GitHub Copilot coding agent](https://docs.github.com/en/copilot/concepts/agents/coding-agent/about-coding-agent) 则把权限和隔离交给平台：无写权限时只能只读，云沙箱遵守防火墙白名单，一任务一 PR，分支规则照常生效。

Super-agent 的独特之处在于同时接受**自然语言群聊**这种高噪音输入，又保留**一个常驻全局上下文**。代价是它必须有 Router 这个持续消耗 Token 的角色。第 4 节的数据会显示，直通对时延几乎没有贡献，它是一项成本优化。

### 2.3 上下文即缓存：Inline、Spill 与链式召回

长文把上下文窗口当 Cache 管理。**Inline** 把大概率用到的信息直接放进窗口；**Spill** 把超出预算的内容留在窗外，只保留续读入口；Trigger、Thread、Worker Session 都有唯一 ID，注入时内联关联对象的 ID，模型便能顺着引用图逐跳找回旧任务，这就是**链式召回**（Chain of Recall）。

这与 [Manus 2025 年总结的经验](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)同源：Manus 把文件系统当终极上下文，强调压缩必须可恢复，并把 KV-cache 命中率视为生产 Agent 最重要的指标。[Anthropic Managed Agents](https://www.anthropic.com/engineering/managed-agents) 则把这一点上升为架构原则：Session 日志是位于上下文窗口之外的持久对象，可按位置取回。三者的差别主要在索引结构：Manus 靠文件路径，Anthropic 靠事件日志的位置切片，Super-agent 靠领域对象之间的引用图。

引用图的好处是不需要向量检索，也不需要模型记住路径；代价是只有事先建了边的关系才能被找到。用户换个说法提起一件旧事，而消息里没有任何 ID，召回就没有起点。长文自己也承认，这只解决近期任务，跨月的长程记忆仍是瓶颈。

### 2.4 提前行动：投机执行

**投机执行**指根据环境信号在后台提前尝试，有价值就交付，没价值就丢弃。长文的例子是内部用户群的「静默复现并修复」策略：有人反馈问题时，Agent 先在后台复现，只有确认问题并找到简单修复才开口，否则全程沉默。

学术上有两个相近方向。[Ye et al. 2025](https://arxiv.org/abs/2510.04371) 的 Speculative Actions 让快模型预测下一步动作并行执行，只有预测命中才提交，下一步预测准确率最高 55%，时延最多降低 20%，属于保持结果不变的优化。[Lin et al. 2025](https://arxiv.org/html/2504.13171v1) 的 Sleep-time Compute 在空闲时预先处理上下文，在其数据集上把同等准确率所需的测试时计算量降低约 5 倍，且用户查询越可预测效果越好。

Super-agent 的版本更激进，它投机的不是下一步动作，而是**整件工作**；CPU 投机错了可以回滚，Agent 投机错了则留下一个废弃的 PR 或一笔账单。更关键的是沉默的代价不可观测：Agent 没开口时，人无从知道它失败了几次、花了多少钱。长文没有报告任何命中率或成本数据，这是该模块最大的证据空白。

### 2.5 全双工交互与多信道

经典 ReAct Loop 的工具调用会阻塞循环。**异步 ReAct Loop** 把耗时工具改成 `start()` 和 `stop()`：立即返回「已启动」，结果日后作为新事件进入会话，于是新输入在当前推理步结束后就能被处理。长文特别说明该机制已在 Harness 中实现但未默认开启。

多信道方面，长文按带宽区分输出：IM 只在需要决策或验收时说话，单次不超过 100 词；GitHub、邮件则结构化交付。这条规则看起来朴素，却可能是全文最容易立刻抄走的一条。值得注意的是，原型把它从提示词升级为硬约束：传输层直接拒绝超长的 IM 消息（见 [prompts/replies.md](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/6337fc8/prompts/replies.md)）。

### 2.6 存算分离与 Watchdog

长文第 5 节分两步解耦：先把 Agent Loop 的计算放进云端无状态容器、Session 存数据库；再把执行环境留在原地，只在端侧放一个无状态 daemon，即 **BYOM**（Bring Your Own Machine）。

长文直接引用了 [Anthropic 的「脑手分离」](https://www.anthropic.com/engineering/managed-agents)（2026 年 4 月）。Anthropic 把 session、harness、sandbox 虚拟化为三个接口，并报告 p50 TTFT 下降约 60%、p95 下降超过 90%。两者的差别在场景：Anthropic 面向托管沙箱和客户 VPC，DeepSeek 首先要接入开发者那台装着未提交修改和本地凭据的个人电脑。这个选择的便利和风险是同一件事：第 5 节会回到这里。

**Watchdog** 是主系统外的独立 Session，用定时消息驱动，既处理基础设施故障，也让模型判断 Worker 是否有实质进展、是否偏离目标。它带完整工具，还能在线改提示词和触发规则。这是对分布式系统中外部控制回路的直接借用，但多了一个变化：传统控制器比被控对象简单得多，而这里监督者与被监督者是同样不可靠的模型，也同样可能被上下文误导。长文没有讨论谁来监督 Watchdog。

## 3. Case Study：原型里到底有什么

`dsh-superagent-prototype` 是 2026 年 10 月 31 日发布的 MIT 仓库，只有一个 commit。按我的统计，`src/` 有 111 个文件、15,587 行，`tests/` 有 65 个文件、14,960 行，`prompts/` 只有 438 行。README 声明它是研究原型，大量工程由 coding agent 完成，与内部版本和长文都不完全相同。

它的范围比长文窄得多：单个 GitHub 仓库，可选飞书。但读完文档和代码，我认为它不是长文的缩水版，而是长文**几乎没写的那一半**。长文用「程序层策略」几句话带过的授权问题，在这里占了最多的设计篇幅。

### 3.1 领域模型：把「为什么可以做」变成一等对象

[docs/001](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/6337fc8/docs/001-domain.md) 定义了十余个概念，核心是这条链路：

```mermaid
flowchart LR
  S[Source] -->|Trigger 不可变事件| T[Thread]
  T -->|批量| E[Eval<br/>gate + assessment]
  T -->|Subscription 扇出| K
  E -->|accept 并生成 Mandate| K[Ticket]
  E -->|ignore / unavailable| N[记录 Decision]
  K -->|Assignment| W[Executor Session<br/>一工单一目录]
  W -->|Report| K
  K -->|Channel| S
```

*图 2：原型的领域流程。依据 docs/001 重绘。*

其中最值得注意的是 **Mandate**：它记录一次接单的 Policy 版本、范围、强度、匹配的规则、发送者身份和接收方式，且不可变，扩大范围必须开新 Ticket。Ticket 结束后 Mandate 依然有效，只有人的 stop 能撤回，Policy 不再支持时才被吊销。这相当于给每项工作发了一张**有明确范围的委托书**，而不是让 Agent 持有一份全局权限。

文档还列出了被否决的设计，这部分和正文一样有价值，例如：不做跨平台身份映射（一个人的多账号关系只作为提示词文本）；不允许一个 Thread 只有一个活跃 Ticket；Policy 变更时不取消运行中的工作，因为会留下半成品；Executor 不能声明「人叫我停」，只有 Eval 能判定。每一条都对应一个容易想到、但实际有坑的方案。

### 3.2 准入：模型判断，代码把关

Eval 分两层。gate 是确定性代码（[src/policy.ts](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/6337fc8/src/policy.ts)）：名单内的人 @ Agent 为 `explicit`，其余按准入表判定，bot 最多得到 `inferred`。assessment 由 Main Session 里的模型完成，但输出要过代码校验：每条启用的规则必须恰好判一次，`direction` 必须说明实现已被请求、目标已确定、没有未决设计问题，接单还必须附 `intent_evidence`。

其中最巧妙的是接单模式的默认值。`observe` 模式下，模型的肯定判断只被记录为「本来会接」，同时保存拟议的标题和范围。这就是软件发布里的 shadow mode，用在了 Agent 的主动性上：团队可以先看一段时间它**本来会做什么**，再决定放开。[prompts/admission.md](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/6337fc8/prompts/admission.md) 的默认范围也非常保守，只允许小而内部的改动，并用大量反例教模型区分「有人抱怨」和「有人要改」。这份 68 行的提示词我认为是整个仓库最值得精读的文件。它甚至明说这些布尔字段是模型的语义判断，schema 并不能证明其真实性。Worker 开工前还要独立复查一次，同样不把 Router 的接受当作证据。

这种做法的局限在于代码只能校验结构。模型若把 `implementation_requested` 填成 `true`，代码无从证伪。所以 assessment 的质量依然要靠 observe 阶段的人工抽查，而原型并没有提供评估接单准确率的工具。

### 3.3 可靠性：朴素而完整

这一层几乎全是经典做法。`Engine` 是领域对象的唯一写入者，方法全同步，每条命令一个事务，外部副作用先入 `effect` 队列再执行，这是 [Transactional Outbox](https://microservices.io/patterns/data/transactional-outbox.html) 的直接应用。存储只有一个 SQLite 文件。重启后，中断的 Assignment 会收到恢复说明，要求先查目录、git 历史和 GitHub，再决定是否重复外部操作。这与 Anthropic [长程 Agent 实践](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)里靠进度文件和 git 历史衔接上下文的思路一致，区别是这里由 host 强制提供。

并发上有个细节很能体现设计取向：默认 3 个 Worker 槽位（可配 1 到 16），但额外保留一个槽位给人的消息和状态询问。CI 通知可以排队，人不能排队。这是把注意力原则落实成调度策略的一个好例子。

可靠性的短板文档也写得很坦白：没有任何数据清理机制，`trigger`、`decision` 等记录会无限增长。对一个声称常驻的系统来说，这说明它还没有经历足够长的运行周期检验。

### 3.4 长文与原型的对照

外界对两者关系的说法并不一致。[什么值得买上的一篇核对文章](https://post.smzdm.com/p/ad7zx8vd/)认为 Watchdog、投机执行和云端分离都对不上。我逐项查了代码，结论比这要细一些：

| 长文模块 | 原型现状 | 依据 |
|---|---|---|
| Router 与 Worker | **已实现**，代码中称 orchestrator 和 worker | `prompts/shared.md` |
| Worker 不直接对外 | **部分实现**：结果由 Router 发出，但 Worker 通过 `orchestrator_ack` 自己确认请求，也自己回复 review 线索 | `prompts/replies.md`、`prompts/work.md` |
| Router 不配 Bash | **未采用**：Main Session 有 `bash`，不读代码只是提示词规则 | docs/007 |
| 两级过滤 | **已实现**，且远比长文细致 | `src/policy.ts` |
| 订阅直通 | **已实现** | `src/core/intake.ts` |
| Inline 和 Spill | **已实现但不用这个词**：卡片截断到 160 字符并附 `read` 指针，Eval 窗口取前 5 条和前后各 5 条 | `src/app/cards.ts`、`prompts/admission.md` |
| 链式召回 | **已实现但不用这个词**：卡片内联 trigger、thread、ticket 的 ID 和读取路径 | `src/app/cards.ts` |
| 投机执行 | **无专门机制，但可以拼出来**：静默规则抑制确认，`dropped` 报告可无声结束工单。不过默认规则和范围都不支持 | docs/002、docs/003 |
| 异步 ReAct | **效果类似**：前台命令 5 秒后转后台，完成时唤醒 | docs/003 |
| 存算分离和 BYOM | **未实现**：单进程跑在操作者机器上，面板绑定 `127.0.0.1` | docs/006 |
| Watchdog | **未实现**：`src`、`prompts`、`docs` 中均无此词；只有健康检查和 30 分钟后台任务上限 | 全文检索 |

因此公开代码能验证的是**前两层**（双层架构和事件驱动），而「持久」这一特征主要仍是长文的描述，只有内部实例的自述作证。

## 4. 重读实验：能说明什么，不能说明什么

长文做了两组实验，并明确称之为基于合成负载和简化环境的初步参考。下面的数字我已对照原文图表。

**消融实验**：每次约 300 条消息，其中约 20 条是工作请求，编码工作由只耗时的工具代替，消息间隔和工作时长按 1/4 缩放，模型调用耗时为真实值，每种方案运行 5 次。

| 方案 | p50（分钟） | p95（分钟） | 读缓存 Token |
|---|---|---|---|
| Super-agent | 12.4 | 15.7 | 2323 万 |
| Super-agent，去掉直通 | 12.6 | 15.5 | 3177 万 |
| 单 Session + Subagent，中性提示 | 20.4 | 29.5 | 605 万 |
| 单 Session + Subagent，优先委派 | 13.8 | 29.0 | 1082 万 |

我从这张表和原文曲线里读出四点，其中后三点是原文没有直接讲的：

1. **最大的差距来自模型是否委派**。中性提示下模型 5 次都没调用 Subagent，优先委派后 5 次有 4 次委派，p50 就从 20.4 降到 13.8，离 Super-agent 只差约 10%。p95 几乎没变，因为剩下那 1 次模型判断工作很小，自己动手，造成长尾。所以这个实验最有力的结论是：**分不分工不该交给模型临场判断**。这一结论不依赖 Router 的存在，一条「主会话禁止执行」的硬规则也可能实现大部分收益，只是实验没有单独测这个变体。
2. **直通不提升速度**。p50 和 p95 与完整版基本相同，读缓存 Token 少了约 27%（相对去直通版，或者说去掉后增加约 37%）。长文 3.2 节提出直通的动机之一是避免推高响应延迟，而实验结果并不支持这一点，原文对此如实说明了。
3. **成本账不算小**。相比中性提示方案，Super-agent 用了 3.8 倍读缓存 Token，换来 p95 缩短 47%；相比优先委派方案是 2.1 倍。原文只报告读缓存这一项，输出和未命中输入的 Token 都没有公布，所以真实成本比例未知。
4. **优势并非全程存在**。按读图估算，到达曲线结束前的前 17 分钟左右，优先委派方案的累计完成数一直不低于 Super-agent，甚至略微领先；差距是在后段才拉开的。这与 Router 一开始有额外路由开销的直觉相符，但样本太少，不宜过度解读。

还有几个 confound 需要点明。时间压缩只作用于消息和工作时长，不作用于模型调用，这等于把推理开销相对放大了 4 倍，而单 Session 方案的推理又恰好最容易阻塞，**这个设定可能放大了单 Session 的劣势**。编码被替换后，长文关于「多任务细节混在一起影响效果」的说法没有得到检验，同样没有检验的还有 Worker 冲突和 Router 决策准确率。每种方案只有 5 次运行，原文没有给置信区间。最后，这是作者对自家系统的评估，没有第三方复现。

**Router 批处理实验**：Router 用真实模型，Worker 用 Mock，Trigger 到达速率从约 1 条/分钟升至约 40 条/分钟，平均 batch 从 1.0 升到 2.8，单次请求从 2.5 秒增至 3.9 秒，单个决定的分摊推理时间从 6.4 秒降到 1.6 秒。原文由此认为，现有规模下无需切分 Router。

这组数字可以用排队论再算一遍，结果有点意思。令到达率为 λ，分摊时间为 t，则 λt 近似于 Router 的忙碌比例。按读图估算：

| 到达率（条/分钟） | 约 1.3 | 约 6 | 约 14 | 约 21 | 约 26 | 约 40 |
|---|---|---|---|---|---|---|
| 分摊时间 t（秒） | 6.4 | 5.3 | 3.6 | 2.75 | 2.3 | 1.55 |
| λt | 0.14 | 0.53 | 0.84 | 0.96 | 1.0 | 1.05 |

从约 20 条/分钟开始，λt 就稳定在 1 附近。这说明**此后 Router 基本一直在忙**，而分摊时间的下降有相当一部分只是 1/λ 这一算术关系：Session 既然没有空闲，总推理时间就约等于实验时长，除以越来越多的决定，数字自然变小。另一个佐证是 40 条/分钟 × 3.9 秒 ≈ 2.6，与观测到的 batch 2.8 相近，正是一个持续满载、靠 batch 吸收到达的系统的特征。

因此我的解读比原文保守一些：实验证明了批处理让 Router 在这个速率下**跟得上**，但它测到的 1.6 秒不是单决定的服务能力，40 条/分钟也不是有余量的工作点。这里的推算有不确定性，原文「分摊推理时间」的准确口径我无法核实，但有一点是明确的：实验没有报告批量大时的决策准确率，而长文自己也说上限取决于模型一轮能准确处理多少条 Trigger。吞吐的代价如果是误判，这张图是看不出来的。

还有一个实验完全够不到的问题：**人的审查队列**。Super-agent 把注意力瓶颈从「盯会话」挪到了「审 PR」。实验的终点是工作结果消息发出的那一刻，而对团队来说，那恰恰是下一段排队的开始。

## 5. 安全：长文承认的，和代码暴露的

长文第 8.4 节说，安全问题解决不了，Super-agent 就只能在很小且可信的范围内工作。我认同这个判断。这一节用三个框架来看。

**三要素**。[Simon Willison 2025 年提出的 lethal trifecta](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/) 是：访问私有数据、接触不可信内容、能向外通信。Super-agent 几乎是按定义同时具备这三点：它的价值就来自读取代码和凭据、监听群聊和 PR 评论、发消息和推代码。

**受困的代理人**。[Norm Hardy 1988 年的 Confused Deputy](https://css.csail.mit.edu/6.5660/2011/readings/confused-deputy.html) 讲的是一个合法程序被低权限调用者利用，动用了自身的高权限。Mandate 模型其实是在回应这个问题：它把权限绑定到工作项，这很接近 Hardy 主张的 capability 思路。但实现上有两个缺口。

第一个缺口在**订阅**。订阅投递不校验发送者，这是文档明确写下的设计：Thread 上任何参与者的消息都会到达订阅的 Ticket；人的消息还能唤醒已结束的 Ticket，「不论发送者是谁」（[docs/002](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/6337fc8/docs/002-authorization.md)，代码见 [intake.ts](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/6337fc8/src/core/intake.ts)）。恢复前的 Mandate 校验只看**原请求者**是否仍有资格，不看这位新发言者。而 [prompts/work.md](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/6337fc8/prompts/work.md) 要求 Worker 对本工单 Thread 上的人的消息自行判断，属于范围内就动手。于是在公开仓库里，陌生人在 Agent 开的 PR 下留一条评论，就可能唤醒一个以 `danger-full-access` 运行的 Worker，而判断这条消息该不该听的，只有这个 Worker 自己。原型当然声明了消息不带权限，但这一层的执行者是模型。我读代码的结论是：**gate 守的是接单，不守跟进**。这一点目前是静态分析，我没有部署验证，仓库也没有针对性的攻击测试；另外，部署者若只用于私有仓库，风险面会小很多。

第二个缺口在 **Main Session 的配置工具**。它有 `orchestrator_settings_save` 和 `orchestrator_prompts_save`，描述写着仅限人明确请求、绝不依据观察到的内容。host 确实对工具来源的调用设了门槛：执行环境和账号 CLI 只能在面板改，代码注释也直说这是防注入的护栏、不是 OS 边界（[src/app/settings.ts](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/6337fc8/src/app/settings.ts)）。但 `policy` 和 `eval` 这两个块没有这种来源守卫。也就是说，白名单、规则和接单模式都可以由一个正在阅读外部消息的 Session 通过工具调用改写。文档说「消息不能改变权限」，在这一点上靠的是模型的自律，而不是代码。

好在原型对边界的自我描述相当诚实。文档明确说账号 wrapper 和工作目录是默认值而非安全边界，Worker 能按绝对路径执行任意程序，能读操作者的 home 目录，要隔离就用专用 OS 账号；Trigger 字段的信任划分也被列入 open questions。

**更强的方案**。[CaMeL（Debenedetti et al. 2025）](https://arxiv.org/abs/2503.18813)从可信查询中提取控制流和数据流，让不可信数据无法影响程序流，在 AgentDojo 上以可证明的安全性解决 77% 的任务（无防御为 84%）。[Beurer-Kellner et al. 2025](https://arxiv.org/html/2506.08837) 给出了 Action-Selector、Plan-Then-Execute、Dual LLM 等六种设计模式。[Anthropic Managed Agents](https://www.anthropic.com/engineering/managed-agents) 的做法更工程化：把 token 放在沙箱外的 vault，或在初始化时绑进 git remote，让 Agent 永远碰不到凭据。这也正是长文 8.4 节提到的待解问题，说明这条路至少部分走通了。不过这些方案大多假设有一个可信的初始指令，而 Super-agent 的工作恰恰起源于不可信的环境事件，**它的「用户查询」本身就是攻击面**。我认为这才是常驻 Agent 与会话式 Agent 在安全上的根本差别。

## 6. 横向比较

下表按公开文档整理，各系统都在快速变化，请以当日文档为准。

| 维度 | dsh-superagent 原型 | OpenAI Symphony | Cursor Automations | Copilot coding agent | Claude Code Agent Teams |
|---|---|---|---|---|---|
| 工作来源 | 自然语言事件 + 工单 | Issue tracker | 定时与事件 | 人或自动化发起 | 人的提示词 |
| 是否常驻全局上下文 | 是（Main Session） | 否，只有调度器状态 | 否，靠 memory 工具 | 否 | 仅限当次会话 |
| 意图识别 | gate + 模型 | 无需（工单已结构化） | 由触发器和提示词决定 | 无需 | 无需 |
| 隔离方式 | 每工单一个目录，默认无沙箱 | 每 issue 一个工作区 | 云沙箱 | 云沙箱或 Actions | 独立 Session，共享机器 |
| Agent 之间通信 | 经 Router 或共同 Thread | 未见说明 | 未见说明 | 未见说明 | 直接互发消息 |
| 主要优势 | 授权与注意力模型最细 | 规范简洁，语言无关 | 接入成本低 | 平台级权限 | 单任务并行探索强 |

如果只有结构化工单，Symphony 式方案已经足够，不必引入 Router。我认为 Super-agent 的额外复杂度只有在**工作请求散落在自然语言对话中**时才值回票价。

## 7. 如果要借鉴

结合以上分析，我的建议按投入从低到高排列：

- **立刻可以抄**：IM 百词硬上限；只在有人必须行动或能用上结果时说话；`observe` 影子模式；人的消息独占一个并发槽。
- **值得精读再改造**：`docs/001` 和 `docs/002` 的 Mandate 与被否决设计；`prompts/admission.md` 的反例写法。
- **部署前务必处理**：公开仓库上给跟进消息加发送者校验；把 Policy 修改限定到面板；使用专用 OS 账号和沙箱；先在私有仓库跑 `observe`。
- **暂时不必追**：存算分离和 Watchdog。公开代码里没有可参考的实现，只有长文的描述。

## 8. Future Challenges

1. **从主动性到判断力的评测**。目前没有公开基准衡量 Agent「该不该开口」，官方实验也只用了合成消息。难点在于真值本身有争议：同一条群聊，不同团队的合理反应不同，而误报和漏报的代价又高度依赖情境。
2. **沉默的可观测性**。「不打扰」与「没做事」从外部看没有区别。投机执行失败后什么也不说，正是设计目标，但也让成本和错误率不可见。需要一种不消耗注意力的审计方式，这本身是个矛盾。
3. **把瓶颈挪到审查之后怎么办**。如果 3 到 5 个 Session 的限制被打破，人是否只是转而被 PR 淹没？这个问题需要真实团队的纵向数据，而不是调度实验能回答的。
4. **全局上下文与切分的取舍**。单 Router 一旦要切分，连续性就要下降，长文也认为全局记忆问题未解决前这一权衡一直存在。难点是切分依据：按项目分会失去跨项目关联，按人分又违背「只有一个 Agent」的承诺。
5. **Worker 冲突的真实频率**。共同订阅后自行发现冲突只是一个假设，实验中工作是假的，根本不会发生冲突。Cognition 的立场正是隐含决策难以事后协调，这需要在真实代码上检验。
6. **长程记忆的腐化**。引用图解决近期检索，但跨月后，曾经正确的决定可能变成错误指引。难点不在存储，而在判断旧信息何时失效，且这种失效通常没有显式信号。
7. **不可信来源驱动下的安全**。CaMeL 一类方案依赖可信初始查询，常驻 Agent 没有这个前提。如何在工作起源于外部事件时仍保持可证明的隔离，目前没有成熟答案。把判断权交给模型的跟进机制，尤其需要有对抗性评测。
8. **多实例之间的权限边界**。长文提出组织配置实例就是在划定上下文边界，跨实例协作便成了 A2A 问题。难点在于一个 Agent 无法验证另一个 Agent 转述内容的授权链，这正是受困代理人问题的放大版。

## 9. 结语

Super-agent 长文的价值，不在于发明了什么，而在于把散落各处的做法组成了一张完整的图，并如实标出了哪里没有解决。原型的价值则在长文之外：它展示了一个 Agent 要代表整个团队说话和行动时，**需要多少关于「凭什么」的工程**。

会话成为实现细节之后，下一个被暴露的问题不再是调度，而是信任。这一点上，所有人都还在早期。

## Citation

Levine Huang. (2026, November). 把 Agent 从会话里解放出来：DeepSeek Super-agent 与 dsh-superagent 深度调研.

```bibtex
@article{huang2026superagent,
  title   = {把 Agent 从会话里解放出来：DeepSeek Super-agent 与 dsh-superagent 深度调研},
  author  = {Huang, Levine},
  year    = {2026},
  month   = {November}
}
```

## Appendix：原型默认值速查

以下取自 commit `6337fc8`，可能随版本变化。

| 配置项 | 默认值 | 位置 |
|---|---|---|
| 接单模式 | `observe` | `src/policy.ts` |
| Eval 超时 | 120 秒（可配 30 至 600） | `src/policy.ts`、`src/limits.ts` |
| Worker 并发 | 3（可配 1 至 16，另留 1 个给人） | `src/policy.ts`、docs/003 |
| 默认主动规则 | Copy fixes、Visual fixes | `src/policy.ts` |
| 前台命令转后台 | 5 秒 | docs/003 |
| turn 结束后后台任务上限 | 30 分钟 | docs/003 |
| 工单目录准备超时 | 10 分钟 | docs/003 |
| IM 消息上限 | 100 词（硬限制） | `prompts/replies.md` |
| 自动 reviewer 轮次上限 | 每 PR 每 reviewer 3 轮 | `prompts/team/communication.md` |
| auto-merge 默认条件 | 增删合计少于 200 行，且需其他账号 CLI | docs/003 |

## References

1. DeepSeek Harness 团队（Yujia Qiao 执笔）. 2026. [Super-agent 设计探索：迈向更自主的 Agent 系统](https://mp.weixin.qq.com/s/zoS7GlReWPhfCjENGxXCdg).
2. DeepSeek. 2026. [dsh-superagent-prototype](https://github.com/deepseek-ai/dsh-superagent-prototype)（commit `6337fc8`，含 docs、prompts、src）.
3. Simon, H. 1971. Designing Organizations for an Information-Rich World. 收录于 Greenberger 编 *Computers, Communications, and the Public Interest*. 本文未读原书，引述经[二手资料](https://en.wikipedia.org/wiki/Attention_economy)转引.
4. Horvitz, E. 1999. [Principles of Mixed-Initiative User Interfaces](https://erichorvitz.com/uiact.htm). CHI '99. 本文只读了摘要页和检索摘要.
5. Chase, H. 2025. [Introducing ambient agents](https://www.langchain.com/blog/introducing-ambient-agents).
6. Hadfield, J. et al. 2025. [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system). Anthropic.
7. Yan, W. 2025. [Don't Build Multi-Agents](https://cognition.com/blog/dont-build-multi-agents). Cognition.
8. Yan, W. 2026. [Multi-Agents: What's Actually Working](https://cognition.com/blog/multi-agents-working). Cognition.
9. Anthropic. 2026. [Orchestrate teams of Claude Code sessions](https://code.claude.com/docs/en/agent-teams).
10. OpenAI. 2026. [Symphony](https://github.com/openai/symphony)（`SPEC.md`）.
11. Cursor. 2026. [Automations](https://cursor.com/blog/automations).
12. OpenClaw. [Heartbeat](https://docs.openclaw.ai/gateway/heartbeat); [openclaw/openclaw](https://github.com/openclaw/openclaw).
13. GitHub. [About GitHub Copilot coding agent](https://docs.github.com/en/copilot/concepts/agents/coding-agent/about-coding-agent).
14. Ji, Y. 2025. [Context Engineering for AI Agents: Lessons from Building Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus).
15. Anthropic. 2026. [Scaling Managed Agents: Decoupling the brain from the hands](https://www.anthropic.com/engineering/managed-agents).
16. Anthropic. 2025. [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents).
17. Ye, N. et al. 2025. [Speculative Actions: A Lossless Framework for Faster Agentic Systems](https://arxiv.org/abs/2510.04371).
18. Lin, K. et al. 2025. [Sleep-time Compute: Beyond Inference Scaling at Test-time](https://arxiv.org/html/2504.13171v1).
19. Richardson, C. [Pattern: Transactional outbox](https://microservices.io/patterns/data/transactional-outbox.html).
20. Hardy, N. 1988. [The Confused Deputy](https://css.csail.mit.edu/6.5660/2011/readings/confused-deputy.html). ACM SIGOPS Operating Systems Review 22(4).
21. Willison, S. 2025. [The lethal trifecta for AI agents](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/).
22. Debenedetti, E. et al. 2025. [Defeating Prompt Injections by Design](https://arxiv.org/abs/2503.18813).
23. Beurer-Kellner, L. et al. 2025. [Design Patterns for Securing LLM Agents against Prompt Injections](https://arxiv.org/html/2506.08837).
24. 什么值得买. 2026. [怎么评 DeepSeek 的 super-agent 构想？方向是共识，交付待验证](https://post.smzdm.com/p/ad7zx8vd/).

相关笔记：[[Research/Web/2026-11-01 - dsh-superagent-prototype]]、[[content/posts/self-evolving/harness-engineering-survey]]、[[content/posts/self-evolving/proactive-memory-long-horizon-agents]]、[[Projects/自进化智能体写作连载]]
