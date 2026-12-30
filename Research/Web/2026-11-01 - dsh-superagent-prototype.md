---
date: 2026-11-01
type: research
tags: [research, deepseek-harness, super-agent, proactive-agent, multi-agent, harness-engineering]
topic: "dsh-superagent-prototype"
mode: free-sources
confidence: high
ai-first: true
sources:
  - https://github.com/deepseek-ai/dsh-superagent-prototype
  - https://github.com/deepseek-ai/dsh-superagent-prototype/tree/main/docs
  - https://deepwiki.com/deepseek-ai/dsh-superagent-prototype
  - https://blog.csdn.net/aidoudoulong/article/details/169731044
  - https://explainx.ai/blog/deepseek-dsh-superagent-prototype-proactive-github-coding-agent-tickets-mandates-mit-2026
  - https://aicoder.com/zh/news/news-20261031-deepseek-dsh-superagent-prototype-proactive-coding-agent-router-worker-mit
  - https://zhuanlan.zhihu.com/p/2099996800551855440
  - https://gitcode.com/gh_mirrors/ds/dsh-superagent-prototype
  - https://startupfortune.com/deepseek-open-sources-the-architecture-behind-its-super-agent/
  - https://news.qiniu.com/archives/1793499698327
  - https://tech.sina.com.cn/csj/2026-11-01/doc-inixepty4335109.shtml
  - https://gigazine.net/gsc_news/en/20260814-deepseek-harness-v0-1/
---

## For future agent

**已被取代的部分（2026-11-01 更新）：** 后续已找到设计长文原文（https://mp.weixin.qq.com/s/zoS7GlReWPhfCjENGxXCdg ，Yujia Qiao 执笔）并读了源码。实验数字已对照原文表格，确认无误。「长文与原型的差异」一节有三处判断需要更正，以 [[content/posts/self-evolving/dsh-superagent-深度调研]] 第 3.4 节为准：Worker 对外回复是部分实现（结果由 Router 发出，Worker 自己确认请求和回复 review 线索），不是单纯不一致；Inline、Spill 和链式召回已实现，只是不用这些词；Watchdog 在 `src/` 和 `prompts/` 中也确认不存在。

这是 2026-11-01 对 DeepSeek 开源原型 `dsh-superagent-prototype` 的调研笔记。一手材料是仓库 README 和 `docs/000-008`：000-005 全读，007 读了核心类、持久化、工具和 Open questions，006 读了部署前半，008 只看了目录。

设计长文《Exploring Super-agent Design: Towards a More Autonomous Agent System》的原文没有找到，所有实验数字都来自 CSDN 和新浪的转述，使用前要回查原文。免费检索 6 个来源只有 2 个返回结果（`stats.success: false`），独立评价基本空白。仓库发布才一天，star 数等动态信息会很快过时。

## Summary

- `dsh-superagent` 是 [[content/posts/self-evolving/20260815-DeepSeek_Harness_1_cordis-kernel-deep-dive|DeepSeek Harness]] 的一个插件包：常驻单个 GitHub 仓库（可选接入飞书）的主动式编码 Agent，收到授权请求后开工单，在独立 Session 和目录里干活，再回到原对话交付，例如一个 PR。(as of 2026-11-01, https://github.com/deepseek-ai/dsh-superagent-prototype; confidence: stated)
- 核心原则是"占用尽量少的人类注意力，给出尽量多的价值"，消息、设置、面板元素都按它消耗的注意力来评判。(as of 2026-11-01, docs/000-philosophy.md; confidence: stated)
- 它的主要工程价值在领域模型和授权模型，也就是 Trigger → Eval → Ticket 这条链路，以及 Mandate 和 Subscription 的规则。"Router + Worker"只是外层形状。(confidence: speculation，本笔记的判断)
- 官方明确声明：这是研究原型，不是正式产品；与内部版本和长文描述的实现都不完全相同；大量工程由 coding agent 完成，可能有 bug。(as of 2026-11-01, README.md; confidence: stated)

## Key Facts

### 仓库状态

- MIT 协议，主语言 TypeScript，描述为 "Towards a More Autonomous Agent System"。(as of 2026-11-01, GitHub API)
- 4841 star，457 fork。(as of 2026-11-01, GitHub API，动态数字)
- 只有一个 commit：`6337fc8` "feat: add the dsh-superagent research prototype"，时间 2026-10-31T12:05:39Z，所以看不到演进历史。(as of 2026-11-01, GitHub API)
- 共 216 个文件，其中 `src/` 下 111 个。(as of 2026-11-01, GitHub tree API)

### 领域模型（docs/001-domain.md, as of 2026-11-01, confidence: stated）

流程：Source 产生 Trigger，Trigger 按 Thread 归组；已被订阅的 Thread 扇出给 Ticket，其余进入 Eval；Eval accept 时创建带 Mandate 的 Ticket，经 Assignment 交给 Executor，结果经 Channel 写回 Source。

| 概念 | 中文 | 关键规则 |
|---|---|---|
| Source | 来源 | 事件流，持有读取位置和 bot 身份，重启不重放 |
| Trigger | 触发 | 不可变事件，审计和幂等的单位；接受两次也只生成一个 Ticket |
| Thread | 线程 | 按时间排列的 Trigger；同一 Thread 同时最多一个 Eval，可有多个 Ticket |
| Correlation | 关联 | Trigger 跨 Thread 的关系，只加上下文，不路由 |
| Channel | 渠道 | Thread 的写入侧 |
| Policy | 策略 | 带版本的评估规则和各 Source 的名单；变更不撤销进行中的工作 |
| Eval | 评估 | 两层：确定性的 gate + 模型的 assessment；无状态 |
| Mandate | 授权 | 不可变；扩大范围必须开新 Ticket；Ticket 结束它也不结束 |
| Ticket | 工单 | 只有 Eval 能创建；状态独立于 Executor |
| Assignment | 派工 | Ticket 与一个 Executor 实例的绑定，一个 Ticket 可有多个 |
| Subscription | 订阅 | Ticket 与 Thread 多对多；后续讨论不用再 @ Agent 就能到达 Executor |

被明确否决的设计也值得记录：跨平台身份映射实体、Eval 自己调度延迟 Trigger、一个 Thread 只能有一个活跃 Ticket、"追加到 Ticket"这种 Decision、Policy 变更时取消运行中的 Ticket（理由是会留下半成品）。

### 授权（docs/002-authorization.md, as of 2026-11-01, confidence: stated）

- 名单、规则和 Mandate 由 host 代码强制执行。消息、评论、引用文档只是决策输入，不能改变权限。
- 强度分两级：`explicit`（名单内的人直接 @ 或私信 Agent，或在已有 Ticket 的 Thread 上跟进）和 `inferred`（bot、未列名者跟进、配置为候选的消息）。bot 永远不能发起 explicit 请求，也不能停止 Ticket。
- 接单模式：`off`、`observe`（默认，只记录"本来会接单"）、`auto`。explicit 请求在所有模式下都生效。
- 准入表按接收范围、发送者是否在名单、是否 @ Agent 三个维度配置。
- 跟进消息归拥有它的 Executor 决定，不进 Eval；Executor 判断超出范围时交回一次，无人拥有后才走新的 Eval。
- 恢复已结束的 Ticket 前要按 Mandate 的依据重新校验，失败则 Ticket 保持结束。
- Eval 超时重排队，连续重试两次后第三次记录 `unavailable`。

### 执行（docs/003-execution.md, as of 2026-11-01, confidence: stated）

- 每个 Ticket 对应一个 `worker-<ticket id>` Session 和独立目录，通常用 prepare 命令建 `git worktree`（超时 10 分钟）。
- 前台 shell 命令 5 秒后转后台，让 Worker 能在下一步收到新消息。turn 结束后后台任务最多再跑 30 分钟。
- 并发限制之外额外留一个槽位给人的消息或状态询问，新工作不会挤掉人对已有 Ticket 的跟进。
- 先存储后执行：Decision 之后的副作用（转发、启动、投递）先入库再做，失败退避重试；重启时给新 Assignment 一条恢复说明，要求重复外部操作前先查目录、git 历史和 GitHub。
- 模型提供方或网络的瞬时错误（408、429、5xx、连接问题）自动重试 3 次；失败后不再自动投递 CI 和 bot 消息，等人介入。
- 默认说明不允许以 Agent 账号开启 auto-merge，因为 GitHub 会把合并归到开启者名下；必须在 Delivery requirements 里指定另一账号的 CLI。默认条件还包括审批覆盖 head commit、增删合计少于 200 行。host 里没有合并判断逻辑，这只是 prompt 指令，要强制需靠分支保护。

### Prompt 与工具（docs/004, docs/007, as of 2026-11-01, confidence: stated）

- 优先级从高到低：工具和 host 强制的事实 > 内置和生成段 > 主动式 Ticket 匹配规则中的流程要求 > 团队段和团队 Skill > 外部文本（只作数据）。
- Policy 段放在 system prompt 末尾，Policy 变更不会改动前面的 prompt 文本。
- 消息约束：聊天默认一句话，硬上限 100 词；路由备注最多 30 词；每个自动 reviewer 每个 PR 最多三轮。
- 主 Session 14 个工具，Executor 6 个应用工具。Executor 交回消息用 `orchestrator_trigger_handback`。
- `noWait` 守卫拒绝主 Session 的 `sleep`、超过 30 秒的 shell timeout、超过 5 秒的 job 等待，因为阻塞一步就会延迟新候选。
- 持久化是单个 SQLite 文件 `<stateDir>/orchestrator.sqlite`；`Engine` 是 Trigger、Thread、Decision、Ticket、Assignment 的唯一写入者，方法全部同步，每条命令一个事务。

### 部署与风险（docs/006, docs/003, docs/007, as of 2026-11-01, confidence: stated）

- 需要 Node.js 22.19+ 或 24+、pnpm、git 2.32+、Python 3.8+、tmux、`gh` 2.48+。推荐让 coding agent 读 `SETUP.md` 带着配置。
- 必须用真实 GitHub 用户账号，不能用 GitHub App（要读账号通知）；不支持 GitHub Enterprise Server。
- 两个 preset 都以 `danger-full-access` 和操作者 OS 用户身份运行。Worker 能按路径执行程序、读操作者 home 目录。文档明确说账号 wrapper 和目录不是安全边界，要隔离须用专用 OS 账号。
- 旧记录没有清理机制，`trigger`、`disposition`、`decision` 等无限增长。

### 设计长文的实验数字（二手，未对照原文）

来源：CSDN 和新浪科技转述，两者数字一致，但可能抄自同一原文，不算独立验证。(as of 2026-11-01; confidence: medium)

条件：群聊和 GitHub CI 消息流，单次约 300 条消息，其中约 20 条为工作请求；编码工作用只耗时的工具替代；每种方案运行 5 次。转述文章称这是合成负载和简化环境，只作初步参考。(https://blog.csdn.net/aidoudoulong/article/details/169731044)

| 对比 | 结果 |
|---|---|
| Super-agent（双层 + 订阅直通） | 任务完成时间 p50 12.4 分钟，p95 15.7 分钟 |
| 单 Session + Subagent，中性提示 | p95 29.5 分钟；5 次运行均未调用 Subagent |
| 单 Session + Subagent，优先委派提示 | 5 次中 4 次委派，仍慢于 Super-agent |
| 去掉订阅直通 | 完成时间基本不变；Router 决定数增加约 30%；读缓存 Token 从 2323 万增至 3177 万（约 37%） |
| Trigger 速率从约 1 条/分钟升至约 40 条/分钟 | 平均 batch 1.0 → 2.8；单次请求 2.5 秒 → 3.9 秒；单个决定分摊推理时间 6.4 秒 → 1.6 秒 |

解读 (confidence: speculation)：编码工作被替换后，这组实验测的是调度和注意力竞争，不是编码质量。按转述的数字，订阅直通省的是 Router 决定数和缓存 Token，不是完成时间。

## 长文与原型的差异

README 声明长文的部分设计是未来方向，原型未实现。下表是对照结果，长文一侧全部来自转述。

| 主题 | 长文（转述） | 原型 docs | 判断 |
|---|---|---|---|
| Worker 对外回复 | Worker 不直接对外回复，由 Router 统一回复 (CSDN) | Executor 自己确认和回复，见 `orchestrator_ack` 和 `reply`（Main Session, Executor） | 不一致 |
| Router 的工具 | 甚至可以不配 Bash (CSDN) | 主 Session 有 `bash`；不读代码只是 prompt 规则 | 不一致 |
| 外部 Watchdog | 独立 Watchdog Session 定时巡检 (CSDN, 新浪) | `docs/*.md` 和文件路径里都搜不到 watchdog；健康检查和 Eval 超时承担部分职责 | 未见实现，未搜 `src/` 文件内容 |
| Inline、Spill、链式召回 | 上下文组织手段 (新浪) | `docs/*.md` 搜不到 spill；有截断内容的资源指针 | 未见对应文档 |
| 存算分离 | 计算在云端，代码在本地，离线不丢任务 (CSDN) | 面板跑在 `127.0.0.1`，状态在本机 SQLite | 原型未体现 |
| 异步 ReAct | `start()`、`stop()`，已实现但未默认开启 (CSDN, 新浪) | 用"前台命令 5 秒转后台"达到类似效果 | 部分对应 |
| 快筛和慢判 | Fast Path + Slow Path (新浪) | gate + assessment | 对应 |
| 订阅直通 | 后续事件直通 Worker (CSDN, 新浪) | Subscription fan-out | 对应 |
| IM 回复长度 | 不超过 100 词 (新浪) | 硬上限 100 词 | 对应 |

命名对照：长文的 Router 对应 docs 的 Main Session（代码和 prompt 里叫 `orchestrator`），Worker 对应 Executor Session（`worker`）。

## Timeline

- 2026-08-13：DeepSeek Harness v0.1 developer preview 发布。(as of 2026-11-01, 来自搜索结果摘要，https://gigazine.net/gsc_news/en/20260814-deepseek-harness-v0-1/; confidence: medium)
- 2026-10-31 09:32 UTC：仓库创建。(GitHub API)
- 2026-10-31 12:05 UTC：唯一一次提交。(GitHub API)
- 2026-10-31 13:41 UTC：Hacker News 首帖 "DeepSeek open-sources dsh-superagent, a coding agent largely built by agents"，9 分，0 评论。(HN 数据, as of 2026-11-01)
- 2026-11-01：新浪科技转载智东西报道。(https://tech.sina.com.cn/csj/2026-11-01/doc-inixepty4335109.shtml)

## Key Players

- DeepSeek Harness 团队：作者方。个人作者 TBD。
- DeepSeek Harness：运行时，底层是 Cordis。库内已有拆解：[[content/posts/self-evolving/20260815-DeepSeek_Harness_1_cordis-kernel-deep-dive]]、[[content/posts/self-evolving/20260815-DeepSeek_Harness_2_session-log-deep-dive]]、[[content/posts/self-evolving/20260815-DeepSeek_Harness_3_runtime-modes-deep-dive]]、[[content/posts/self-evolving/20260815-DeepSeek_Harness_4_loop-engineering-deep-dive]]。
- 飞书、GitHub：原型内置的两个 Source。

## Contrarian Views

本次没有检索到独立的批评或实测报告，HN 三帖都是 0 评论。以下来自官方自述或本笔记的推断，不是第三方观点。

- 官方自认：研究代码，可能有 bug，代码风格和工程实践可能不一致。(README.md; confidence: stated)
- 官方自认：Super-agent 用更多 Token 换更短、更稳定的完成时间。(转述自新浪; confidence: medium)
- 实验未覆盖真实编码，也就不能说明最终交付质量或人工审查负担。(confidence: speculation)
- 文档把"只在被要求时行动"定为原则，却以 `danger-full-access` 运行，并读取订阅 Thread 中的外部消息。prompt 注入的防线主要靠 gate 和 Mandate，而一个已授权 Worker 读到恶意评论后能做什么，不受这些机制约束。官方也把 Trigger 字段的信任划分列为 open question。(推断, confidence: speculation; 依据 docs/006, docs/007)

## Further Reading

建议顺序：`docs/000` → `001` → `002` → `003`，再按需看 `004`。

- [[content/posts/self-evolving/harness-engineering-survey]]：Harness Engineering 综述
- [[content/posts/self-evolving/proactive-memory-long-horizon-agents]]：Agent 何时主动开口，与 Eval 和 Subscription 问题相邻
- [[content/posts/self-evolving/20260711-AgentLoop]]：Agent Loop，可对照异步 ReAct
- [[Projects/自进化智能体写作连载]]：可能的写作去向
- https://github.com/deepseek-ai/dsh-superagent-prototype/blob/main/docs/008-cookbook.md：新增 Source 的 11 步指南，本次只看了目录

## Open Questions

- [ ] 长文原文的 URL：本次一次英文标题搜索未找到；知乎 Datawhale 文章可能附链接，未读全文。
- [ ] 实验数字对照原文，并确认基线模型、硬件和 Token 总量。
- [ ] Watchdog、Spill、链式召回在 `src/` 代码中是否有未写进文档的实现：只搜了 docs 和文件路径，没搜代码内容。
- [ ] 真实团队部署后的噪音、成本、PR 接受率：TBD，暂无公开数据。
- [ ] 官方未决（docs/007, as of 2026-11-01）：哪些 Trigger 字段可信；Agent profile 如何固定在独立 Harness 安装上。

## Sources

一手，已读（范围见开头）：
- https://github.com/deepseek-ai/dsh-superagent-prototype
- https://github.com/deepseek-ai/dsh-superagent-prototype/tree/main/docs

二手，已抓取正文（经抽取模型摘要，非逐字阅读）：
- https://blog.csdn.net/aidoudoulong/article/details/169731044
- https://tech.sina.com.cn/csj/2026-11-01/doc-inixepty4335109.shtml

抓取失败，只有搜索摘要：
- https://aicoder.com/zh/news/news-20261031-deepseek-dsh-superagent-prototype-proactive-coding-agent-router-worker-mit
- https://explainx.ai/blog/deepseek-dsh-superagent-prototype-proactive-github-coding-agent-tickets-mandates-mit-2026
- https://startupfortune.com/deepseek-open-sources-the-architecture-behind-its-super-agent/

未抓取，只有搜索摘要：
- https://deepwiki.com/deepseek-ai/dsh-superagent-prototype
- https://zhuanlan.zhihu.com/p/2099996800551855440
- https://gitcode.com/gh_mirrors/ds/dsh-superagent-prototype
- https://news.qiniu.com/archives/1793499698327
- https://gigazine.net/gsc_news/en/20260814-deepseek-harness-v0-1/
