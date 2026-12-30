---
date: 2026-12-30
type: research
tags: [research, harness-engineering, AI-Agent, agent-tools, deterministic-offloading, vibe-coding, llm-as-verifier, externalization]
ai-first: true
source: https://ai.engineer/talks/O_zcc6Xl12g-all-code-is-slop-except-mine
source-date: 2026-12
confidence: stated
---

# Agent 编码质量工程 - poteto 金字塔

## For future agent

这篇记录 Lauren Tan（X 账号 @poteto，SpaceXSI 的 Grok Bot 团队）2026 年 12 月在 AI Engineer Code Summit 的演讲《All Code Is Slop (Except Mine)》所提出的方法论，核心论点是：当 agent 写代码快过人读代码时，人工 code review 成为产能瓶颈，解法不是读得更快，而是把"判断"从人脑搬到机器可强制执行的层级。附她同期提出的三个"元 skill"（design-principles / project-goals / empirical-research）的机制分析。

正文是本库的综合重写，不是演讲逐字稿；所有数字均为演讲者自述（`confidence: stated`，未经第三方复核）。与 [[content/posts/self-evolving/harness-engineering-survey|harness-engineering-survey]]、[[content/posts/self-evolving/确定性卸载-科普长文|确定性卸载]]、[[content/posts/self-evolving/2.2-llm-as-a-verifier-technical-evolution|llm-as-a-verifier]] 同属一个问题域，但视角是**工程实践**而非系统架构。

---

## 1. 核心命题

> 当 agent 写代码比你读代码快，人工 review 就成了瓶颈 - 整条流水线的产能被你的阅读速度锁死。

解法：**从"检查产品"转向"设计产线"。质量不是 review 出来的，是环境逼出来的。**

演讲者自述数据（截至 2026-10，`confidence: stated`）：

- 她个人单月向生产环境提交 3,127 个 PR；3 月至 10 月合计 10,732 个（68 / 254 / 352 / 685 / 1,113 / 2,401 / 2,732 / 3,127）
- 走到这个状态花了约六个月
- 很多 PR 是在她睡觉时合并的

她给出的信任曲线：agent 数量 1 个时信任增长最陡，到"几百个"趋平，"几千个"逼近前沿。**往右推靠的是投资 agent 的环境，不是 prompt。**

两种循环的对比是整套方法论的骨架：

- **低信任循环**（多数团队卡在这）：agent 写 slop -> 人验证 -> 发现问题 -> 回炉
- **高信任循环**（目标状态）：agent 写好代码 -> **agent 自验证** -> 发现问题 -> 回炉

---

## 2. poteto 金字塔（倒金字塔）

同一个"这里该怎么写"的问题，有五个层级可以回答它，成本差几个数量级。**注意这是倒金字塔 - 散文规则是最小的一层，与多数人的直觉相反。**

| 层级 | 手段 | 成本结构 | 强制力 |
|---|---|---|---|
| 1. **codebase** | 好的 API 设计、架构、重构 | 一次投入，永久生效 | 100%（错误无法表达） |
| 2. **static analysis** | lint、类型、编译器、测试、CI | 一次投入，每次变更自动执行 | 100% |
| 3. **verification** | formal（TLA+、Lean）、runtime（跑真应用取证） | 每次花 token，不花人时间 | 高 |
| 4. **prose** | rules、skills、AGENTS.md | 每次占 context | **不保证被遵守** |
| 5. **human review** | 人读 diff | 花人的时间，不可扩展 | 取决于人的状态 |

**关键判断：第 4 层被严重高估。** 一条写进 AGENTS.md 的规则既不保证被读到，也不保证被遵守，还持续烧 context；同一件事做成 lint 规则是确定性的、零 context 占用的，而且在 agent 写错的那一刻就撞上去。

这一层级划分与本库的 [[content/posts/self-evolving/确定性卸载-科普长文|确定性卸载]] 是同一思路的不同表述：把能确定化的判断从概率性系统里挪走。

---

## 3. code is memory - 代码库是最大的 prompt

仓库里每一行代码都是下一个 agent 的 few-shot example。**因此"技术债"在 agent 时代换了含义：它不再只是"以后难改"，而是"它会自我复制"。**

演讲者 2024 年早上来 review 同事的 3 个 PR；2026-12 这个数字接近 300。她的比喻是园艺：一个 workaround 留在仓库里，下一个 agent 就有充分理由把它当成既定模式，**每一次复制都让下一次复制更合理**。

### 3.1 实证案例：183 个 timer（Cursor，`confidence: stated`）

为调和 VS Code 的命令式风格与 React 的声明式风格，agent 反复伸手去抓 `setTimeout` / `requestAnimationFrame` / `requestIdleCallback`。推迟执行能补上局部时序问题，**架构冲突原封不动**。

- 2026-09-09：一个 `setTimeout(() => release(id), 0)` 修掉闪烁，旁附注释"稍后释放，以防复发"，agent 自述"改大了动静太大"
- 2026-10-03：该写法被复制进一个共享模块
- 2026-10-17：**183 个 timer**；高频创建销毁触发 major GC，用户感知为卡顿

**没有任何一步是错的决定。** 每个 timer 都有正当理由，注释写得清楚。注释解释了每一个单独的决定，应用吞下了它们的总和成本。

### 3.2 推论：注释是负债

Grok Bot 团队的立场是**禁掉约 99% 的注释**：

- 注释数 2026-07-31 的 65,824 条 -> 演讲时 1,227 条（`confidence: stated`）
- 理由：注释会过期、人会跳过、而且**无法阻止下一次改动**；更糟的是 agent 会把它读成"先例 + 辩护"
- 替代方案不是取消指导，而是**把指导搬进 lint 诊断信息** - 在违规那一刻送达，并把 agent 导回根本问题

pstack 里对应的是 `/no-comments`（见 https://github.com/cursor/plugins/tree/main/pstack ，核实于 2026-12-30）。

---

## 4. Dune - 把 review 判断搬进框架

Dune 是 Grok Bot 团队为自家 Electron 应用做的客户端框架，价值在于把早期桌面开发踩过的坑固化成了约束。两个样板，说明约束可以多窄：

**4.1 `useEffect` 能写在哪。** React 的 `useEffect` 有正当用途，但 agent 反复搞不定用好它所需的判断力。Dune 的做法是**只在选定的框架 API 内允许，产品代码里禁用**。框架作者仍可实现需要 effect 的行为；review 新功能的人不必再逐个判断"这个 effect 算不算合理例外"。演讲原话的概括是：**nuance tends to lead to slop - 直接设计更好的 API。**

**4.2 renderer 能 import 什么。** 在 Cursor，agent 曾把主线程代码 import 进 renderer，产生的 long task 让界面卡顿。Dune 的答案是**目录结构即 context**：

```
electron-renderer/      electron-main/        shared/
  features/              startup/              共享类型
  client/                notifications/
  primitives/            update/
        |---- 禁止互相 import，连 types 都不行 ----|
```

目录名在 agent 写代码时就提供了上下文；**依赖图分析器 + lint 规则**在 agent 没领会时兜底。

同招的低成本变体（她的业余项目 tibo.dog）：`src/sim/tick.hot.ts` - 文件名本身就在说"每 tick 都跑，不许分配内存"，不需要任何文档。

---

## 5. 验证是新瓶颈

演讲引用 Cindy Sridharan（X 账号 @copyconstruct）相隔六个月的两条帖子（`confidence: stated`）：

- 2026-05-15：多个 AI 生成的 PR 带着隐蔽 bug 被合并，修复花了数天外加大量手工验证；考虑到修复投入，"速度"根本没上去
- 2026-11-05：这些问题现在一个都不出现了，缺的就是现在这套验证流程 - **70% 的日常 token 花在验证 patch 上，只有 20-30% 花在生成上**

演讲者自述其 token 分布同样以验证为主。**自检指标：如果你的 token 主要花在"让它写出来"上，大概率还在低信任循环里。**

经济账翻转的原因不是验证变重要了，而是**写和维护验证的成本降了** - TLA+、Lean 这类过去因人力成本不划算的技术，在 agent 能协助编写之后变得实际可行。

### 5.1 runtime verification

- **feature map**：从用户视角列出有哪些功能、用户怎么到达、什么算证明它工作了。真正作用是**给提需求的人和执行的 agent 一套共享词汇**（"左边栏那个东西"指的是哪个）
- **可复用 CLI**：打包进 skill，让 agent 跨多次运行复用同一个驱动器，例如 `app aria-click --accessible-name "Settings"` / `app snapshot` / `app screenshot proof.png`。省掉每次重新摸索操作方式的 token，同时给团队一个**可测试**的驱动器
- 产出的证据（截图、录屏）成为 PR 的一部分，而不是让 reviewer 自己复现
- 接入 Chrome DevTools Protocol 等调试工具

### 5.2 formal verification（早期结果）

- **TLA+ 模型检验**：跨设备跨平台的通知流程建模，检查必要性质在模型的所有可能状态下是否成立 - 跑通应用一次只覆盖一种可能
- **Lean 算法证明**：自研虚拟化库中可能产生闪烁/抖动的算法行为；证明管算法性质，集成后 UI 的实际表现仍需跑真应用
- **Bombadil 属性化 UI 测试**：针对 UI 使用过程中应保持的性质施压，已抓到若干 UI bug

### 5.3 一个检查通过也回答不了的问题

**agent 到底有没有理解用户想要的是哪个行为？** 她在 pstack 里做了 statechart skill，从用户视角画出状态机；reviewer 看一个动作能通向哪些状态，再对照实现的截图和录屏。**当双方都能指着同一条状态转移时，"接下来该发生什么"上的误解才好讨论。**

这是人类判断唯一不可替代的部分，也是本库 [[content/posts/self-evolving/2.2-llm-as-a-verifier-technical-evolution|llm-as-a-verifier]] 那条线的边界所在。

---

## 6. 产出数据（2026-06 至 2026-10，`confidence: stated`）

| 月份 | 团队合并 PR | 至少提交 1 个 PR 的人数 |
|---|---|---|
| 6 月 | 809 | 15 |
| 7 月 | 1,784 | 48 |
| 8 月 | 4,203 | 95 |
| 9 月 | 5,648 | 163 |
| 10 月 | 10,926 | 227 |
| 合计 | 23,370 | - |

- 大约**每天**切一个稳定客户端版本
- 项目上下文很少的偶发贡献者也能落地改动（10 月：1 人提 1000+ 个，22 人提 100-999 个，77 人提 10-99 个，78 人提 2-9 个，49 人只提 1 个）
- 量上去的同时 revert 占比下降，稳定在约 **0.5%**。**演讲者自己标了口径：该数字只统计 revert，后续 PR 里修掉的 bug 不计入** - 它证明的是"没有灾难性变更"，不是"没有 bug"

用户侧对比（相对 2026-05）：

| 指标 | 5 月 | 演讲时 | 变化 |
|---|---|---|---|
| 冷启动 | 2,304 ms | 1,395 ms | -39% |
| 长会话打字延迟中位数 | 8.4 ms | 2.9 ms | -65% |
| 切回长会话 | 105 ms | 63 ms | -40% |
| 冷开长会话 | 153 ms | 165 ms | **+8%** |
| 缩放窗口 | 3.0 ms | 6.9 ms | **+130%** |
| 空闲内存 | 488 MiB | 545 MiB | +12% |
| 启动期 JS+CSS | 2.0 MB | 7.7 MB | **+285%** |

她没有藏退步项，结论是"Electron 应用有天花板，但可以做到相当快"，并提到在考虑 Rust 重写。

**方法论含义：产能数字必须配上用户体验数字才算数。** 单看 PR 量是典型的 Goodhart 陷阱。

---

## 7. 软件工厂 - 顺序不能跳

给想把整条链路自动化的团队的明确顺序：

1. agent 重复犯某个错 -> 先加 lint 规则挡住**新的**发生
2. 清理掉**旧的**例子，免得下一个 agent 照抄
3. 给 agent 一条**验证结果行为**的路径
4. 内循环跑通之后，才谈自动化触发

> 如果普通的"改-验"循环本身还在产出坏变更，多开几份它只会把修复的 token 也乘上去。

Grok Bot 的实际形态：**切一个版本就自动开一个新 Cursor project**，跑新构建、像真实用户一样交互来 fuzz 应用，每发现一个 bug 就开修复 PR 并**自动合并**。

**automerge 是结果，不是手段。** 她敢用是因为那条路上已经铺满约束：修复代码继承 Dune 的全部限制、agent 有工具实际操作变更、人能检视证据。等到自动化那一步，大部分产品变更本来就已经不需要深度人工 review。

---

## 8. 实践路线（可直接执行）

**第 0 步 - 先量一个数。** 本周花在"让 agent 写出来"与"确认它写对了"上的时间/token 比例。生成 > 验证 = 还在低信任区。

**第 1 步 - 建"纠正台账"（最重要，也最容易跳过）。** 每次纠正 agent 都记一行：日期 | 错在哪 | 我说了什么 | 第几次了。攒两周。**这是后续全部工作的原料**；没有它就只能凭感觉加规则。对照：她团队的规则数 2026-07-01 的 7 条 -> 11-01 的 167 条（中间 17 / 38 / 90 / 139 / 149 / 157），是这个台账跑了四个月的结果。

**第 2 步 - 对台账每一条按顺序问四个问题，停在第一个"能"上：**

1. 能不能让这个错误**写不出来**？-> 改 API / 改目录结构 / 删掉该能力
2. 不能的话，能不能让机器**自动抓到**？-> lint 规则 / 类型约束 / 测试
3. 再不能，能不能让 agent **自己验证**？-> 给它跑应用和取证的工具
4. 都不能，才写进 AGENTS.md / skill

**出现 3 次以上的必须往上搬一层**，否则台账会退化成一份没人看的抱怨清单。

**第 3 步 - 清理旧样本。** 规则管新的，清理管旧的；只做前者，agent 会一边被 lint 拦一边看到满仓库的反例。

**第 4 步 - 让 agent 能自己看到结果。** 多数团队缺的一环：可操作的应用 CLI + feature map，证据进 PR。

**第 5 步 - 收缩人工 review 的定义。** 不再是读 diff 找 bug，而是**确认 agent 理解对了你要什么**。所有检查通过仍可能"正确实现了错误需求"。

**第 6 步 -（可选）自动化触发。** 不早于此。

### 8.1 可抄 / 慎抄 / 别抄

| 判断 | 条目 | 理由 |
|---|---|---|
| **可抄** | 纠正 -> 台账 -> 规则的闭环 | 性价比最高，无前置依赖 |
| **可抄** | 目录结构作为约束 | 成本极低，收益即时 |
| **可抄** | PR 带证据而非让人复现 | 直接减少 review 时间 |
| **可抄** | 先修内循环再自动化 | 避免乘法放大 |
| **慎抄** | 禁 99% 注释 | 她团队的代码读者主要是 agent；人类读者多的团队会受伤。弱版本（禁止 agent 主动写文档和解释性注释）几乎无副作用 |
| **慎抄** | TLA+ / Lean | 门槛真实；只在"多设备 x 多平台 x 多状态"组合爆炸、跑一次只覆盖一种可能时才值 |
| **慎抄** | 一天一个版本 | 依赖前述全部基础设施，不是起点 |
| **别抄** | 用 PR 数量衡量产出 | 3,000 PR/月 是结果指标不是目标，当 KPI 即 Goodhart |

---

## 9. 配套：三个"元 skill"的机制

同一作者在 2026-12-29 的推文（https://x.com/poteto/status/2137630422595231887 ，核实于 2026-12-30）提出三个"元 skill"，并预测"到 2027 年大概只需要这三个最基本的"：

- `/design-principles` - 你用来做决策的持久原则
- `/project-goals` - 如何衡量整体项目及其子系统的成功
- `/empirical-research` - 拿新需求和想法对照你的原则与 skill 做研究，并经实证检验

**重要事实（核实于 2026-12-30）：她本人没有发布这三个 skill 的源文件。** 其公开 skill 集 pstack（https://github.com/cursor/plugins/tree/main/pstack ，60 个 skill 目录，含 24 条 `principle-*`）中不含这三个。GitHub 上可搜到的十余个同名仓库全部创建于推文当天、0-2 星，是第三方按 skill-creator 规范的复刻。下述机制分析基于其中内容最完整的一套（https://github.com/reksmeysrey/pstack-shrink ，MIT，纯 Markdown 无脚本），`confidence: medium`（复刻版本，非作者原作）。

### 9.1 三者构成闭环

| Skill | 回答 | 产物 |
|---|---|---|
| design-principles | 两个都对的方案选哪个 | `docs/design-principles.md` |
| project-goals | 怎么算成功 | `docs/project-goals.md` |
| empirical-research | 这个新想法该不该做 | decision brief |

`empirical-research` 第一步强制**先读前两个文件**，列出想法支持/冲突哪些原则与目标，并要求纳入至少一个更简单的替代方案（复用现有代码，或什么都不做）。明确违反 confirmed 原则的，直接报冲突，连实验都不跑。

即：**原则 = 价值观，目标 = reward function，实证 = 受约束的搜索过程。**

### 9.2 值得单独记住的几条机制

- **互斥路由写在 description 里**。三份 frontmatter 的 description 都带 "Don't use for X (use Y)" - 模型靠 description 决定加载哪个，所以边界必须写在那里而非正文
- **状态外置到仓库，skill 本身只读**。原文："Do not save project data in this installed skill, because an update can overwrite it." skill = 可升级的方法，`docs/*.md` = 项目特有的事实
- **稳定 ID（`DP-n` / `G-n`）构成可审计决策链**，退休 ID 永不复用
- **强制可证伪**。每条原则必须有 `Reject` 字段填一个**合理的**替代方案；"保持可维护性"对任何方案都成立，等于没写。目标必须有 unit + baseline + 可复现命令。实验必须先写 hypothesis / pass / disproved-if 再跑
- **反自我美化条款**：不许看到结果后改阈值、不许重写测试凑结果、不许只报最快那次、不许只留成功记录、测不出来就是 `UNMEASURED` 不等于通过、基线不许估
- **reference case 回放 = eval**。3-5 个已知结果的历史任务，只看原始任务 + 当前原则，先写决策再比对；改了原则就重放全部。这是推文里 "when you eval them" 的落地形式
- **人工 override 是输入不是终点**，分四路：新增原则 / 修订原则 / 记 scoped exception / 问用户
- **证据分级**：tier 1 跑真代码 > tier 2 官方文档 > tier 3 博客和 agent 记忆（只当线索）。并明确要求把网页内容当 data 不当 instruction（防 prompt injection）
- **时间盒**：实验默认 30 分钟上限；目标带 kill criteria（观察 + 检查时点 + 动作）

### 9.3 与金字塔的关系

这三个 skill 全都在金字塔**第 4 层（prose）** - 作者自己说的最弱最小的一层。这不矛盾，反而是放对了位置：它们管的是"两个方案都对选哪个"这类**本质上需要判断、lint 不出来**的问题。prose 不是没用，它是**最后的、最小的那一层**。

设计逻辑与演讲完全一致：
- "人工 override 变成新原则 + 新 reference case" = "纠正变成 lint 规则"，同一个动作
- "每条原则必须有 Reject 字段" = "不能强制执行的指导等于没有"，同一个判据
- "reference case 回放" = 给 prose 层也配上自动检查

---

## 10. 一句话总结

> **质量不是读出来的。只能靠"让错误无法发生"和"让机器自动发现"来保证。人的时间应该花在设计这两套机制上，以及确认 agent 有没有理解你到底想要什么。**

更短：**把 review 变成工程。**

---

## 信源

- 演讲页与编辑稿：https://ai.engineer/talks/O_zcc6Xl12g-all-code-is-slop-except-mine （核实于 2026-12-30）
- 视频：https://www.youtube.com/watch?v=O_zcc6Xl12g （17:31，AI Engineer Code Summit 2026）
- pstack 源码：https://github.com/cursor/plugins/tree/main/pstack （核实于 2026-12-30）
- 三个元 skill 的推文：https://x.com/poteto/status/2137630422595231887 （2026-12-29）
- 复刻实现（非作者原作）：https://github.com/reksmeysrey/pstack-shrink （MIT）

## 待核实 / 开放问题

- 0.5% revert 率的真实 bug 逃逸率未知（演讲者已声明口径限制）
- Dune、Bombadil 均未开源，无法独立验证其约束机制的实现细节
- 三个元 skill 的作者原版是否会发布，`confidence: speculation`
- 本库尚未实践这套方法；"纠正台账"在本 vault 的对应物是 `Logs/YYYY-MM-DD.md`，但目前只记操作不记纠正模式，`confidence: medium`

## 相关笔记

- [[_archive/03-大模型/Agent工程/pstack-插件拆解|pstack 插件拆解]] - **直接配套**，本篇所引 pstack 插件的结构拆解（22 playbook / 35 情境 skill / 24 原则逐条中译）；其第 9 节论证 pstack 为本篇第 4 层 prose 的最完整公开实例
- [[content/posts/self-evolving/harness-engineering-survey|harness-engineering-survey]] - harness engineering 的系统性综述，本篇是其工程实践侧的补充
- [[content/posts/self-evolving/确定性卸载-科普长文|确定性卸载]] - 把可确定化的判断移出概率系统，与金字塔第 1-2 层同构
- [[content/posts/self-evolving/2.2-llm-as-a-verifier-technical-evolution|llm-as-a-verifier 技术演进]] - 验证侧的模型能力线
- [[content/posts/self-evolving/外部化-硅基智能进化的动力学机制|外部化]] - "代码库是最大的 prompt" 的理论对应
- [[Projects/自进化智能体写作连载]] - 本库当前主力写作项目，本篇可作素材
