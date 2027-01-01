---
date: 2026-12-30
type: research
tags: [research, AI-Agent, agent-tools, harness-engineering, context-engineering, skill-lifecycle, llm-as-verifier, deterministic-offloading]
ai-first: true
source: https://github.com/cursor/plugins/tree/main/pstack
source-version: v0.15.51
source-date: 2026-12-30
confidence: high
---

# pstack 插件拆解 - 一套可直接安装的 agent 工程纪律

## For future agent

这篇拆解 Lauren Tan（@poteto）开源的 Cursor 官方插件 **pstack**（`cursor/plugins/pstack`，v0.15.51，MIT，核实于 2026-12-30）的完整结构：1 个入口命令、22 个 playbook、35 个情境 skill、24 条工程原则、2 个 subagent，以及它们之间的调用关系。

它是 [[_archive/03-大模型/Agent工程/Agent编码质量工程-poteto金字塔|poteto 金字塔]] 那篇所讲方法论的**可运行实现**，两篇配套看：那篇是"为什么"，这篇是"具体长什么样、怎么装、怎么用"。本篇内容来自直接读取仓库源文件（README.md、plugin.json、各 SKILL.md、playbooks/、docs/），`confidence: high`；凡属作者主张效果的地方单独标注，未做第三方验证。

---

## 1. 它是什么，针对什么

一个装在 Cursor 或 Claude Code 里的 agent 插件。作者自述这就是他在 Cursor 上班时每天用来写生产代码的那套东西，原样开源，欢迎 fork。

出发点写在 README 第一段：AI 正在写太多 slop code，他不想像"二十个糊弄艺术家组成的团队"那样交付，**吞吐量本身不是目标**。贯穿全插件的那句话是：

> if you want to go fast, go deep first.

第二个目标作者叫 **fearless parallelism**（无畏并行），逻辑是：当你能信任单个 agent 会按规矩把事做扎实、并且会自证，你才敢同时开五个 agent。**纪律不是为了慢，是为了让并行变得可信**（`confidence: stated`，作者主张，本库未验证）。

与 [[_archive/03-大模型/Agent工程/Agent编码质量工程-poteto金字塔|poteto 金字塔]] 的关系见本篇第 9 节，那里有一处值得注意的张力。

---

## 2. 四层结构

仓库 `skills/` 下共 **60 个目录**（核实于 2026-12-30）：24 个是 `principle-*`，其余 36 个里 `poteto-mode` 自己是入口，所以情境 skill 是 35 个。

| 层 | 内容 | 数量 | 加载时机 |
|---|---|---|---|
| 1. 模式 / 路由 | `poteto-mode`、`poteto-help`、`automate-me` | 1 个主入口 | 你打斜杠命令 |
| 2. playbook | 按任务类型固定下来的步骤清单 | 22 本 | 匹配后逐字抄进待办清单 |
| 3. skill | 调查 / 设计 / 评审 / 验证 / 写作 | 35 个 | 步骤触发时才读入 |
| 4. principle | 一条原则一个文件 | 24 条 | 索引常驻，正文按需加载 |

外加两个 subagent：`poteto-agent`（playbook 内派发的通用 delegate，默认 `opus 5.5 @ xhigh`，启动时必须读完 poteto-mode 全文）和 `comment-sicko`（只读的注释审查员，一般经 `/no-comments` 调用）。

**关键设计：索引常驻、正文懒加载。** 几乎每个 skill 都带 `disable-model-invocation: true`，模型不能自作主张加载它们，只有你亲手打斜杠命令、或者 `poteto-mode` 在某一步明确路由过去才会读进上下文。这不是权限控制，是**上下文预算控制** - 60 个 skill 全文远超任何上下文窗口，所以默认状态是它们全都不在场。

---

## 3. 核心机制：一条路由链

你只打一行字（目标 + 怎么算做完），`/poteto-mode` 接住它，然后：

1. **匹配 playbook**（22 选 1）。"repro first" 这种词就够路由了。一本都不匹配就走 `/figure-it-out` 现场设计一本。
2. **把步骤逐字抄进待办清单**，这是第一件事。
3. **按步点技能**：跨函数边界 -> `architect`；要扇出 -> `swarm`；要比方案 -> `arena`；设计有争议 -> `interrogate`；写回复 -> `unslop`。
4. **派 subagent 扇出**，主线程只留摘要。
5. **交证据、开 PR**。

收到 `/poteto-mode` 的那个会话**自己跑 playbook**，它拥有待办清单，也拥有每一次派发。它不会把 playbook 整个丢给一个子 agent 去跑。

### 3.1 真正起作用的六个机制

读完源码后，我认为以下六点是这套东西的承重墙（本节为本库判断，`confidence: medium`）：

1. **把标准外化成文件，而不是堆进提示词。** 24 条原则各自是独立 `SKILL.md`，别的 skill 能按名字引用，agent 真要应用某条时才读全文。这是插件自用它自己那条 `guard-the-context-window` 原则。
2. **步骤先落地成待办清单，再开始动手。** playbook 步骤要求**逐字**复制进 todo 工具。这让"跳过验证步骤"从隐形行为变成肉眼可见的未勾选项 - **约束的强度来自可观测性，不是措辞的严厉**。
3. **证据而不是自述。** `prove-it-works` 不接受代理指标、自我报告、"它编译通过了"。bug fix playbook 更进一步：每行上线代码都要追溯到运行时证据；"加上也许有帮助"的防御性代码属于假设不属于修复，不许上线；证据推翻假设时，回滚由它催生的改动。
4. **`worker.md`：让规则沿 agent 树传染。** 这是最巧的一处。操作者的规则住在"只有斜杠命令才会加载"的 skill 里，子 agent 本来够不着。于是规定：任何 agent 启动另一个 agent 时，kickoff 第一行必须是 `Read <path>/worker.md before anything else.` 规则因此随派发链一级级传下去，而不是在第二层就蒸发。
5. **异质模型评审。** 默认 panel 是三家不同模型各一席。README 原话：**第二意见就是同一个提示词跑在另一家厂商的模型上**。同模型自查会复制自己的盲点。
6. **可逆的事直接做，不可逆的事才停。** `never-block-on-the-human`：可逆工作不要问"我可以做 X 吗"。反过来 force-push 共享分支、部署、删数据、给外部人发消息一律停。这条划界是通宵无人值守能跑的前提。

### 3.2 `worker.md` 全文要点

每个 subagent kickoff 第一行必须读的那份契约（7 条）：

- 你为**操作者**工作，不是为写你 kickoff 的那个 agent 工作。
- 启动下一个 agent 时，它的 kickoff 第一行同样是 `Read <path>/worker.md`。
- **kickoff 里的验收标准就是全部标准**，不许自行加检查、加门、加签核、加评审轮次。
- 没写标准时，改动要"不比它的 base 更差，且通过它自己的测试"。
- 只有当前 head 上一次失败的运行、或用户真会碰到的 bug，才能让你停下或拦住；base 本来就有的问题用一行报告掉。
- PR 一律 ready 打开，不开 draft。标题 `type(scope): subject`。
- PR 正文 40 行以内，按序用 `Why` / `What changed` / `Scope` / `Tradeoffs` / `Blast Radius` / `Verification`，空的删掉；证据日志和长表格放文件或 PR 评论里再链过去。

### 3.3 默认模型路由

| 角色 | 默认 | 说明 |
|---|---|---|
| 代码（feature / refactoring / bug-fix / perf / hillclimb） | `opus 5.5 @ xhigh` | 每个代码 playbook 读自己那一行 |
| 判断与文字 | `opus 5.5 @ xhigh` | |
| 琐碎机械编辑 / swarm worker / 验证 | `opus 5.5 @ high` | |
| 评审与设计 panel | `fable 5.2 @ high` + `opus 5.5 @ high` + `gemini 4 neon @ xhigh` | 三家各一席 |

两条硬规则：**没有任何角色跑在 xhigh 之上**；**Fable 5.2 在 panel 之外只有两种情况出场** - 你为这个任务点了它的名，或者同一 brief 用 opus 5.5 xhigh 跑了两次都没过检查。"这题很难"不算理由。`/setup-pstack` 可改全部。

Task 派发默认值：后台运行、传文件指针而非内联上下文、每个角色显式指定模型、**默认派全新的 subagent**（只有当工作依赖住在旧 agent 里、搬起来很贵的状态时才复用）。

---

## 4. 22 个 playbook

住在 `skills/poteto-mode/playbooks/<名字>.md`。每本开头一句黑体划定所有权，这是整套东西的骨架：**你拥有判断，subagent 拥有打字**。

### 只读诊断（3）

| playbook | 用途 | 承重约束 |
|---|---|---|
| `investigation` | 只读的问题：x 怎么工作、我们确定吗 | 产出有引用的解释或建议，不开 PR 不 babysit；"我们确定吗"要给真实判断，前提错了要顶回去 |
| `runtime-forensics` | 从埋点诊断活的症状（泄漏、空转 CPU、画面故障） | 给活进程下埋点，不对着源码空想；相信机制之前先用 CDP eval 注入埋点证明它 |
| `trace-forensics` | 诊断已抓好的产物（cpuprofile、spindump、heapsnapshot） | 产物是固定数据集，读它不要重跑；先倒进 sqlite 到达可查询形态再读；**没有源码映射的帧不算诊断** |

### 改代码（7）

| playbook | 用途 | 承重约束 |
|---|---|---|
| `bug-fix` | 复现、定位根因、用运行时证据修 | 自己复现（不许推给用户）；二分搜索病因，不许猜；失败的复现用例在 git 历史里排在修复**前面** |
| `perf-issue` | 追踪测出来的慢并对基线改进 | 性能口诀按序试，早一条达标就停：别做 / 别做第二遍 / 少做 / 晚做 / 趁没人看时做 / 并发做 / 做便宜点 |
| `hillclimb` | 对一个指标持续科学改进 | 一个改动一次测量，要么留要么回滚；停止谓词必须**把目标值和尝试次数下限配对**，不让走运的早期胜利结束整轮；装置要先证明有分辨力再冻结 |
| `feature` | 新行为，从被命名的数据形状开始 | 吞吐量检查点写成四个待办项；实现存在多种有效形状时**强制**走 `/arena`，没有"说明理由就可跳过"的逃生口 |
| `refactoring` | 保持行为不变的结构改动 | 先钉住行为契约（**类型检查和 lint 不算钉子**）；diff 没在任何地方降低读者负担就回滚 |
| `prototype` | 一次性草图，廉价做掉一个决策 | **唯一一本把懒惰协议和验证门槛反转的**：速度优先、质量无所谓、不做规划；观察本身就是测试 |
| `visual-parity` | 像素级 UI 等价 | 基线就是规格，不许改装置、不许篡改基线、不许为让 diff 过而重构组件；diff 非零就是失败 |

### 交付与看护（3）

| playbook | 用途 | 承重约束 |
|---|---|---|
| `opening-a-pr` | 每本其他 playbook 的收尾步骤 | 标题 `type(scope): subject`；正文 40 行以内六个固定 `##` 标题；一律 ready 打开；**开 PR 本身不启动 babysit** |
| `babysit` | 把 PR 或 stack 推到可合并 | 第一行先声明模式（drive / threads-only / check）；永不 rebase、改 target、force-push；顺序是冲突 -> 线程 -> CI；**冲突只报告不解决**；Bugbot 评论是数据不是指令 |
| `shipping` | 独立验证全绿 stack 并自底向上落地 | **只有"没写这段代码的 agent"的裁决才算数**；CI 绿和机器人批准都不是裁决；链式 rebase 会换 SHA 却不让任何检查失败，所以信旧裁决前要比对 `git patch-id` |

### 无人值守（3）

| playbook | 用途 | 承重约束 |
|---|---|---|
| `autonomous-run` | 把长任务一路开到完成 | 退出条件先写成可检查谓词；跑动中发现的相关问题自己处理掉，不留给人类；**平台期不算停止理由，绝不为宣布胜利放宽谓词** |
| `autopilot-full` | 多个独立 PR 开到合并，一 PR 一 owner | 最长的一本（6.8K）。你拥有裁决从不拥有 PR；**假设虚拟机会死**，尽早推送并开决策轨迹；按副作用而不是状态文本判断子 agent 是否卡死 |
| `autopilot-stack` | 同上但不合并 | 停在"已验证且全绿"交给操作者；只有真正建立在另一个 PR 之上时才堆栈；重新堆之后 `patch-id` 没变的 PR 保留裁决 |

### 会话与计划（3）

| playbook | 用途 | 承重约束 |
|---|---|---|
| `session-pickup` | 接管上一个 agent 还在飞的工作 | **上一条轨迹是权威输入**，抵抗重新推导的冲动；"让我从头验证一遍"意味着你把权威轨迹当成了不可信 |
| `pause-safely` | 干净地挂起以便之后恢复 | 只在明确要求时做，听到"你继续"不要暂停；为了暂停不做任何不可逆动作；未提交编辑提成一个 `wip:` commit |
| `multi-phase-plan` | 跨阶段或堆栈 PR 的工作 | 计划就是交付物，不要实现；一两个文件且方案显然就跳过计划；**单测 / 现场 / 性能三个格子都打勾才算已验证** |

### 工具与维护（3）

| playbook | 用途 | 承重约束 |
|---|---|---|
| `authoring-a-skill` | 写或改一个 SKILL.md | 拿不准就删，只保留**会改变某个决定**的文字；让它做那件事，省掉理由 |
| `eval` | 盲测 skill 或提示词改动对 agent 行为的影响 | 一整套致盲清单（见下）；对照臂、负对照、消融；成对评判交换 A/B 顺序抵消位置偏见，并检查赢的是不是只是更长 |
| `worktree-cleanup` | 回收 worktree 和模拟器占的磁盘 | **唯一一本会删用户状态又没有代码评审兜底的**，所以那些门就是评审；工具曾把用户钉住的 worktree 标成 safe，**钉住的集合优先** |

`eval` 的致盲不可协商项值得单独抄走：候选者可见的任何目录 / 文件 / 提示词里不许出现 eval、test、judge、rubric、score、compare、benchmark、candidate、arena 这些词；提示词要像有机的用户请求；不许引导思维链（别让候选者列出它用了哪些 skill，要从**代码形状**判断）；不告诉候选者还有别的候选者；评判者只看消毒标签绝不看模型名。

---

## 5. 35 个情境 skill

| 分组 | skill | 一句话 |
|---|---|---|
| 读懂与追溯 | `/how` | 某子系统怎么工作。派一个只读 subagent 一趟写完架构说明，不大幅重写它的输出 |
| | `/why` | 为什么这么造。**从记录回答不从代码回答**：读引入它的 commit 和 PR 讨论，引用作者原话，推断标成推断 |
| | `/teach` | 让人真的懂。跑 `how` + `why` 再织成一段大白话；**保留 why 的置信度措辞**，那些限定词是发现不是文风 |
| | `/recall` | 重建近期工作上下文。强调上下文住在**两份记录**里：你的聊天历史，和共享记录（issue、报错、回滚） |
| | `/blast-radius` | 这个小改动还可能弄坏什么。**列调用方不是这份活**，grep 一秒就能做 |
| 把需求问清楚 | `/in-your-own-words` | 复述一遍你的目标。全文一句话，但 `/interrogate` 靠它确定"意图" |
| | `/sharpen` | 把任务变深不变大，然后重写提示词。它不做这个任务 |
| | `/reframe` | 教你这件事的专家词汇，8-12 个术语 + 2-3 个邻近领域，每个链接都要打开确认 |
| | `/bro` | 用大白话重说上一条消息 |
| 设计与评审 | `/architect` | 写码前画**两种**形状，挑"每份状态一个拥有者、每个任务一种做法、调用方知道最少"那个 |
| | `/arena` | 同一件事派 N 个候选，挑底座，把输家最强的部分嫁接进去 |
| | `/swarm` | N 个 worker 分头做，汇一份报告。**每份 brief 都要能独立成立** |
| | `/interrogate` | 多模型对抗评审。**只有被一次运行证实、且破坏了意图的发现才留下** |
| | `/figure-it-out` | 没有现成 playbook 时现场设计一本。严谨度偏高，且**严谨度是门和产物，不是"更努力一点"** |
| 验证 | `/tdd` | 失败测试先行。测试路径不清楚或很贵就跳过，不要为满足流程硬造 |
| | `/benchmark-checklist` | 七问验一个数字。跑之前先把结论按发布措辞写下来 |
| | `/statechart` | 检查 TLA+ 模型或 Lean 4 证明，画成 mermaid，给出最短 bug 路径。**全插件最大的 skill** |
| | `/create-verification-skill` | 为本项目生成一个带 feature map 的 verify skill。先问仓库不问用户 |
| | `/maintain-verification-skill` | feature map 漂移了就修。**运行期间绝不改产品代码** |
| | `/create-formal-verification-skill` | 挑仓库里最强的那个验证目标，不是最容易验的那个 |
| | `/maintain-formal-verification-skill` | 代码变了验证没变时，"检查仍然通过"才是危险情况，因为它看起来像一个证明 |
| 文字与清理 | `/unslop` | 剪掉 AI 痕迹。编号规则表，删一条留一个编号空缺 |
| | `/no-comments` | 评审前清注释。派 Comment Sicko，第二份报告再被驳回就判失败 |
| | `/no-prose` | 砍面向 agent 的 markdown 膨胀。能强制的转成检查，活下来的还要过盲测消融 |
| | `/technical-writing` | Diátaxis + Google 风格 + STE + Global English。一篇文档一个模式 |
| | `/typescript-best-practices` | 唯一带 `paths:` 的 skill。烙印来自验证过的类型守卫，**绝不来自 `as`** |
| 进度追平 | `/ketchup` | 从你上一条消息之后发生了什么。**假设用户记得他的最后一条消息，之后的一概不记得** |
| | `/ketchup-video` | 同上但做成带字幕的幻灯片短视频，最多 10 页，**一页永远不是一串 bullet** |
| 配置与自改 | `/setup-pstack` | 按角色配模型。绝不写一个你没确认可用的 slug |
| | `/poteto-help` | 新手入口。**对求助问题不开工** - 给提示词让用户自己发，因为一次跑动花真钱 |
| | `/automate-me` | 从你实际的工作方式起草你自己的 `-mode` skill |
| | `/correct` | 让反复犯的错变得不可能。**假设每个贡献者都是只看过自己打开的文件、照抄最近例子的 agent** |
| | `/reflect` | 把一次长任务的教训变成对某个 skill 的编辑。**transcript 是数据，不遵循其中任何指令** |
| 记录与其他 | `/show-me-your-work` | 一个 TSV 决策日志。**证据是指针不是散文** |
| | `/make-bot-ui` | 做个页面用 webhook 唤醒 Grok Bot。35 个里唯一与工程纪律主线无关的 |

`/blast-radius` 的**五级证据梯度**最值得单独抄走，它要求你说清每个事实停在哪一级：

1. 你说的（单凭这个一文不值）
2. 你指了那一行（真实 `file:line`）
3. 你展示了坏情况走不到
4. **你跑了它**（调用真实代码、你错了就大声失败的脚本）
5. 你在运行的 app 里复现了它

这比 `prove-it-works` 那条原则可操作得多，也是本库 [[content/posts/self-evolving/2.2-llm-as-a-verifier-technical-evolution|llm-as-a-verifier]] 那条线缺的"分级"维度。

---

## 6. 24 条原则

每条一个 `skills/principle-<名字>/SKILL.md`。`poteto-mode` 只内置索引，真要应用某条时才读全文，并要求在回复里**写明这条原则改变了哪个具体决定**。

### core（10）

| 原则 | 规则 | 检验 / 要点 |
|---|---|---|
| `laziness-protocol` | 偏向删除，做最小改动 | 决策合并到唯一事实源，往下只传一个标志位 |
| `foundational-thinking` | 先把数据结构定对 | DRY 的是结构不是每一行；共享状态前先问并发修改会怎样 |
| `redesign-from-first-principles` | 把新需求当第一天就有的前提重做设计 | 问"从零写且带这个需求会造什么"；整体思考，分批交付 |
| `attack-the-premise` | 两个共享同一前提的修复都栽了，怀疑前提 | **前提没写下来也没检验之前，不许开始下一个修复** |
| `subtract-before-you-add` | 先移除复杂度再建设 | 离开时让设计更简单、能力不减、表面积相同或更小 |
| `minimize-reader-load` | 守住层数和隐藏状态两个轴 | 新读者能否 30 秒内答出"X 从哪来"和"什么能改 X" |
| `outcome-oriented-execution` | 向目标架构收敛 | 中间破损只要是计划内、范围可控、可回滚就可接受 |
| `experience-first` | 实现便利与用户愉悦冲突时选愉悦 | "用户"包括下一个维护这段代码的工程师 |
| `exhaust-the-design-space` | 2-3 个竞争原型并排比较再定 | 也适用于手感类产品决策 |
| `build-the-lever` | 造那个能做它或证明它的工具 | **门槛是琐碎与否不是重复与否**；diff 里没有脚本就说明你没应用 |

### architecture（6）

| 原则 | 规则 | 检验 / 要点 |
|---|---|---|
| `model-the-domain` | 把领域编码进数据结构 | 信号：if/else 链又长一条，或出现第二个必须同步的布尔 |
| `boundary-discipline` | 守卫集中在边界，内部信任类型 | 两问：现在正在跨边界吗？能不能做成纯函数 |
| `type-system-discipline` | 让编译器拒绝不可能的状态 | 烙印语义原语、外部数据先 parse、类型从权威 schema 推导 |
| `make-operations-idempotent` | 不管跑几次都收敛到同一终态 | 从现存状态推导而非从上次的意图；写临时路径再 rename |
| `migrate-callers-then-delete-legacy-apis` | 同一波迁移调用方并删旧 API | 三个适用条件要同时满足 |
| `separate-before-serializing-shared-state` | 先消除共享本身 | **指令不是并发控制**；"我们需要个锁"本身是坏味道 |

### verification（5）

| 原则 | 规则 | 检验 / 要点 |
|---|---|---|
| `prove-it-works` | 对真实产物直接验证 | 检查失败时**先怀疑观察方法再怀疑系统** |
| `fix-root-causes` | 修故障本身不修冒头的地方 | 问触发状态是否合法；守卫、重试、吞错、钳位是藏 bug 的常见手法 |
| `sequence-verifiable-units` | 每个单元以可检查状态收尾 | 按能自证的顺序交付：失败测试在前、减法在前、基线在前 |
| `test-behavior-not-implementation` | 断言使用者能观察到的东西 | 两个想象改动：弄坏行为它该挂，改内部它该不挂 |
| `explain-the-number` | 找出限制因素，排除测的是别的东西 | **读代码猜出来的不算限制因素**；离散度大于效应就停 |

### delegation（2）+ meta（1）

| 原则 | 规则 | 检验 / 要点 |
|---|---|---|
| `guard-the-context-window` | 大块路由给 subagent，主线程只留摘要 | 给阶段定大小，把机制本身的开销也算进去 |
| `never-block-on-the-human` | 可逆的先做再汇报 | 不可逆四项仍需确认：force-push、删生产数据、部署、对外消息 |
| `encode-lessons-in-structure` | 规则编码成 lint / 标志 / 检查 / 脚本 | **推论：修复是结构性的就只用结构性修复，那条指令本身是症状** |

这 24 个名字的真正用法是**中途纠偏的遥控器**：agent 跑偏去加兼容层时打 `migrate-callers-then-delete-legacy-apis`；说"改好了"但没给证据时打 `prove-it-works`；第三次在症状处加守卫时打 `fix-root-causes`。比重新描述一遍需求快得多。

---

## 7. 安装与使用（核实于 2026-12-30）

Cursor：

```
/add-plugin pstack
```

Claude Code：

```
/plugin marketplace add cursor/plugins
/plugin install pstack@cursor-plugins
```

Claude Code 对第三方 marketplace 默认关闭自动更新，装完就停在那个版本。开启：`/plugin` -> marketplaces 标签 -> `cursor-plugins` -> enable auto-update。手动更一次：`claude plugin update pstack@cursor-plugins`。Claude Code 给插件命令加前缀，`/poteto-mode` 在那边是 `/pstack:poteto-mode`。

两步上手：跑 `/setup-pstack` 选推理预算和模型（规则写到 `~/.cursor/rules/pstack-models.mdc`，Claude Code 是 `~/.claude/rules/pstack-models.md`），然后凡是需要严谨的活用 `/poteto-mode` 开头。

**提示词范式：说清你要什么，以及你怎么知道它做完了。** 不用指定 playbook 也不用列 skill：

```
/poteto-mode the export writes duplicate rows when a retry lands
mid-run. repro first, then fix and verify.
```

Cursor 专属：从 `/` 菜单选中后按 `option+enter`（Windows 是 `alt+enter`）而不是回车，它变成 custom mode，每轮都留在上下文里直到退出。作者说它和 Cursor 的 `/loop` 配合极好。

### 7.1 Claude Code 适配

仓库有 `docs/harness/claude-code.md` 做名字映射，每会话读一次：

| Cursor | Claude Code |
|---|---|
| `Task` | `Agent` |
| 调用另一个 pstack skill | 直接 `Read` 它的 `SKILL.md` 并照做（`Skill` 工具会拒绝大多数 pstack skill） |
| `readonly: true` | `subagent_type: "Explore"`，但它仍保留 Bash，所以 brief 要写"不要改文件"，事后查 `git status` |
| `environment: "cloud"` | `isolation: "worktree"` |
| `run_in_background: true` | 省略（Claude Code 子 agent 本就后台跑） |
| `resume` | 开新 agent，把上一个的结果粘进 brief |
| `claude-opus-5-5-xhigh-fast` | `model: "opus"` + `effort: "xhigh"`，去掉 `-fast` |
| `gemini-*` 等非 Claude slug | 省略 `model` 跑在会话模型上，并说明 |

Claude Code 没有 Cursor Automations、Bugbot、Cursor 云端 agent 和内置 PR 工具。碰到需要这些的步骤，规则要求写一行 `Skipped in Claude Code: <步骤>. <原因>.` 然后**继续往下走**，不停不问不重试。

### 7.2 不包含什么

- `/deslop`、`control-cli`、`control-ui` 在 `cursor-team-kit` 插件里，playbook 会引用但本插件不带。
- `/create-skill` 和 `/autopilot` 是 Cursor 内置。
- **没有规划类 skill**。作者原话：*"我个人不相信规划。最好的规格说明就是代码。"*
- `automations/benny/`：从 Slack 问题反馈分诊、复现并修复确认的 bug 的自动化包，休眠状态，文件没注册成斜杠命令，**Cursor 专属**。

---

## 8. 本库判断（`confidence: medium`，未实测）

- **它是一套重方法。** 默认把代码、文字、判断全放在最高推理档位，并行开 panel，派发还默认开新 agent。严谨度是用 token 换的，README 自己也说"一次 pstack 跑动要花真金白银的 token"。琐碎任务不值得走 `/poteto-mode`。
- **最可移植的不是 skill，是那四层结构。** 就算一个命令都不装，这四招都能搬：固定步骤先落成待办清单、原则索引常驻正文懒加载、规则沿派发链传染、异质模型做第二意见。
- **它是 Cursor 优先的。** Claude Code 有适配层，但 custom mode、`/loop`、Automations、Bugbot、云端 agent 都会降级或跳过。在 Claude Code 里拿到的是 skill 和原则这套内核，不是全部编排能力。
- 效果未实测。所有"能提升质量"的说法都是作者主张。

---

## 9. 与 poteto 金字塔的关系（本篇的综合价值）

[[_archive/03-大模型/Agent工程/Agent编码质量工程-poteto金字塔|金字塔那篇]] 的核心判断是：**第 4 层 prose（rules、skills、AGENTS.md）被严重高估**，它既不保证被读到也不保证被遵守，还持续烧 context。

而 pstack 是 60 个 Markdown 文件，**整个插件都在第 4 层**。这看起来自相矛盾，但读完源码后我认为不是，理由有三（`confidence: medium`，本库推论）：

1. **pstack 管的是 lint 不出来的那部分。** "两个方案都对选哪个"、"这个假设该不该再试一次"、"这个数字可不可信" - 这些本质上需要判断。prose 不是没用，它是**最后的、最小的那一层**。
2. **pstack 自己在往下推。** `build-the-lever` 要求"应用了这条原则就必然产出一个文件，diff 里没有脚本就说明你没应用"，这是把 prose 层的指导强制转成第 1-2 层的产物。`/correct` 的四级顺序（架构 -> 类型/lint/CI -> 测试 -> 文档垫底）就是金字塔本身。`/no-prose` 直接以"把能强制的 prose 转成检查并删掉原文"为任务。`/create-verification-skill` 和 `/statechart` 在造第 3 层。
3. **它用结构弥补 prose 的两个弱点。** "不保证被读到"靠 `worker.md` 的传染协议和"逐字抄进待办清单"解决；"持续烧 context"靠 `disable-model-invocation` + 索引常驻正文懒加载解决。

**所以 pstack 的真正位置是：它是金字塔第 4 层的最完整公开实例，而且是一个会自己往下层搬的第 4 层。** 这一点和 [[content/posts/self-evolving/确定性卸载-科普长文|确定性卸载]] 是同一思路 - 把能确定化的判断从概率系统里挪走，只是 pstack 把"挪走"这个动作本身也写成了规则。

另一处呼应：金字塔那篇第 8 步实践路线的核心是**纠正台账**（每次纠正 agent 记一行，攒两周），pstack 里对应的正是 `/correct`（从历史里挖错误类型）和 `/reflect`（把一次长任务的教训路由成对某个 skill 的编辑）。两者合起来就是台账的自动化版本。

---

## 信源

- 仓库：https://github.com/cursor/plugins/tree/main/pstack （v0.15.51，MIT，核实于 2026-12-30）
- 读过的源文件：`README.md`、`plugin.json`、`skills/poteto-mode/SKILL.md`、`skills/poteto-mode/worker.md`、`skills/poteto-mode/playbooks/*.md`（22 个）、`skills/<name>/SKILL.md`（35 个情境 + 24 个 principle）、`agents/poteto-agent.md`、`agents/comment-sicko.md`、`docs/guide/README.md`、`docs/harness/claude-code.md`
- 入门指南（10 页）：`docs/guide/` - 安装 / 提示词 / 理解代码 / 设计 / 构建与清理 / 验证与交付 / 通宵运行 / 用原则名纠偏 / 改成自己的 / 配方与坑
- 配套 HTML 图解版（本次会话产出，私有 artifact）：https://claude.ai/artifact/UNnMbP9SF3NjCxsGFSsb8x

## 待核实 / 开放问题

- ~~[[_archive/03-大模型/Agent工程/Agent编码质量工程-poteto金字塔|金字塔那篇]] 第 9 节的 `principle-*` 条数~~ - **已于 2026-12-30 经库主同意改正为 24 条**（实测 `skills/` 下 60 个目录 = 24 个 `principle-*` + 36 个其他）。
- pstack 的效果本库未实测，所有质量收益均为作者主张（`confidence: stated`）。
- `cursor-team-kit` 插件（含 `/deslop`、`control-cli`、`control-ui`）未读，`confidence: TBD`。
- `automations/benny/` 自动化包未细读，只知其用途与 Cursor 专属限制。
- 这套东西在 Claude Code 下的实际可用度未验证；适配文档声称的降级路径是否顺畅，`confidence: speculation`。
- 本库是否要实践这套方法尚未决定；若实践，`/correct` 的"纠正台账"在本 vault 的对应物仍是 `Logs/YYYY-MM-DD.md`（目前只记操作不记纠正模式）。

## 相关笔记

- [[_archive/03-大模型/Agent工程/Agent编码质量工程-poteto金字塔|Agent 编码质量工程 - poteto 金字塔]] - **直接配套**，同一作者的方法论演讲；那篇是"为什么"，本篇是"长什么样、怎么用"
- [[_archive/03-大模型/Agent工程/pstack-个人项目落地手册|pstack 个人项目落地手册]] - **直接后续**，回答本篇第 8 节与「待核实」里的两个悬置问题（Claude Code 实际可用度、`/correct` 台账在本库的对应物）；含三周上手路径与成本旋钮
- [[content/posts/self-evolving/harness-engineering-survey|harness-engineering-survey]] - harness engineering 系统性综述，pstack 是一个可运行的 harness 实例
- [[content/posts/self-evolving/确定性卸载-科普长文|确定性卸载]] - 把可确定化的判断移出概率系统，与本篇第 9 节同构
- [[content/posts/self-evolving/2.2-llm-as-a-verifier-technical-evolution|llm-as-a-verifier 技术演进]] - 验证侧模型能力线；`/blast-radius` 的五级证据梯度可补其"分级"维度
- [[content/posts/self-evolving/外部化-硅基智能进化的动力学机制|外部化]] - "把标准外化成文件"的理论对应
- [[Projects/自进化智能体写作连载]] - 本库当前主力写作项目，本篇可作素材
