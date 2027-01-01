---
date: 2027-01-01
type: practice
tags: [practice, AI-Agent, agent-tools, harness-engineering, skill-lifecycle, one-person-company, cost-control]
ai-first: true
source: https://github.com/backnotprop/pstack
source-version: v0.15.51
source-date: 2027-01-01
confidence: medium
---

# pstack 个人项目落地手册 - 装哪些、怎么上手、怎么沉淀

## For future agent

这是 Agent 工程三篇里的第三篇，**只回答"我这样一个人的项目要不要用、怎么用"**，不重复前两篇已经讲透的内容：

- [[_archive/03-大模型/Agent工程/Agent编码质量工程-poteto金字塔|poteto 金字塔]] - 为什么（方法论）
- [[_archive/03-大模型/Agent工程/pstack-插件拆解|pstack 插件拆解]] - 长什么样（结构，60 skill / 22 playbook / 24 principle 的逐条全表在那篇）
- 本篇 - 取舍与落地（装哪些、三周路径、成本旋钮、Claude Code 实际落差、经验沉淀闭环）

本篇是拆解篇第 8 节「本库判断」和「待核实」里两个悬置问题的回答：**在 Claude Code 下的实际可用度**、**`/correct` 纠正台账在本 vault 的对应物**。

新增的一手材料是 `docs/guide/` **十章入门指南全文**（拆解篇只列了章节标题）和 **standalone mirror `backnotprop/pstack`** 的 `MIRROR.md` / `SYNC-LOG.md` / `docs/harness/claude-code.md`。凡属作者主张效果处仍标注，本库仍未实测质量收益。

---

## 1. 最重要的一条：走 mirror，不走 Cursor marketplace

拆解篇给的是 `cursor/plugins` 路径。**对 Claude Code 用户，`backnotprop/pstack` 这个 mirror 是更优解**（核实于 2027-01-01）：

```bash
npx skills add backnotprop/pstack
```

CLI 会把全部 skill 列成可搜索列表让你勾选，再选目标 agent（支持 Claude Code / Codex / Pi / Cursor / OpenCode / Antigravity / Hermes）。**硬理由是它带了四个还没进上游的社区修复**，其中两个正好压在本库 2026-12-31 踩的那个坑上：

| mirror 修复 | 解决什么 |
|---|---|
| #32 / #33 模型名 harness 无关化 | 上游 `setup-pstack` 写 Cursor slug（`claude-opus-5-5-high-fast`），而 Claude Code 的 `Agent` 工具 `model` 是固定枚举（opus/sonnet/haiku/fable）+ 独立 `effort`，会被拒；mirror 改成写 `opus high` 这种形式。`poteto-agent` 也不再硬编码 Cursor 模型，没指定时跟随父 agent |
| #14 `no-comments` | 无法核实的外部约束注释（依赖、平台、协议）标记待审而不是直接删；单条审查被拒不再中断整轮 |
| #24 `watch-pr` | fork 来的 PR 不再进入监听栈（fork 的评论不污染 agent 上下文），并在打印前剥掉 review 路径/作者/评论里的控制字符 |
| worktree 审计 | `rg` 缺失或路径含 `+` 等正则字符时，不再把在用的 worktree 误判成 `safe` |

`SYNC-LOG.md` 显示 mirror 维护者**几乎每天**对一次上游，没变更也留一条记录 —— 这个维护节奏本身是个正面信号（`confidence: high`，直接读日志）。

走 Cursor marketplace 的代价：拿不到上述修复，且 Claude Code 对第三方 marketplace 默认关自动更新。

---

## 2. 装哪些：个人项目的取舍

pstack 默认面向大仓库 + CI + stacked PR + 多 agent 并行。**原样照搬到个人项目，等于为用不上的仪式付 token**。

**先装（投入产出比最高的一档）**

| skill | 为什么对个人项目成立 |
|---|---|
| `poteto-mode` + 全部 `principle-*` | 入口与纠偏词汇表；缺 principle 会退化成空路由 |
| `how` / `why` | 读懂旧代码与旧决策。`why` 从 commit 与 PR 记录答，不从代码猜，答不出就说"没人写下来过"也是答案 |
| `interrogate` | 小改动不放心时的唯一必需品：多模型对抗，**只保留重跑能复现的发现**，还会列出被丢弃的和丢弃理由 |
| `create-verification-skill` | guide 原话：本指南里回报最高的一项 |
| `correct` / `reflect` | 经验沉淀闭环，见第 5 节 |
| `unslop` / `no-comments` | 清 AI 腔和废注释，立竿见影 |

**明确跳过**：`autopilot-full` / `autopilot-stack` / `shipping` / `babysit`（都要 PR 队列和 CI）、`benny` 自动化包（Cursor Automations 专属）、`make-bot-ui`（Grok Bot 专属）、`statechart` 与两个 formal-verification（除非真有并发 / 重试 / 状态机 / 解析器）。

**依赖关系**（mirror README 明示，装的时候别漏）：`architect` 要带 `arena`；`blast-radius` 要带 `arena`+`how`+`why`+`unslop`；`ketchup` 要带 `bro`；`teach` 要带 `how`+`why`；`no-prose` 要带 `poteto-mode`+`principle-encode-lessons-in-structure`；`poteto-mode` 要带全部 `principle-*`。

---

## 3. 三周上手路径

**Day 0 - 只做两件事。** 跑 `/pstack:setup-pstack` 选 `medium` 预算（默认 `large` 是 Opus + xhigh，个人项目烧不起），**然后必须开新会话**（规则只对新 session 生效）。接着拿一个真实但小的任务跑一次 `/pstack:poteto-mode`，盯 todo list 看它抄进来的 playbook 步骤。

**第 1 周 - 只练提示词。** 一个好 prompt 最多五件事，每件一句话：

1. **目标** - 哪里不对，或你要什么
2. **完成条件** - 必须能判定通过/失败。"做得更好些""干一小时"都不算
3. **你要看的证据** - 真实命令输出 / 流程录像 / 存进去的值 / 前后对比数字
4. **你已知的线索** - 症状、复现步骤、一行日志、一个链接
5. **真实约束** - "先复现""先别改代码""零行为变化""改之前先让我看"

五件齐全的范例：

```text
/pstack:poteto-mode csv 导出从昨天部署后掉最后一行。失败 job id 4812。
先复现再修。done 的标准是 6 万行 fixture 每行都导出。给我看修前修后的行数。
```

两样**别写进去**：**怎么做**（留出它找到更好路径的空间）、**你对病因的猜测**（会把搜索范围锁死在你指的地方 —— 让它先复述问题，再给你的 hunch）。

报告很噪的时候，把复述本身当第一步：`读这个 thread，用你自己的话把底层问题讲一遍，先别改代码`。误读会出现在复述里，纠正一次只花一条消息，而不是一个错修。只要复述不要 playbook，用 `/in-your-own-words`；不确定 prompt 瞄得对不对，先用 `/sharpen` 重写（它只改 prompt 不干活）；连自己要什么都说不清，用 `/reframe`。

**第 2 周 - 建 verification skill。** 这是"敢不敢并行"的分水岭。`/create-verification-skill` 访谈你的**仓库**而不是访谈你，产出 `.claude/skills/verify-<app>/`，含精确的 Launch / Doctor / Drive / Evidence / Cleanup 段和 `features/` 特性图，**交付前自己端到端验证一遍**（启动、体检、驱动一个特性、采证、清理、确认证据在清理后仍在）。这一步要是失败，别用它的产物。

> **本库的现成优势**：`scripts/vault_drift.py` 已经在做同一件事 —— 跑真实 Hugo 构建（输出到临时目录、不碰 `public/`）、核对最近一次 Pages 部署、把可重算的结论自动 apply、不可重算的归 `ask`、且不存基线所以自己不会漂移。这正是 `build-the-lever` + `prove-it-works` + `encode-lessons-in-structure` 三条原则的实现。本库的 verify skill 不必从零造，**把它包一层写清五个段即可**（`confidence: medium`，本库推论，未实施）。

**第 3 周 - 才开始放手跑。** guide 给了四个前置条件，四条全满足才行：

1. 你亲手做过一次这类任务，或看着 agent 做过，所以知道"好"长什么样
2. agent 拿得到你自己会用的工具和信号（verification skill、profiler、日志）
3. 每个阶段都能证明自己的工作，**并且能在不达标时叫停整条线**
4. 你读过几份 transcript，并把重复出现的失败变成了工具、skill 或检查

四条不全，就盯着跑。**不信任的循环只是更快地生产没人检查的工作，而且每轮都在复利。**

---

## 4. Claude Code 下的实际落差（回答拆解篇的悬置问题）

拆解篇 7.1 给了名字映射表。补三条实际影响判断的：

**(1) cross-judge 在 Claude Code 下近乎失效。** 本库 2026-12-31 已实测确认：`Agent` 工具的 `model` 是固定枚举，没有口子路由到 OpenAI / Gemini；`gemini-4-neon` 席位只能降级成 `inherit-parent`，而 `inherit-parent` 永不担任 judge，Fable 与 Opus 又同属一家。结论：**`/arena` 的"异厂商只读裁判"这一层在 Claude Code 下拿不到**，coordinator 会跳过 judge 自己挑基底。这不是配置问题是 harness 问题，硬写 `gpt-*` slug 只会让席位静默退回 Claude —— 规则文件声称厂商多样性而实际没有，比干脆没有更糟（`confidence: high`，见 [[Logs/2026-12-31]]）。

**(2) 降级是静默且有规定动作的。** 适配文档要求：碰到需要 Cursor Automations / Bugbot / Cursor 云 agent 的步骤，在回复里写一行 `Skipped in Claude Code: <步骤>. <原因>.` 然后**继续往下走，不停、不问、不重试**；后续步骤需要被跳过那步的产物（URL、key）时留占位符并点名。所以**看到这行不是出错，是按规矩降级**。

**(3) 拿不到的编排能力清单**：custom mode（`option+enter` 常驻）、`/loop`、Automations、Bugbot、Cursor 云 agent、`/deslop` 与 `control-ui` / `control-cli`（在 `cursor-team-kit`，不在 pstack）、`/create-skill`。`environment: "cloud"` 映射成 `isolation: "worktree"`。

**净评估**（`confidence: medium`）：在 Claude Code 里拿到的是**纪律内核**（skill + principle + playbook 步骤），拿不到的是**编排外壳**（常驻模式、定时/事件触发、异厂商裁判）。对个人项目，内核才是价值所在，外壳本来也用不上 —— 所以落差可接受。

---

## 5. 经验沉淀闭环（回答"纠正台账在本 vault 的对应物"）

pstack 给的不是建议，是一个**按修复层级排序**的分工。层级本身比工具更值得记住：

1. **用架构或更好的数据结构让错误不可能发生**
2. **用类型、lint、CI 挡住** —— 报错信息直接说怎么改
3. **用测试抓住**
4. **写成文档或 agent 规则** —— **排最后**，因为 agent 跳过规则时什么都不会失败

人工 review **不在列表里**。guide 原话：*一个必须在每个 PR 上抓同一个错误的 reviewer，正是这件事要解决的问题。*

对应工具与触发时机：

| 工具 | 什么时候跑 | 机制要点 |
|---|---|---|
| `/reflect` | 一次任务刚结束 | 读 transcript，只留会改变未来 agent 行为的教训，分 Accepted / Rejected / Backlog 等你批。**一次怪异的 session 是轶事，不是规律** |
| `/correct` | 同一个错误纠正过**两次** | 挖 commit、revert、review 评论，归类成"错误类"（一类要发生过两次才算），在**最高可行层级**各修一个 commit，并**证明新检查能在真实的历史错误上失败**；还维护一张规则↔执行者配对表，没有东西执行的规则会暴露成重复项 |
| `/no-prose` | 定期 | 审计 agent 面向的 markdown（`CLAUDE.md`、`.claude/rules/**`、skills），能机械执行的转成代码，已被检查覆盖的删掉，**剩下的跑 3 臂盲测消融，没过预注册 prune 线的也删** |
| `/automate-me` | 跑过几十个任务后 | 挖你的历史 transcript 找重复偏好，问你哪些真的是你，生成 `<你的名字>-mode`，底层仍走 pstack |
| Eval playbook | 改了 skill 之后 | 见下 |

**`/reflect` 与 `/correct` 的分工**：前者从一次 session 改进 skill，后者改 repo 让某类错误回不来。

**Eval playbook 整个是围绕观察者效应设计的**（这条单独值得记）：候选 agent 拿到的是看起来很自然的任务、在脱敏目录里、永远不出现 "eval" 或 "candidate" 字样、彼此不知道对方存在；一个 judge 用中性标签给所有输出打分；**是否遵循指令链是看它实际读了哪些文件，不看它自己声称的**。理由是"从一次糟糕 session 写出来的修复倾向于过拟合那次 session，改多了 skill 会漂移"。

### 本 vault 的对应物

拆解篇留的问题是"`/correct` 的纠正台账在本库对应什么"。答案（`confidence: medium`，本库推论）：

- **第 4 层已经有了，而且偏重** —— `CLAUDE.md` + `_CLAUDE.md` + `index.md` 就是 agent 面向的 prose 层。按 pstack 的排序这是**最弱的一层**，所以本库真正该做的不是继续加规则，是往下搬。
- **第 2 层也已经有了** —— `vault_drift.py --check` 就是"用脚本挡住"，而且它的 `autoupdate` / `ask` / `log` 三分类**恰好是 pstack 第 4 层往第 2 层搬的标准形态**：能从仓库现状重算出唯一答案的交给脚本，不能且涉及发布的必须问人。
- **缺的是台账本身** —— `Logs/YYYY-MM-DD.md` 目前只记**操作**不记**纠正模式**。要接上闭环，缺的那一步是：每次库主纠正 agent 时在当日日志里留一个可检索的标记（比如动作词 `correct`），攒两周后跑 `/correct` 从这些标记里挖错误类。
- **自然候选错误类**（从现有日志里已能看出苗头）：重名 basename 解析到错误文件（`index.md` 附录记了 7 个、涉 15 文件 —— 这是典型的"第 4 层写着、但没有东西执行"）、`git add -A` 顺手纳入敏感文件、散文数字与脚本托管计数不同步。前两条都能搬到第 2 层。

---

## 6. 成本旋钮

这是个人项目采用的真实阻力。严谨度是拿 token 换的 —— 子 agent、评审团、xhigh 推理。四个旋钮：

1. 重跑 `setup-pstack` 选小预算（`medium` 每个角色降一档、`small` 降两档）
2. 把角色设成 `auto` 或 `inherit-parent`，跑主会话模型。**注意这两个不是模型名**，意思是"省略 `model` 字段让子 agent 继承父会话"
3. 缩短 panel 列表 —— **一个条目一个子 agent**，列表长度就是 panel 规模
4. **小而明显的改动根本别用 `/poteto-mode`**

好配比：主会话用强模型，code 角色用便宜快的模型。

---

## 7. 会踩的坑（guide 的 pitfalls，只留对个人项目成立的）

- **别在 prompt 里枚举 skill。** "先 /architect 再 /arena 再 /interrogate" 会打乱 playbook 已排好的顺序，手写序列通常会重排或漏掉它本会保留的步骤。只在要覆盖某个默认选择时点名。
- **时长不是完成条件。** "干 4 小时"给循环的是运动量不是结果。
- **绿色构建不是证据。** 构建只证明它能编译。
- **`/arena` 不是用来做覆盖的。** arena 是同一 brief 跑 N 次然后挑基底、嫁接优点；覆盖矩阵和声明式竞速用 `/swarm`。
- **别对着抽象方案做对抗评审。** 没有代码支撑时 `/interrogate` 会丢掉所有无法复现的发现，等于白花钱。先 prototype 把开放问题落地，再评审造出来的东西。
- **别因为 skill 表现不好就在任务中途改它。** 单开一个 PR 改，任务继续往前 —— 混进功能改动里的 skill 编辑对 review 不可见、也无法评估。
- **别手写 `SKILL.md`。** 走 authoring-a-skill playbook，让校验和 review 发生。
- **并行 agent 不要共用一个 worktree。** 会互相覆盖，而且没人分得清谁改了什么。

---

## 8. 一句话总结

先装六个 skill、把 `vault_drift.py` 包成 verification skill、用 `medium` 预算跑两周真实任务、每次任务后跑 `/reflect`、同一个错误第二次出现就跑 `/correct`、攒够几十个任务再跑 `/automate-me` 生成自己的 mode。**不要一上来就装 60 个 skill 和开并行。**

---

## 信源

- mirror 仓库：https://github.com/backnotprop/pstack （v0.15.51，MIT，核实于 2027-01-01）
- 上游：https://github.com/cursor/plugins/tree/main/pstack
- 本次读过的源文件：`README.md`、`MIRROR.md`、`SYNC-LOG.md`、`plugin.json`、`docs/guide/` 全十章、`docs/harness/claude-code.md`、`skills/poteto-mode/SKILL.md`、目录清单（60 skills / 24 principles / 22 playbooks，`find` 核实）
- 本库实测记录：[[Logs/2026-12-31]]（per-role 模型配置与 cross-judge 失效的实测结论）

## 待核实 / 开放问题

- 本库尚未实际安装 pstack，第 2-3 节的路径是**设计而非复盘**（`confidence: medium`）。
- `vault_drift.py` 包成 verification skill 的具体形态未实施，五个段怎么分尚未验证。
- `npx skills add` 这条安装路径本库未跑过；CLI 的勾选交互与落盘位置未实测。
- mirror 的四个社区修复未逐行 diff 核对，采信其 README 与 `SYNC-LOG.md` 自述（`confidence: medium`）。
- `/correct` 接入 `Logs/` 的标记方案是本库推论，未与库主确认。
- pstack 的质量收益本库仍未实测，所有效果说法仍为作者主张（`confidence: stated`）。

## 相关笔记

- [[_archive/03-大模型/Agent工程/pstack-插件拆解|pstack 插件拆解]] - **直接前置**，结构与逐条全表在那篇；本篇回答它第 8 节与「待核实」里的两个悬置问题
- [[_archive/03-大模型/Agent工程/Agent编码质量工程-poteto金字塔|Agent 编码质量工程 - poteto 金字塔]] - 方法论源头；本篇第 5 节的四级修复顺序就是那篇的倒金字塔
- [[content/posts/self-evolving/harness-engineering-survey|harness-engineering-survey]] - harness engineering 综述，本篇是其中一个实例的落地视角
- [[content/posts/self-evolving/确定性卸载-科普长文|确定性卸载]] - 第 5 节「把第 4 层往下搬」与之同构
