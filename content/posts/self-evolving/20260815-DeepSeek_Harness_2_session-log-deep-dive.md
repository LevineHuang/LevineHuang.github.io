---
draft: true
tags: [harness-engineering, DeepSeek, memory]
---

# 模型看见的一切，都必须被记下来

## ——DeepSeek Harness 的会话事件流与 Trajectory

> DeepSeek Harness 系列调研之二 · 2026 年 8 月

---

## 溯源、定义与范围

把状态存成"当前值"还是"变化流水"，是一个很老的分歧。复式记账选了后者：账本记的是一笔笔交易，余额是算出来的，不是存下来的。数据库的预写日志（WAL）选了后者：先记要做什么，再改数据页，崩溃后靠日志重放。2005 年 12 月，Martin Fowler 把这个模式命名为 **event sourcing**——应用状态由一串不可变事件完全决定，任何时刻的状态都是这串事件的折叠结果[[1](#ref1)]。

AI agent 领域此前的默认做法，恰恰站在这个分歧的另一边：维护一个 `messages` 数组，需要压缩上下文就把数组里的旧消息删掉换成摘要，需要恢复会话就把数组存下来再读回来。**当前值就是唯一的真相。**

DeepSeek Harness（`dsh`）在 2026 年 8 月以 MIT 协议开源时[[9](#ref9)]，把这条线换到了另一侧：

> **在 dsh 中，一个会话（Session）是一条只追加的、带类型的 `SessionEvent` 日志，它是这次交互全部历史的唯一真相来源；送给模型的消息历史不被单独存储，而是从日志推导出来的，而"重放"就是用同一批事件再推导一次。**[[2](#ref2)]

与"保存对话记录"的分界线就在这句定义的后半段。绝大多数 agent 框架也会把对话存下来，但它们存的是**结果**——推导之后的那个 `messages` 数组。dsh 存的是**过程**，`messages` 是每次现算的投影。这个差别听起来只是实现细节，实际后果是：压缩不再销毁原文，回放不再是近似，分叉不再需要额外机制。

本文只谈这一层：事件词汇表、日志与"模型可见表面"的分离、四种基于同一条流的操作（恢复 / 分叉 / 回放 / 搜索）、持久化与崩溃恢复，以及维系这一切的运行时不变量。**不覆盖** Cordis 插件内核（上一篇已写）、四种 runtime mode 的取舍、上下文工程与提示词组装策略、以及横向对标。之所以把这一层单列，是因为它和插件内核构成 dsh 的两根承重柱：一根管"系统怎么拆装"，一根管"运行怎么被看见"。

---

## 一、旧范式的代价：当 `messages` 数组是唯一真相

先把问题说清楚，否则后面的设计看起来只是过度工程。

假设一个 agent 跑了两小时的长任务，中途上下文超限，框架自动做了一次压缩：把前 40 条消息总结成一段话，替换进数组。任务结束后你想弄清楚"它当初为什么决定改那个文件"。

你会遇到三件事：

**一，不可回放。** 被总结掉的 40 条消息不在了。你能看到的只有那段摘要，以及摘要之后的对话。当时模型究竟看到了什么，无从复原。

**二，不可归因。** `messages` 数组里有一条 user 消息，内容是一段项目说明。它是用户打的字？是框架自动注入的 `AGENTS.md`？是某个 skill 的正文？是定时任务的通知？数组只有 `role` 和 `content`，来源信息在写入的那一刻就被抹平了。

**三，不可分叉。** 你想从"第 37 步之前"重新试一条路，只能手工裁剪数组，而裁剪点是否合法（比如会不会切在一次工具调用和它的结果之间）全靠自己判断。

dsh 用一条运行时不变量回应这三件事，写在架构文档里的原话大意是：**模型可见即已记录**——任何抵达一次模型请求的东西，都必须能从日志重建，运行时有断言检查这一点；所以新增一种模型可见的输入，意味着新增一个会话事件类型，而不是开一条旁路[[3](#ref3)]。

这句话是整套设计的宪法。后面所有的复杂度，都是为了让它成立。

---

## 二、事件：日志的最小单位

**一个 `SessionEvent` 是日志里一条不可变的记录。** 它的结构极简：类型 `type`、序号 `seq`、时间戳 `time`、载荷 `data`。

关键在于三条契约[[2](#ref2)]：

**序号连续性。** `seq` 就是写入时的日志长度：

$$\texttt{seq} = |\,\text{log}\,|$$

不允许有洞。这条看似平凡的约束后面会付出代价——它意味着连流式输出的每个原始 chunk 都必须占一个序号，不能为了省空间过滤掉。

**JSON 无损。** `Session.append()` 在写入时递归校验 `data` 是否可无损序列化，遇到 BigInt、函数、Symbol、`undefined`、负零、非有限数、循环引用、稀疏数组，或者 Map/Set/Date/类实例这类"异形对象"，直接在写入点抛错。

这里有一个非常见功力的细节：整个校验和拷贝是**一次递归遍历**完成的，每个嵌套值只读一次。文档给出的理由是防止一个"有状态的 getter"给校验环节返回一个值、给存储环节返回另一个值[[2](#ref2)]。为一个几乎不会发生的攻击面写一遍单趟遍历，这种偏执程度在应用层代码里不多见。

**深冻结。** 事件及其嵌套数据在被接受时就被 deep-freeze，普通 JavaScript 无法改写已经落盘的历史。

事件类型是一张可合并扩展的词汇表 `SessionEventMap`。核心成员大致分四类：

| 类别 | 事件 | 作用 |
|---|---|---|
| 执行结构 | `turn/start`、`turn/end`、`step/start`、`step/end` | 划分回合与步骤的边界 |
| 消息内容 | `user/message`、`assistant/message`、`tool/call`、`tool/result` | 真正产生对话内容 |
| 流式保真 | `assistant/chunk` | 逐 token 的原始流片段 |
| 纯记录 | `todo/write`、`request/header`、`request/context`、`session/end-seed` | 进日志但不进对话 |

一个 **step** 是一次模型请求加上它触发的工具调用；一个 **turn** 是零个或多个 step——它在第一份输入被认领之前打开，在无事可做时关闭[[3](#ref3)]。注意"零个"：一个被策略拒绝的输入也会开一个 turn 再关掉，日志里留下这次尝试的痕迹。仓库里有一张自动生成的时序图，把这条流水线上每个事件的产生位置逐一标了出来[[8](#ref8)]，其中一个容易忽略的分工值得记住：`turn/*`、`step/*`、`user/message`、`assistant/*`、`tool/*` 是**持久的会话事件**，而 `agent/*` 那一族是**活的协调接口**——SDK 使用者要可回放的记录就订阅前者，要队列状态和拦截时机才用后者。

插件可以通过 TypeScript 声明合并往这张表里加自己的事件类型。压缩能力加了 `compaction/start` / `compaction/summary` / `compaction/end`，hook 桥接加了 `hook/invoked` / `hook/result`[[2](#ref2)][[4](#ref4)]。

可扩展性带来一个直接后果：对 `SessionEvent` 做 `switch` 时**不能**用穷尽性检查（`assertNever`），因为插件加的变体是一个合法的未知值。dsh 的处理办法是给事件信封加一个 `ignorable: true` 标记——没有这个标记的未知事件，读取方**必须拒绝重建整个会话**，而不是悄悄跳过。文档给的理由很直白：一个未被识别的必需事件可能改变后面整段日志该怎么解释；把默认设成"必需"，意味着忘记打标记会导致过度拒绝（不便），而不是静默地恢复出一个被掏空的会话（灾难）[[2](#ref2)]。

我很欣赏这种默认值的选法。**当你不确定该往哪边错的时候，往"吵闹"那边错。**

---

## 三、真正的关键分层：日志与「表面」

到这里为止，都还只是一个规矩比较严的日志。真正让这套设计立住的，是下一层抽象。

**并非所有事件都产生模型消息。** dsh 把会产生消息的事件单独划出来，叫 **SurfaceEventType**（表面事件类型），只有三种[[2](#ref2)]：

```
user/message      assistant/message      tool/result
```

这三种事件——也只有这三种——必须携带一个 `surfaceOp`，声明自己**怎样加入表面**：

- `'append'`：追加到表面末尾。正常路径。
- `{ op: 'replace', start, end }`：把表面上从 `start` 到 `end`（含两端）的节点**遮蔽**掉，用自己顶替。

于是同一条日志上跑着两条轨道：

```
日志（append-only，永不修改）
seq: 0    1    2    3    4    5    6    7    8    9   10   11
     ─────────────────────────────────────────────────────────▶
     ts   um   ss   am   tc   tr   se   ts   um  [cs] [sum] um*
                                                   │    │    │
表面（surface，模型真正看到的）                      │    │    │
     ─────────────────────────────────────────────────────────▶
     [1] [3] [5] .................. 被 11 号遮蔽 ......[11] [8]

     ts=turn/start  um=user/message  ss=step/start  am=assistant/message
     tc=tool/call   tr=tool/result   se=step/end
     cs=compaction/start  sum=compaction/summary  um*=替换型 user/message
```

`Session.deriveMessages()` 沿着表面顺序把节点投影成模型看到的 `Message[]`。投影规则是明确的[[2](#ref2)]：

- `user/message` → user 消息，内容逐字照搬
- `assistant/message` → assistant 消息，带上产出它的 provider 与 model
- `tool/result` → 一条携带 `tool-result` 块的 user 消息
- `assistant/chunk` → **跳过**（原始 chunk 是回放和 UI 用的，组装好的消息才是权威）
- 内容为空的 `assistant/message` → **也跳过**（一个被 max-tokens 截断、什么都没输出的步骤仍然要记一条事件来保存用量和路由，但空内容不该进 provider 的对话）
- `turn/*`、`step/*` 等结构性事件 → 不产生消息

性能上，每个表面节点只投影一次，缓存住；一次 `replace` 会让 `replaceGeneration` 自增，增量消费者靠这个计数区分"纯尾部增长"和"历史被改写"[[2](#ref2)]。

**这一层分离带来的最重要后果是：压缩不再是删除，而是遮蔽。**

被替换掉的那 40 条消息，序号 1 到 40 还老老实实躺在日志里，只是不再出现在表面上。你想看原文，随时能看。搜索服务甚至专门给事件定义了三种状态——`current`（在表面上）、`shadowed`（被遮蔽）、`log-only`（从来就不产生消息）[[5](#ref5)]。

复杂度也从这里泄漏了出来，而且泄漏得挺明显。因为替换会把一个高序号的新节点放到一个旧位置上，`shadowedRange` 的 `start` **可能大于** `end`——文档不得不专门警告：这是一个"表面位置跨度"，不是数值区间，真正权威的是按表面顺序列出的 `shadowedSeqs` 数组[[4](#ref4)]。一个需要在文档里反复澄清"这两个数字不能按大小理解"的字段，说明这个抽象的边缘还不够光滑。

---

## 四、四种操作，一条流

官方发布页把这一层的价值概括成一句话：恢复、分叉、搜索、回放，全都在同一条事件流上进行[[6](#ref6)]。这四件事在传统实现里通常需要四套机制，在这里是同一套。

**回放（replay）就是再推导一次。** 没有单独的回放引擎——把同一批事件喂给 `Session`，`deriveMessages()` 走同样的规则，得到同样的结果。`deriveEventMessage()` 这个逐节点的纯函数被特意做成公开 API，理由是让外部重建器和开发期的不变量检查用**完全相同的规则**投影日志前缀，从而不可能和内部缓存产生分歧[[2](#ref2)]。

**分叉（fork）是按序号切前缀。** `ctx.sessions.fork(source, boundary?, childSessionId?)` 取到 `boundary` 为止（含）的事件，深拷贝成子会话的种子，并写入 `parentSession`、`seedLength`、继承的 `cwd` 等血缘元数据[[2](#ref2)]。

这里有一个我认为值得单独拎出来的设计决定：**如果选中的前缀停在一个尚未关闭的 turn 内部，API 直接拒绝，而不是悄悄裁剪到上一个合法边界。** 沉默的自动修正会让调用方以为自己拿到了想要的那个分叉点。同一份文档还说明了一个例外——`dsh-subagent-fork-in-process` 保留了自动裁剪，因为工具执行期的委派通常发生在父 turn 还开着的时候；而普通的会话分支应该把边界写明白。

**恢复（resume）与种子边界。** 一个从种子创建的会话——不管是恢复、分叉还是回放——会在种子之后立刻写入一个 `session/end-seed` 事件，作为它这个生命周期的第一次实写[[2](#ref2)]。

这个事件的载荷是空的，位置和时间就是它的全部含义：在它之前的事件来自种子，在它之后的是本次进程写的。为什么需要它？文档给的理由相当锋利——**种子历史和实时工作在字节层面完全一样**。一个没有配对 `compaction/end` 的孤儿 `compaction/start`，究竟意味着"上一个进程压缩到一半崩了"还是"现在正在压缩"，光看日志分不出来。有了这个边界标记，位于标记之前的未配对开始符就一定属于一个已经结束的生命周期，它的主人可以放心当它是死的。

诚实的部分在于文档同时承认了这个机制的边界：它只覆盖**本会话继承来的**括号。如果有另一个并发存活的会话正持有同一段历史上的开括号，它的边界在别处——要容忍并发写入者，需要一个日志之外的存活性信号，而这个信号目前不存在。

**搜索（search）是一个独立的能力缝。** `ctx.sessionQuery` 提供跨会话与会话内两种全文搜索、与提供者无关的过滤器、血缘追溯、以及事件关系追踪[[5](#ref5)]。语义文本的抽取范围是明确划定的：消息、推理、工具调用与结果、被拦截的提示、待办、失败与状态详情参与索引；结构性事件和流式 chunk 不参与。

事件关系追踪这个 API 特别值得看一眼，它返回的字段几乎就是一张"归因图"的定义：`replacedBy`（谁遮蔽了我）、`replacementChain`（一路追到最终的那个替换者）、`replacedEventSeqs`（我遮蔽了谁）、`sourceEventSeqs`（我引用了哪些更早的事件）、`derivedEventSeqs`（谁引用了我）[[5](#ref5)]。Trajectory 视图能"按来源检视"，靠的就是这套结构。

搜索这一环也是整套设计里成色最不确定的一环：它是可选缝，SQLite 提供者才带全文索引，错误码里甚至有一个 `SESSION_QUERY_SEARCH_DISABLED`——部署可以整个关掉它。也就是说，四种操作里有三种是内核保证的，第四种是配置出来的。

---

## 五、Case study：压缩，一次不破坏历史的历史改写

抽象讲够了。看压缩这个能力怎么在这套约束下工作——它是唯一会主动改写表面的核心能力，因此是检验设计的最好样本。

**压缩要解决的问题**：上下文快满了，得把旧内容换成摘要。

**归属**：`ctx.compaction` 是一个能力缝，接口在 `dsh-compaction`，默认后端是 `dsh-compaction-basic`，人类入口是 `dsh-command-compact`[[4](#ref4)]。

**机制**是一个四步的、带锁的事务：

```
1. compaction/start   { turn }          ← 获取日志记录的锁
2.        （调模型做总结）
3. compaction/summary { summary, shadowedRange, shadowedSeqs,
                        shadowedTokenCount, provider, model, usage? }
4. user/message       surfaceOp: { op:'replace', start, end }   ← 唯一的表面变更
5. compaction/end     { turn, error? } ← 释放锁
```

三个 `compaction/*` 事件全部是 log-only——它们不进表面，不产生模型消息。摘要本身骑在第 4 步那条普通的 `user/message` 上。这个安排的用意是保持"只有三种事件类型能产生消息"这条规则不被破坏：压缩没有获得任何特权，它只是用了一次 `replace`。

**锁的释放顺序是这里最漂亮的一笔。** `compaction/end` 排在最后。这样一来，中途崩溃留下的是一个**没有配对结束符的孤儿 start**，而不是一个谎称"压缩已完成"的 end[[4](#ref4)]。故障状态被设计成了可检测的形状，而不是可信但错误的形状。

**结果**：压缩之后，`shadowedSeqs` 里列出的每一条原始事件仍然完整存在于日志中；`compaction/summary` 同时记下了这次总结调用的 provider、model、生成上限和用量，用文档的说法，是为了让这次一次性请求可以从"日志 + 代码"重建出来。

**代价**分布在几个地方。手工压缩定义了六种预期失败——`busy`、`cancelled`、`changed`、`summary`、`commit`、`persistence`——其中 `commit` 明确标注"可能发生在部分变更之后"[[4](#ref4)]。也就是说，这个事务不是原子的：提交阶段失败会留下一个中间状态。文档选择把它诚实地暴露成一个错误码，而不是假装事务性。这比大多数系统的做法更坦白，但它没有让问题消失。

---

## 六、落到磁盘：持久化与崩溃恢复

内存里的日志要变成磁盘上的字节，这是另一个能力缝 `ctx.sessionPersistence`，有两个可互换的后端[[7](#ref7)]：

- **JSONL 后端**：每个会话一份只追加的逻辑 JSONL 日志，默认存成带校验和的 Zstandard 连续帧（也可配置成裸文本行），带崩溃安全的原子写。
- **SQLite 后端**：`node:sqlite`，一行一个事件，行字段 `(session_id, seq, type, time, data, source_event_seqs, surface_op)` 与事件**一一对应**，包括可选的表面元数据。

第二点里藏着一个刻意的约束：**没有并行的持久化事件类型**。存储层不定义自己的一套 schema，它存的就是 `SessionEvent` 本身。这消灭了"内存模型和磁盘模型逐渐漂移"这个经典故障源。

**写入路径不阻塞。** `session/event` 是同步通知，持久化插件把事件复制进一个 per-session 控制器就返回，不拖慢生产者。第一条待写事件启动一个固定的批处理窗口，后续事件加入但不重置截止时间；到期写一批。`session/flush` 可以取消等待并排干队列——agent loop 就是用它作为"认领下一个回合前"的排序与错误观察检查点[[7](#ref7)]。

**崩溃恢复不截断。** 这是我认为整篇持久化文档里最值得学的一条决策。

后端重新加载一份崩在半路的日志，会看到一个有 `turn/start` 却没有 `turn/end` 的开着的回合。直觉做法是把这个不完整的回合砍掉。dsh 不这么做，理由写得很具体：**在长周期任务里，单个 turn 可能极大**（很多 step、很多大块工具输出），而这些事件在崩溃前是真真切切持久化成功了的[[7](#ref7)]。

所以它的做法是补一个合成的 `turn/end { reason: { kind: 'interrupted' } }`，把执行结构配平，前后的独立事件一个不动。`interrupted` 是唯一一个**没有任何 agent loop 会产生**的回合结束原因——它只可能由崩溃恢复合成出来。日志里因此保留了一条清晰的痕迹：这里出过事。

修复只对冷会话生效。对一个仍然活着的会话 id，`load()` 会等到内存里那份权威快照变得持久且配平才返回；一个开着的活跃回合会被拒绝，而不是被塞进合成的中断边界。

**版本不兼容与"损坏"被明确区分开。** `SessionFormatUnsupportedError` 表示"读不懂"，`SessionPersistenceCorruptionError` 表示"坏了"，两者不是一回事。而且提示词是有方向的：header 里的版本号高于本 build，报"这是更新版 harness 写的——升级 harness 才能打开"；低于本 build，报"本 build 不带这条升级路径"[[7](#ref7)]。

诚实地说，"不带升级路径"是当前状态的委婉说法——`SESSION_FORMAT_VERSION` 目前根本**没有**迁移机制，加载时遇到别的版本一律拒绝。对一个还在 developer preview 的项目这可以理解，但它意味着现在产生的所有会话日志，在格式变更后大概率会变成只读的历史遗物。

---

## 七、不变量：这套东西靠什么不散架

回到那条宪法：模型可见即已记录。它靠三样东西维持。

**第一，请求信封本身进日志。** `request/header` 事件记录了一次请求的完整外壳——调用配置（provider、model、推理强度、采样参数）、适配器提供的默认值标记、渲染后的系统提示词、组装好的工具 schema[[2](#ref2)]。它是 log-only，不产生消息。

这意味着一个相当强的性质：**每一次对话请求都是日志的纯函数。** 系统提示词变了、工具集变了、模型换了，都会留下一条新的完整快照，`foldRequestHeader()` 取最新的那条即可重建。想知道"三小时前那次调用到底带了哪些工具"，答案在日志里，不在某个已经被覆盖的运行时变量里。

**第二，核心关系由一个专门的不变量插件强制。** `dsh-session/invariant` 检查 turn 与 step 的编号、执行事件的包含关系、同一 step 内工具调用与结果的配对[[2](#ref2)]。

**第三，写入点校验。** 前面提过的单趟递归读取加深冻结，让"坏事件永远不进日志"这件事在源头成立，而不是等到后端刷盘时才失败。文档的措辞是：事件日志是持久的真相来源，所以坏事件在写入点失败，而不是稍后在刷盘时失败。

不过这套不变量的强度是**分层**的，而且核心刻意留了口子。文档明确说：可合并扩展的事件关系归声明它的插件所有，核心**不会**仅仅因为某个未知事件出现时没有开着的 turn 就拒绝它[[2](#ref2)]。换句话说，插件自己声明的关系要靠插件自己写伴生检查器来守。这是一个合理的权衡——核心不可能预知插件的语义——但它也意味着日志一致性的下限，取决于生态里最不严谨的那个插件作者。

---

## 八、这套设计真正买到了什么

**可归因。** 三种 user 消息——用户真实输入、`agent.inject()` 注入的上下文（文件变更通知、子目录 AGENTS.md、skill 正文、定时通知）、目标继续轮次——在表面上都逐字投影为 user 角色的内容，但日志里的 `source` 字段把它们区分得清清楚楚[[2](#ref2)]。这就是 Trajectory 视图能"按来源检视"的物理基础。

**可实验。** 从任意一个稳定的回合边界分叉出一条支线跑对照，成本是一次 API 调用，不是一套新机制。对想研究 harness 自我改进的人来说，这是必需品。

**可审计。** `assistant/message` 携带 `sourceEventSeqs`，明确列出是哪些 `assistant/chunk` 拼成了它——甚至允许一个"已知为空"的空数组，用来区分"provider 确实什么都没发"和"这条记录没记录来源"[[2](#ref2)]。

**代价也很清楚，而且写进了契约。** 耐久性契约要求持久层无损保存**每一个**事件，**包括** `assistant/chunk`；因为 `seq` 必须连续，chunk **不能**被过滤出规范日志[[2](#ref2)]。一个跑了两小时、输出几十万 token 的长任务，它的日志里绝大多数条目是逐 token 的流片段。JSONL 后端默认上 Zstandard 压缩显然是在应对这件事，但压缩只是缓解，不是解决。

我的判断是：**这是一笔值得的交易，但它的账单会随着 agent 任务时长线性增长。** 目前公开材料里没有任何关于长会话日志体积的实测数字，这是评估这套设计时最缺的一块证据。

---

## Future Challenges

1. **流式 chunk 的存储成本与序号连续性之间的硬冲突。** `seq = |log|` 这条契约让"丢弃无用 chunk"在语义上不可能——丢一条就断一个号。要在保留连续性的同时压缩体积，只能靠物理编码层做文章（JSONL 后端的打包 chunk 行就是一例），但这把复杂度推给了每一个后端实现，且无法减少逻辑事件数量。是否存在一个既保留回放保真度又允许逻辑降采样的中间设计，目前没有答案。

2. **格式版本没有迁移路径。** `SESSION_FORMAT_VERSION` 不匹配就整份拒绝，没有升级器链。对一个格式仍在快速变动的 developer preview，这等于宣告今天的日志明天可能打不开。难点在于：日志是 merge-extensible 的，第三方插件贡献的事件类型也在里面，一个通用的迁移器必须能迁移它不认识的事件——这在现有设计下无解。

3. **并发写入者缺少存活性信号。** `session/end-seed` 只能判定"这个开括号是我继承来的，因此属于一个已经结束的生命周期"。如果另一个进程正活着并持有同一段历史上的开括号，日志里没有任何东西能区分它和一个崩溃残留。文档自己承认要容忍并发写入者需要日志之外的信号。这在多进程或多机部署下会直接变成正确性问题。

4. **表面替换让序号语义分裂。** 替换操作使得 `shadowedRange.start` 可能大于 `end`，因为它们是表面位置而非数值区间。任何写消费者的人都要在脑子里同时维护两套顺序（日志序 vs 表面序），而类型系统对此毫无帮助——两个字段都只是 `number`。这类"同名不同义"的量在系统长大后是稳定的 bug 来源。

5. **压缩事务的提交阶段不原子。** `ManualCompactionErrorCode` 里的 `commit` 明确标注"可能跟在部分变更之后"。这意味着一次失败的压缩可能留下已经落地的部分替换。当前的补偿手段是把失败也记进日志让它可见，但"可见"不等于"可恢复"——从一个部分提交的表面状态自动回退到一致状态，现在没有机制。

6. **不变量的下限由插件生态决定。** 核心只强制它自己声明的关系；插件贡献的事件类型，其关系约束由插件自带的伴生检查器负责。一旦生态里出现一个不写检查器的流行插件，它产生的日志在核心看来完全合法，却可能在某个消费者那里无法解释。这类问题在单团队开发期不会暴露。

7. **缺乏公开的规模化证据。** 到目前为止，没有关于长会话日志体积、`deriveMessages()` 在超大表面上的开销、全文索引在大量会话下表现的公开数据。整套设计的合理性在原理层面是清楚的，但它在几十万条事件量级上的实际行为，目前只能算是待验证。

---

## 结语

如果说上一篇讲的 Cordis 内核回答的是"这台机器能不能被拆开"，那么这一层回答的是另一个问题：**这台机器跑过的每一步，能不能被重新看见。**

两个问题指向同一种气质。一个系统只有先做到"可完整撤销"和"可完整重建"，才谈得上被实验、被度量、被改进。dsh 把这两件事都当成了地基，而不是事后补的观测功能——这在我看来是它最值得借鉴的地方，比"一切皆插件"这个口号本身更重要。

留一句可以带走的：**当你把"过程"而不是"结果"当作真相来源，回放、分叉、审计和归因就不再是四个功能，而是同一件事的四种读法。**

---

## Citation

> Levine.《模型看见的一切，都必须被记下来：DeepSeek Harness 的会话事件流与 Trajectory》. 2026 年 8 月.

```bibtex
@misc{dsh-session-log-2026,
  title  = {模型看见的一切，都必须被记下来：DeepSeek Harness 的会话事件流与 Trajectory},
  author = {Levine},
  year   = {2026},
  month  = {August},
  note   = {DeepSeek Harness 系列调研之二}
}
```

---

## Appendix：核心事件词汇表速查

| 事件 | 是否产生模型消息 | 载荷要点 |
|---|---|---|
| `turn/start` | 否 | `{ turn }`；无触发原因字段 |
| `turn/end` | 否 | `{ turn, reason }`，六种结束原因 |
| `step/start` / `step/end` | 否 | `{ turn, step }` |
| `user/message` | **是** | 用户输入 / 注入上下文 / 目标继续轮，靠 `source` 区分 |
| `assistant/chunk` | 否（回放用） | `{ turn, step, chunk }`，逐 token 保真 |
| `assistant/message` | **是**（空内容除外） | 组装后的消息 + 可选 `usage` |
| `tool/call` | 否 | `{ callId, name, arguments }`，参数是模型原样产出的未解析 JSON |
| `tool/result` | **是** | 结果消息 + 可选错误标识 + 工具私有 `meta` |
| `todo/write` | 否 | 整列表快照，回放时后写覆盖先写 |
| `request/header` | 否 | 完整请求信封快照，取最新一条重建 |
| `request/context` | 否 | 路由容量元数据，仅在变化时记录 |
| `session/end-seed` | 否 | 空载荷；位置与时间即含义 |
| `compaction/*`（插件） | 否 | 锁、摘要、遮蔽范围与用量 |
| `hook/*`（插件） | 否 | hook 桥接的调用与结果，按 `handlerId` 关联 |

**回合结束原因**（`TurnEndReasonMap`）：`completed`、`aborted`、`blocked`、`error`、`max-tokens`、`interrupted`。其中 `max-tokens` 会覆盖 `completed`——一个回合里只要有任何一步触顶，整个回合就记为截断而非正常完成；`interrupted` 是唯一由崩溃恢复合成、任何 loop 都不会产生的原因[[2](#ref2)][[7](#ref7)]。

---

## References

<a id="ref1"></a>[1] Fowler, M. *Event Sourcing.* martinfowler.com, 2005-12-12. https://martinfowler.com/eaaDev/EventSourcing.html

<a id="ref2"></a>[2] DeepSeek AI. *Sessions（`dsh-session` 子系统文档）.* https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/subsystems/session.md

<a id="ref3"></a>[3] DeepSeek AI. *DeepSeek Harness Architecture.* https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/architecture.md

<a id="ref4"></a>[4] DeepSeek AI. *Compaction（压缩能力缝）.* https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/subsystems/compaction.md

<a id="ref5"></a>[5] DeepSeek AI. *Session Query.* https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/subsystems/session-query.md

<a id="ref6"></a>[6] DeepSeek AI. *DeepSeek Harness developer preview: Everything is a plugin.* 2026-08-13. https://deepseek.com/harness/en/

<a id="ref7"></a>[7] DeepSeek AI. *Session Persistence.* https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/subsystems/persistence.md

<a id="ref8"></a>[8] DeepSeek AI. *Agent Turn And Step Lifecycle（生成的时序图）.* https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/agent-lifecycle.md

<a id="ref9"></a>[9] DeepSeek AI. *deepseek-ai/deepseek-harness.* 2026, MIT. https://github.com/deepseek-ai/deepseek-harness

---

**Tags**: `DeepSeek Harness` · `event sourcing` · `会话日志` · `Trajectory` · `可回放性` · `agent 可观测性`

## 相关笔记

- [[content/posts/self-evolving/20260815-DeepSeek_Harness_2_一个不会失忆的助手|20260815-DeepSeek_Harness_2_一个不会失忆的助手]]
