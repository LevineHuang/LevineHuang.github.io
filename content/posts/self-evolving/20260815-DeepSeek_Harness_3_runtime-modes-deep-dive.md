---
draft: true
tags: [harness-engineering, DeepSeek]
---

# 该给模型多大的自由度

## ——DeepSeek Harness 四种 runtime mode 的设计取舍

> DeepSeek Harness 系列调研之三 · 2026 年 8 月

---

## 溯源、定义与范围

"模型该怎么表达自己想做的事"，是 agent 工程里一个反复被重新回答的问题。

最早的答案是**结构化输出**：让模型吐一段 JSON 或固定格式的文本，框架解析后去调对应的函数。它的问题在 2024 年被系统性地指出——Wang 等人在 ICML 2024 的 CodeAct 论文里主张，JSON/文本这类预定义格式限制了动作空间和灵活性，而把动作统一成**可执行的 Python 代码**，在他们构建的 M3ToolEval 上比 Text 与 JSON 方案的成功率最高高出 20 个百分点[[1](#ref1)]。2025 年，这条路线从研究进入工程：Cloudflare 用 "Code Mode" 命名了它，Anthropic 在同年 11 月的工程博客里给出了一个更直接的动机——把 MCP 工具呈现成代码 API 而非直接工具调用，一个例子里的上下文开销从 15 万 token 降到 2 千，节省 98.7%[[2](#ref2)]。

DeepSeek Harness（`dsh`）没有在这三条路线里选一条，而是把它们**并置**成四种可切换的运行模式。理解这套设计的关键，是先理解"模式"在 dsh 里到底是什么东西：

> **在 dsh 中，一个 runtime mode 不是一个功能开关，而是一份 agent preset——一个目录里的 `agent.cordis.yml` 组合文件。它在进程内挂载一次，形成一个"常驻作用域"；每个声明使用它的会话，把自己 agent 的作用域键挂到这个常驻挂载点下面，从而继承它注册的全部工具与提示词段落。模式之间的差别，是这份组合里插件行的差别，而不是代码里 `if-else` 的差别。**[[3](#ref3)]

这句话划出了与"配置项"的分界线。一个普通框架的 "mode" 通常是一个布尔或枚举，代码里到处散落着对它的判断。dsh 的模式是**整棵插件子树的替换**：Minimal 模式之所以只有两个工具，不是因为某处代码把其他工具过滤掉了，而是因为它那份组合文件里根本没有那些行。

本文围绕四种官方模式——Standard、Code、Minimal、Creator[[4](#ref4)]——讨论它们各自在回答什么问题、机制如何、代价在哪。**不覆盖** Cordis 插件内核（本系列第一篇）、会话事件流与 Trajectory（第二篇）、以及与其他 harness 产品的横向对标。之所以把模式单列一篇，是因为它是前两层地基之上第一个真正面向使用者的抽象：内核决定"能不能换"，事件流决定"换了能不能看见"，而模式决定"到底该换成什么"。

---

## 一、先把问题拆开：四种模式在回答三个正交的问题

把四种模式并排看，容易误以为它们是"从简到繁"的四个档位。实际上它们分布在三个互不相干的维度上。

**问题一：模型的动作用什么语言表达？**
原生工具调用（模型吐工具名 + 参数），还是生成一段程序（模型写代码，代码里再调工具）？这是 Standard 与 Code 的分歧。

**问题二：给模型多大的工具面？**
全套（文件编辑、shell、搜索、技能、计划、子 agent、工作流……），还是压到两件？这是 Standard 与 Minimal 的分歧。

**问题三：模型能不能修改 harness 自己？**
只能使用既有能力，还是能在运行时定义并启动新的插件？这是 Standard 与 Creator 的分歧。

三个问题正交，意味着它们原则上可以自由组合——一个"只有两个工具、但允许自我修改"的模式在机制上完全成立，只是官方没有出厂预置它。**我认为这正是 preset 机制真正的价值所在：官方给的四种不是四个产品档位，而是三维空间里四个有代表性的采样点。** 你可以复制一份改成第五个。

下面按这三个问题逐一展开。

---

## 二、承载机制：agent preset 是怎么工作的

在讨论具体模式之前，得先看清承载它们的那层机制，否则后面所有的取舍都会显得像是拍脑袋。

**一个 preset 是一个目录，里面放一份 `agent.cordis.yml`。**

**归属**：`ctx.agentPresets` 服务，实现在 `dsh-agent-presets` 包[[3](#ref3)]。

**机制**分三步。第一步，**挂载一次**：一份 preset 在整个进程里只挂载一次，形成一个常驻子树，它的工具、提示词段落、投影单元都只存在一份。第二步，**按父链加入**：每个使用它的会话，把自己 agent 的作用域键挂到常驻挂载点下面。第三步，**按最近者优先解析**：一个 agent 的视图沿着 `agent → preset → global` 三级解析，近的遮蔽远的；同时兄弟 preset 的监听器对它是"聋"的。

这套设计有一个容易被忽略的后果，文档写得很直白：**每一行面向模型的插件都活在 agent 平面上，工具注册表的全局层是空的。** 一个没有加入任何 preset 的子 agent，抵达模型时会**一个工具都没有**，也拿不到父 agent 的任何提示词段落[[3](#ref3)]。

这不是 bug，是刻意的：能力必须显式地被组合进来，不存在"默认继承一堆东西"。

**子 agent 的处理方式又是一个值得看的细节。** 子 agent 不是按 id 重新挂载父 agent 的 preset，而是通过 `composeFrom()` **绑定**到父 agent 已经在跑的那个常驻组合上。理由有两条：一是组合文件如果在父 agent 启动之后被编辑过，重新挂载会让子 agent 拿到**与父 agent 的历史不同的那一代**；二是绑定是同步的，而进程内的子 agent 驱动必须在一个同步的创建窗口里完成组合[[3](#ref3)]。

**关键结果**：一次组合在 agent 发布之前安装完成，之后在这个 agent 的整个生命周期内不再重读。文档专门用一个 "KV Cache effect" 小节说明这件事的意义——请求前缀在 agent 存活期间是稳定的，给新会话选一个不同的 preset 只为那个会话建立不同的前缀，**不会让任何已在运行的会话丢失缓存复用**[[3](#ref3)]。

把 KV 缓存影响写进每个包的文档，这个习惯本身我觉得挺值得学：它把一个通常只在性能事故后才被想起的量，变成了每个模块作者交付时必须回答的问题。

代价出现在切换上。`recompose()` 只允许换一个**什么都还没产出的**会话的 preset，而且这是产品规则而非机械限制——中途换工具集会留下一串新组合根本无法执行的历史工具调用[[3](#ref3)]。网关层直接在协议上拒绝，回一个 `agent-preset-locked`。这个限制合理，但它意味着"跑到一半发现该换个模式"这种很自然的需求，目前只能靠 fork 出新会话解决。

---

## 三、Standard：原生工具调用，全套能力

**Standard 是出厂默认，也是另外三种模式的参照系。** 官方描述是一个完整的编码 agent：文件编辑、shell、文件与网页搜索、技能、计划、目标、子 agent、工作流[[4](#ref4)]。

**机制**上，它走的是最传统的路径：工具注册表把每个工具投影成模型可见的 `ToolSchema`（只允许 `name`/`description`/`parameters` 三个字段上线，`execute`、`output`、`timeoutMs`、`isConcurrencySafe`、UI 展示回调这些都被显式挡在请求之外），模型吐出工具名和参数，注册表把这次调用推进一条五段管线[[5](#ref5)]：

```
tools/pre-execute  →  guards  →  tools/execute  →  tools/post-execute  →  tools/result
   允许/拒绝/询问      单调守卫    环绕式包装      接受/替换/拦截        冻结的最终结果
```

其中 `guards`（守卫）这一环的类型设计值得单独看一眼：**守卫的返回类型里根本没有"允许"这个选项**——返回 `undefined` 表示"我不改变现状"，返回一个字符串表示拒绝的理由[[5](#ref5)]。因为守卫没有放行结果，监听器的注册顺序就不可能把一个已被拒绝的调用重新变成允许。

这是一个用类型系统而不是文档来保证"权限只减不增"的例子。相比 waterfall 那种靠"必须调用 `next()`"的口头纪律，这一层的约束是编译期的。

**关键结果**：出厂 `dsh-base` 组合里挂了七十多行插件，其中面向模型的工具覆盖了 bash/pwsh、文件读写与搜索、网页搜索与抓取、技能、待办、目标、子 agent、工作流、后台任务等[[6](#ref6)]。

这份完整性本身就是账单：每个工具的 schema 在每次请求里都要重新发一遍，而这正是 Code 模式要解决的问题。Anthropic 那篇博客把这个成本量化得很清楚——连接上百个工具时，模型在读到用户请求之前就要先处理几十万 token 的工具定义[[2](#ref2)]。

---

## 四、Code：把工具塞进一段程序里

**Code 模式的主张是：不要让模型一次调一个工具，让它写一段程序，在程序里连续调用多个工具。**

**归属**：能力缝 `ctx.codeRuntime`（`dsh-code-runtime`），默认后端是 worker thread 实现，工具注册表是它的消费者[[7](#ref7)]。学理上游是 CodeAct[[1](#ref1)]，工程上游是 Cloudflare 的 Code Mode 与 Anthropic 的 MCP 代码执行方案[[2](#ref2)]。

**机制**：模型不再直呼工具名，而是调用一个保留工具 `run_code`，提交一段程序。这段程序作为一个 async 函数体运行——顶层 `await` 和 `return` 都可用，返回值成为运行结果[[7](#ref7)]。宿主把工具作为**绑定**（bindings）注入成程序里的全局对象（Code Mode 消费者注入的那个叫 `tools`）。

形式化地说，Standard 模式下一个 step 里模型与工具的关系是：

$$\text{step} \;\to\; \{c_1, c_2, \dots, c_n\}, \quad \text{每个 } c_i \text{ 的结果都回到模型上下文}$$

而 Code 模式下变成：

$$\text{step} \;\to\; P, \quad P \text{ 内部执行 } \{c_1, \dots, c_n\}, \quad \text{只有 } P \text{ 的 } \texttt{return} \text{ 与 } \texttt{logs} \text{ 回到上下文}$$

中间结果留在执行环境里，不进模型。这就是 token 节省的来源。

**这套机制里最干净的一处约束，是它怎么防止模型"绕过"程序直接调工具。** 每个从程序里发出的子调用都带一个 `parent` token，标记它是一次传输层子分发。而在 `mode: 'code'` 下，**只有带 parent 的调用才被允许执行原生工具名；一个模型直发的、没有 parent 的调用，会在进入策略管线之前就被拒为 `UNKNOWN_TOOL`**[[5](#ref5)]。

一个入口，没有后门。这个判定放在策略管线**之前**尤其讲究——它不是一条可以被某个插件覆盖的策略，而是传输层的结构性事实。

**可观测性也没有被牺牲。** 程序里每一次子调用结算后，都会经过一个 `tools/code-dispatch-log` waterfall，然后作为 `tool/code-dispatch` 事件写进会话日志。这里有个三方分离的细节：程序拿到的是结构化的 `value`，模型什么都看不到，而日志里存的是**渲染后的内容**——监听器只能改日志那一份副本（例如溢出策略用一个预览加定位符替换掉超大文本），程序和模型看到的都不受影响[[5](#ref5)]。

**失败被分成六类正交的结果**，而不是笼统的"出错了"[[7](#ref7)]：

| 失败类型 | 含义 |
|---|---|
| `exception` | 程序抛异常，或解析/转换失败 |
| `timeout` | 实现方拥有的时间预算到期 |
| `abort` | 调用方的取消信号触发 |
| `worker-exit` | 执行基底自己死了（例如 OOM） |
| `invalid-output` | 返回值不是无损 JSON |
| `output-limit` | 序列化后的日志/返回值超过配置上限 |

文档明确说明这几类是**独立报告的正交结果**：预算到期不是异常，中止不是超时，基底死亡两者都不是。而且错误是**结果对象上的一个字段**，不是 `run()` 的 reject——"报告一个失败的程序是调用方的职责，不是异常路径"。

**关键结果**：Anthropic 报告的那个例子是 150,000 → 2,000 token[[2](#ref2)]，CodeAct 报告的是成功率最高 +20 个百分点[[1](#ref1)]。

但这两个数字都不能直接搬到 dsh 身上。CodeAct 的对比对象是 2024 年的模型和它自己构建的 M3ToolEval；Anthropic 的 98.7% 来自一个特定的 MCP 场景示例，官方措辞也是"up to"。dsh 仓库里的 `BENCHMARK.md` 只有三行，讲的是怎么用 Python SDK 跑 `jsonrpc-agent` 的 minimal 变体，**没有给出任何模式之间的对比数字**[[8](#ref8)]。这个方向上目前公开的证据，仍然停留在"原理清楚、他人有数、本项目未测"的状态。

还有两处限制值得留意。语言层面，服务声明了 `'typescript'` 和 `'python'` 两个已知值，但**只有 TypeScript 有已发布的后端**[[7](#ref7)]。隔离层面，`isolation` 字段（`worker-thread` / `process` / `container`）被明确标注为**诊断标签而非安全声明**——文档不打算让人把它当成沙箱强度的承诺。

---

## 五、Minimal：把 harness 的贡献减到接近零

**Minimal 模式只给两个工具：一个持久的 bash，一个 `str_replace_editor` 文件编辑器。**[[4](#ref4)]

**归属**：出厂 preset 之一；出厂组合里确实有 `dsh-tool-str-replace-editor` 这一行[[6](#ref6)]，而 preset 文档里那段展示 `preset.yml` 写法的示例，用的正是它的中文元数据——"极简模式：仅提供持久 bash 与 `str_replace_editor` 的双工具编码 Agent"[[3](#ref3)]。两处独立材料互相印证了这个组合。

**机制**上没什么可讲的，这正是重点：它就是一份短得多的组合文件。

**真正值得琢磨的是它的用途声明**。官方给 Minimal 模式的定位是"**在最小环境中给模型做基准测试**"[[4](#ref4)]。

停下来想一想这句话的分量。

一个 harness 产品，出厂自带一个配置，其明确目的是**把 harness 自己的贡献减到接近零**，好让人看清模型本身有多少能耐。这等于内建了一个对照组。

在我看来这是整套设计里最不寻常的一点，而且它的动机是可以推断的：如果你相信 Agent = Model + Harness 这个等式，那么你迟早要回答"这一项到底贡献了多少分"。而要回答它，你必须有能力把 harness 项调到接近零。**大多数框架不提供这个配置，不是因为技术上做不到，而是因为它测出来的结果对框架本身不利。**

这个论断当然是我的推测，官方没有这么说，也没有公开任何 Standard 与 Minimal 的对照数据。有一个佐证是：默认 preset 是一个用户设置，文档给出的示例配置恰好是 `default: minimal`[[3](#ref3)]——虽然这多半只是随手举例，不宜过度解读。

Minimal 的适用边界也很清楚：它是评测工具，不是日用配置。两个工具意味着所有的搜索、网页访问、子 agent 委派都得靠模型自己在 bash 里拼出来。

---

## 六、Creator：让 agent 改造 harness 自己

**Creator 模式在 Standard 的全部能力之上，加了运行时检视、插件实验和预设撰写指导。**[[4](#ref4)]

**归属**：官方描述对应的能力，实现在 `dsh-tool-cordis` 工具集加 `dsh-cordis-host-runner` 运行器上[[9](#ref9)]。需要说明的是，官方发布页用的名字是 "Creator mode"，而 preset 文档在列举出厂集合时提到的 id 是 `cordis` 和 `code`[[3](#ref3)]——两者的对应关系是我根据能力描述做的推断，不是文档明说的。

**机制**是五个面向模型的工具，两对动词加一个只读报告[[9](#ref9)]：

- `cordis_inspect`——只读报告：当前进程里的服务、所有活着的插件 fiber、已注册工具、本会话的动态包，以及反射生成的 API / 事件契约
- `cordis_define`——记录一个包（宿主半边的代码，可选的浏览器半边），先做语法检查，**但什么都不运行**，用户在对话里看到一张带启动控件的卡片
- `cordis_run`——在沙箱里求值宿主半边，并把浏览器半边推送到每个打开的页面
- `cordis_stop`——把宿主半边销毁到静默，撤回浏览器半边；定义还在，可以再跑
- `cordis_undefine`——停掉并遗忘定义

`inspect` 报告的数据来源有一处设计我觉得很漂亮：它**把一份编译期生成的 API 目录与运行时的服务存储做交集**——"什么正在跑"来自存储，"每个服务能做什么"来自目录[[9](#ref9)]。目录是同一套 AST 遍历产出的，和 `docs/subsystems` 下的文档同源，所以模型读到的数据和人读到的文档不可能分叉。

**边界被刻意画得很紧。** 动态包只活在共享进程的内存里。文档一口气列了七个"不"：不创建插件文件、不安装包、不改任何 `cordis.yml` 或个人/项目配置、重启不存活、不能被自动提升为正式插件[[9](#ref9)]。想留下一个实验成果？走正常开发流程实现一个真插件。

**我认为这条边界是这个模式里最重要的设计**，比五个工具本身重要。它把"实验"和"交付"用一道进程边界隔开了：agent 可以在运行时任意折腾 harness，但它折腾出来的东西不会自己溜进你的仓库。自我改进被允许，自我持久化被禁止。

**安全立场也说得毫不含糊**：沙箱隔离了全局对象，但**不是安全边界**——宿主领域的辅助函数可达，逃逸是可能的。文档给的建议是：**像对待授予 bash 权限一样谨慎地加载这个插件**[[9](#ref9)]。

代价散落在几处。`ctx` 门面不提供 `effect()`，所以包代码无法注册自定义的销毁器，只能走 `on`/`provide`/`tools.register` 这几条支持的清理路径；一个异步的宿主半边函数体会逃逸掉 `vmTimeoutMs` 的约束；动态包虽然是会话作用域可见可控的，但它们**可能影响同进程里的其他会话**——这一条在多用户部署下相当扎眼。

---

## 七、Case study：三份出厂组合是完整拷贝，不是补丁

前面讲的都是机制。看一个具体的工程决策，它最能说明这套设计当下的成色。

出厂的几份 preset 里，`cordis` 和 `code` 是 `standard` 的**完整目录拷贝**——不是"standard 加两行改动"，而是整份复制一遍[[3](#ref3)]。

为什么这么做？文档给的理由是：**这一层没有 patch 语义**。"standard 加一处改动"这种表达属于 bundle 层——那一层确实有 `cordis.patch.yml`，出厂的 `dsh-base` 就是靠它把七十多行插件叠在空的 profile 根上，后续 bundle 与用户层再按 id 覆盖[[10](#ref10)]——preset 层没有。而选择接受完整拷贝的代价，是为了让整份组合"在一个文件里可读"。

这个决定的账单，文档自己在"已知限制"里列了出来，措辞是"一份拷贝是一个会漂移的快照"：升级部署不会更新任何一份拷贝，包括官方自己的三份[[3](#ref3)]。也就是说，改一个所有模式都该有的默认值，你得改三个文件；漏改一个，三种模式就在这一点上悄悄分家了。

用户自己复制出来的 preset 处境更差：它们不会随着 dsh 升级而更新，也没有任何机制告诉你"你的自定义模式落后于官方 standard 五个版本了"。

**这是一个诚实但明显不够好的现状。** 我倾向于认为它会变——preset 层迟早需要一套类似 bundle 层的分层补丁语义，否则"复制一份改改"这个官方唯一推荐的定制路径，会随着版本迭代变成一个技术债生成器。

顺带说一句：撰写机制被限制成**只能复制**，调用方永远不提供组合文本，所以一份拷贝的可加载性恰好等于它源头的可加载性[[3](#ref3)]。这个约束本身是对的——它让"新建一个 preset"这个操作不可能引入源头没有的问题。问题不在复制，在复制之后的失联。

---

## 八、横向对比

| 维度 | Standard | Code | Minimal | Creator |
|---|---|---|---|---|
| 动作表达 | 原生工具调用 | 生成 TypeScript 程序 | 原生工具调用 | 原生工具调用 |
| 工具面 | 全套 | 全套（经 SDK 暴露） | bash + str_replace_editor | 全套 + 5 个自省工具 |
| 中间结果 | 全部进上下文 | 留在执行环境 | 全部进上下文 | 全部进上下文 |
| 能否改 harness | 否 | 否 | 否 | 是（仅进程内存） |
| 主要成本 | 工具 schema 常驻上下文 | 需要代码执行基底 | 能力极窄 | 沙箱非安全边界 |
| 典型场景 | 日常编码 | 多步工具编排、大结果过滤 | 模型能力基准测试 | 撰写自定义预设与插件实验 |

**该选哪个？** 我的判断是这样：

- 工具调用次数少、每次结果不大——Standard 没有理由被替换掉，它的调试性最好，每一步都在日志里显形。
- 一个任务里要连续调十几次工具，或者要从大结果里筛出一小部分——Code 的收益在这里最实在，但你得接受多一层执行基底和多一类失败模式。
- 要评估模型本身，或者要给一个新模型做对照——Minimal 是唯一诚实的选项。
- 要探索"这个 harness 还能怎么组合"——Creator，且只在你信任的机器上。

---

## Future Challenges

1. **模式之间缺少公开的对照实验。** dsh 自带了做对照实验所需的全部基础设施——四种预置组合、可回放的事件流、可分叉的会话——但仓库里没有任何模式间的横向数据。`BENCHMARK.md` 只有三行，指向 Python SDK 的最小变体[[8](#ref8)]。难点不在跑实验，在设计一个公平的实验：Code 模式在多工具编排任务上占优是可以预期的，真正需要回答的是"在什么任务分布下它反而更差"，而这需要一个模式无关的任务集，目前不存在。

2. **preset 层没有补丁语义，定制路径通向漂移。** 官方唯一支持的定制方式是整目录复制，而复制品不随升级更新。bundle 层已经有分层补丁的先例，把它下沉到 preset 层看起来是自然的下一步，但难在两层的语义不同：bundle 是部署级的静态叠加，preset 是运行时按会话挂载的、还要处理"运行中的会话保持自己那一代"的问题。补丁与代际快照如何共存，没有现成答案。

3. **代码执行的隔离强度没有承诺。** `isolation` 字段被明说是诊断标签而非安全声明[[7](#ref7)]，Creator 的 vm 沙箱被明说不是安全边界[[9](#ref9)]。这意味着 Code 与 Creator 两种模式在多租户或不可信输入场景下都缺少可依赖的边界。要真正解决，需要的是进程或容器级隔离加上一套完整的能力授权模型，而这会让 Code 模式的延迟优势打折——收益和安全在这里是直接冲突的。

4. **Python 后端缺席削弱了 CodeAct 血统。** 服务声明支持 `'python'`，但只有 TypeScript 有已发布实现[[7](#ref7)]。这值得注意，是因为 CodeAct 的实证结果建立在 Python 上，而模型在两种语言上的代码能力、以及生态里可用库的丰富程度并不对等。把 TypeScript 上的表现直接当作 CodeAct 结论的复现，目前没有依据。

5. **模式切换被锁死在"尚未产出"的会话上。** 中途换 preset 会留下新组合无法执行的历史工具调用，所以网关直接拒绝[[3](#ref3)]。这个限制的逻辑无懈可击，但需求是真实的——"先用 Standard 探索，确认方案后切到 Code 批量执行"是很自然的工作流。要支持它，得先定义"历史里那些新组合不认识的工具调用该如何呈现给模型"，这是一个比看起来更深的语义问题。

6. **动态包的进程内可见性在多用户部署下是隐患。** Creator 定义的动态包"可能影响同进程里的其他会话"[[9](#ref9)]。在单人本地使用时无所谓，在托管部署里这是一条跨会话的影响通道。要修，要么给动态包一个真正的作用域隔离，要么禁止托管部署加载这个工具集——而后者等于放弃了"让 agent 改进 harness"这件事在服务端的可能性。

7. **三份出厂拷贝的一致性靠人工维护。** 没有任何机制检查 `standard`、`code`、`cordis` 三份组合在"本该相同"的那些行上是否仍然相同。这类问题不会在测试里暴露，因为三份组合各自都是合法的；它只会在某天有人发现"Code 模式下这个默认值不对"的时候浮出水面。

---

## 结语

把三篇连起来看，dsh 的结构变得清晰了：Cordis 内核决定**能不能换**，会话事件流决定**换了之后能不能看见**，而 runtime mode 决定**换成什么**。

四种模式里，我认为真正的思想在两个极端上。Minimal 承认了 harness 可能没那么重要，并且提供了验证这一点的手段；Creator 承认了 harness 应该可以被 agent 改写，同时用一道进程边界拦住了它自我持久化。**一个系统愿意内建自己的对照组，又愿意开放自己被修改的入口，同时明确拒绝让修改自动落盘——这三件事放在一起，比"支持四种模式"这个功能列表本身更能说明设计者在想什么。**

留一句可以带走的：**模式不是档位，是采样点。真正的产品形态是那个你可以在里面自由取点的空间。**

---

## Citation

> Levine.《该给模型多大的自由度：DeepSeek Harness 四种 runtime mode 的设计取舍》. 2026 年 8 月.

```bibtex
@misc{dsh-runtime-modes-2026,
  title  = {该给模型多大的自由度：DeepSeek Harness 四种 runtime mode 的设计取舍},
  author = {Levine},
  year   = {2026},
  month  = {August},
  note   = {DeepSeek Harness 系列调研之三}
}
```

---

## Appendix：关键机制速查

**代码运行失败分类**（`CodeRunFailure.kind`）：`exception` · `timeout` · `abort` · `worker-exit` · `invalid-output` · `output-limit`。六类正交，错误是结果字段而非 `run()` 的 reject[[7](#ref7)]。

**Creator 的五个工具**：`cordis_inspect`（只读报告）· `cordis_define`（记录，不运行）· `cordis_run`（沙箱求值 + 推送浏览器半边）· `cordis_stop`（销毁到静默，定义保留）· `cordis_undefine`（停掉并遗忘）[[9](#ref9)]。

**工具执行管线五段**：`tools/pre-execute`（allow/deny/ask 的可重排 waterfall）→ 单调守卫（无"允许"返回值，只能减权限）→ `tools/execute`（环绕式包装）→ `tools/post-execute`（接受/替换内容或值/拦截）→ 可选的 `finalizeContent` → `tools/result`（冻结的权威结果）[[5](#ref5)]。

**preset 的三类拒绝**：无作用域的挂载目标（会把工具注册成全局）· 一行始终没能就绪（等一个组合从未提供的服务）· 一行把服务发布进了根领域（进程全局，第二份 preset 会撞名）。最后一条由包不变量在每次服务通知时复查，因为一个从定时器或异步续延里发布的行会逃过一次性审计[[3](#ref3)]。

**preset id 规则**：`[a-z0-9][a-z0-9-]*`。id 就是目录名，所以"包含性"是 id 自身的性质，而不是事后的路径检查——`../escape`、`a/b`、绝对路径都在 id 这一层被拒绝[[3](#ref3)]。

---

## References

<a id="ref1"></a>[1] Wang, X., Chen, Y., Yuan, L., Zhang, Y., Li, Y., Peng, H. & Ji, H. *Executable Code Actions Elicit Better LLM Agents (CodeAct).* ICML 2024, PMLR 235:50208–50232. https://arxiv.org/abs/2402.01030

<a id="ref2"></a>[2] Jones, A. & Kelly, C. *Code execution with MCP: Building more efficient agents.* Anthropic Engineering, 2025-11-04. https://www.anthropic.com/engineering/code-execution-with-mcp

<a id="ref3"></a>[3] DeepSeek AI. *`dsh-agent-presets`——每预设的 agent 组合.* https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/preset/agent-presets/README.md

<a id="ref4"></a>[4] DeepSeek AI. *DeepSeek Harness developer preview: Everything is a plugin.* 2026-08-13. https://deepseek.com/harness/en/

<a id="ref5"></a>[5] DeepSeek AI. *Tools（工具管线子系统文档）.* https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/subsystems/tools.md

<a id="ref6"></a>[6] DeepSeek AI. *DSH Base Composition（自动生成的出厂组合图）.* https://github.com/deepseek-ai/deepseek-harness/blob/master/apps/cli/composition.md

<a id="ref7"></a>[7] DeepSeek AI. *Code Runtime（代码执行能力缝）.* https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/subsystems/code-runtime.md

<a id="ref8"></a>[8] DeepSeek AI. *Running benchmarks.* https://github.com/deepseek-ai/deepseek-harness/blob/master/BENCHMARK.md

<a id="ref9"></a>[9] DeepSeek AI. *`@deepseek-ai/dsh-tool-cordis`——自指的 Cordis 工具集.* https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/extensions/tool-cordis/README.md

<a id="ref10"></a>[10] DeepSeek AI. *`@deepseek-ai/dsh-base`——共享核心作为 profile bundle.* https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/bundle/base/README.md

---

**Tags**: `DeepSeek Harness` · `runtime mode` · `agent preset` · `Code Mode` · `CodeAct` · `工具编排`

## 相关笔记

- [[content/posts/self-evolving/20260815-DeepSeek_Harness_3_该给它多大的自由度|20260815-DeepSeek_Harness_3_该给它多大的自由度]]
