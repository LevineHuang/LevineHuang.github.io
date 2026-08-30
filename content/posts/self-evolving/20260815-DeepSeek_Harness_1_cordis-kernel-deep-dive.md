---
draft: true
tags: [harness-engineering, DeepSeek]
---

# 一切皆插件：拆解 DeepSeek Harness 底下的 Cordis 内核

> DeepSeek Harness 系列调研之一 · 2026 年 8 月

---

## 溯源、定义与范围

插件系统不是新发明。1980 年代的 Emacs 就允许用户用 Lisp 重写编辑器自身；2000 年代初的 Eclipse 借 OSGi 把 Java 应用切成可动态装卸的 bundle；Erlang/OTP 更早就把热代码替换写进了运行时。这条工程线索追求的一直是同一件事：**让一个正在运行的系统被改变，而不必停下来**。

与此并行的是另一条更学术的线索。1986 年 Gifford 与 Lucassen 提出**效应系统**（effect system），用类型来刻画"一段计算对环境做了什么"[[1](#ref1)]；2014 年 Petricek、Orchard 与 Mycroft 提出它的对偶——**协效应**（coeffect），刻画"一段计算需要环境提供什么"[[2](#ref2)]。两者都是编译期的静态分析工具，此前很少有人把它们当作运行时机制来用。

Cordis 的主张是把这两条线索接上。

> **Cordis 是一个「时空可组合性」（spatiotemporal composability）的元框架：它把组件对共享上下文的每一次修改建模为可逆效应（revertible effect），使卸载能完整撤销副作用；把组件对上下文的每一项需求建模为反应式协效应（reactive coeffect），使上下文变化能反向通知组件；并将效应上下文与协效应上下文统一为单一的 context 类型，从而构成一种编程范式。**[[3](#ref3)]

这句定义里藏着与传统插件系统的分界线。绝大多数插件系统的可组合性只覆盖"装"这一半：`register()` 有，`unregister()` 靠自觉；依赖检查发生在启动时，之后不再过问。Cordis 要求两件事对称——**卸载必须是加载的严格逆运算**（时间维度），**依赖必须被持续跟踪而不是一次性校验**（空间维度）。DeepSeek 在 2026 年 8 月 13 日以 MIT 协议开源的 DeepSeek Harness（`dsh`），整个产品就是 Cordis 上的一棵插件树[[4](#ref4)][[5](#ref5)]。

本文只谈这一层：context、effect、inject、事件、加载器，以及它们在 dsh 里的具体落地。**不覆盖**只追加会话日志与 Trajectory 回放（那是另一个独立主题）、四种 runtime mode 的取舍、上下文工程与 agent loop 的细节，以及与 Claude Code 等系统的横向对标。之所以先啃这一层，是因为后面四个主题全部建立在它之上——不理解"注册即效应"，就理解不了 dsh 为什么敢说"每一部分都可替换"。

---

## 一、先问一个问题：agent harness 为什么非要一个能拆的内核

**Harness 是模型与真实环境之间的中间层**：它管提示词组装、上下文管理、工具编排、循环驱动、状态、错误恢复、权限与安全。DeepSeek 官方把这件事概括成一个等式——Agent = Model + Harness，模型是灵魂，harness 让灵魂能在真实环境里持续干活[[5](#ref5)]。

那为什么 harness 比一般应用更需要动态组合？我看到三个真实压力。

**第一，能力选择是部署级决策，不是开发级决策。** 同一个"执行 shell 命令"的能力，在笔记本上应该落到本地进程，在 CI 里应该落到容器，在托管服务里应该落到远程沙箱。这个选择不该逼使用者 fork 代码。

**第二，harness 自身要成为可被实验的对象。** dsh 的 Creator mode 允许在运行时检视当前 runtime、在内存里试挂插件、把它们组合成新的预设。这意味着"改 harness"这件事必须能在进程不重启的前提下发生。

**第三，同一进程内不同 agent 需要不同能力集。** 主 agent 能写文件，子 agent 只能读；两个会话各自绑定不同配置的 shell。这要求"服务"不是全局单例，而是可以按作用域隔离的。

我认为这才是 dsh 把插件化推到极端的真正动机——不是为了做生态、招插件作者，而是为了让 harness 本身变成一个可以被反复拆装和度量的实验台。生态是副产品。

---

## 二、五个构件

Cordis 官方把自己浓缩成"五个想法"[[6](#ref6)]。我按抽象层级重排了顺序：先有放东西的地方（context），再有放进去能拿出来的保证（effect），再有找得到东西的规则（inject），再有不用互相认识也能协作的方式（events），最后是把这一切写成文件的能力（loader）。

### 2.1 Context：服务的仓库，而不是全局变量

**上下文（context）是一个服务仓库。** 一个服务在 context 上认领一个稳定的键，比如 `ctx.tools`、`ctx.llm`、`ctx.sessions`；其他插件通过键找到它，而不是 import 某个具体实现[[6](#ref6)]。

机制上，服务是一个继承 `Service` 的类，构造时把自己注册到给定名字下：

```ts
export class GreeterService extends Service {
  constructor(ctx: Context) {
    super(ctx, 'greeter')      // 从此任何插件都能拿到 ctx.greeter
  }
  greet(who: string) { return `Hello, ${who}!` }
}
```

同时用 TypeScript 的声明合并（declaration merging）把 `greeter` 加进 `Context` 接口，让 `ctx.greeter` 在全工程范围内有类型[[7](#ref7)]。这行声明不产生任何运行时代码——运行时靠 `super(ctx, 'greeter')`，编译时靠 `declare module`，两者是一件事的两面。

这跟"全局单例 + 依赖注入容器"的区别在哪？区别在于 context 本身是可以派生和隔离的。dsh 目前在这个仓库里挂了五十余个服务键，其中 26 个被官方标注为可替换的 **seam**（能力缝）[[8](#ref8)]。键是契约，实现是配置。

一个容易被忽视的代价：服务名活在**每应用一个的扁平命名空间**里。harness 已经占掉了 `tools`、`llm`、`fs`、`shell` 这类朴素名字，第三方插件必须自己加前缀避让——文档明确提醒了这一点，但没有强制机制。命名冲突在生态长大之后会是一件麻烦事。

### 2.2 Effect：注册是可以撤销的（时间维度）

**效应（effect）是 Cordis 对"副作用"的运行时封装：每一次注册都自带一个逆操作，由运行时代管。** 这是"时间可组合性"在工程层的落点。

写法上，凡是 Cordis 管不到的资源——定时器、连接、文件监听——都包进 `ctx.effect()` 并返回一个销毁函数：

```ts
ctx.effect(() => {
  const timer = setInterval(() => console.log('tick'), 200)
  return () => { clearInterval(timer); console.log('heartbeat cleaned up') }
})
```

而绝大多数时候你根本不用写它，因为内建的注册 API 本身就是效应：`ctx.on(event, listener)` 卸载时自动摘监听器，`ctx.plugin(child)` 随父插件一起销毁，`ctx.tools.register(...)` 把返回的 disposer 挂到调用它的插件上[[9](#ref9)]。这条规矩在 dsh 的架构文档里被写成一句更强硬的话：不存在需要打补丁的特权内核，你扩展 dsh 的方式是在旁边挂一个插件，而所有注册都是插件卸载时会自行退绕的效应[[10](#ref10)]。

每个已加载的插件实例拥有一个 **fiber**——这一次加载的运行时句柄，它走一个五状态机：

```
PENDING ──▶ LOADING ──▶ ACTIVE ──▶ UNLOADING ──▶ DISPOSED
                   ╲
                    ╲──▶ FAILED
```

- `PENDING`：已声明，但 `inject` 要求的某个服务还不存在
- `LOADING` / `ACTIVE`：`apply` 正在跑 / 已跑完
- `FAILED`：`apply` 或配置校验抛错
- `UNLOADING` / `DISPOSED`：销毁器执行中 / 已彻底拆干净

`fiber.dispose()` 会在**全部清理完成之后**（包括异步销毁器）才 resolve，并递归卸载它挂过的所有子插件[[9](#ref9)]。

这套机制的实际收益是可验证的：教程里那个心跳插件，卸载后 `tick` 立刻停止，控制台按序打出 `heartbeat cleaned up` 再打 `disposed`——没有孤儿定时器，没有"卸载后还在跑"的幽灵。

代价藏在一行不起眼的注意事项里：销毁器按注册的**逆序**开始执行，但多个**异步**销毁器是并发跑的。也就是说，只有同步部分保证了顺序性；如果两步拆卸有先后依赖，你必须把它们塞进同一个销毁器里 `await`。这是一个典型的"形式化承诺"与"工程实现"之间的缝隙——论文谈的是完整可逆，实现给的是"逆序启动 + 并发完成"。

### 2.3 Inject：依赖是反应式的（空间维度）

**`inject` 声明一个插件必需的服务；Cordis 让它停在 PENDING 状态，直到这些服务全部就位。**

```ts
export const inject = ['greeter']
export function apply(ctx: Context) {
  console.log(ctx.greeter.greet('world'))   // 进到这里，greeter 必然可用
}
```

第一层收益很直白：**加载顺序不再由文件顺序决定，而由依赖关系决定**。把 `cordis.yml` 里两行对调，输出一模一样[[7](#ref7)]。这消灭了传统插件系统里那种脆弱的"手工排 boot 序列"。

第二层收益才是真正区别于常规 DI 的地方——**`inject` 不是一次性的启动检查**。如果一个必需服务在运行期消失了（它的提供者被卸载或热替换），每个依赖它的插件也会被卸载，等服务回来再重新加载。文档把这个性质说得很明白：这防止了一个还在运行的消费者持有一个已经不可用的服务引用，因为它自己的注册也在依赖消失时被退绕了[[7](#ref7)]。

用协效应的语言说：`inject` 就是这个组件对上下文的需求规格，而运行时负责在上下文每次变化时按这份规格反向通知它。静态类型系统里的 coeffect 只在编译期检查一次，Cordis 把它变成了一条持续生效的运行时约束。

这也正好解释了为什么"换 provider"在配置层面就能生效：卸掉 `dsh-bash-local` 那一行，挂上另一个 `shell` 提供者，所有 `inject: ['shell']` 的插件干净地对着新实现重启一遍。

不过反应式依赖有它自己的失败模式，而且是**静默的**。一个 `inject` 了无人提供的服务的插件会永远停在 PENDING，不报错、不打印、什么都不做——因为 PENDING 是一个完全合法的状态，提供者可能稍后才挂上。教程用整整一节教你怎么诊断"我的插件为什么一声不吭"，办法是遍历 `ctx.registry` 把 fiber 状态打出来[[11](#ref11)]。一个需要专门章节教用户排查沉默的设计，说明这里的可观测性还欠一层。

### 2.4 类型化事件与 waterfall：不共享服务也能协作

服务解决的是"我要直接调用一个能力"；**事件解决的是"我要宣告一件事，但不关心谁在听"**。

事件名和监听器签名同样通过声明合并注册进 `interface Events`，于是 `ctx.emit` 和 `ctx.on` 全程有类型[[12](#ref12)]。命名沿用 `namespace/action` 约定，让扁平的事件命名空间保持可读。

真正值得琢磨的是**分发模式（dispatch mode）**。同一个事件名只能用它声明的那一种模式分发，模式是事件公开契约的一部分：

| 模式 | 调用 | 语义 |
|---|---|---|
| `emit` | `ctx.emit(name, ...)` | 同步广播；返回值与 promise 都不收集 |
| `parallel` | `await ctx.parallel(...)` | 所有监听器并发跑，一起 await |
| `serial` | `await ctx.serial(...)` | 按序 await，第一个非 `null`/`false`/`undefined` 的返回值获胜并终止后续 |
| `bail` | `ctx.bail(...)` | `serial` 的同步版本 |
| `waterfall` | `ctx.waterfall(..., next)` | 环绕式中间件 |

`waterfall` 是这套体系里最有意思的一个。它是 **around-middleware**：每个监听器拿到参数外加一个 `next()` 续延，它可以加工 `next()` 的返回值，也可以**不调用 `next()` 直接返回**，从而短路掉整条链——Cordis 文档管这叫"否决权"（veto）[[12](#ref12)]。

教程里那个例子很能说明问题。两个监听器：第一个调 `next()` 然后把结果转大写；第二个看到输入含 `blocked` 就直接返回 `** blocked **` 而不调 `next()`。于是：

```
输入 'hello'          → HELLO
输入 'blocked words'  → ** BLOCKED **
```

第二行的执行路径是：监听器 1 调 `next()` → 监听器 2 短路 → 传给 `ctx.waterfall` 的默认实现**根本没跑** → 监听器 1 在回程上把替换结果转成大写。

这套语义在 harness 里承担了全部的策略与拦截职责：`agent/request` 让插件替换掉模型调用配置，`approval/request` 让某条策略代替人来回答权限询问，`tools/pre-execute`、`tools/execute`、`tools/post-execute` 三段包住工具执行[[10](#ref10)]。**一个决策点、任意多个协作者、其中任何一个都可能拥有最终决定权**——这是插件化 harness 能做策略编排的关键。

但 `waterfall` 的强大同时是它的危险。文档把这条纪律写成了仓库级铁律：只做观察或标注的监听器**必须**调用 `next()`；一个日志监听器忘了 `next()`，会静默吞掉所有下游的默认行为[[12](#ref12)]。这是一个纯靠约定维持的不变量，类型系统给不了任何保护。

顺带一个能说明"developer preview"成色的细节：Cordis primer 里的分发模式表列了 4 种，说"每个事件只能是以下之一"；而教程第 4 章开篇就说"`emit` 是五种分发模式之一"并列出了含 `bail` 的 5 行[[6](#ref6)][[12](#ref12)]。文档尚未自洽。dsh 仓库自己给出的补救是给每个事件加 `@mode` 标签，由生成的目录去校验声明与实际分发点是否一致——把一致性问题交给了工具链而不是人。

### 2.5 Loader：把组合写成文件

前四个构件解决了"插件之间怎么相处"。**加载器解决的是"这一次运行到底由哪些插件构成"——而答案是一个 YAML 文件。**

一条配置条目不只有名字：

```yaml
- id: greeter          # 稳定身份
  name: './greeter.ts'
- id: consumer
  name: './consumer.ts'
  disabled: true       # 保留条目，只是不挂载
```

`id` 是关键设计。它给条目一个稳定身份，让加载器能区分"改了一个已有条目"和"删一个再加一个"。没有显式 `id` 的条目每次读取都会拿到一个新生成的 id，于是任何一次配置文件编辑都会让它被判定为"删除 + 新增"而重挂一遍，哪怕它自己那几行一个字都没动[[11](#ref11)]。这是个很容易踩的坑，也很能体现整套设计的取向：**身份先于内容**。

在这之上，dsh 加了自己的两层分发格式[[10](#ref10)]：

- **bundle**：一批 Cordis 配置行加上它们挂载的代码，是分发单位。`dsh-base` 是每个 profile 的第一层（模型适配器、工具、持久化、沙箱与审批策略、设置、凭据、遥测）；`dsh-web-app` 加浏览器应用；`dsh-headless` 加一个完全不起服务的一次性 runner。
- **profile**：一个具名组合，存放在 Harness home 里，列出它叠哪些 bundle，装了哪些树外插件，以及用户自己的 `cordis.patch.yml`。

分层顺序是确定的：从空列表开始，按 profile 列出的顺序叠每个 bundle，然后是 profile 级的 patch，然后是 home 级的，最后是命令行 `--patch` 覆盖层。一个 patch 按 id 定位某行，整体替换它的配置，或者插入新行。想看你这台机器实际启动的树长什么样：

```sh
dsh --profile web --dump-config
```

它打印的任何一行，你都能用自己的 patch 换掉。

还有两个正交能力值得单说。**group** 把一批条目作为一个整体加载卸载；**isolate** 给一个 group 自己的一份服务实例[[13](#ref13)]：

```yaml
- id: group-a
  name: '@deepseek-ai/cordis-plugin-group'
  group: true
  isolate: { shell: true }
  config:
    - name: '@deepseek-ai/dsh-bash-local'
      config: { timeoutMs: 5000 }
    - name: './src/plugin-a.ts'
```

两个 group 各看到一个独立配置的 `shell`，互不干扰。这就是 dsh 能给单个会话配一套不同能力集（agent preset）的底层机制——架构文档里那句"某个服务行需要一个 `isolate` realm"，指的正是这个。

最后是 **HMR**，它不是一个新机制，而是前面所有机制的自然结论：因为卸载会释放全部效应，因为加载遵循依赖关系，所以"替换一个正在运行的插件"就等于"卸载它再加载它"。`cordis-plugin-hmr` 监听文件变动，存盘即重挂：

```
2026-07-22 15:44:36 [I] hmr watching [ '.' ]
2026-07-22 15:44:39 [I] hmr reload plugin at hello.ts
hello from my EDITED plugin
```

我想强调这个因果方向。不是"为了支持热更新所以设计了效应系统"，而是"把注册做成可逆效应之后，热更新掉出来了"。一个设计能让本来很难的功能变成推论，通常说明这个抽象选对了。

---

## 三、Case study：Bash 能力的三角形

抽象讲到这里够多了，看一个真实能力怎么落地。

dsh 把足够通用、需要可替换实现的能力拆成三个角色：**服务定义**（Service Definition）、**服务提供者**（Service Provider）、**消费者**（Consumer）。三者合起来才叫一个 seam；单独任何一个角色都不是[[14](#ref14)]。Bash 执行能力的三角形是这样：

```
   ┌──────────────┐      ┌────────────────────┐      ┌────────────────┐
   │  dsh-shell   │─────▶│   dsh-bash-local   │      │  dsh-tool-bash │
   │   （定义）    │      │     （提供者）      │      │  （消费者/工具） │
   └──────────────┘      └────────────────────┘      └────────────────┘
          ▲                                                    │
          └────────────────────────────────────────────────────┘
                          inject: ['shell']
```

- `dsh-shell` 定义 Cordis 服务以及 Bash 请求/结果类型
- `dsh-bash-local` 在本机执行命令
- `dsh-tool-bash` 把这个能力包装成模型可调用的工具

关键在于**提供者与消费者互不依赖**，它们都只依赖定义。于是换掉 `cordis.yml` 里那一行提供者，定义和工具一个字都不用改。dsh 当前在 `ctx.shell` 这个 seam 下已经有 `bash-local`、`bash-sandbox`、`pwsh-local` 三个实现[[8](#ref8)]。

真正让我觉得这套设计"值回票价"的，是架构文档里的一句话及其后果：文件系统与子进程提供者共享同一个执行世界，所以**把它们指向一个远程沙箱，Bash、PTY 和 LSP 会跟着一起搬过去，不需要为任何一个单独 fork 一份实现**[[10](#ref10)]。换两行配置，整个工具层的物理执行位置就换了。这不是"插件多"，这是"缝切在了对的地方"。

同一张能力图上还有一处让人多看两眼的地方：`ctx.subagents` 这个 seam 下挂着六个提供者，其中包括 `subagent-codex` 和 `subagent-claude-code`[[8](#ref8)]。也就是说，在 dsh 的抽象里，"一个子 agent"和"另一家公司的整个编码 agent 产品"占据同一个接口位置。架构文档自己的说法是，子 agent 提供者的差异跨度极大，从一个全新的子进程 agent 到另一个产品里的一次委派回合，都藏在同一个接口后面。

---

## 四、回到形式化：可逆效应与反应式协效应

现在可以把工程细节和论文对上了。Cordis 论文的技术路线是**把经典的 effect 与 coeffect 概念提升（lift）为运行时机制**[[3](#ref3)]：

- **可逆效应**（revertible effect）：每一次上下文变换都携带一个逆变换，由运行时跟踪。对应工程里的 `ctx.effect()` 与自动退绕的注册 API。
- **反应式协效应**（reactive coeffect）：上下文的每一次变化，都按组件的协效应规格通知该组件。对应工程里的 `inject` 与"服务消失则依赖者卸载、服务回来则重新加载"。
- **统一的 context 类型**：效应上下文与协效应上下文被合并为同一个类型——这正是为什么 `ctx` 既是你注册东西的地方，也是你索取东西的地方。

论文进一步把这些机制打包成**组件**（component）的概念，给出一套动态组合的演算，其元理论把单个组件的时空可组合性推广到整个交错组件系统[[3](#ref3)]。

四个概念的对应关系，可以这样看：

| 维度 | 经典概念 | 关心的问题 | Cordis 的运行时对应 | dsh 里的样子 |
|---|---|---|---|---|
| 时间 | effect（1986） | 计算对环境做了什么 | 可逆效应 | `ctx.effect()`、自动退绕的注册、HMR |
| 空间 | coeffect（2014） | 计算需要环境什么 | 反应式协效应 | `inject`、PENDING、依赖消失即卸载 |

需要非常明确地标注证据成色：这篇论文的状态是 **2026 年 8 月 13 日的草稿**，仓库首页自己挂着提示，说这是一份正在积极修订的预印本，内容可能大幅变动，引用时请核对最新版[[3](#ref3)]。我没能取到 PDF 全文，上面对形式化部分的复述完全基于官方摘要，没有读到定理陈述与证明。所以更准确的说法是：**Cordis 声称其元理论覆盖了整个系统级的时空可组合性，这一主张目前尚未经过同行评议**。

还有一个耐人寻味的数字对比。承载着这套形式化野心的 `cordiverse/cordis` 仓库，抓取时约 120 个 star、15 个 fork、548 次提交[[15](#ref15)]——一个典型的小众 PL 项目体量。它被 DeepSeek 直接 vendor 进 `dsh` 仓库当作底座，一夜之间获得了几个数量级的曝光。这大概是 2026 年最不寻常的技术采纳路径之一：一个前沿模型公司的旗舰基础设施，把赌注押在了一个几乎没人用过的编程范式上。

---

## 五、这套设计买到了什么，代价是什么

**买到的：**

一，**扩展点是被枚举的，而不是被发现的**。dsh 架构文档有一张"新行为该往哪放"的表，把二十来种常见需求逐条映射到确定的机制：加模型提供者就在 `ctx.llm` 上注册适配器；加模型可见的能力就注册到 `ctx.tools`，它的 schema 会自动加入提示词组装（教程第 7 章用不到二十行代码走完了这条路径，`inject: ['tools']` 等注册表就位、`ctx.tools.register()` 挂上工具、卸载时自动注销）[[10](#ref10)][[16](#ref16)]；要拦截一次请求就用对应的 `agent/*` 或 `tools/*` 事件。这张表本身就是一种架构约束——它明示了"如果你的需求不在表上，你可能想错了"。

二，**一次提供者替换改变整个产品**，前面那个远程沙箱的例子已经说明了。

三，**可实验性**。因为组合是一份可 dump、可 patch 的配置树，"换掉 agent loop 跑个对照实验"这件事在成本上从"改代码"降到了"改一行 YAML"。对一个想做 harness 自我进化研究的团队来说，这是刚需而非锦上添花。

**代价：**

一，**认知负担被前置了**。理解 dsh 的一个功能，你得先理解 Cordis；架构文档开篇就写着"读 `packages/` 下任何东西之前先读这个，它假设你已经懂 Cordis"，并且直接建议你**用一个 agent 去探索代码库**[[10](#ref10)]——文档承认了人类直接读这棵树是有难度的。

二，**沉默失败是主要故障模式**。PENDING 不报错，忘记 `next()` 不报错，配置条目缺 `id` 导致的多余重挂也不报错。这类问题在编译期完全不可见。

三，**扁平命名空间与约定式纪律**在生态规模下的可持续性没有被验证过。目前所有插件都出自同一个团队，第三方插件大量涌入之后会发生什么，现在没有数据。

---

## Future Challenges

1. **可逆性的边界在哪里。** 论文承诺"完全撤销副作用"，但运行时只能撤销它跟踪得到的效应。一个插件往磁盘写了文件、往远端 API 发了请求、改了别的进程的状态——这些效应在语义上不可逆。当前设计把它们推给开发者的 `ctx.effect()` 销毁器来手工补偿，而这恰恰是最容易写错的地方。真正难的是：如何在类型或工具层面把"未被跟踪的副作用"标记出来。

2. **异步销毁的顺序语义。** 逆序启动、并发完成，意味着"完整撤销"在异步场景下只是近似成立。多个插件的异步销毁器之间若存在隐式时序依赖（比如 A 必须在 B 关闭连接之后才能删除临时目录），当前机制无法表达。补救办法是把它们合进同一个销毁器，但那要求跨插件的开发者事先知道彼此存在——这违背了插件化的初衷。

3. **短路语义的可验证性。** waterfall 的"必须调 `next()`"是一条纯约定。一条错误的短路会静默改变全系统行为，且症状离原因很远（用户看到的是"某个默认策略没生效"，而不是"某个日志插件忘了 next"）。这类问题需要的是运行时的 waterfall 链路追踪，而不是更多文档。

4. **静默 PENDING 的可观测性。** 依赖驱动加载的代价是，"什么都没发生"和"依赖没满足"在外部表现上完全一样。dsh 已经有 `--dump-config` 和 registry 遍历，但都需要用户主动去查。一个更好的默认行为可能是：启动收敛之后，把仍处于 PENDING 的 fiber 及其缺失依赖统一报告一次。难点在于判断"收敛"——因为提供者随时可能后到，这在语义上是合法的。

5. **扁平命名空间的演化路径。** 五十余个服务键已经把 `tools`、`llm`、`fs`、`shell`、`web` 这类通用词占满了。第三方插件的命名冲突不是"会不会"而是"什么时候"。而一旦生态里出现了两个都叫 `ctx.memory` 的服务，`isolate` 只能在 group 级别缓解，无法解决跨 group 的语义歧义。

6. **形式化与实现的差距尚未被度量。** 论文的元理论声称把单组件的可组合性推广到整个交错系统，但没有公开的一致性测试说明 Cordis 的 TypeScript 实现在多大程度上满足这些定理。对一个把"每一部分都可替换"当作卖点的系统，这里缺一个类似 Jepsen 之于分布式数据库的验证工具。

7. **API 稳定性本身是风险。** dsh 的 README 用全大写警告"会有破坏兼容性的变更"，官方也说核心插件与 API 会继续演化[[4](#ref4)][[5](#ref5)]。对第三方插件作者来说，现在投入的适配成本有多少会在几个版本之后归零，是一个无法估算的量。

---

## 结语

如果只让我留下一句话：**Cordis 的贡献不是"又一个插件系统"，而是把"卸载"提升到了与"加载"同等的形式地位。** 一旦你要求每次注册都携带自己的逆运算、每项依赖都被持续跟踪，热更新、provider 替换、按会话隔离能力集、运行时组装新 agent 预设——这些原本各自需要专门机制的功能，就都变成了同一条原理的推论。

这套东西是不是最终会被证明为一种"组织发明"级别的设计，现在言之尚早。但它至少提出了一个值得所有 agent 基础设施作者认真回答的问题：**你的系统能不能把自己拆掉，再装回去？**

---

## Citation

> Levine.《一切皆插件：拆解 DeepSeek Harness 底下的 Cordis 内核》. 2026 年 8 月.

```bibtex
@misc{cordis-kernel-2026,
  title  = {一切皆插件：拆解 DeepSeek Harness 底下的 Cordis 内核},
  author = {Levine},
  year   = {2026},
  month  = {August},
  note   = {DeepSeek Harness 系列调研之一}
}
```

---

## References

<a id="ref1"></a>[1] Gifford, D. K. & Lucassen, J. M. *Integrating functional and imperative programming.* Proceedings of the 1986 ACM Conference on LISP and Functional Programming, 1986. https://dl.acm.org/doi/10.1145/319838.319848

<a id="ref2"></a>[2] Petricek, T., Orchard, D. & Mycroft, A. *Coeffects: a calculus of context-dependent computation.* ICFP 2014, pp. 123–135. https://dl.acm.org/doi/10.1145/2628136.2628160

<a id="ref3"></a>[3] Cordiverse. *A Programming Paradigm for Spatiotemporal Composability.* Draft of August 13, 2026（预印本，持续修订中）. https://github.com/cordiverse/paper

<a id="ref4"></a>[4] DeepSeek AI. *deepseek-ai/deepseek-harness — README.* 2026. https://github.com/deepseek-ai/deepseek-harness

<a id="ref5"></a>[5] DeepSeek AI. *DeepSeek Harness developer preview: Everything is a plugin.* 2026-08-13. https://deepseek.com/harness/en/

<a id="ref6"></a>[6] DeepSeek AI. *Cordis Primer.* deepseek-harness/docs/cordis-primer.md. https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/cordis-primer.md

<a id="ref7"></a>[7] DeepSeek AI. *Cordis tutorial, ch.3: Services.* https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/cordis-tutorial/03-services.md

<a id="ref8"></a>[8] DeepSeek AI. *Capability Seams And Core Services.*（自动生成） https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/capability-seams.md

<a id="ref9"></a>[9] DeepSeek AI. *Cordis tutorial, ch.2: Lifecycle and effects.* https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/cordis-tutorial/02-lifecycle-and-effects.md

<a id="ref10"></a>[10] DeepSeek AI. *DeepSeek Harness Architecture.* https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/architecture.md

<a id="ref11"></a>[11] DeepSeek AI. *Cordis tutorial, ch.6: Composition and HMR.* https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/cordis-tutorial/06-composition-and-hmr.md

<a id="ref12"></a>[12] DeepSeek AI. *Cordis tutorial, ch.4: Events.* https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/cordis-tutorial/04-events.md

<a id="ref13"></a>[13] DeepSeek AI. *Services and dependencies（含 Service isolation）.* https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/develop/framework/service.md

<a id="ref14"></a>[14] DeepSeek AI. *Three-role capability design.* https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/develop/practice/index.md

<a id="ref15"></a>[15] Cordiverse. *cordiverse/cordis — Meta-Framework of Spatiotemporal Composability.* https://github.com/cordiverse/cordis

<a id="ref16"></a>[16] DeepSeek AI. *Cordis tutorial, ch.7: Into the harness.* https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/cordis-tutorial/07-into-the-harness.md

---

**Tags**: `DeepSeek Harness` · `Cordis` · `插件架构` · `effect / coeffect` · `agent harness` · `动态组合`

## 相关笔记

- [[content/posts/self-evolving/20260815-DeepSeek_Harness_1_能自己拆自己的机器|20260815-DeepSeek_Harness_1_能自己拆自己的机器]]
