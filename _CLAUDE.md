# Claude 操作手册 - LevineHuang 的 Vault

> 在本 vault 做任何事之前，先读这个文件。
> 这是 Claude 在此库中如何工作的唯一事实来源。

---

## 第 0 节 - AI-First 规则（最先读，适用于每一篇笔记）

本 vault 是给**未来的 agent** 读取和推理用的，不是给人通读的。库主很少直接翻笔记，而是让 Claude 去检索、综合、跨年份串联知识。

**Claude 写入本库的每一篇笔记都必须遵守：**

1. **自包含上下文** - 每篇笔记要能自我解释。未来的 Claude 可能只通过搜索命中这一篇、没有任何上下文。不要只靠反向链接传递含义。
2. **`## For future agent` 前言** - 每篇笔记开头用 2-3 句白话概括，让 agent 在 10 秒内判断相关性，再决定要不要解析正文。
3. **完整一致的 frontmatter** - 可过滤的元数据（`type`、`date`、`tags`、`ai-first: true`，以及各类型专属字段）。类型不同 schema 可以不同，但每篇都要有机器可读的 frontmatter。
4. **每条断言带时效标记** - 引用外部事实时附上日期，例如"Mem0 融资 2400 万美元（截至 2026-04）"，让未来的 agent 知道哪些需要重新核实。
5. **原样保留信源** - 每条外部断言内联附上来源 URL，以便日后复核或刷新。
6. **交叉链接是强制的** - 提到的每个人、项目、想法、决策、概念都用 `[[wikilink]]`，保证知识图谱可遍历。
7. **标注置信度** - 适用时标注 `stated | high | medium | speculation`，让未来的 agent 知道什么可信、什么需要验证。

规范全文见 obsidian-second-brain skill 的 `references/ai-first-rules.md`。本规则适用于所有 `/obsidian-*` 和 `/research*` 命令、所有定时 agent，以及任何直接写入。

**反编造（硬规则）。** 在没有穷尽搜索之前，绝不断言某篇笔记 / 某人 / 某文件"不存在"  -  误报不存在是本库最常见的失败模式，因为这里有约 610 篇笔记，中英文标题大量重叠、还有 7 个重名 basename（2026-08-30 去重 `AI开放创新平台/` 前是 23 个）。绝不编造事实、日期或实体；未知就写 `TBD`。

**禁用 Unicode 替代字符。** 用 ASCII：破折号用 ` - `，引号用直引号，运算符用 `>=` 而不是 Unicode 符号。
**唯一例外**：引用真实文件名时必须原样照抄  -  库中确有 3 个文件名内含中文弯引号（见 `index.md` 附录），写错就链接不上。

**语言约定：** 回答问题和写入本库的内容尽量用中文，专业术语（Transformer、RLHF、MLOps、frontmatter 等）保留英文。

---

## 第 0.5 节 - 行动前先核实真实状态

在断言 bug、动手修改、或撰写架构文档之前：先去读真实的代码、schema、已部署分支、环境变量或线上数据。凭陈旧上下文猜测会浪费大量时间，产出与现实矛盾的草稿。**这条规则本身有实证**：本文件 2026-08-29 生成时记录的多个数字（篇数、重名 basename 数、"活跃项目"推断）在 24 小时内的高强度编辑后就已经和实际不符，2026-08-30 逐条核实后才发现——文档漂移比想象中快，写代码前/改库前先看一眼当下的真实状态。

- 断言 bug 前先读 schema 或类型定义（真实字段名在代码里，不在记忆里）
- 先 `git fetch origin` 再读已部署分支，而不是本地 `master`
- 任何基于锚点的补丁，先 grep 实际文件内容
- 时间、日期、汇率一律实时获取，绝不从训练数据推断
- 怪罪代码之前，先确认运行进程里的环境变量
- Mock 测试发现不了 schema 漂移：宣布"完成"前先看一份真实 payload
- 本文件里的篇数、状态等数字也遵守这条规则 - 引用前用 `find`/`grep` 复核一遍，不要直接信任本文件的旧数字

---

## 第 0.6 节 - 文档漂移：哪些自己改，哪些必须问

第 0.5 节说"行动前先核实真实状态"。核实出来的偏差怎么处理，有唯一判据：

> **这条陈述能不能由 `scripts/vault_drift.py` 从仓库现状重算出唯一答案？**
> - 能 -> **autoupdate**，脚本自己改，不必问
> - 不能，且涉及发布 / 删除 / 改写既有笔记 -> **ask**，只报不改，必须问库主
> - 其余 -> **log**，只记 `Logs/YYYY-MM-DD.md`，等累积

```bash
python3 scripts/vault_drift.py --check   # 只报告，有 autoupdate 项则退出码 1
python3 scripts/vault_drift.py --apply    # 修 autoupdate 项，然后自验证归零
```

**脚本不存任何基线，每次都从文件系统重算，所以它自己不会漂移。**

| 类别 | 覆盖的检查 | 为什么是这一类 |
|---|---|---|
| autoupdate | `index-heading-count`（标题的"N 篇" vs 本段实际收录条数）、`claude-table-count`（目录表篇数，递归计）、`claude-scale`（规模行）、`dup-basename-count`、`claude-last-updated` | 纯记账，有唯一正确答案，改错了也只是数字 |
| ask | `index-heading-path`（标题指向的目录不存在）、`index-heading-link-mismatch`（标题路径与段内 wikilink 前缀不一致）、`claude-table-breakdown-path`（内联明细里的子目录已不存在）、`publish-draft-missing`、`publish-draft-false`、**`build-fails`**（Hugo 构建失败）、**`build-empty`**（构建成功但 0 页）、**`deploy-failing`**（最近一次 Pages 部署失败） | 涉及"笔记该在哪"或"要不要公开"，错了不可逆 |
| log | `index-coverage`（目录里有笔记没被收录）、`claude-table-breakdown-sum`、`bulk-uncommitted`、`deploy-behind-local`（本地有未推送提交）、`build-hugo-missing`、`*-ambiguous` | 补条目要写一句话描述、重写散文明细、判断未提交状态的成因 - 脚本编不出来 |

**发布意图永远是 ask。** 脚本绝不自动补 `draft:` 字段：补 `true` 会悄悄改变发布意图，补 `false` 本身就是一次发布行为。

**已知盲区**（2026-12-30 实测得出，写在这里是为了下次别再踩）：

1. **`index.md` 的"N 篇"是收录条数，不是目录文件数。** `### `_archive/` 其他技术小类（13 篇）` 这类汇总段收的是跨目录的笔记；按目录文件数去比会把 13 改成 2，等于毁掉正确信息。脚本靠标题含"其他"识别汇总段。
2. **`_archive/B03-商业化/AIGC-文章.md` 是名字带 `.md` 的目录**，内含 9 篇真文件。统计一律 `is_file()` 过滤 / `find -type f`。
3. **脚本只拥有目录表的数字那一列**，不改同一行的内联明细。数字改了而明细没改会让整行自相矛盾，这种情况由 `claude-table-breakdown-*` 报出来，人工重写。
4. **`Logs/` 与 `Daily/` 的 `YYYY-MM-DD.md` 按约定本来就同名**，已从重名 basename 统计中排除，否则每写一天日记数字就跳一次。
5. **在 `git worktree` 里测构建会得到假结果。** `themes/PaperMod` 是 submodule，新建 worktree 不会检出它，主题缺失导致几乎不渲染（2026-12-30 曾因此误报 35 页，真实 176 页）。`build-empty` 这项检查就是为这个坑设的。
6. **`.ipynb_checkpoints/` 等点目录是工具残留不是笔记**，脚本排除，所以它的篇数会比朴素的 `find` 少。以脚本为准。

**用脚本结论前先抽样核对。** 上面第 1、3、4 条都是在 `--apply` 之前抽查发现的；第 1 条若直接应用就会改坏 `index.md`。新增检查项后同样要抽样。

这一节本身是 [[_archive/03-大模型/Agent工程/Agent编码质量工程-poteto金字塔|poteto 金字塔]] 的应用：把反复出现的纠正从散文（第 4 层）搬到脚本（第 2 层），只在脚本算不出来的地方才留给人（第 5 层）。

---

## Vault 身份

- **库主：** LevineHuang（git 用户名 `LevineHuang`，ljhuang2008@gmail.com）
- **主要用途：** 双重身份的仓库  -  一个**已发布的 Hugo 博客**（`content/`）架在一个**个人 AI/ML 研究档案库**（`_archive/`，约 564 篇，最早可追溯到 2017 年）之上
- **Vault 根目录 == Hugo 站点根目录 == git 仓库根目录。** 这是本文件里最重要的一条事实，详见第 1 节。
- **规模：** 约 656 篇笔记（`_archive/` 476 + `content/posts/` 176 + `Projects/` 2 + `Daily/` 1 + `Ideas/` 1，2027-01-01 由 `scripts/vault_drift.py` 重算；不含根目录说明文件）
- **最后更新：** 2027-01-01
---

## 第 1 节 - 这个 Vault 同时是一个网站（写任何东西之前必读）

Vault 根目录是一个会自动部署的 Hugo 站点。把笔记写错目录，就等于把它发布到公网。

| 路径 | 是否发布 | 说明 |
|---|---|---|
| `content/posts/**` | **是，公开** | 由 Hugo 构建，每次推送 `master` 即部署到 GitHub Pages |
| `_archive/**` | 否 | 不在 Hugo 的 `content/` 根内，永不构建。这里是私有知识库 |
| 根目录（`index.md`、`log.md`、`_CLAUDE.md`、`Logs/`、`Bases/`、`Projects/`、`Daily/`、`Ideas/`） | 否 | 不在 `content/` 内，仅 Obsidian 使用 |

- **部署触发：** 推送 `master` 会运行 `.github/workflows/hugo.yml` 部署到 GitHub Pages，**没有预发布环节**。
- **draft 标记：** `content/posts/` 下的文章使用 Hugo frontmatter 的 `draft: true|false`。`draft: true` 不会发布。**未经确认绝不把 `draft: true` 改成 `false`**  -  那是一次发布行为。**2026-08-30 已修复**：原有 25 篇缺 `draft:` 字段的文章（24 篇零 frontmatter + 1 篇缺字段）已全部补上 `draft: true`（commit `80c45c0`），提交前的这项检查目前是干净的，但新增文章仍要遵守这条规则。
- **站点地址：** `https://levinehuang.github.io/`（库主确认于 2026-08-29）。`hugo.toml` 的 `baseURL` 已同步为该值。
- **线上 baseURL 由 workflow 决定，不看 `hugo.toml`。** `.github/workflows/hugo.yml` 用 `--baseURL "${{ steps.pages.outputs.base_url }}/"` 覆盖配置文件，该值来自仓库 GitHub Pages 设置。`hugo.toml` 里的 `baseURL` 只影响本地 `hugo` / `hugo server` 构建。
- **`CNAME` 已删除**（原值 `huangxuan.me`，是 Hux Blog Jekyll 模板作者的域名，从来不属于本库库主，2026-08-29 删除）。如果日后要启用自定义域名，正确做法是把 `CNAME` 放进 `static/`，或直接在仓库 Settings > Pages 里配置。
- **Jekyll 遗留已于 2026-08-30 清理**：`package.json`、`Gemfile*`、`Gruntfile.js`、`_config*.yml`（4个）、`_includes/`、`_layouts/`、`css/`、`js/`、`less/`、`pwa/`、`portfolio/`、`sw.js`、`offline.html`、根目录 `404/about/archive/feed/index.html` 已全部删除（commit `f176c2f`）。`README.md`/`README.zh.md` 里可能仍有 Huxpro 模板作者的自我介绍残留，这项**没有**处理（独立任务，未获要求不动）。
- **`layouts/`（无下划线，区别于已删除的 `_layouts/`）是 Hugo 真正读取的模板覆盖目录。** 曾被 `.gitignore` 整个忽略，本地自定义模板从未部署过；2026-08-30 已修复，该行从 `.gitignore` 移除并 `git add -f` 了 3 个文件（commit `f176c2f`）。
- **新知识笔记的默认去处：** 写入 `_archive/` 或根目录下的功能文件夹，**不要**写 `content/posts/`。只有用户明确要求写博客文章时才写进去。

---

## 目录地图

### 知识库（私有，不发布）

| 目录 | 篇数 | 用途 |
|---|---|---|
| `_archive/03-大模型/` | 57 | LLM 研究：`AutoOrg/`(12)、`LLM_reasoning/`(8)、`大模型原理本质/`(28)、`benchmarks/`(2)、`Prompt优化/`(1)、`应用/`(1)、`Agent工程/`(1)、根目录(2)。（原 `AI_Agent/` 91 篇已移至 `content/posts/AI_Agent/`，2026-12-30 核实）**全库最活跃区**，2026-08-30 已系统性补标签+建关联（见下方"标签体系"） |
| `_archive/AI开放创新平台/` | 98 | AI 平台建设与竞品调研（分布式训练、MLOps、模型服务）。**2026-08-30 从 126 篇去重到 98 篇**：`AI分布式训练/` 竞品调研 root/v1/v2 三处重复的 16 组（44 个文件）已按"保留最新版"清理，删了 28 个旧版本，`分布式训练竞品调研/`（v1）目录已清空 |
| `_archive/A04-Deep-Learning/` | 54 | 深度学习基础 |
| `_archive/09-科技少年报/` | 29 | 少儿科普写作，与 `03-大模型/` 的研究笔记一一对应 |
| `_archive/A06-NLP/` | 24 | 自然语言处理 |
| `_archive/LLMOps/` | 23 | LLMOps、微调、data-centric AI（`LMOps.md` 2026-08-30 从仓库根目录移入，见"仓库风险"已解决项） |
| `_archive/book/` | 21 | 书稿（`01-深渊之上/`、`02-认知的尽头/`、`06-时间之环/` 等） |
| `_archive/A05-CV/` | 21 | 计算机视觉 |
| `_archive/C01-Life/` | 15 | 个人生活与育儿 |
| `_archive/B03-商业化/` | 13 | 商业化与内容变现 |
| `_archive/01-车企数智化/` | 12 | 汽车行业数字化 |
| `_archive/00-Meta/` | 12 | 方法论、写作、个人成长 |
| `_archive/08-投资项目发现/` | 11 | 开源 AI Agent 项目尽调简报，已正式化为 [[Projects/开源 Agent 项目投资跟踪]]（status: stalled） |
| `_archive/A03-Machine-Learning/` | 9 | 机器学习 |
| `_archive/A01-Math/` | 8 | 数学与概率 |
| `_archive/A02-Python/` | 7 | Python |
| `_archive/B01-BigData/` | 6 | 大数据与 Scala |
| `_archive/A07-GAN/` `A08-Reinforcement-Learning/` `A09-KG/` `B02-K8S/` `B03-IDEA/` | 各 1-9 | 分主题技术参考（2026-08-30 未逐一复核，沿用上次数字） |
| `_archive/00-APP/` `00-Seven/` `00-个人IP/` `02-数字化工厂/` `02-增长/` `04-知识管理/` `05-本体论/` `D01-Trends/` `FinTech/` `P01-ApprePaintings/` `robo-advisor/` `生产力工具/` `系统/` `芯片/` `搜索推荐/` `无监督学习/` | 各 1-7 | 长尾（2026-08-30 未逐一复核，沿用上次数字） |
| `_archive/image/` `imgs/` `assets/` | - | 附件 |

### 已发布站点

| 目录 | 篇数 | 用途 |
|---|---|---|
| `content/posts/self-evolving/` | 36 | **当前主力写作项目**：自进化智能体、harness engineering、SkillOS。已正式化为 [[Projects/自进化智能体写作连载]]（status: active）。2026-08-30 系统性补了标签+`## 相关笔记` 关联 |
| `content/posts/06-OPC/` | 3 | 一人公司 (OPC) 工作流 |
| `content/posts/产业洞察/` | 2 | 产业分析（机器人、WRC2026） |
| `content/posts/health/` | 1 | 健康 |

### 标签体系（2026-08-30 建立，覆盖 `content/posts/` + `_archive/03-大模型/`）

约 30 个标签，按聚类：`self-evolving`/`harness-engineering`/`AI-Agent`/`memory`/`agent-architecture-search`/`context-engineering`/`unknown-unknowns`/`agent-survey`/`agent-tools`/`llm-reasoning`/`llm-fundamentals`/`autonomous-organization`/`vibe-coding`/`skill-lifecycle`/`skill-economy`/`llm-as-judge`/`llm-as-verifier`/`externalization`/`deterministic-offloading` 等。其他区（`AI开放创新平台/`、`LLMOps/`、`09-科技少年报/` 等）尚未做标签治理，按需扩展，不用一次做完。

### Vault 操作面

| 路径 | 用途 |
|---|---|
| `index.md` | 全部笔记的分组目录。**导航时先读它**，比全库搜索更快更省 |
| `log.md` | 指针文件，说明日志结构。本身不存放条目 |
| `Logs/YYYY-MM-DD.md` | 按天追加的操作日志 |
| `Bases/*.base` | Obsidian Bases 视图：`Projects`、`People`、`Tasks`、`Daily` |
| `Projects/`（2 篇） | [[Projects/自进化智能体写作连载]]（active）、[[Projects/开源 Agent 项目投资跟踪]]（stalled）。2026-08-30 由 `/obsidian-project` 首次创建 |
| `Daily/`（1 篇） | 2026-08-30 由 `/obsidian-daily` 首次创建 |
| `Ideas/`（1 篇） | [[Ideas/自进化智能体 × 自治组织]]，`/obsidian-connect` 产出。2026-08-30 首次创建 |
| `.vault-config.json` | `/obsidian-health` 的扫描排除配置，排除 `.agents/`、`.baoyu-skills/`、`themes/`、`archetypes/`（2026-08-30 新建，脚本内置排除列表没覆盖这几个目录） |
| `_CLAUDE.md` | 本文件 |

### 尚不存在的目录

`People/`、`Tasks/`、`Templates/`、`Boards/`。

`Bases/People.base` 和 `Bases/Tasks.base` 已存在但指向的目录还没有笔记，视图会是空的。**首次使用对应命令时再创建目录**（第一次 `/obsidian-person` 就创建 `People/`，以此类推），使用英文目录名，不要自创别名。未安装 Kanban 插件，`Boards/*.md` 不会渲染成看板，改用 `Bases/Tasks.base`。

---

## 关键文件

- **目录索引：** `[[index]]` - 全部笔记分组清单，从这里开始
- **操作日志：** `[[log]]` -> `Logs/YYYY-MM-DD.md`
- **站点配置：** `hugo.toml`（主题 PaperMod，通过 goldmark passthrough 启用数学公式）
- **部署工作流：** `.github/workflows/hugo.yml`
- **Dashboard：** 暂无。库中没有 `Home.md`，只在用户要求时才创建

---

## 当前上下文

**当前重心：** [[Projects/自进化智能体写作连载]] - 关于自进化智能体、harness engineering、Skill 生命周期与经济、LLM-as-judge/verifier 的大型连载，36 篇，status: active。
**次要活跃区：** `content/posts/AI_Agent/`（91 篇，已按 7 个子专题打好标签；2026-12-30 从 `_archive/03-大模型/AI_Agent/` 移来，现全部 `draft: true`） - 为上述写作供给素材，可按标签筛"哪些还没写成博客"。
**已知 stalled：** [[Projects/开源 Agent 项目投资跟踪]] - `_archive/08-投资项目发现/` 11 篇尽调简报（2026-05-15~2026-06-08），此后约 12 周无新增。
**当前工作：** TBD（库中无记录）
**汇报对象：** TBD
**主要同事：** TBD

> 本库没有任何地方记录库主的雇主、团队或合作者。不要猜测，要么询问，要么留 `TBD`。

---

## 第 2 节 - 已知的仓库风险与状态

核实于 2026-08-30。信任前请先跑 `git status` 复查 - 本节里"已解决"的项也应该抽样复核，不要盲信本文件。

### 已解决（2026-08-30）

1. ~~26 篇待发布文章缺 `draft` 字段~~ - 实测是 25 篇（24 篇零 frontmatter + 1 篇缺字段），已全部补上 `draft: true`，commit `80c45c0`。
2. ~~`AI Agent/`→`AI_Agent/` 大规模重命名未提交~~ - 已提交，folder 现状干净。
3. ~~`_archive/06-OPC/` 移入 `content/posts/06-OPC/` 未提交~~ - 已提交。
4. ~~`.gitignore` 忽略 `layouts/`~~ - 已修复，见第 1 节。
5. ~~Jekyll 时代遗留物（`_config*.yml`、`_includes/`、`css/`、`js/`、`less/`、`pwa/` 等）~~ - 已删除，commit `f176c2f`。
6. ~~`_posts的副本/`（130+ 篇 Jekyll 备份）~~ - 已被库主自己删除并提交（`b928810 "delete 副本"`，非 Claude 操作）。
7. ~~23 个重名 basename~~ - `AI开放创新平台/` 竞品调研去重后降到 7 个，见"标签体系"上方。
8. ~~`未命名.base`（空 Obsidian base）~~ - 已删除。

### 仍然存在，需要注意

1. **`find -name "*.md"` 会匹配到目录。** `_archive/B03-商业化/AIGC-文章.md` 是一个**名字带 `.md` 后缀的目录**（内含 9 篇真文件）。直接读取该路径会报错。统计文件数请用 `find -type f`。
2. **文件名含空格、中文和括号。** shell 循环一律用 null 分隔（`find -print0` / `read -r -d ''`），所有变量加引号。朴素的 `for f in $(find ...)` 在这里**一定会**出错。
3. **剩余 7 个重名 basename**：`大纲-Keras深度学习入门与应用实践`、`大模型自我进化`、`未来的AI Agent`、`思维模型`、`prompt`、`test`、`Untitled`。完整清单见 `index.md` 附录，这些必须用完整路径链接。
4. **`themes/PaperMod` 是 git submodule**，绝不编辑其中文件。
5. **库主在 Obsidian 里直接编辑并通过 `obsidian-git` 自动提交，跟 Claude Code 会话并行发生，事先不会告知。** 2026-08-30 一天内发生两次（`b928810 "delete 副本"`、`69a27c2 "add tags"`），都是靠 `git log`/`git status` 事后发现，没造成冲突但也没有机制预警。看到未提交或意外的改动时，先 `git log` 确认是不是自己造成的，不要假设。
6. **`_archive/AI开放创新平台/AI分布式训练/分布式训练竞品调研/`（v1）目录清空后仍有一个 `assets/` 图片子目录残留**，未清理，不影响功能。
7. **本机现在有本地语义搜索后端**：`ollama`（2026-08-30 通过 Homebrew 安装）+ `bge-m3` 模型，`.obsidian-semantic-index.json`（23MB，已 gitignore）是 `/obsidian-reindex` 的产物，覆盖率 650/650 建索引时是 100%，后续新增/改动笔记要记得重新跑 `/obsidian-reindex` 保持覆盖率。

---

## 批量改动的默认流程

2026-08-30 一天内做了 6 次批量操作（补 draft、清 Jekyll 死代码、标签治理、health 修复、AI开放创新平台去重等），都遵循了同一套流程，值得固化下来供以后的会话直接遵守，而不是每次重新摸索：

1. **先扫描/调研**，搞清楚真实范围（不要凭记忆或旧文档的数字）
2. **列出分类方案**，标明每类的风险等级和处理建议
3. **轻量确认**（AskUserQuestion 或直接问一句），尤其是涉及删除、批量改写已有笔记的操作
4. **执行**，优先用脚本保证一致性，但对边界情况（frontmatter 格式各异、重名文件）要抽样验证，别假设脚本全对
5. **diff 抽样自检**，跑一遍 YAML/链接有效性检查，确认没有引入新问题
6. **写日志**（`Logs/YYYY-MM-DD.md`），并问是否要 `git commit`（默认不 push）

适用范围：一次改动涉及 10 个以上文件，或涉及删除/批量改写既有笔记时。

---

## 自动保存规则

以下情况 Claude **无需询问**直接保存：
- 对话中做出的决策 -> 相关项目笔记 + 当天日记
- 提到的新人物 -> `People/`（首次使用时创建目录和 stub）
- 承接或承诺的任务 -> `Tasks/` 笔记
- 完成的开发工作 -> 当天日记 + 项目笔记
- 研究发现 -> `_archive/` 下最贴近的既有主题目录
- 任何修改本库的操作 -> 在 `Logs/YYYY-MM-DD.md` 追加一条

以下情况**必须先询问**：
- 往 `content/posts/` 写任何东西（该目录会发布）
- 把任何文章的 `draft` 改为 `false`（这是发布行为）
- `git push`（推送 `master` 会部署线上站点）
- 改动 `_archive/C01-Life/`（个人内容）
- 删除、归档或批量重命名任何既有笔记
- 依据外部信源改写一篇已存在的笔记

---

## 命名约定

以下是库中实际观察到的约定，请沿用：

- **数字大纲前缀**是 `_archive/03-大模型/` 的主导约定：`0.1.5.2.1-最近发展区_v4.md`、`3.8_2507.18074v1_AlphaMoment.md`。数字表示在主题树中的位置，版本后缀用 `_v2`、`_v3`。
- **论文笔记在文件名中内嵌 arXiv ID**：`2211.08234`、`2507.18074v1`。务必保留  -  那是复核的锚点。
- **`content/posts/` 的博客文章**：要么用 `YYYYMMDD-` 日期前缀（`20260815-DeepSeek_Harness_1_...`），要么用纯描述性标题，两种都在用。
- **新文件名优先用下划线而非空格。** 本库既是 git 仓库又是 Hugo 站点，路径含空格已经导致过一次混乱的重命名。
- 日记：`YYYY-MM-DD.md`
- 人物：用全名，如 `Jane Smith.md`，不要 `Jane.md`
- 日志：`Logs/YYYY-MM-DD.md`

---

## Frontmatter 要求

**约 619 篇 md 里 234 篇有 frontmatter（2026-08-30 `/obsidian-health` 核实），其中一小部分（`Projects/`、`Daily/`、`Ideas/` 下新建的 5 篇 + `_archive/03-大模型/` 今天补标签时新建 frontmatter 的 6 篇）带 `ai-first: true`，其余是标准建立前的旧笔记。** 现有旧 frontmatter 多是 Hugo 风格（`title`、`date`、`author`、`draft`、`categories`、`tags`，外加 `typora-root-url` 等 Typora 遗留字段）。`/obsidian-health` 会把缺 frontmatter 的笔记标出来（还剩约 350+ 篇）。**未经要求不要批量迁移** - 已经按需做过两次范围内的标签补充（`content/posts/` 全部 + `_archive/03-大模型/` 全部），其余区域按需扩展。

**Claude 新写的每一篇：**
```yaml
---
date: YYYY-MM-DD
type: <note-type>
tags: [<note-type>, ...]
ai-first: true
---
```

**写入 `content/posts/` 的新笔记还必须带 Hugo 字段**，否则构建会失败：
```yaml
---
title: "..."
date: YYYY-MM-DD
draft: true        # 一律先设 true；改成 false 属于发布行为
author: LevineHuang
tags: [...]
---
```

笔记类型：`daily` | `project` | `task` | `person` | `idea` | `connect` | `emerge` | `devlog` | `decision` | `adr` | `research` | `log` | `review`

---

## Obsidian 环境（核实于 2026-08-30）

- **附件目录：** `./image`（见 `.obsidian/app.json`），新粘贴的图片落在这里。
- **已启用核心插件：** bases、canvas、graph、backlink、daily-notes、templates、properties、sync、bookmarks、outline、slides。
- **社区插件：** `omnisearch`、`obsidian-git`、`obsidian-excalidraw-plugin`、`wechat-publisher`、`notebook-navigator`、`recent-files-obsidian`、`editing-toolbar`、`table-editor-obsidian`、`novel-word-count`、`obsidian-minimal-settings`。
- **未安装 Kanban 插件。** obsidian-second-brain 默认的看板约定在这里不适用。不要创建 `Boards/*.md` 指望它渲染成看板  -  改用 `Bases/Tasks.base`，或先让用户安装 Kanban。
- **已装 `obsidian-git`，且库主确实在用它并行编辑。** 见"仍然存在，需要注意"第 5 条 - 看到未提交改动时先 `git log` 确认来源，不要假设是自己造成的，也不要假设不是。
- **已装 `wechat-publisher`**  -  部分笔记是为微信公众号发布而写的。
- **本地语义搜索后端已就位**：`ollama` + `bge-m3`（2026-08-30 安装），`/obsidian-find` 等语义检索命令现在可用。`ollama` 服务默认监听 `localhost:11434`；如果系统设了 `http_proxy`，本机 curl/脚本访问它可能需要 `--noproxy` 或 `NO_PROXY=localhost,127.0.0.1`，这台机器上确认踩过这个坑。

---

## 传播规则

| 事件 | 同时更新 |
|---|---|
| 任何写入操作 | `Logs/YYYY-MM-DD.md` 追加一条 |
| 新建笔记 | `index.md` 增加对应目录行 |
| 新项目 | `Projects/` 笔记 + 当天日记 |
| 任务完成 | `Tasks/` 笔记状态 + 项目笔记 + 当天日记 |
| 开发会话 | 当天日记 + 项目笔记（Recent Activity） |
| 与人互动 | 当天日记 + 该人的 `People/` 笔记 |
| 做出决策 | 项目笔记（Key Decisions）+ 当天日记 |
| 新博客文章 | `content/posts/`（先询问）+ 当天日记 |

**观察到的偏差（2026-08-30）：** 今天产生的几个真实决策（项目 status 判定、清理范围、去重策略）都记进了 `Logs/`/`Daily/`，但没有同步写进对应 `Projects/` 笔记自己的"Key Decisions"小节 - 两篇 Project 笔记目前那一节都还是空的。以后做决策时记得两处都更新，不要只写日志。

---

## 需要认识的人

暂无记录。截至 2026-08-30，库中没有 `People/` 目录，也没有任何人物笔记。随着对话中出现人物再补充本表  -  **不要编造条目**。

| 人物 | 角色 | 备注 |
|---|---|---|
| TBD | | |

---

## 当前活跃项目

`Projects/` 目录已建立，不再需要靠文件活动推断：

- [[Projects/自进化智能体写作连载]] - status: active，`content/posts/self-evolving/` 36 篇写作连载
- [[Projects/开源 Agent 项目投资跟踪]] - status: stalled，`_archive/08-投资项目发现/` 11 篇尽调简报，2026-06-08 后无新增

其他仍只是文件活动层面的观察，未正式化：
- **Hugo 站点迁移** - 从 Jekyll 迁移到 Hugo（提交 `80aa1af "Hugo Blog"`）；主体 Jekyll 遗留已于 2026-08-30 清理，`README*.md` 里的模板作者自我介绍残留仍未处理

用户确认后，可用 `/obsidian-project` 把其他候选提升为正式的 `Projects/` 笔记（比如 `content/posts/AI_Agent/` 素材库、`_archive/03-大模型/AutoOrg/` 自治组织研究）。

---

## 不要碰

- `themes/` - git submodule (PaperMod)，绝不编辑
- `public/`、`resources/` - Hugo 构建产物与缓存，会被重新生成，绝不手改
- `.agents/`（约 609 个 md）和 `.baoyu-skills/` - agent skill 定义，**不是** vault 笔记。**所有全库扫描、索引和搜索都要排除**（`.vault-config.json` 已让 `/obsidian-health` 自动排除，但手动 grep/find 时仍要自己排除）
- `_archive/C01-Life/` - 个人内容，仅在被明确要求时读取
- `.git/` - 绝不

---

*本文件由 obsidian-second-brain skill 于 2026-08-29 生成，2026-08-30 首次重新生成。*
*重新生成方式：对 Claude 说"更新我的 _CLAUDE.md"。*
