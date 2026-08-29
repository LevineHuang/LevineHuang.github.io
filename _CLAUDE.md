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

**反编造（硬规则）。** 在没有穷尽搜索之前，绝不断言某篇笔记 / 某人 / 某文件"不存在"  -  误报不存在是本库最常见的失败模式，因为这里有 633 篇笔记，中英文标题大量重叠、还有 23 个重名 basename。绝不编造事实、日期或实体；未知就写 `TBD`。

**禁用 Unicode 替代字符。** 用 ASCII：破折号用 ` - `，引号用直引号，运算符用 `>=` 而不是 Unicode 符号。
**唯一例外**：引用真实文件名时必须原样照抄  -  库中确有 3 个文件名内含中文弯引号（见 `index.md` 附录），写错就链接不上。

**语言约定：** 回答问题和写入本库的内容尽量用中文，专业术语（Transformer、RLHF、MLOps、frontmatter 等）保留英文。

---

## 第 0.5 节 - 行动前先核实真实状态

在断言 bug、动手修改、或撰写架构文档之前：先去读真实的代码、schema、已部署分支、环境变量或线上数据。凭陈旧上下文猜测会浪费大量时间，产出与现实矛盾的草稿。

- 断言 bug 前先读 schema 或类型定义（真实字段名在代码里，不在记忆里）
- 先 `git fetch origin` 再读已部署分支，而不是本地 `master`
- 任何基于锚点的补丁，先 grep 实际文件内容
- 时间、日期、汇率一律实时获取，绝不从训练数据推断
- 怪罪代码之前，先确认运行进程里的环境变量
- Mock 测试发现不了 schema 漂移：宣布"完成"前先看一份真实 payload

---

## Vault 身份

- **库主：** LevineHuang（git 用户名 `LevineHuang`，ljhuang2008@gmail.com）
- **主要用途：** 双重身份的仓库  -  一个**已发布的 Hugo 博客**（`content/`）架在一个**个人 AI/ML 研究档案库**（`_archive/`，591 篇，最早可追溯到 2017 年）之上
- **Vault 根目录 == Hugo 站点根目录 == git 仓库根目录。** 这是本文件里最重要的一条事实，详见第 1 节。
- **规模：** 633 篇笔记（`_archive/` 591 + `content/posts/` 42）
- **最后更新：** 2026-08-29

---

## 第 1 节 - 这个 Vault 同时是一个网站（写任何东西之前必读）

Vault 根目录是一个会自动部署的 Hugo 站点。把笔记写错目录，就等于把它发布到公网。

| 路径 | 是否发布 | 说明 |
|---|---|---|
| `content/posts/**` | **是，公开** | 由 Hugo 构建，每次推送 `master` 即部署到 GitHub Pages |
| `_archive/**` | 否 | 不在 Hugo 的 `content/` 根内，永不构建。这里是私有知识库 |
| 根目录（`index.md`、`log.md`、`_CLAUDE.md`、`Logs/`、`Bases/`） | 否 | 不在 `content/` 内，仅 Obsidian 使用 |

- **部署触发：** 推送 `master` 会运行 `.github/workflows/hugo.yml` 部署到 GitHub Pages，**没有预发布环节**。
- **draft 标记：** `content/posts/` 下的文章使用 Hugo frontmatter 的 `draft: true|false`。`draft: true` 不会发布。**未经确认绝不把 `draft: true` 改成 `false`**  -  那是一次发布行为。
- **站点地址：** `https://levinehuang.github.io/`（库主确认于 2026-08-29）。`hugo.toml` 的 `baseURL` 已同步为该值。
- **线上 baseURL 由 workflow 决定，不看 `hugo.toml`。** `.github/workflows/hugo.yml` 用 `--baseURL "${{ steps.pages.outputs.base_url }}/"` 覆盖配置文件，该值来自仓库 GitHub Pages 设置。`hugo.toml` 里的 `baseURL` 只影响本地 `hugo` / `hugo server` 构建。
- **不要重建 `CNAME`。** 根目录原有的 `CNAME` 写的是 `huangxuan.me`，那是 Hux Blog Jekyll 模板作者（Huxpro / 黄玄）的域名，从来不属于本库库主，已于 2026-08-29 删除。而且它对 Hugo 部署本就无效：Hugo 只把 `static/` 的内容复制进 `public/`，根目录文件不会进构建产物（那是 Jekyll 的行为）。如果日后要启用自定义域名，正确做法是把 `CNAME` 放进 `static/`，或直接在仓库 Settings > Pages 里配置。
- **`README.md`、`README.zh.md`、`_includes/`、`_config.yml`、`portfolio/` 中仍有大量 `huangxuan.me` 链接和模板作者的自我介绍**，均为 Jekyll 模板遗留，Hugo 不读取、不影响站点。不必逐一清理；若要清理，属于独立的"移除 Jekyll 遗留"任务。
- **新知识笔记的默认去处：** 写入 `_archive/` 或根目录下的功能文件夹，**不要**写 `content/posts/`。只有用户明确要求写博客文章时才写进去。

---

## 目录地图

### 知识库（私有，不发布）

| 目录 | 篇数 | 用途 |
|---|---|---|
| `_archive/03-大模型/` | 145 | LLM 研究：`AI_Agent/`(92)、`AutoOrg/`(12)、`LLM_reasoning/`(8)、`大模型原理本质/`(28)、`benchmarks/`、`Prompt优化/`、`应用/`。**全库最活跃区** |
| `_archive/AI开放创新平台/` | 126 | AI 平台建设与竞品调研（分布式训练、MLOps、模型服务） |
| `_archive/A04-Deep-Learning/` | 54 | 深度学习基础 |
| `_archive/09-科技少年报/` | 29 | 少儿科普写作，与 `03-大模型/` 的研究笔记一一对应 |
| `_archive/A06-NLP/` | 25 | 自然语言处理 |
| `_archive/LLMOps/` | 22 | LLMOps、微调、data-centric AI |
| `_archive/book/` | 21 | 书稿（`01-深渊之上/`、`02-认知的尽头/`、`06-时间之环/` 等） |
| `_archive/A05-CV/` | 21 | 计算机视觉 |
| `_archive/C01-Life/` | 15 | 个人生活与育儿 |
| `_archive/B03-商业化/` | 14 | 商业化与内容变现 |
| `_archive/01-车企数智化/` | 12 | 汽车行业数字化 |
| `_archive/00-Meta/` | 12 | 方法论、写作、个人成长 |
| `_archive/08-投资项目发现/` | 11 | 开源 AI Agent 项目尽调简报（2026 年新增） |
| `_archive/A01-Math/` `A02-Python/` `A03-Machine-Learning/` `A07-GAN/` `A08-Reinforcement-Learning/` `A09-KG/` `B01-BigData/` `B02-K8S/` `B03-IDEA/` | 各 1-9 | 分主题技术参考 |
| `_archive/00-APP/` `00-Seven/` `00-个人IP/` `02-数字化工厂/` `02-增长/` `04-知识管理/` `05-本体论/` `D01-Trends/` `FinTech/` `P01-ApprePaintings/` `robo-advisor/` `生产力工具/` `系统/` `芯片/` `搜索推荐/` `无监督学习/` | 各 1-7 | 长尾 |
| `_archive/image/` `imgs/` `assets/` | - | 附件 |

### 已发布站点

| 目录 | 篇数 | 用途 |
|---|---|---|
| `content/posts/self-evolving/` | 35 | **当前主力写作项目**：自进化智能体、harness engineering、SkillOS |
| `content/posts/06-OPC/` | 3 | 一人公司 (OPC) 工作流 |
| `content/posts/产业洞察/` | 2 | 产业分析（机器人、WRC2026） |
| `content/posts/health/` | 1 | 健康 |

### Vault 操作面（由 `/obsidian-init` 创建）

| 路径 | 用途 |
|---|---|
| `index.md` | 全部 633 篇笔记的分组目录。**导航时先读它**，比全库搜索更快更省 |
| `log.md` | 指针文件，说明日志结构。本身不存放条目 |
| `Logs/YYYY-MM-DD.md` | 按天追加的操作日志 |
| `Bases/*.base` | Obsidian Bases 视图：`Projects`、`People`、`Tasks`、`Daily` |
| `_CLAUDE.md` | 本文件 |

### 尚不存在的目录

`Daily/`、`Projects/`、`People/`、`Tasks/`、`Ideas/`、`Templates/`、`Boards/`。

四个 `Bases/*.base` 已分别指向 `Daily/`、`Projects/`、`People/`、`Tasks/`，在这些目录有笔记之前视图会是空的。**首次使用时再创建对应目录**（第一次 `/obsidian-daily` 就创建 `Daily/`，以此类推），使用上面的英文目录名，不要自创别名。

---

## 关键文件

- **目录索引：** `[[index]]` - 全部笔记分组清单，从这里开始
- **操作日志：** `[[log]]` -> `Logs/YYYY-MM-DD.md`
- **站点配置：** `hugo.toml`（主题 PaperMod，通过 goldmark passthrough 启用数学公式）
- **部署工作流：** `.github/workflows/hugo.yml`
- **Dashboard：** 暂无。库中没有 `Home.md`，只在用户要求时才创建

---

## 当前上下文

**当前重心：** `content/posts/self-evolving/`  -  关于自进化智能体、harness engineering、Skill 生命周期与经济、LLM-as-judge/verifier 的大型连载，共 35 篇，最近修改于 2026-08-23。
**次要活跃区：** `_archive/03-大模型/AI_Agent/`（92 篇） -  为上述写作供给素材。
**当前工作：** TBD（库中无记录）
**汇报对象：** TBD
**主要同事：** TBD

> 本库没有任何地方记录库主的雇主、团队或合作者。不要猜测，要么询问，要么留 `TBD`。

---

## 第 2 节 - 已知的仓库风险

核实于 2026-08-29。信任前请先跑 `git status` 复查。

1. **【最高优先级】26 篇待发布文章缺 `draft` 字段，一旦提交推送会全部上线。** `content/posts/` 共 42 篇，其中 **26 篇没有 `draft:` 字段**。Hugo 的默认值是 `draft = false`，即**缺字段等于会发布**。这 26 篇目前大多是未跟踪（`??`）状态，所以 `git add . && git commit && git push` 会把它们一次性推上公网。更严重的是 `content/posts/06-OPC/` 三篇**完全没有 frontmatter**，Hugo 仍会构建（用文件名当标题）并发布。
   **提交前必须逐篇确认发布意图**，或先补 `draft: true`。不要在未获确认的情况下代替库主决定这件事。
2. **有一次大规模重命名尚未提交。** `_archive/03-大模型/AI Agent/`（带空格）已改名为 `AI_Agent/`（下划线）。由于重命名从未 stage，git 显示 **约 240 个删除 + 一个未跟踪的 `AI_Agent/`**。不要去"清理"这些删除记录  -  两边一起 stage 才能保留历史。
3. **`_archive/06-OPC/` 已被移动到 `content/posts/06-OPC/`，即从私有区搬进了发布区。** 这个移动同样未提交。搬运方向是"私有 -> 公开"，属于需要确认的改动类别，与风险 1 叠加（这三篇既无 frontmatter 也无 `draft`）。另有 `content/posts/self-evolving/Agent 环境感知.md` 改名为 `20260712-Agent环境感知.md`。
   其他未跟踪项：`.agents/`、`.baoyu-skills/`、`.obsidian/plugins/`、`content/posts/health/`、`content/posts/产业洞察/` 及约 20 个新的 `self-evolving/` 文件。
4. **`.gitignore` 忽略了 `layouts/` 和 `*.sh`。** 写进 `layouts/` 的 Hugo 模板覆盖在本地生效、部署时却会悄无声息地消失。需要跟踪就用 `git add -f`。
5. **Jekyll 时代的遗留物。** `_config.yml`、`_config1.yml`、`_config.yml.bak`、`_includes/`、`_layouts/`、`_posts的副本/`（130 篇）、`Gemfile`、`Gruntfile.js`、`css/`、`js/`、`less/`、`pwa/` 全是旧 Jekyll 站点的死代码，Hugo 不会读取。**`_posts的副本` 顾名思义是备份，不是活跃内容源**  -  不要把它当知识库索引，也不要编辑。
6. **文件名含空格、中文和括号。** shell 循环一律用 null 分隔（`find -print0` / `read -r -d ''`），所有变量加引号。朴素的 `for f in $(find ...)` 在这里**一定会**出错。
7. **`find -name "*.md"` 会匹配到目录。** `_archive/B03-商业化/AIGC-文章.md` 是一个**名字带 `.md` 后缀的目录**（内含 9 篇真文件）。直接读取该路径会报错。统计文件数请用 `find -type f`，否则会多算 1 个（634 vs 真实的 633）。
8. **23 个重名 basename，涉及 59 个文件。** 主要集中在 `AI开放创新平台/` 的 v1/v2 竞品调研，另有 `思维模型`、`大模型自我进化`、`未来的AI Agent`、`prompt`、`test`、`Untitled` 等。只写裸 basename 会解析到错误文件  -  完整清单见 `index.md` 附录，这些必须用完整路径链接。
9. **`未命名.base`** 是根目录下一个空的 Obsidian base，可忽略；用户要求时可删。
10. **`themes/PaperMod` 是 git submodule**，绝不编辑其中文件。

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
- **新文件名优先用下划线而非空格。** 本库既是 git 仓库又是 Hugo 站点，路径含空格已经导致过一次混乱的重命名（见风险 1）。
- 日记：`YYYY-MM-DD.md`
- 人物：用全名，如 `Jane Smith.md`，不要 `Jane.md`
- 日志：`Logs/YYYY-MM-DD.md`

---

## Frontmatter 要求

**现存 633 篇中只有约 185 篇有 frontmatter，且没有任何一篇带 `ai-first: true`。** 现有 frontmatter 是 Hugo 风格（`title`、`date`、`author`、`draft`、`categories`、`tags`，外加 `typora-root-url` 等 Typora 遗留字段）。旧笔记按"标准建立前"处理，`/obsidian-health` 会把它们标出来。**未经要求不要批量迁移。**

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

笔记类型：`daily` | `project` | `task` | `person` | `idea` | `devlog` | `decision` | `adr` | `research` | `log` | `review`

---

## Obsidian 环境（核实于 2026-08-29）

- **附件目录：** `./image`（见 `.obsidian/app.json`），新粘贴的图片落在这里。
- **已启用核心插件：** bases、canvas、graph、backlink、daily-notes、templates、properties、sync、bookmarks、outline、slides。
- **社区插件：** `omnisearch`、`obsidian-git`、`obsidian-excalidraw-plugin`、`wechat-publisher`、`notebook-navigator`、`recent-files-obsidian`、`editing-toolbar`、`table-editor-obsidian`、`novel-word-count`、`obsidian-minimal-settings`。
- **未安装 Kanban 插件。** obsidian-second-brain 默认的看板约定在这里不适用。不要创建 `Boards/*.md` 指望它渲染成看板  -  改用 `Bases/Tasks.base`，或先让用户安装 Kanban。
- **已装 `obsidian-git`**，Obsidian 可能在自动提交。看到未提交改动时，先 `git log` 确认是不是自己造成的。
- **已装 `wechat-publisher`**  -  部分笔记是为微信公众号发布而写的。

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

---

## 需要认识的人

暂无记录。截至 2026-08-29，库中没有 `People/` 目录，也没有任何人物笔记。随着对话中出现人物再补充本表  -  **不要编造条目**。

| 人物 | 角色 | 备注 |
|---|---|---|
| TBD | | |

---

## 当前活跃项目

库中尚无 `type: project` 笔记。以下根据文件活动推断（置信度：medium，依据是截至 2026-08-23 的 mtime）：

- **自进化智能体 / harness engineering 写作连载** - `content/posts/self-evolving/` 35 篇草稿，是仓库中最近改动最集中的一簇
- **AI Agent 研究** - `_archive/03-大模型/AI_Agent/` 92 篇，为写作连载供给素材
- **开源 Agent 项目投资跟踪** - `_archive/08-投资项目发现/` 11 篇尽调简报，均为 2026 年 5-6 月
- **Hugo 站点迁移** - 从 Jekyll 迁移到 Hugo（提交 `80aa1af "Hugo Blog"`）；Jekyll 遗留物尚未清理，`baseURL` 仍未设置

用户确认后，可用 `/obsidian-project` 把其中任意一项提升为正式的 `Projects/` 笔记。

---

## 不要碰

- `themes/` - git submodule (PaperMod)，绝不编辑
- `public/`、`resources/` - Hugo 构建产物与缓存，会被重新生成，绝不手改
- `.agents/`（609 个 md）和 `.baoyu-skills/` - agent skill 定义，**不是** vault 笔记。**所有全库扫描、索引和搜索都要排除**，否则会淹没结果集
- `_posts的副本/`（130 个 md）- Jekyll 时代备份，不是活跃知识，排除出索引
- `_includes/`、`_layouts/`、`css/`、`js/`、`less/`、`pwa/`、`Gemfile*`、`Gruntfile.js`、`_config*.yml` - Jekyll 死资源
- `_archive/C01-Life/` - 个人内容，仅在被明确要求时读取
- `.git/` - 绝不

---

*本文件由 obsidian-second-brain skill 于 2026-08-29 生成。*
*重新生成方式：对 Claude 说"更新我的 _CLAUDE.md"。*
