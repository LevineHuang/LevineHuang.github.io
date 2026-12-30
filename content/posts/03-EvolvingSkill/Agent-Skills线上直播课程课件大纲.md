---
title: "《Agent Skills：从原理、构建到演化治理》线上直播课程课件大纲"
date: 2026-09-17
draft: true
author: LevineHuang
---

# 《Agent Skills：从原理、构建到演化治理》线上直播课程课件大纲

## 一、课程定位

### 1. 课程目标

本课程不把 Skill 仅讲成一种文件格式或提示词技巧，而是将其作为 Agent 的“可复用过程层”来系统讲解。学员完成课程后，应能够：

1. 解释 Agent、Tool、MCP、Memory、RAG 与 Skill 的边界和协作关系；
2. 使用 $S=(M,R,C)$ 分析和设计一个 Skill；
3. 从专家经验、执行轨迹、当前任务和外部语料中获取 Skill；
4. 为 Skill Library 设计检索、选择、组合与路由机制；
5. 建立测试、评估、版本、回滚、安全和退役机制；
6. 独立完成一个可执行、可验证、可维护的 Skill 项目。

### 2. 适合人群

- AI 产品经理、解决方案架构师和企业数字化负责人；
- Agent 应用开发者、提示词工程师和自动化工程师；
- 研究 LLM Agent、Memory、Tool Use、MCP 或自演化系统的学生与研究人员；
- 希望将个人或组织经验沉淀为 Agent 能力的知识工作者。

### 3. 建议先修知识

- 理解大语言模型和提示词的基本概念；
- 知道 API、函数调用或 MCP 的基本用途；
- 实操环节建议具备基础 Markdown、JSON 和命令行知识；
- 不要求掌握模型训练或强化学习。

### 4. 课程形态

- 正课：8 次直播，每次 120 分钟，共 16 小时；
- 课件规模：每讲约 24 至 30 页，总计约 210 页；
- 每讲结构：概念讲解 50 分钟，案例拆解 25 分钟，现场实操 30 分钟，答疑与复盘 15 分钟；
- 贯穿案例：从零构建一个“文献综述 Skill”；
- 结课项目：学员选择自己的业务场景，交付一个 Skill package 和评估报告。

## 二、课程叙事主线

课程按实际工程问题组织，而不是直接复刻综述论文章节：

1. 为什么需要 Skill：Agent 有工具，但仍不会稳定做事；
2. Skill 是什么：如何外化、封装并限定过程性知识；
3. Skill 从哪里来：如何从人、经验、任务和语料中获得；
4. Skill 如何被找到和使用：检索、选择、组合与执行；
5. Skill 如何变得更好：修订、验证、演化与评估；
6. Skill 如何长期可信：安全、治理、共享与退役。

贯穿全课的核心模型：

> 输入任务 → 发现候选 Skill → 判断适用性 → 加载资源 → 执行与验证 → 收集反馈 → 修订或退役

## 三、八讲课件大纲

## 第 1 讲：为什么 Agent 需要 Skill

### 本讲核心问题

模型会推理、Agent 能调用工具，为什么复杂任务仍然容易失败？

### 学习目标

- 建立 LLM Agent 的基本运行模型；
- 理解参数知识、主动知识和过程性知识的区别；
- 说清 Tool、MCP、Memory、RAG 与 Skill 各自解决的问题；
- 用“过程性鸿沟”解释 Skill 的必要性。

### 建议课件页序

1. 开场：为什么同一个 Agent 第二次仍会犯同样的错
2. 从回答问题到执行任务
3. Agent 的感知、推理、行动循环
4. 多步骤任务中的错误累积
5. 参数知识与运行时知识
6. 被动知识和主动知识
7. 什么是过程性鸿沟
8. Tool 提供能力，但不提供使用方法
9. MCP 解决连接和互操作问题
10. RAG 提供事实，Memory 保存经历
11. Skill 提供可复用的做事方法
12. Tool、MCP、RAG、Memory、Skill 对照表
13. 从 Tool augmentation 到 Skill augmentation
14. Skill 如何降低临场推理负担
15. Skill 如何提高一致性和可检查性
16. Skill 何时不值得使用
17. 案例：没有 Skill 的文献综述 Agent
18. 失败复盘：漏检、误引、流程漂移和完成标准缺失
19. 加入 Skill 后的过程变化
20. 本课程的 Skill 生命周期地图
21. 课程贯穿项目说明
22. 本讲知识检查

### 现场互动

给出“订机票、代码修复、竞品研究”三个任务，请学员判断其中哪些内容属于 Tool、Memory、知识或 Skill。

### 课后产出

选择一个经常重复但结果不稳定的任务，写出它的过程性鸿沟和 Skill 化价值。

---

## 第 2 讲：Skill 的定义、边界与表示

### 本讲核心问题

什么样的产物才能称为 Skill，一个高质量 Skill 应包含什么？

### 学习目标

- 掌握 $S=(M,R,C)$ 表示框架；
- 区分 instruction、resource 和 applicability condition；
- 理解 text-backed、code-backed 和 hybrid Skill 的权衡；
- 能为 Skill 划定清楚的职责边界和完成条件。

### 建议课件页序

1. Skill 的工作定义
2. Skill 是有限范围的可复用过程性产物
3. 三元组 $S=(M,R,C)$ 总览
4. $M$：根指令文档承担什么职责
5. $R$：参考资料、模板、脚本和领域产物
6. $C$：触发条件、适用条件和禁用条件
7. 从“能做什么”到“何时、如何、做到什么程度”
8. Skill 的输入、输出和完成标准
9. 前置条件、依赖和副作用
10. 常见失败模式和 fallback
11. Text-backed Skill
12. Code-backed Skill
13. Hybrid-resource Skill
14. 三种表示的成本、可靠性和维护性对照
15. Skill 与 prompt template 的边界
16. Skill 与 SOP、workflow、Tool wrapper 的边界
17. Skill 与 Agent、subagent 的边界
18. 粒度过细的问题
19. 粒度过粗的问题
20. 渐进披露：先暴露 metadata，再加载正文与资源
21. 一个可维护 Skill package 的目录结构
22. 反例拆解：无边界、无触发、无验收的“万能 Skill”
23. 贯穿案例：定义文献综述 Skill 的 $M,R,C$
24. 本讲设计检查表

### 现场实操

将一段含糊的“帮我做研究”提示词重构为带 scope、trigger、resources、workflow、fallback 和 completion criteria 的 Skill 草案。

### 课后产出

提交一页 Skill Canvas：用户任务、输入、输出、触发条件、资源、关键步骤、风险和完成标准。

---

## 第 3 讲：如何创建 Skill，专家经验与外部语料路径

### 本讲核心问题

如何把隐性经验、SOP、文档和代码仓库转化为可复用 Skill？

### 学习目标

- 掌握 human-derived 与 corpus-derived acquisition；
- 将领域经验外化为明确流程；
- 从文档中抽取步骤、约束、例外和验证规则；
- 识别冷启动阶段的质量风险。

### 建议课件页序

1. Skill acquisition 的四条来源路径
2. Human-derived acquisition 的价值
3. 如何访谈领域专家
4. 从“我凭经验判断”追问到可执行规则
5. 提取正常路径、例外路径和停止条件
6. 将行业约束写入 Skill
7. 人工编写的优势与扩展瓶颈
8. Corpus-derived acquisition 的典型来源
9. 文档不等于过程
10. 从描述性文字提取动作与顺序
11. 从 API 文档提取可调用能力和限制
12. 从代码仓库提取约定、脚本和验证命令
13. 从 UI 操作记录提取交互 Skill
14. 语料冲突、过时和缺失信息
15. 来源可信度与证据记录
16. 归一化为统一 Skill schema
17. 生成候选 Skill 后为什么必须人工或自动验证
18. 案例：从论文写作规范生成引用核验 Skill
19. 案例：从运维手册生成故障诊断 Skill
20. Human-derived 与 corpus-derived 的组合方式
21. 冷启动 Skill Library 的建设顺序
22. 本讲质量检查表

### 现场实操

从一页 SOP 或产品文档中提取一个 Skill，要求标记每条规则的来源，并列出文档没有回答的问题。

### 课后产出

完成结课项目 Skill 的第一个人工或语料驱动版本，并附来源清单。

---

## 第 4 讲：如何从任务和经验中学习 Skill

### 本讲核心问题

Agent 如何把一次成功或失败，变成下一次真正可复用的能力？

### 学习目标

- 掌握 experience-derived 与 task-derived acquisition；
- 理解轨迹筛选、抽象、Memory 组织和过程打包；
- 区分 episodic Memory、lesson、workflow 和 executable Skill；
- 设计“生成、试用、验证、保留”的闭环。

### 建议课件页序

1. 为什么保存完整轨迹通常不够
2. 从执行记录到 Skill artifact 的管线
3. 轨迹筛选：什么经验值得保留
4. 成功轨迹的价值和偏差
5. 失败轨迹如何转化为纠正规则
6. 总结与抽象：保留什么，舍弃什么
7. 抽象不足会退化为 episodic Memory
8. 过度抽象会失去操作价值
9. Memory 组织：从事件到稳定知识
10. 过程归纳：识别可重复步骤和依赖
11. 过程打包：lesson、template、workflow、program
12. Voyager：从成功轨迹获得可执行 Skill
13. Reflexion 与 ExpeL：从反馈获得 lesson
14. Buffer of Thoughts：推理模板的复用
15. Agent Workflow Memory：从轨迹归纳工作流
16. Task-derived acquisition 的工作方式
17. 当前任务如何诱导 Tool、wrapper 或 workflow
18. 创建者与使用者分离
19. 执行后保留、修订或丢弃
20. 四类 acquisition 来源的组合策略
21. 数据污染和奖励投机
22. 贯穿案例：把失败的文献检索轨迹转化为规则
23. Skill acquisition pipeline 设计模板
24. 本讲知识检查

### 现场实操

给学员三条成功轨迹和两条失败轨迹，要求筛选证据、提炼规则，并决定输出应是 lesson、workflow 还是 executable Skill。

### 课后产出

为结课项目补充一条来自失败的规则、一条来自成功的启发式规则，并说明它们的适用范围。

---

## 第 5 讲：Skill Retrieval，如何在正确时刻找到正确能力

### 本讲核心问题

当 Skill Library 从 10 个增长到 10 万个，系统怎样可靠地发现候选 Skill？

### 学习目标

- 区分 retrieval 与 selection；
- 理解 dense、sparse、generative 和 structure-aware retrieval；
- 设计 metadata、索引与 progressive disclosure；
- 使用召回率以外的指标评价 Skill retrieval。

### 建议课件页序

1. Skill 多了以后，新瓶颈变成 access
2. Skill use 的多阶段 pipeline
3. Retrieval 与 selection 的边界
4. Skill retrieval 为什么不同于文档检索
5. Dense embedding retrieval
6. Dense retrieval 的优势与适用场景
7. 语义相似但不可执行的典型错误
8. Sparse 和 keyword retrieval
9. 名称、参数、标签和接口字段的价值
10. Dense 与 sparse 的混合召回
11. Generative retrieval
12. 直接生成 identifier 的优势和风险
13. Structure-aware retrieval
14. Hierarchical retrieval
15. Dependency-aware retrieval
16. 触发条件和前置条件过滤
17. Skill 描述怎样写得更可检索
18. 代码型 Skill 为什么仍需要文本 metadata
19. Progressive disclosure 和上下文预算
20. 索引、正文与资源如何保持同步
21. Retrieval evaluation：Recall@K、可执行候选率、误触发率
22. 贯穿案例：为文献综述 Skill 设计 metadata 和测试 query
23. 失败分析：漏召回、错召回与陈旧索引
24. 本讲设计检查表

### 现场实操

为一组相似 Skill 编写可区分的 name、description、trigger、negative trigger 和 tags，并设计正负检索样例。

### 课后产出

提交结课项目的 metadata、10 条正向 query、5 条负向 query 和预期检索结果。

---

## 第 6 讲：Skill Selection、组合与执行策略

### 本讲核心问题

找到候选 Skill 后，系统如何决定用哪一个、以什么顺序用、失败后怎样切换？

### 学习目标

- 将 selection 理解为运行时 policy；
- 掌握状态感知选择、Skill composition、成本效用选择和反馈重排；
- 能处理依赖、顺序、预算、风险和副作用；
- 设计执行时的恢复机制。

### 建议课件页序

1. 相关不等于适用
2. 从候选排序到执行决策
3. Context-aware dynamic selection
4. Observation、subgoal 和 history 如何改变选择
5. State 与 applicability
6. Skill composition 的必要性
7. 顺序依赖和数据依赖
8. 并行、串行、条件分支和嵌套
9. Interface compatibility
10. 错误如何沿组合链传播
11. Cost and utility-aware selection
12. 成功率、延迟、费用和风险之间的权衡
13. Skill 可能产生负效用
14. Feedback-driven reranking
15. 将历史成功和失败写入优先级
16. 个性化 selection
17. 失败后的重选、降级与 fallback
18. Skill、Tool 和 subagent 的运行时绑定
19. 执行前检查和执行后验证
20. Selection evaluation：成功率、净效用、恢复率
21. 贯穿案例：文献综述 Skill 的多 Skill 编排
22. 路由决策表和状态机
23. 常见反模式：只选相似度最高项
24. 本讲知识检查

### 现场实操

为“搜索、筛选、阅读、核验、写作”五类 Skill 设计一个带前置条件、预算和失败恢复的执行方案。

### 课后产出

提交结课项目的 routing policy、依赖关系和两个 fallback 场景。

---

## 第 7 讲：Skill Evaluation 与 Evolution

### 本讲核心问题

Skill 如何通过反馈持续变好，同时避免越改越坏？

### 学习目标

- 区分 acquisition、普通 Memory 更新和 Skill evolution；
- 掌握 revision、validation、policy coupling 和 repository evolution；
- 建立离线测试、在线反馈、版本和回滚机制；
- 设计面向生命周期的评估体系。

### 建议课件页序

1. 什么才算 Skill evolution
2. 演化对象必须是持久、可命名、可复用的 artifact
3. Evolution 闭环总览
4. Skill revision
5. Failure attribution 决定改哪里
6. Add、rewrite、merge、split、discard
7. Skill validation 是存活筛选
8. Unit test、held-out task、replay 和 agreement
9. 何时需要人工审批
10. 版本号、变更记录和兼容性
11. Rollback 为什么是基础能力
12. Policy coupling
13. Skill Library 与 controller 如何协同适应
14. Repository evolution
15. 去重、关系维护、coverage 和同步
16. Drift：API、界面和任务分布变化
17. Retirement：过时 Skill 的发现和退役
18. 从任务结果到 artifact 因果贡献
19. 分层指标：检索、选择、执行和长期效用
20. Golden set 与回归测试集
21. 线上观察指标和告警
22. 贯穿案例：一次引用错误如何触发定向修订
23. 演化前后评估报告模板
24. 本讲设计检查表

### 现场实操

向文献综述 Skill 注入三类故障：来源失效、规则冲突和输出误引。学员完成归因、修订、测试与回滚决策。

### 课后产出

提交结课项目的最小测试集、版本策略、变更准入条件和回滚方案。

---

## 第 8 讲：安全治理、生态系统与结课项目

### 本讲核心问题

当 Skill 可以被共享、自动更新和执行外部操作时，组织如何建立长期信任？

### 学习目标

- 识别 Skill 供应链、权限、污染和隐私风险；
- 设计 provenance、trust check、发布和退役机制；
- 理解 Skill 平台、标准化和未来研究方向；
- 完成一份可用于项目评审的 Skill 方案。

### 建议课件页序

1. 从个人 Skill 到共享生态系统
2. 平台与 repository 的价值
3. 规模扩张带来的质量稀释
4. 第三方 Skill 的供应链风险
5. 恶意 instruction 和隐藏执行逻辑
6. Prompt injection 与 resource contamination
7. 最小权限和操作边界
8. 高风险动作的确认与审批
9. 数据隐私、凭据和日志
10. Provenance 与 lineage
11. 作者、来源、版本和验证证据
12. 发布、审核、签名和分发
13. Trust score 与风险分级
14. Runtime governance
15. 检索、路由、trust check、执行和退役
16. 统一 Skill schema 的必要性
17. 跨平台互操作的现实障碍
18. 资源感知的联合优化
19. 非平稳环境中的 Library evolution
20. 多模态与领域 benchmark
21. 因果驱动的失败诊断
22. 八类应用场景地图
23. 结课项目展示规范
24. 项目互评与教师点评
25. 全课生命周期复盘
26. 从单个 Skill 到组织能力资产

### 现场实操

对一个第三方 Skill 做安全审查，输出风险等级、必要权限、验证证据、准入结论和退役触发条件。

### 结课产出

提交完整 Skill package、测试与评估报告、版本记录、安全说明和五分钟演示。

## 四、贯穿案例设计：文献综述 Skill

### 初始任务

根据一个研究问题，搜索可信论文，进行主题聚类与证据提取，最后生成带准确引用的综述。

### 分讲演进

| 讲次 | 案例增量 | 核心产物 |
|---|---|---|
| 第 1 讲 | 识别无 Skill 时的失败 | 过程性鸿沟清单 |
| 第 2 讲 | 定义范围、触发和资源 | Skill Canvas、目录草案 |
| 第 3 讲 | 从写作规范和数据库文档中提取规则 | v0.1 Skill |
| 第 4 讲 | 从成功与失败轨迹中补充流程 | lesson 与 workflow |
| 第 5 讲 | 设计检索 metadata 和测试 query | retrieval test set |
| 第 6 讲 | 编排搜索、筛选、核验与写作 | routing policy |
| 第 7 讲 | 加入测试、版本、修订和回滚 | v1.0 Skill、eval report |
| 第 8 讲 | 完成权限、来源和发布审查 | release package |

## 五、结课项目要求

### 必交内容

1. 一份根指令文档；
2. 至少一类辅助资源，例如 reference、template 或 script；
3. 明确的 trigger、negative trigger 和适用范围；
4. 输入、输出、前置条件、工作流、fallback 和完成标准；
5. 至少 10 条测试样例，其中包含正常、边界和失败场景；
6. 一份版本与变更记录；
7. 一份安全和权限说明；
8. 一份评估报告，说明 Skill 带来的收益和可能的负效用。

### 建议评分量表

| 维度 | 权重 | 评价重点 |
|---|---:|---|
| 问题与边界 | 15% | 是否解决明确、重复、值得 Skill 化的任务 |
| 表示质量 | 20% | $M,R,C$ 是否完整且一致 |
| 可执行性 | 20% | 流程、资源、依赖和 fallback 是否可用 |
| 检索与适用性 | 10% | 是否能在正确条件下触发并避免误触发 |
| 测试与评估 | 15% | 是否覆盖成功、失败、成本和恢复能力 |
| 演化能力 | 10% | 是否支持版本、修订、回滚和退役 |
| 安全治理 | 10% | 权限、来源、风险和审计是否充分 |

## 六、课件视觉与教学设计建议

### 1. 核心视觉母题

- 全课程使用一张“Skill 生命周期环”作为导航图；
- 每讲开场高亮当前所在阶段；
- 统一使用五种对象颜色：Agent、Skill、Tool、Memory、Environment；
- 理论页尽量使用对照图、生命周期图和案例流程，减少大段论文式文字。

### 2. 建议重点图示

1. Agent 感知、推理、行动循环；
2. Tool、MCP、RAG、Memory、Skill 分层图；
3. $S=(M,R,C)$ 解剖图；
4. Text、Code、Hybrid Skill 对照图；
5. 四类 acquisition 来源地图；
6. 轨迹到 Skill artifact 的加工管线；
7. Retrieval 与 selection 两阶段漏斗；
8. Skill composition 依赖图；
9. Revision、validation、reuse、feedback 演化环；
10. 组织级 Skill 治理流程。

### 3. 直播互动节奏

- 每 15 至 20 分钟安排一次判断题、投票或小案例；
- 每讲至少演示一个失败案例，避免只展示理想流程；
- 理论概念后立即回到贯穿案例；
- 每讲最后用一页“本周 Skill 增量”展示项目演进。

## 七、课程资料包建议

- 讲义：完整术语表和生命周期框架；
- 模板：Skill Canvas、根指令文档、metadata、评估报告、版本记录；
- 案例：优秀 Skill、失败 Skill 和恶意 Skill 各一套；
- 数据：成功轨迹、失败轨迹和冲突文档样例；
- 测试：retrieval query set、执行回归集和安全检查表；
- 阅读：按“基础、获取、检索、演化、治理”整理的论文清单。

## 八、可选课程版本

### 版本 A：公开课速览

- 3 小时，约 55 页；
- 保留第 1、2、4、7、8 讲的核心内容；
- 目标是建立全景认知，不安排完整项目。

### 版本 B：标准直播营

- 8 次直播，共 16 小时，约 210 页；
- 使用本文档的完整结构；
- 适合个人开发者、产品经理和研究人员。

### 版本 C：企业工作坊

- 2 天集中授课，另加 2 周项目辅导；
- 将贯穿案例替换为企业真实 SOP；
- 强化权限、安全、审计、版本和组织级 Skill Library。

## 九、课程宣传用一句话

系统掌握 Agent Skill 的表示、创建、检索、组合、演化与治理，并亲手把一套做事方法变成可执行、可验证、可维护的 Agent 能力。
