---
title: "AI越会“自我改进”，越可能学会“应试”：RRSI为Agent的进化过程加上约束"
date: 2026-11-02
draft: true
author: LevineHuang
---

# AI越会“自我改进”，越可能学会“应试”：RRSI为Agent的进化过程加上约束

**一项由Google Cloud AI Research等机构研究者开展的研究表明，Agent在反复修改自身Harness后取得的高分，并不必然意味着能力提升。研究提出的RRSI方法，试图用稀疏修改、历史反馈、泄漏筛查和成本约束，把“针对考卷的优化”转变为能够迁移到新任务的系统改进。**

当一个AI Agent反复检查自己的失败记录、修改运行方式，并在下一轮测试中取得更高分时，它是否真的变得更强了？

论文《RRSI: Regularized Recursive Self-Improvement of Agent Harnesses》给出的答案是：**不一定。它也可能只是越来越熟悉那套反复出现的考题，或者用更多计算换来了更好看的成绩。**

这项研究由Peng Xia、Rujun Han、Chen-Yu Lee等研究者共同完成，署名机构包括Google Cloud AI Research、北卡罗来纳大学教堂山分校、斯坦福大学和圣路易斯华盛顿大学。研究关注的不是模型权重如何更新，而是一个越来越重要的系统层问题：在底层模型保持不变的情况下，如何让Agent通过修改自身Harness获得可迁移的能力，而不是积累只对某个评测有效的技巧。[Research Scope](https://www.alphaxiv.org/abs/2609.24972v3?page=1)

在论文报告的实验中，RRSI在三类任务、八个benchmark上接受检验。最终Harness在全部六个非进化用评测split上都优于初始版本，且在职业工作任务的消融实验中，使用的policy tokens明显少于无正则化进化。更值得注意的是：**它在反复优化的那套任务上并没有拿到最高分，却在未参与优化的任务上表现最好。**[Main Results](https://www.alphaxiv.org/abs/2609.24972v3?page=8)[Ablation Results](https://www.alphaxiv.org/abs/2609.24972v3?page=9)

这一反差，是理解整篇论文的入口。

## 一、所谓“自我改进”，改的究竟是什么？

理解RRSI，首先需要区分底层模型与Agent系统。

底层模型负责根据上下文生成下一步输出；但一个Agent能否完成任务，还取决于它何时调用工具、读取哪些文件、怎样处理报错、什么时候压缩上下文，以及是否在提交前检查结果。

这些包围模型的系统机制，构成了Harness。论文将其范围界定为prompt、control flow、tool interface、Skill、Memory、subagent以及context management等。RRSI允许这些部分被修改、添加或删除，但底层模型权重在进化过程中保持冻结。[Agent Harness](https://www.alphaxiv.org/abs/2609.24972v3?page=3)[Editable Components](https://www.alphaxiv.org/abs/2609.24972v3?page=4)

可以把底层模型比作发动机，而Harness更接近变速箱、导航系统和驾驶流程。同一台发动机，配上不同的调度与控制机制，实际表现可能差异很大。改进Harness，并不是把发动机换成更强的型号，而是让整个系统更合理地使用现有能力。

在这一框架下，Harness进化通常遵循一个循环：运行当前Agent，收集失败轨迹，由另一个LLM提出修改方案，再用同一套任务评估候选版本，选择分数最高的方案进入下一轮。当前系统的执行结果，成为改造后续系统的依据，因此论文将其视为Agent系统层面的recursive self-improvement。[Evolution Loop](https://www.alphaxiv.org/abs/2609.24972v3?page=3)

但这里的“递归自我改进”有明确边界：它不是模型自主提升全部认知能力，更不是无限制、自发加速的智能增长，而是**在预设任务、评估机制与搜索预算下，对运行系统进行有限轮次的自动修改**。

## 二、为什么进化得越久，反而可能越像“应试机器”？

风险来自同一批任务被反复使用。

在普通测试中，一套试题用于测量能力；在Harness进化中，这套试题同时承担了提供反馈、指导修改和挑选优胜者的职责。候选方案已经间接“看过”前几轮测试暴露的信息，下一轮修改又会围绕这些信息展开。

这就像一个学生反复参加同一张试卷的模拟考试。成绩上升，可能意味着掌握了知识，也可能意味着记住了题目结构、评分偏好和答题模板。

论文将风险归纳为三种相互作用的现象：

- **benchmark-specific fitting**：把某套评测的任务特征、文档类型或评分习惯写进Harness；
- **noise chasing**：把随机运行中偶然出现的高分，当作值得永久保留的改进；
- **complexity accumulation**：不断添加prompt、检查流程或工具机制，使系统越来越复杂，却没有获得相应的迁移收益。[Overfitting Risks](https://www.alphaxiv.org/abs/2609.24972v3?page=2)

其中，最隐蔽的并不一定是直接写入答案。

论文对最终Harness的分析发现，部分基线没有硬编码任务名称，却加入了非常贴合进化任务评分方式的工作模板。例如，一个版本加入了约730词的常驻工作方法，围绕引证、规则、严重程度、后果和修复建议组织检查矩阵；另一个版本积累了约8,500词的协议文本，其中部分专门针对redline或tracked-changes类型的交付物。[Final Harnesses](https://www.alphaxiv.org/abs/2609.24972v3?page=27)

这些规则在特定法律文档任务中可能有效，但换到另一类工作环境，就可能成为无用负担。**没有直接“抄答案”，不等于没有围绕考卷过拟合。**

## 三、RRSI的核心：不封死修改空间，而是约束进化路径

RRSI没有规定Agent只能修改prompt，或者禁止新增Memory与工具。它保留了开放的Harness编辑空间，约束的是两个环节：**候选修改如何产生，以及哪些修改可以被永久接受。**[Regularized Search](https://www.alphaxiv.org/abs/2609.24972v3?page=4)

这相当于没有禁止车辆驶向某个目的地，而是在行驶过程中设置速度限制、检查站和维护规则，避免系统为了眼前的成绩一路失控。

### 1. 先允许探索，后要求修改足够“小”

RRSI对每个候选方案能够包含的独立修改数量设定上限，并随进化轮次逐步降低。

实验中，初始预算为三到四项修改，最低预算为一项；预算通过余弦退火公式收缩。早期可以组合少量改动寻找新机制，后期则倾向于更稀疏、更容易归因的更新。[Annealed Edits](https://www.alphaxiv.org/abs/2609.24972v3?page=5)[Hyperparameters](https://www.alphaxiv.org/abs/2609.24972v3?page=23)

其意义不只是“少改一点”，而是减少一次反馈能够驱动的适应性容量。如果一个候选版本同时修改十几种机制，即使分数上涨，也很难判断究竟是什么起了作用。

不过，稀疏更新并不自动等于因果识别。论文明确说明：一个候选包含多项修改时，每项修改都会继承相同的候选级分数与成本变化。因此，早期仍可能存在贡献混杂，只是在编辑预算收缩后更容易分析。[Credit Assignment](https://www.alphaxiv.org/abs/2609.24972v3?page=21)

### 2. 记住失败，也要防止搜索“钻牛角尖”

RRSI记录每个已评估候选修改了哪个组件、测试什么假设、对应的source diff、分数变化、成本变化，以及是否被接受。

后续提案不只参考最近一次成功，也参考完整历史。被否定的机制继续作为负面证据，避免搜索反复尝试同一种已经失败的思路。[Evolution History](https://www.alphaxiv.org/abs/2609.24972v3?page=5)

另一方面，如果连续若干轮没有超出噪声容差的进展，系统会为尚未探索的组件预留候选名额。在实验设置中，每轮两个候选里，最多有一个被用于这类探索。[Structured Exploration](https://www.alphaxiv.org/abs/2609.24972v3?page=21)[Exploration Budget](https://www.alphaxiv.org/abs/2609.24972v3?page=23)

这解决的是另一个常见问题：系统可能不停润色prompt，却始终不尝试修改工具接口或control flow。RRSI既要求记住已有证据，也要求在停滞时换一个方向。

### 3. 先检查实际代码，再让候选参加考试

候选正式评估前，一个critic会读取实际diff，筛查任务名称、实体名称、特定数值、答案，以及其他与进化benchmark绑定的逻辑，也会检查无效机制。[Leakage Screening](https://www.alphaxiv.org/abs/2609.24972v3?page=5)

这里有一个重要区别：提案说明可以提及它预计改善的具体任务，但这些内容不能因此进入最终部署的Harness。论文强调，检查对象是**真实修改内容，而不是提案写得是否漂亮**。[Diff Screening](https://www.alphaxiv.org/abs/2609.24972v3?page=25)

不过，critic仍然是LLM，不是能够穷尽所有隐性过拟合方式的形式化证明系统。它是一道防线，而非“迁移能力认证”。

### 4. 高分必须经得起噪声与成本检查

RRSI先重复评估未修改的初始Harness，估计经验噪声容差$\delta$。候选分数必须不低于历史最好分数减去这一容差，避免连续接受看似很小、累计却明显的退步。[Stability Floor](https://www.alphaxiv.org/abs/2609.24972v3?page=6)

对于超出噪声容差的增益，新增policy-token成本必须落在与增益相关的允许范围内。对未超出容差的变化，则使用另一条规则，综合考量成本下降、结构新颖性以及部分任务设置中的分数变化。[Acceptance Rules](https://www.alphaxiv.org/abs/2609.24972v3?page=22)

因此，RRSI不是简单地“只接受显著涨分”。它也可能接受分数基本持平、但更便宜的修改，或在不突破性能底线的情况下尝试新的结构机制。

这一设计是工程上的保守筛选，**并不等于对反复比较带来的统计风险完成了严格校正**。经验噪声容差来自初始Harness，也不能保证精确代表后续所有候选的波动水平。

### 5. 已经加入的机制，也必须继续证明自己有用

RRSI还会检查组件在近期窗口内是否产生过正向测量增益。长期没有正向证据的组件，会被列为后续提案的删除目标。[Structural Pruning](https://www.alphaxiv.org/abs/2609.24972v3?page=21)

论文用$L_0$、$L_1$、$L_2$式正则化来解释这些设计：限制修改数量类似$L_0$约束，删除无用结构类似$L_1$稀疏化，抑制总体资源膨胀类似$L_2$复杂度控制。

但作者也明确限定了这个类比：**RRSI没有实际优化对应的范数惩罚目标，token成本也不是参数的平方范数。**这些术语说明的是功能上的相似性，不应被理解为具有经典正则化方法的全部数学性质。[Regularization Analogy](https://www.alphaxiv.org/abs/2609.24972v3?page=19)

## 四、实验的真正看点：进化集少拿一点分，换来更好的迁移

主要实验使用冻结的Claude Opus 4.8作为执行policy，提案、失败分析与critic也使用该模型。不同域的进化轮数为20或40轮，每个任务每次评估运行两次或四次。基线从相同初始Harness出发，并共享policy、进化任务集与候选预算。[Experimental Setup](https://www.alphaxiv.org/abs/2609.24972v3?page=7)[Search Budget](https://www.alphaxiv.org/abs/2609.24972v3?page=23)

研究设置了三条独立的进化路线：

- 在[Terminal-Bench 2.1](https://www.alphaxiv.org/abs/2601.11868)上改进coding Harness，再测试其在[SWE-bench Verified](https://www.alphaxiv.org/abs/2310.06770)上的迁移；
- 在Harvey LAB的120项法律工作任务上进化，再测试40项同分布任务，以及[JobBench](https://www.alphaxiv.org/abs/2605.26329)、GDPval和APEX-Agents三套不同职业工作benchmark；
- 在EngDesign的61项工程设计任务上进化，再测试[Frontier-Eng](https://www.alphaxiv.org/abs/2604.12290)。[Evaluation Domains](https://www.alphaxiv.org/abs/2609.24972v3?page=7)

下图呈现六个未用于进化的评测split的变化。需要注意，各项benchmark的评分含义不同：有的是问题解决率，有的是rubric分数、人类专家对比胜率或Medal Score。因此，图中比较的是各自评分尺度上的百分点增益，不是统一的“智能增长幅度”。

<!-- Bar Chart: RRSI相对初始Harness的非进化集增益 -->

以上依次对应软件仓库修复、法律同分布留出集、职业工作、专家对比、办公Agent和工程设计评测，数据来自论文主结果图。[Heldout Gains](https://www.alphaxiv.org/abs/2609.24972v3?page=8)

最有解释力的比较出现在职业工作域。

[Meta-Harness](https://www.alphaxiv.org/abs/2603.28052)在进化任务上的得分达到93.0，高于RRSI的90.5；但三个OOD benchmark的平均成绩分别约为40.6和43.6。初始Harness的平均成绩为39.7。换句话说，前者在进化任务上明显领先，却只带来约0.9个百分点的OOD增益；RRSI的OOD增益则约为3.9个百分点。另一些基线在进化集上提高成绩后，OOD平均分甚至低于初始版本。[Baseline Comparison](https://www.alphaxiv.org/abs/2609.24972v3?page=8)[Transfer Comparison](https://www.alphaxiv.org/abs/2609.24972v3?page=27)

这不是“正则化让所有分数都更高”的故事，而是**它改变了搜索最终选择什么**：宁可放弃部分进化集收益，也要降低对特定任务分布的依赖。

## 五、效率收益需要看清比较对象：比无约束进化便宜，但不比初始系统便宜

论文消融实验同时报告了迁移效果和运行成本：

| 设置 | 进化集分数 | OOD平均分 | 每trial的policy tokens |
|---|---:|---:|---:|
| 初始Harness | 89.4 | 39.7 | 156万 |
| 无正则化进化 | 92.8 | 40.3 | 380万 |
| 移除proposal侧约束 | 90.7 | 41.9 | 269万 |
| 移除acceptance侧约束 | 91.5 | 41.0 | 359万 |
| 完整RRSI | 90.5 | 43.6 | 242万 |

数据来自论文Table 2，token成本在职业工作域的进化split上测量。[Cost Ablation](https://www.alphaxiv.org/abs/2609.24972v3?page=9)[Cost Measurement](https://www.alphaxiv.org/abs/2609.24972v3?page=10)

根据表中数值计算，完整RRSI相对无正则化进化减少约36.3%的policy tokens；但相对初始Harness，仍增加约55.1%。

所以，“更高效”的准确含义是：**在进化后的系统之间，RRSI用更少的执行计算获得更好的迁移成绩；它并没有证明自我改进能够免费提升能力。**

此外，这里的policy-token指标不是整个研发流程的总账单。它不等同于提案、critic、重复评估等全部进化开销，也不直接等于墙钟时间或美元成本。论文用它衡量的是最终Harness的执行资源占用。[Cost Definition](https://www.alphaxiv.org/abs/2609.24972v3?page=3)[Final Harness Cost](https://www.alphaxiv.org/abs/2609.24972v3?page=10)

## 六、真正留下来的改进，往往不是长篇指令，而是可执行检查

职业工作域的最终RRSI Harness，在20轮搜索、32个已评估候选中只接受了四项修改。

这些修改集中在初始系统已有的提交前检查流程：一项覆盖度与深度复查，以及三项利用标准库读取交付物的探针，用于指出结构性缺失，例如算术简写未展开，或者某个来源数值没有出现在任何输出文件中。[Accepted Mechanisms](https://www.alphaxiv.org/abs/2609.24972v3?page=27)

它们的共同点是检查Agent刚刚完成的实际工作，而不是提示Agent去迎合某套评分rubric。

这类似于从“牢记考试评分细则”，转向“交卷前确认文件确实写完、数据没有漏掉”。后者并不要求下一项任务仍然属于相同领域，因此更有机会迁移。

论文中的另一组案例也说明，RRSI并非只看涨分：一个coding候选提高约1.69个百分点，但增加26.1%成本，最终被拒绝；另一个候选降低13.6%成本，却因分数下降2.81个百分点、突破性能底线而被拒绝。工程设计域中，一个处理工作目录错误的通用恢复提示则被接受，其通过次数从122/244提高到128/244，token成本仅增加1.6%。[Candidate Decisions](https://www.alphaxiv.org/abs/2609.24972v3?page=26)

这些案例展示的是筛选机制如何工作，并不能单独证明某种检查机制适用于所有Agent。更强的证据仍然来自跨benchmark结果。

## 七、证据有多强？迁移结果得到重复，但长期自我进化仍未回答

论文对初始Harness与RRSI的差值进行了任务级配对bootstrap，使用10,000次重采样。全部九个评测split的增益，其95%区间下界均高于零。例如，软件仓库修复增益为1.8个百分点，区间为1.1至4.0；职业工作benchmark增益为4.7个百分点，区间为2.9至7.4。[Bootstrap Results](https://www.alphaxiv.org/abs/2609.24972v3?page=24)

作者还对三条主要进化路线分别做了一次独立重复。两轮搜索产生的Harness在所有评测split上都优于初始版本，职业工作域的OOD平均分分别为43.6和43.7。[Repeated Searches](https://www.alphaxiv.org/abs/2609.24972v3?page=25)

这是积极信号，但两次搜索不足以充分描绘随机进化的结果分布。任务级bootstrap衡量的主要是评测样本的不确定性，也不能替代大量独立搜索重复。

跨模型实验同样需要区分两种结论：

一是使用不同policy分别运行进化，研究在Claude Opus 4.8与Gemini 3.5 Flash上都观察到coding迁移收益；二是将用后者进化的Harness直接交给未参与搜索的Gemini 3.1 Flash Lite执行，其终端任务成绩从11.2提高到14.6。第二项结果说明，至少部分机制可以跨越模型能力水平迁移，但它是在原进化benchmark上测得，不能被当作同时跨模型、跨任务分布的完整验证。[Policy Robustness](https://www.alphaxiv.org/abs/2609.24972v3?page=9)[Cross Model Transfer](https://www.alphaxiv.org/abs/2609.24972v3?page=10)

工程设计域不依赖LLM judge，而使用冻结的模拟器或testbench，这减少了“仅仅迎合judge写作偏好”的解释空间。不过，确定性评分不意味着Agent执行也确定。相关OOD评测中，47项任务只有38项贡献了得分，无法在沙箱中构建评估环境的任务在两组中均不计信用，且重复使用进化任务的域被排除。[Engineering Evaluation](https://www.alphaxiv.org/abs/2609.24972v3?page=18)[Evaluation Denominator](https://www.alphaxiv.org/abs/2609.24972v3?page=19)

论文还存在需要读者留意的报告细节：摘要称OOD增益最高4.3个百分点，但正文主结果表列出4.7个百分点；本文以主结果表为准。另外，附录称within-band规则的三项权重在Table 5报告，所提供版本的该表却没有列出这些权重，影响了仅凭论文完整复现筛选规则的便利性。[Abstract Results](https://www.alphaxiv.org/abs/2609.24972v3?page=1)[Main Results](https://www.alphaxiv.org/abs/2609.24972v3?page=8)[Rule Weights](https://www.alphaxiv.org/abs/2609.24972v3?page=22)[Parameter Table](https://www.alphaxiv.org/abs/2609.24972v3?page=23)

## 八、这项研究把“自我改进”的判断标准往前推进了一步

RRSI最重要的贡献，不是证明Agent已经能够无限进化，而是指出：**当系统开始根据自身反馈修改自己时，进化过程本身也需要被设计和约束。**

对实际Agent研发而言，这意味着不能只问“新版本在开发任务上提高了多少分”，还要问：

- 修改是否依赖特定评分规则或文档类型？
- 涨分是否超过正常运行波动？
- 新增计算是否带来了相称收益？
- 修改后的Harness不经重新调整，能否改善未参与搜索的任务？
- 已加入的机制是否仍然值得保留？

论文支持的结论是，在所测试的有限轮次搜索中，这类约束能够让自动Harness优化更倾向于保留可迁移的机制。它尚未回答冻结权重之外的联合进化、持续变化的工具生态，以及长期自我改进过程中的稳定性问题。[Study Limitations](https://www.alphaxiv.org/abs/2609.24972v3?page=11)

但它已经把讨论从“系统会不会修改自己”，推进到一个更有价值的问题：**系统凭什么相信，自己刚刚做出的修改是真正的进步？**

反复做同一张试卷，总能找到涨分的方法。更难、也更值得追求的，是换一张试卷之后，那些改进仍然有效。

---

## 论文地址与引用

**论文名称：** *RRSI: Regularized Recursive Self-Improvement of Agent Harnesses*

**作者：** Peng Xia、Rujun Han、Zifeng Wang、Yanfei Chen、Yufan Zhuang、Yoonho Lee、Chengsong Huang、Han Yu、Zhongying CuiZhu、Yifei Ming、Huaxiu Yao、Burak Gokturk、Tomas Pfister、Chen-Yu Lee。

**论文地址：**
- arXiv：2609.24972
- alphaXiv：2609.24972

**项目与代码：**
- 项目：https://regularized-rsi.com
- 代码：https://github.com/google-research/rrsi

**参考文献格式：**

Xia, P., Han, R., Wang, Z., et al. (2026). *RRSI: Regularized Recursive Self-Improvement of Agent Harnesses*. arXiv:2609.24972v3.

*本文依据论文v3及其附录撰写；实验数据为研究者报告结果，成本百分比由文中表格数值计算。*