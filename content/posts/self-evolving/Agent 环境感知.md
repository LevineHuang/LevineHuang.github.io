---
title: "运行时觉知：AI Agent 对物理世界与信息系统拓扑感知的研究进展"
date: 2026-07-09
author: "黄绿君"
draft: false
---

# 运行时觉知：AI Agent 对物理世界与信息系统拓扑感知的研究进展

## 开篇：从“闭眼想象”到“睁眼看世界”

如果我们将 LLM 的预训练阶段比作“博览群书”，那么传统的提示词工程（Prompt Engineering）本质上是在要求一个足不出户的学者仅凭记忆来解决现实问题。这种“离线智能”在面对瞬息万变的物理世界或复杂的企业级信息系统时，往往表现出一种致命的滞后感。

1995 年，Endsley 提出了“情境觉知”（Situational Awareness, SA）的概念，将其定义为“在一定的时间和空间内对环境要素的感知、理解以及对未来状态的预测”。 [Agent AI综述](https://www.alphaxiv.org/abs/2401.03568?page=1) 对于现代 AI Agent 而言，这种觉知能力正在经历从“静态上下文（Static Context）”向“动态运行环境（Runtime Environment）”的范式转移。

本文的核心关注点在于：**AI Agent 系统在运行时（Runtime）究竟如何感知物理世界的状态、探测信息系统的底层环境，并构建出对象之间复杂的拓扑关系？** 这不仅是一个感知接口的问题，更是一场关于“环境 Harness”如何从被动接收信号演变为主动探索世界的工程变革。

---

## 一、感知模式：Agent 的三维触角

目前的 Agent 系统环境感知主要呈现出三种核心模式，它们共同构成了 Agent 的“运行时骨架”。

### 模式 1：基于协议的标准化探测（The Protocol-Based Sensor）

在信息系统环境感知中，最显著的进展是 **[Model Context Protocol (MCP)](https://www.alphaxiv.org/abs/2505.02279)** 的提出。这是一种由 Anthropic 推动并迅速社区化的行业标准，旨在解决 Agent 与异构数据源（如 GitHub 仓库、Slack 频道、本地文件系统）之间集成成本过高的问题。

MCP 的核心思想是将“感知”抽象为一套标准接口：

* **资源（Resources）**：Agent 可以像读取网页一样读取系统状态。
* **提示词（Prompts）**：系统主动向 Agent 提供当前情境的预设模板。
* **工具（Tools）**：Agent 通过执行代码来主动探测（Probe）系统。

这种模式改变了感知的主被动关系——环境不再只是被塞进提示词的“背景板”，而是一个可查询、可订阅的动态实体。 [MCP综述](https://www.alphaxiv.org/abs/2505.02279?page=1)

### 模式 2：多模态世界模型融合（Multimodal World Model Fusion）

在物理世界感知领域，研究重心正在从单纯的“图像描述”转向“具身世界模型（Embodied World Models）”。 **[Agent AI](https://www.alphaxiv.org/abs/2401.03568)** 强调，Agent 需要将视觉、听觉与语言先验交织，形成对三维空间的实时表征。

在这种模式下，感知不再是离散的帧，而是一个具备物理法则约束的连续流。Agent 通过“感官输入（Visual/Audio）→ 内部状态更新（World State Update）→ 动作预测（Action Prediction）”的闭环，实现对物理世界实体状态（如物体坐标、运动矢量）的持续跟踪。

### 模式 3：拓扑关系与对象图提取（Topological Graph Extraction）

Agent 在复杂信息系统中执行任务（如排查一个 K8s 集群的故障）时，最难的不是感知单个节点的状态，而是感知对象之间的**拓扑关系**。

最新的研究如 **[Agentic World Modeling](https://www.alphaxiv.org/abs/2604.22748)** 提出，Agent 应具备“拓扑推断”能力。这意味着 Agent 能够通过遍历 API 响应或文件系统层级，在运行时构建出一张动态图。这张图不仅包含“对象 A 在位置 B”，还包含“对象 A 依赖于服务 B，且受到权限 C 的限制”这种隐含的、逻辑上的拓扑关系。

---

## 二、案例研究：MCP 作为 Agent 的“感官神经系统”

**[Model Context Protocol (MCP)](https://www.alphaxiv.org/abs/2505.02279)** 是目前 Agent 环境感知领域最成功的大规模工程实践。我们可以将其视为一种“标准化感官适配器”。

### 核心架构：Host-Server-Client 模型

在 MCP 架构中，感知流如下运行：

1. **感知接入（Server层）**：针对特定环境（如 Google Drive）编写 MCP Server，负责将环境私有状态转化为标准 JSON 数据。
2. **上下文路由（Host层）**：Agent 的运行环境（如 Claude Desktop）作为 Host，负责管理多个感知源的连接。
3. **认知决策（Client/Agent层）**：Agent 像调用“感官 API”一样，在推理过程中动态请求最新的环境状态。

<!-- Bar Chart: MCP 集成对感知延迟与准确性的影响（模拟数据） -->

### 关键意义：从 Snapshot 到 Stateful

传统感知模式是“快照式（Snapshot）”的：感知发生并终止于提示词构建的一瞬间。而基于 MCP 的感知是“状态化（Stateful）”的：如果 Agent 正在编辑一个代码仓库，由于 MCP 连接了本地文件系统的事件监听（File Watcher），任何物理文件的变动都会实时更新 Agent 的感知视图，从而避免了“由于环境已变动导致的执行冲突”。

---

## 三、技术深潜：感知能力的演化轴线

感知物理与信息系统环境的能力，正沿着一条从“扁平”到“深邃”的轴线演进。

### 阶段 1：扁平上下文（Flat Context）

这是 Agent 发展的初级阶段。环境状态被转化为纯文本，直接硬编码在提示词中。

* **特征**：无状态、单次快照、感知范围受限于上下文窗口。
* **局限**：无法感知大规模信息系统的复杂拓扑（如数千个微服务之间的调用关系）。

### 阶段 2：状态化存储与检索（Stateful Memory）

引入了 RAG 和持久化存储。Agent 开始具备“环境记忆”。

* **特征**：利用向量数据库存储过去的环境快照。
* **局限**：感知是滞后的。Agent 检索到的是“过去的状态”，而非“当下的真实（Ground Truth）”。

### 阶段 3：自进化世界模型（Self-Evolving World Models）

这是目前的前沿方向。代表作是 **[COMAP](https://www.alphaxiv.org/abs/2606.02372)** 和 **[Self-Evolving World Models](https://www.alphaxiv.org/abs/2606.30639)**。

* **核心逻辑**：Agent 不仅感知当前，还构建出一套关于环境如何运作的“动态模拟器”。
* **进化点**：Agent 通过执行探测动作（Probing Actions）来验证其对拓扑关系的认知是否正确。如果 Agent 预测“停止服务 A 会导致服务 B 报错”，而实际感知到的结果并非如此，它会实时修正其内部的“环境拓扑模型”。 [自进化世界模型](https://www.alphaxiv.org/abs/2606.30639?page=1)

---

## 四、批判性视角：感知中的幻觉与陷阱

尽管技术在进步，但 Agent 的环境感知仍面临几个深层次的挑战。

### 1. 状态幻觉（Hallucination of State）

当 Agent 的感知接口返回了含糊或不完整的信息时，大模型天然的“补全”倾向会诱发严重的“状态幻觉”。例如，一个 Agent 看到 `database.yml` 文件，可能会在没有任何感知证据的情况下，“脑补”出数据库当前连接正常、表结构完整的结论。这种现象在 **[Agentic World Modeling](https://www.alphaxiv.org/abs/2604.22748)** 中被识别为 Agent 执行长程任务失败的主要诱因。

### 2. 拓扑腐烂（Topology Rot）

在动态的信息系统中，对象之间的关系是高度不稳定的。Agent 在 10 分钟前感知的微服务调用图，可能因为一次自动扩缩缩容或网络抖动而变得毫无意义。目前的 Agent 系统缺乏一套高效的“拓扑刷新（Refresh）”机制——要么过度频繁地重读环境导致延迟暴增，要么依赖过时的拓扑信息导致执行崩溃。

### 3. 模拟鸿沟（The Simulation Gap）

在具身智能（Embodied AI）中，这是一个经典问题：Agent 在虚拟环境或数字孪生（Digital Twin）中感知的拓扑关系，往往无法完美映射到物理世界复杂的摩擦力、光照变动和传感器噪音中。 **[Agent-World](https://www.alphaxiv.org/abs/2604.18292)** 指出，感知能力的评估必须引入“真实环境闭环测试”，而非仅仅依赖静态数据集。

---

## 五、未来挑战与研究议程

基于目前的进展，Agent 系统环境感知的下一个突破点可能集中在以下领域：

**1. 实时数字孪生感知（Real-time Digital Twin Perception）**。感知不应再通过笨重的 API 轮询，而应通过高效的数据总线，将 Agent 直接挂载到系统的数字孪生镜像上。

**2. 隐私敏感的感知边界（Privacy-Aware Perception Boundaries）**。如何在让 Agent 感知系统拓扑的同时，通过“零知识证明”或“脱敏网关”防止敏感数据（如用户密码、密钥）泄露给模型推理层，是企业级应用的核心障碍。

**3. 拓扑关系的语义内化**。目前的 Agent 需要人类编写复杂的代码去“解释”拓扑图。未来的 Agent 应该能从原始的二进制流或网络流量包中，利用无监督学习直接“悟出”环境的运行逻辑。 [世界建模规律](https://www.alphaxiv.org/abs/2604.22748?page=1)

---

## 结语

感知不是为了记录，而是为了行动。AI Agent 从“文本生成器”到“执行实体”的转变，其本质是它与环境之间连接层（Harness）的深度与广度。

正如 **[Autogenesis](https://www.alphaxiv.org/abs/2604.15034)** 所描绘的愿景，未来的 Agent 将不仅是一个使用者，而是一个环境的“自适应探测器”。通过像 MCP 这样的标准化协议，加上具备预测能力的动态世界模型，Agent 最终将能够在那张错综复杂的物理与信息拓扑网中，找到那条通往最优解的确定性路径。
