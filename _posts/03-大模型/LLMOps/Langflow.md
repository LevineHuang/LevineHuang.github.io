


## FLowise 

在LangchainJS基础上打造的开源的UI可视化工具，用于自定义LLM工作流，便捷的构建LLM应用。

为什么需要这么一个工具，是为了解决什么痛点问题呢？

构建LLM应用的典型流程是什么，包含哪些组件？

## Langflow

Langflow是制作LangChain流原型的简单方法。提供拖拽功能快速轻松进行实验，而内置的聊天界面有助于实时交互。它提供了编辑prompt参数、创建chain和agent、跟踪思维过程和导出LangChain流的选项。

Langflow基于react-flow设计。


体验地址：https://huggingface.co/spaces/Logspace/Langflow

GitHub地址：https://github.com/logspace-ai/langflow

文档地址：https://langflow.org/getting-started/installation



### 基本使用流程

#### 创建流
使用 Langflow 创建流很容易。

1. 将侧边栏组件拖到画布上并将它们连接在一起即可创建管道。Langflow 提供了一系列 LangChain 组件可供选择，包括 LLM、prompt序列化程序、代理(agent)和链(chain)。

2. 通过编辑提示参数、链接chain和agent进行探索，跟踪agent的思维过程。【以便低门槛的快速调试，无需代码开发】

3. 测试。验证组件是否满足先决条件并正确实例化。发送聊天消息时，流将首次运行，执行管道。

4. 单击画布右上角的“导出”按钮，可以将流程导出为 JSON 文件，然后在 Python 中，加载导出的JSON文件。【以便二次编辑，与其他程序结合？】

```python
from langflow import load_flow_from_json

flow = load_flow_from_json("path/to/flow.json")
# Now you can use it like any chain
flow("Hey, have you heard of Langflow?")
```

![图 0](images/2023-07-26_pic_1690334483567.png)  

#### Fork社区中开放的流

从 Langflow 开始的最简单方法是fork一个社区示例。fork的示例在项目集合中存储副本，允许编辑修改后的版本并将其另存为新流程。

#### 共享Langflow流

通过GitHub仓库，管理社区共享的Langflow流。官方审批后，才会合并至主分支。

GitHub地址：https://github.com/logspace-ai/langflow_examples

1. 创建流：首先，使用 Langflow 创建流。可以使用任何可用的模板或从头开始创建新流。

2. 导出流：创建流后，将其导出为 .json 文件。为文件指定一个描述性名称，并简要说明流的功能。

3. 提交拉取请求：最后，将拉取请求 （PR） 提交到示例文件夹。需确保在 PR 中包含 .json 文件。


### Langflow中的基本组件

#### 组件（Component）
流的构建基础模块。它们由定义其功能的输入、输出和参数组成，提供了一种方便直接的方式来编写基于 LLM 的应用程序。

#### Agents

代理是通过推理来做出决策和采取行动的组件，旨在自主执行任务或提供具有一定程度“自由”（或代理）的服务。它们将LLM链接过程的强大功能与对外部工具（如API）的访问相结合，以与应用程序交互并完成任务。

目前提供的Agent：

- AgentInitializer
- CSVAgent
- JSONAgent
- SQLAgent
- VectorStoreAgent
- VectorStoreRouterAgent
- ZeroShotAgent

**AgentInitializer**
AgentInitializer 组件是一种从语言模型 （LLM） 和工具构造zero-shot代理的快速方法。

**CSVAgent**
CSVAgent 是设计用于与 CSV（逗号分隔值）文件交互的代理。CSV 代理可以执行各种任务，例如：
- 读取和写入 CSV 文件、处理数据和生成表
- 从 CSV 文件中提取信息、操作数据并执行筛选、排序和聚合等操作。

**JSONAgent**

JSONAgent处理JSON（JavaScript对象表示法）数据。与CSVAgent类似，它与语言模型（LLM）和专为JSON操作设计的工具包一起使用。此代理可以：
- 迭代方式浏览 JSON blob，以查找回答用户问题所需的信息。
- 列出键、获取值并在 JSON 对象的结构中导航。

**SQLAgent**
SQLAgent 是设计用于与 SQL 数据库交互、高效管理和使用SQL数据库的代理。它能够执行各种任务，例如：
- 查询数据库、检索数据和执行 SQL 语句
- 提供有关数据库结构的信息，包括表及其架构
- 执行在数据库中插入、更新和删除数据等操作。

**VectorStoreAgent**
VectorStoreAgent旨在与矢量存储一起使用，查询矢量存储，根据用户输入查找相关信息。

**VectorStoreRouterAgent**
VectorStoreRouterAgent是一个自定义代理，它将矢量存储路由器作为输入。当需要从多个矢量存储中检索信息时，通常会使用它。配置了多个矢量存储的代理可以根据上下文将查询路由到相应的存储。

如何根据上下文将查询路由到相应的存储呢？怎么增加策略判断？

**ZeroShotAgent**
ZeroShotAgent是一个代理，它使用ReAct框架，仅根据工具的描述来确定使用哪种工具。

它可以配置任意数量的工具，并且需要对每个工具进行描述。该代理旨在成为最通用的操作代理。它使用 LLMChain 来确定要执行的操作以及顺序。


#### Chains

在语言模型的上下文中，Chain是指对语言模型进行的一系列调用。它允许将一个调用的输出用作另一个调用的输入。

不同类型的链允许不同程度的复杂性。链对于创建管道和执行特定方案非常有用。


目前提供的Chain：
- CombineDocsChain
- ConversationChain
- ConversationalRetrievalChain
- LLMChain
- LLMMathChain
- RetrievalQA
- SQLDatabaseChain


**CombineDocsChain**
CombineDocsChain 包含合并或聚合已加载多个文档的方法，以实现问答功能。

根据使用文档内容方式的差异，文档链有以下几种类型：

![图 1](images/2023-07-26_pic_1690360159084.png)  


1）stuff
stuff文档链是最直接的文档链。它获取文档列表，将它们全部插入到prompt中，然后将该prompt传递给LLM。

此链非常适合文档较小的应用程序，并且大多数调用仅传入少量文档。

2）map_reduce
map-reduce文档链首先将LLM链单独应用于每个文档（映射步骤），将链输出视为新文档。然后，它将所有新文档传递到单独的组合文档链，以获得单个输出（Reduce步骤）。它可以选择首先压缩或折叠映射的文档，以确保它们适合组合的文档链（通常会将它们传递给LLM）。如有必要，将以递归方式执行此压缩步骤。

3）map_rerank
先对每个文档执行初始prompt，该提示不仅尝试完成任务，而且还会给出答案确定性的分数。然后返回得分最高的结果。

**改进思路**：返回分数TopN结果，再给LLM综合一下输出？因为如何用户问题的参考信息本身就在多个文档中，直接取Top1会导致回答不完整。

4）refine
通过循环访问输入文档并迭代更新其答案来构造答案。对于每个文档，它将所有非文档输入(用户输入?)、当前文档和最新的中间答案传递给LLM链以获取新答案。

相比于map_reduce，除了文档内容，考虑了用户输入和中间结果。

由于Refine链一次只将一个文档传递给LLM，因此它**非常适合需要分析比模型上下文所能容纳的更多文档的任务**。

明显的权衡是，该链将比Stuff文档链进行更多的LLM调用。还有一些任务很难迭代完成。例如，当文档频繁相互交叉引用或任务需要来自许多文档的详细信息时，Refine 链的性能可能会很差。


**ConversationChain**

ConversationChain是与语言模型进行交互式对话的简单链，是聊天机器人或虚拟助手的理想选择。它允许动态对话、问答和复杂对话。

疑问：是如何支持多轮对话的？

提供默认的记忆存储。
可通过input_key设置关键词，来将匹配的用户输入存储在对话记忆中，允许将用户的输入提供给chain进行处理，然后生成回复。
也可以通过ouput_key设置关键词，来将匹配的生成答案存储在对话记忆中，可以通过特定的key来检索LLM回复。


**ConversationalRetrievalChain**

ConversationalRetrievalChain（会话检索链）通过结合文档搜索和问答功能来提取信息、提供答案，并（可选的）在生成回复中包含参考文档来源。

其中Retriever用来基于查询来获取相关的文档。Retriever并不存储文档本身，只是返回匹配查询的文档。


**RetrievalQA**

RetrievalQA（检索QA）用于查找相关文档或信息以回答给定的查询。
检索器负责根据查询返回相关文档，然后 QA 组件从这些文档中提取答案。
依赖CombineDocumentsChain以组合文档。


**LLMChain**
LLMChain将提示模板与语言模型相结合。使用时，创建输入变量以格式化prompt template（提示模板）。然后将格式化的prompt发送到语言模型，生成结果返回。


**LLMMathChain**

LLMMathChain结合了语言模型（LLM）和数学计算组件。

核心工作原理如下：
- 用户输入数学问题
- 使用LLM理解用户输入的数学问题，并生成对应的数学表达式
- 将数学表达式传递给数学计算组件，计算结果
- 获得相应的解决方案。



**SQLDatabaseChain**

SQLDatabaseChain 使用 SQL 数据库查找问题的答案。通过Prompt template将自然语言转换为SQL语句。

核心工作原理如下：

- 使用语言模型来理解用户查询需求
- 生成相应的 SQL 语句
- 将 SQL 代码传递给 SQL 数据库组件，该组件对数据库执行查询并返回结果


#### Memories

内存是基于聊天的应用程序中的一个概念，它允许系统记住以前的交互。它有助于维护对话的上下文，并使系统能够理解与过去消息相关的新消息。

就像人与人之间的对话交流一样，往往会把过去沟通的内容作为对话背景的。

另外，对话主体之间的关系、对话主题在其它对话中已经知道的一些信息、近期热点社会事件等，都可能作为新对话的背景信息。

需要解决的问题是：

- 如何识别哪些内容需要作为记忆存下来？

- 使用时，如何知道应该调用、参考哪些内容呢？

- 如何处理背景信息的更新？优先参考最近的？
  

目前提供的记忆管理方式有：
- ConversationBufferMemory
- ConversationBufferWindowMemory
- ConversationEntityMemory
- ConversationKGMemory
- ConversationSummaryMemory
- PostgresChatMessageHistory
- VectorRetrieverMemory


**ConversationBufferMemory**
存储一个会话的最近几个输入、输出。


**ConversationBufferWindowMemory**

是ConversationBufferMemory的一个变种。通过一个滑动窗口，保存最近K次交互。

**ConversationEntityMemory**

将对话中与指定实体相关的信息以key-value的形式保存下来，方便检索。

**ConversationKGMemory**
使用知识图谱重建记忆。它允许使用以前的消息作为上下文，从新消息中提取实体和知识三元组。


**ConversationSummaryMemory**

用于创建一段时间内的对话摘要。它压缩对话中的信息，并将当前摘要存储在内存中。它对于较长的对话特别有用，因为如果将整个消息历史记录保留在promp中会占用太多tokens。

**PostgresChatMessageHistory**

允许使用PostgreSQL数据库存储和检索聊天消息历史记录。

改进思路：检索到相关的历史记录时，把这条记录的上下文也作为背景信息提取出来。


**VectorRetrieverMemory**

#### LLMs

LLM 代表 大型语言模型。它是Langflow的核心组件，提供了一个标准接口，用于与来自不同提供商（如OpenAI，Cohere和HuggingFace）的不同LLM进行交互。LLM在整个Langflow中广泛使用，包括链和代理。它们可用于根据给定的提示（或输入）生成文本。

#### Embeddings

嵌入是文本的向量表示形式，用于捕获文本的语义含义。它们是使用**文本嵌入模型**创建的，借助文本向量化表示，可以执行语义搜索等任务寻找向量空间中最相似的文本片段。

#### Retrievers

检索器是一个在给定非结构化查询的情况下返回文档的接口。它比矢量存储更通用，不需要能够存储文档，只需返回或检索它们。


#### PromptTemplate

提示是指提供给语言模型的输入。它由多个组件构造，可以使用提示模板进行参数化。提示模板是一种可重现的生成提示的方法，并允许通过输入变量轻松自定义。

PromptTemplate 组件允许用户创建提示并定义变量，这些变量提供对模型指令的控制。模板可以从最终用户那里获取一组变量，并在启动对话后生成提示。


#### Wrappers
用于自定义组件。

**TextRequestsWrapper**

此组件旨在与 Python 请求模块配合使用，该模块是用于发出 Web 请求的常用工具，用于从特定网站获取数据。



##  langchain


