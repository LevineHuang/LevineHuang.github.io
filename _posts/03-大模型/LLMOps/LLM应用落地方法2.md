构建LLMOps平台的工具

## 基于LLM构建应用的基本流程

![图 8](images/2023-08-28_pic_1693225676316.png)  

参考资料：
https://towardsdatascience.com/all-you-need-to-know-to-build-your-first-llm-app-eb982c78ffac


## 基于LLM构建应用的局限性

![图 2](images/2023-08-28_pic_1693223197432.png)  


## 企业使用LLM的典型模式

1. 黑盒 LLM APIs
2. LLM 应用商店中的企业应用
3. 企业 LLMOps - LLM微调
4. Multi-agent  LLM编排

![图 3](images/2023-08-28_pic_1693224433557.png)  

### 调用黑盒LLM APIs模式

把LLM当做黑盒，通过访问 LLM API/UI处理任务，例如知识检索、总结、自动更正、翻译、自然语言生成（NLG）等。

Prompt是这种方式里的主要交互模式，开发者需要持续提高Prompt Engineering的能力。

Prompt 指的是调整用户输入，并为 LLM API 提供正确的上下文和指导的输入，以最大限度地提高获得 "正确"响应的机会。这促使提示工程（Prompt Engineering）成为一门专业学科，Prompt工程师系统地进行试验，记录试验结果，以获得 "正确 "的prompt，诱发 "最佳 "的响应。

**使用该模式需要考虑的事项**：

不同LLM模型，对Prompt的要求不同，需要了解不同大模型的“习性”，才能更好的与LLM交流，激活LLM的能力。要求使用者快速调整、测试Prompt，已解决业务问题。

数据安全问题。调用API时，Prompt中包含的context信息可能导致数据泄露。

![图 4](images/2023-08-28_pic_1693224836829.png)  



### LLM AppStore中的企业应用程序(SAAS)模式

虽然企业 LLM 应用有可能成为一个价值数十亿美元的市场，并可通过提供企业级的解决方案加速 LLM 的应用；但与之前使用第三方模型一样，需要谨慎行事--验证 LLM/训练数据的所有权、知识产权和责任条款[2]。

数据所有权：数据对于监督式AI/机器学习系统至关重要，对于通常在公共数据集上进行训练的 LLM 来说更是如此。例如，Reddit 最近宣布（https://arstechnica.com/information-technology/2023/04/reddit-will-start-charging-ai-models-learning-from-its-extremely-human-archives/），将开始对从极度个性化的资料中学习的企业 AI/ML 模型收费。
因此，不仅要围绕训练数据，还要围绕输入数据、输出数据和其他生成的数据，就所有权问题进行谈判至关重要。

另一方面，了解/评估企业应用程序提供商将如何使用因与用户互动而接收/生成的数据也很重要。




![图 5](images/2023-08-28_pic_1693224874761.png)  


### 企业LLMOps - LLM微调模式

LLM模型都是通用的。要充分发挥 LLM 在企业中的潜力，就需要将其与内部的文档、wiki、业务流程等方面的企业知识结合起来。
这可以通过利用企业知识/embeddings 对 LLM 进行微调来实现，从而开发出针对具体语境的 LLM [3]。

鉴于在这种情况下，企业负责 ML（微调）管道，因此需要 LLMOps（针对 LLM 的 MLOps [4]）以可扩展的方式交付。
LLMOps 可以说比通常的 MLOps 管道更为复杂，特别是为了实现持续改进的反馈回路--从人类反馈中强化学习（RLHF）[5]。

LMFlow（https://optimalscale.github.io/LMFlow/）是一个很好的例子，它是一个新兴的 LLMOps 框架。


![图 6](images/2023-08-28_pic_1693224900137.png)  


### Muti-Agent LLM编排模式
在未来，企业将能够通过协调/组合多个现有的人工智能应用程序来开发新的企业人工智能应用程序。

围绕 ChatGPT 的讨论现在已经演变成围绕AutoGPT。ChatGPT 主要是一个可以生成文本回复的聊天机器人，而 AutoGPT 则是一个功能更强大的AI Agent，可以执行复杂的任务，如销售、计划旅行、预订机票、预订承包商做家务、订购披萨等。LangChain可能是当今最成熟的编写 LLM 的框架。

![图 7](images/2023-08-28_pic_1693224926247.png)  



参考资料：
https://medium.datadriveninvestor.com/generative-ai-llmops-deployment-architecture-patterns-6d45d1668aba

企业使用LLM的四种LLMOps架构模式
https://mp.weixin.qq.com/s/_xAM7stT3YvdzIhiVcKk6w





# Best LLMOps Tools
https://slashdot.org/software/llmops/

Awesome-LLOps:https://github.com/tensorchord/Awesome-LLMOps#observability


## DCAI
斯坦福联合苏黎世联邦理工举办了一个为期 2 天的 Data Centric AI Workshop
https://zhuanlan.zhihu.com/p/435894738

DCBench:https://www.datacentricai.cc/benchmark/

## 数据管理

[DVC](https://github.com/iterative/dvc)

	
# LLM Apps Are Mostly Data Pipelines
https://meltano.com/blog/llm-apps-are-mostly-data-pipelines/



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



##  langchain

吴恩达 x LangChain《基于LangChain的大语言模型应用开发》
https://juejin.cn/post/7248599585735114789

https://juejin.cn/post/7250669238419439673




## 大模型推理

### vLLM
### LightLLM

### OpenLLM


1. 内置大量开源的LLM模型和模型对应的运行时
2. 一行命令即可将LLM发布为服务，开放出RESTful API或gRPC，并可通过WebUI、CLI、Python/Javascrip客户端和任何HTTP和客户端进行访问
3. 支持与LangChain、B嗯ToML和Hugging Face等集成，将LLM模型与其他模型、服务组装，构架按用户自己的AI应用
4. 能够自动生成LLM服务的容器镜像，或通过BentoCloud部署为serverless端点
5. LLM模型微调（即将支持）




## 大模型评估

https://github.com/MLGroupJLU/LLM-eval-survey

PromptBench：https://github.com/microsoft/promptbench



## 商业化产品
https://www.fiddler.ai/llmops

