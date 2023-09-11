# 产品调研

从哪几个方面进行调研呢？需要看调研的目的。

打造一款客户满意、商业成功的产品。

- 公司简介
- 团队核心成员介绍
- 产品定位
- 产品架构
- 产品商业模式
- 产品演进动态

### Agenta

官网地址：https://agenta.ai/
GitHubd地址：https://github.com/Agenta-AI/agenta
产品地址：https://demo.agenta.ai/apps
产品文档：https://docs.agenta.ai/quickstart/introduction

![](images/agenta1.png)

#### 产品介绍
Agenta是一个开源的端到端LLMOps平台，用于生产复杂的大型语言模型应用程序（快速构建、迭代、评估、部署chatbots、agents以及Q&A系统）。 使用Agenta，您可以：

- 快速实验，对prompt、参数和复杂策略（使用embedding进行上下文学习、代理、自定义业务逻辑等）进行版本管理
- 与领域专家合作进行prompt工程和评估
- 系统地评估您的LLM应用程序
- 一键部署应用程序
- 自动生成python、cURL或TypeScript代码，集成至其他系统中。

![](images/agenta2.png)

Agenta不会对您选择的框架，库或模型施加任何限制。 它与Langchain，Llama_index，OpenAI SDK等兼容。 您可以使用诸如Llama2或任何其他开源模型，例如Cohere，OpenAI，Google Bart等。

主要步骤如下：

1. 使用langchain等来自定义应用：
https://docs.agenta.ai/tutorials/your-first-llm-app

2. 通过Agenta SDK封装应用，部署应用。

3. 在playground中进行迭代改进。

#### 产品价值
为什么选择Agenta来构建LLM应用？

🔨 快速构建：您需要在不同的模型架构和prompt上多次迭代，才能将应用程序投入生产。我们简化了这个过程，允许您在几天内而不是几周内完成。

🏗️ 构建强大的应用程序并减少幻觉：我们为您提供了系统、轻松地评估应用程序的工具，以确保您只为生产提供强大的应用

👨‍💻 以开发人员为中心：我们为需要多个简单prompt的复杂LLM应用程序和管道提供服务。我们允许您在具有复杂集成、业务逻辑和许多提示的应用程序上进行实验和迭代。

🌐 支持灵活自定义，构建应用不限制框架、模型或依赖库：您可以自由使用任何库和模型，无论是Langchain、llma_index还是自定义编写的替代方案。

🔒 隐私至上：我们尊重您的隐私，不会通过第三方服务托管您的数据。平台和数据托管在您的基础设施上。

#### 商业模式

目前为开源项目，进行了20次迭代发布，最新版本：v0.2.3。

#### 核心模块1：playground

![](images/agenta-playgroud1.png)

![](images/agenta-playgroud2.png)

![](images/agenta-playgroud3.png)

#### 核心模块1：应用评估
不同应用版本评估、对比
![](images/agenta-evaluation.png)

#### 核心模块1：应用调用
![](images/agenta-endpoints.png)

### Dify

### OpenLLM

Github地址：https://github.com/bentoml/OpenLLM

#### 简介

微调：是在哪儿指定微调数据集的？如何查看微调后的效果？

构建、打包为一个docker镜像。然后借助其他的PaaS平台进行部署。

OpenLLM自身未解决部署、升级、运维问题。


### HoneyHive

帮助文档是学习LMOps的很好资料。
https://docs.honeyhive.ai/introduction

#### 项目：
项目是指一组提示、模型、数据集、评估运行和度量，它们共同完成一个特定任务。

HoneyHive允许您在每个项目中定义、版本和管理提示模板和模型配置。
这允许您为每个单独的项目标准化数据结构和模式，但允许在每个项目空间中灵活存储多个提示变体。

#### Playground 

使用新的提示、模型、OpenAI功能和外部工具进行试验。

**提示-模型配置**是指特定版本的包含特有的提示、模型和超参数设置的组合。


定义prompt、版本管理、测试

![](images/hh-playground2.png)

#### Tools
添加OpenAI functions和外部工具

添加OpenAI functions
![](images/hh-playground-function.png)

添加外部工具
![](images/hh-playground2-ext-tools.png)

#### Logging

Logging模块可以帮助您跟踪应用程序的性能，识别问题，并了解应用程序在运行时的行为。HoneyHive提供强大的日志记录功能，允许您跟踪AI模型和管道的执行情况。


#### 评估
成本、安全、性能。


### 百度千帆大模型平台
![](images/baidu-qianfan.png)

参考资料：

1. [千帆大模型2.0发布](https://mp.weixin.qq.com/s/ZN9DNGcUP8_Wa-OO1fr6nQ)
2. https://cloud.baidu.com/product/wenxinworkshop

### 白海

2022 年 1 月 14 日，国产自研的云原生 AI 开发生产平台——IDP(Intelligent Development Platform) 试用版正式发布。IDP 由白海科技研发，目标在于为数据科学家、算法工程师等提供易用的 AI 开发与生产工具，填补该领域国产软件的空白，打造更具极致体验的“Jupyter”。

IDP 以集成开发环境 IDP Studio 为唯一用户交互界面，通过内置可灵活安装与卸载的机器学习库 / 包、算法开发涉及的各功能组件等，让使用者可在 IDP Studio 内一站式、稳定、高效地完成包括数据准备、数据探索、模型构建、模型训练、模型评估模型部署与发布的全流程工作。IDP Studio 同时支持直接使用 SQL 进行数据处理，并支持团队协作编程和实时共享。

此外，为满足专业算法开发团队对性能的要求，IDP 以高性能分布式计算引擎 IDP Engine 为核心支撑，帮助企业实现智能分布式执行，提升算法开发效率，降低资源消耗成本。


![](images/baihai1.png)


![](images/baihai2.png)

https://www.zhihu.com/column/c_1465275278654500864



### 腾讯云 MaaS 全景图

基于客户实际痛点和需求，腾讯云全新公布 MaaS 全景图，依托腾讯云 TI 平台打造行业大模型精选商店，为企业客户提供涵盖模型预训练、模型精调、智能应用开发等一站式行业大模型解决方案。

在 TI 平台内置高质量行业大模型基础上，企业加入自己独有的场景数据，就可以快速生成自己的专属模型；

同时，也可根据自身业务场景需求，“量体裁衣、按需定制”不同参数、不同规格的模型服务。

![](immages/../images/腾讯云MaaS全景图.jpeg)


### 火山引擎

#### 产品全景图
火山方舟是面向开发者的企业级大模型服务平台，提供模型训练、推理、评测、精调等全方位功能与服务，并重点支撑大模型生态。
![](images/fangzhou2.png)

#### 开放的大模型生态
火山方舟通过稳定可靠的安全互信方案，保障模型提供方的模型安全与模型使用者的信息安全，加速大模型能力渗透到千行百业，助力模型提供方和使用者实现商业新增长。

![](images/fangzhou1.png)



https://www.volcengine.com/docs/82379/1099455

### 阿里云-智算服务 PAI-灵骏

智算服务 PAI-灵骏是面向大规模深度学习及融合智算的PaaS产品，支持公共云Serverless版、单租版以及混合云形态，基于软硬件一体优化技术，构建高性能异构算力底座，提供AI工程化全流程能力，具备高性能、高效率、高利用率等核心优势，满足高性能计算等领域需求，在大模型训练、自动驾驶、基础科研、金融等领域广泛应用。

![](images/PAI-1.avif)

https://www.aliyun.com/product/bigdata/learn/pailingjun?spm=5176.28055625.J_3207526240.293.5bd2154a4w1Zac&scm=20140722.M_5276154._.V_1



## 参考资料

1. [9 Best Open Source LLMOps Platforms to Develop AI Models](https://geekflare.com/best-open-source-llmops-platforms/)

















