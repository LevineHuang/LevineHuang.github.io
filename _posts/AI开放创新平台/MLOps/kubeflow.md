Kubeflow 是一个技术栈，包括机器学习在Kubernetes 云平台上部署的各方面技术，如负责端到端编排的Pipelines、负责超参调优的Katib 等

### Kubeflow 是什么

Kubeflow 从2017 年开始在Google 内部使用，用于将TensorFlow 机器学习框架快速地运行和部署到 Kubernetes 集群。Kubeflow 于2018 年初开源，只用了一年时间，就发展成了能够运行整个机器学习Pipelines的多架构、多云框架。

Kubeflow 自开源以来，在2019 年已经有数十家公司做出了贡献，包括Google、IBM、才云、阿里巴巴、Red Hat（已经是IBM 的一家子公司）、Intel、华为、思科等，Google 是发起者，也是贡献最多的公司，其次是IBM。目前已经有数百名贡献者，其中比较活跃的贡献者有一百多人，也有很多Kubeflow 的应用实例。

**Kubeflow定义**

Kubeflow 是 Kubernetes 的机器学习工具包，是一个为Kubernetes 构建的简单、可组合、便携式、可扩展的机器学习技术栈，作用是方便机器学习的工作流部署。

Kubeflow 的作用是支持机器学习框架在Kubernetes 云平台上运行，它通过提供对应的Operator、基于Kubernetes 的Pod/Headless Service 等基础资源为机器学习框架提供与之相配的更高层次的、自定义的资源。

在真实的生产环境中，模型训练只是机器学习流程中一个很小的模块，而大部分工作是模型训练之外的工作，如平台的搭建和配置、数据收集、数据检查、数据转换、模型分析、监控、日志收集和分析、服务发布和更新、迁移训练等

![image-20210622094609011](assets/image-20210622094609011.png)

机器学习的组成模块

![image-20210622094658555](assets/image-20210622094658555.png)

### Kubeflow 的发展路线图

![image-20210622095238225](assets/image-20210622095238225-4326758.png)

### Kubeflow 的核心组件

Kubeflow 现在已经有三十多个项目，其中比较活跃的核心项目有近二十个，并且不断有新的项目产生。

![image-20210622100814135](assets/image-20210622100814135.png)

**Operator**

TFOperator为TensorFlow 提供了Job 维度的生命周期管理能力，以满足TensorFlow 进行分布式训练的资源和拓扑需求，实现了一键式部署TensorFlow 训练任务的效果。

**Kubeflow Pipelines**

将机器学习中的应用代码按照流水线的方式编排，形成可重复的工作流，并且提供平台相关的工作，如编排、部署、管理这些端到端的机器学习工作流。KubeflowPipelines 可以有效地连接机器学习的各个步骤（如数据采集、数据检查、数据预处理、模型分析、模型检验、服务发布等），并且保存上一步的结果供后续步骤使用，也可以用于对比不同的机器学习效果。    

**Metadata**

跟踪和管理Kubeflow 机器学习工作流的元数据。元数据是关于执行（运行）、模型、数据集和其他组成机器学习工作流组件的输入、输出的文件和对象信息。Metadata 具有类似于modelDB 的功能。

**KFServing**

用于发布服务、监控和解释模型、升级并回滚服务的组件。

KFServing 属于后起之秀，并且有苗头发展成跨框架快速发布模型的标杆技术。因为KFServing 是基于Istio/Knative 开发的，有着天然的**Serverless优势**。目前KFServing 的功能不仅是服务的发布和管理，还包括模型解释、预测之后的行为定义等。

**Katib**

超参调优和神经架构搜索的原生Kubernetes 系统，该系统是受Google 的vizier项目启发而设计的，它支持多个机器学习框架，如TensorFlow、MXNet、PyTorch 等。

**Manifests**

基于kustomize 安装Kubeflow 的工具包。

**Kfctl**

是部署和管理Kubeflow 的工具。==Kfctl与Manifests的联系是什么？==

Kubeflow Manifests 是Kubeflow 组件的配置仓库，Kfctl 会使用Kubeflow Manifests中的配置文件安装Kubeflow 组件。Kubeflow 组件是使用kustomize 工具的格式定义的，因此可以使用Kfctl 安装，也可以使用kustomize 安装。

**Fairing**

是一个Python 库，用于帮助数据科学家和机器学习工程师将机器学习的镜像构建、模型训练和服务发布等流程快速运行到本地或云平台上，部署的平台可以是基于Kubernetes 的混合云平台，也可以是公有云平台。目前Kubeflow Fairing 支持大部分公有云平台，如AWS 云服务、Google Cloud、微软云、IBM Cloud 等。

==如何使用？==

**Kubebench**

Kubebench 可以在大规模的工作负载和各个机器学习框架、不同的硬件平台上进行基准测试，或者在相同的维度下，对比各个机器学习框架或不同的硬件平台的运行结果。

### Kubeflow 的部署与应用

#### Kubeflow 的安装与部署

Kfctl 是Kubeflow 的部署工具，使用它可以部署Kubeflow 的应用到现有的Kubernetes集群中或指定的公有云平台上。

目前，Kfctl 已经发展成基于Go 语言编写的可执行文件。在后续的发展规划中，Kfctl 不仅是Kubeflow的部署工具，还会成为Kubeflow的管理工具。

#### Kubeflow 的用户故事

Kubeflow在安装时默认创建Kubeflow Jupyter Notebook Hub，用户可以使用Kubeflow Jupyter Notebook Hub 创建一个Jupyter Notebook，在JupyterNotebook 中创建机器学习项目，进行超参调优、模型训练等操作。

KubeflowJupyter Notebook Hub 支持多个用户同时使用Jupyter Notebook。

用户可以使用Jupyter Notebook 调用Pipelines 的API 来完成数据预处理、超参调优、模型训练和服务发布等端到端的机器学习工作流。

==调用Pipelines的API有一定的学习成本==

在模型训练完成后，可以使用KFServing 进行服务发布，在Jupyter Notebook中，可以直接调用KFServing SDK 的客户端API。KFServing 支持**服务的升级、业务量的分流**等。可以使用KFServing API **监控、更新、删除服务**等。KFServing 提供了一个Kubernetes自定义资源，名为InferenceService，用于在任意机器学习框架上为机器学习模型提供服务。

==进一步了解KFServing的使用方式，其它平台是如何通过产品化的方式解决的？==

![image-20210622110205712](assets/image-20210622110205712.png)

实际应用案例：https://weread.qq.com/web/reader/40332ce071f94aa94031441k636320102206364d3f0ffdc

### Kubeflow Pipelines 流水线式机器学习

#### Kubeflow Pipelines 是什么

在机器学习中，如何端到端地编排这些模块显得至关重要。使用有效的编排工具或平台，可以使数据科学家和机器学习工程师无须关注各个模块的衔接和平台的搭建，只需关注模型的性能本身。

![image-20210624094935743](assets/image-20210624094935743.png)

Kubeflow Pipelines 主要用于进行机器学习端到端的编排，并且管理和简化流程，使机器学习各个模块或步骤之间无缝衔接，使数据科学家和机器学习工程师可以轻松地尝试各种想法或流程编排（Kubeflow 在Pipelines 中，一种编排是一个Experiments），并且快速得到验证，同时对比不同的流程之间的差异。

Pipelines实质上是基于Argo 的CRD Workflow，用于对上述机器学习工作流程进行机器语言的描述，主要包括工作流程中的所有组件，以及以图形形式组合、衔接的信息。

**Pipelines 的每个步骤中都包括一个Docker镜像、输入参数的定义、输出参数的定义等**。Pipelines 的一个重要目标是使各个模块可以重复使用，并且尝试构建一些泛化的模块。例如，构建服务发布模块，只要数据科学家和机器学习工程师提供训练好的模型的地址，就可以通过Pipelines 模块化的镜像快速地发布服务。

Kubeflow Pipelines 分为前台和后台，**用户通过kfp SDK 定义自己的机器学习工作流程**==（有一定的学习成本）==，然后通过API 或用户界面上传并共享。kfp SDK 定义的Python 文件在转换后是一个Workflow（Argo 的CRD），前台可以创建一个实验来运行该Kubeflow Pipelines。

#### Kubeflow Pipelines 的基本概念

**1.组件（Component）**

组件（Component）是指一组独立的代码，表示在机器学习工作流程中执行的一个步骤或一个环节，如数据预处理、模型训练、服务发布等。Component 类似于函数，有名称、参数、返回值、主体等。

每个Component 的代码包括两部分。

· 客户端代码：与Endpoints 进行交互，从而提交作业的代码。例如，与GoogleDataproc API 对话，从而提交Spark 作业的代码。

· 运行时代码：执行实际工作的代码，通常在集群中运行，如Spark 代码将原始数据转换为预处理的数据。

在Pipelines 中，需要将Component 的代码打包为Docker 镜像，并且该Docker镜像具有特定程序或入口点。

**Pipelines 中的每个Component 都独立执行，需要注意的是，这些组件不能在同一个进程中执行，并且不能直接共享内存中的数据。**将组件之间传递的所有数据序列化（转换为字符串或文件），以便数据在分布式网络上传输，然后将数据反序列化以供下游组件使用。

**2.步骤（Step）**

步骤（Step）是Kubeflow Pipelines 中某个组件的执行过程，**可以看作组件的实例化运行**。在复杂的Pipelines 中，组件可以**循环执行**，也可以在执行Pipelines 代码中的if … else 语句时**有条件地执行**。

**3.图形（Graph）**

图形是Kubeflow Pipelines 用户界面在运行时（或运行后）的图形表示。在Kubeflow Pipelines 运行后，用户可以通过Kubeflow 用户界面查看图形获得工作流的实时进展。

Kubeflow Pipelines Graph 示例如图5-2 所示，该图展示了Kubeflow Pipelines 运行已执行或正在执行的步骤。在图5-2 中，每个节点都对应Pipelines 中的一个步骤，箭头表示相应步骤代表的Pipelines 组件之间的父子关系。

![image-20210624100153188](assets/image-20210624100153188.png)

**4.实验（Experiment）**

实验（Experiment）实际上是一些相关或相同工作流的归类。在一个实验中，可以创建多个（组）工作流，然后触发运行，或者重复运行，进而对比、分析模型的性能、输出的参数等。

Kubeflow Pipelines 用户界面可以理解并渲染丰富的可视化图形，用户根据这些可视化图形，能够非常容易地评估模型的性能。

**5.运行（run）**

运行（run）是Kubeflow Pipelines 的单次执行，在Kubeflow Pipelines 用户界面中查看其运行情况的详细信息页面，可以跟踪运行的进度，也可以查看运行时的图形、输出工件及运行中每个步骤的日志。

run 可以被重复执行。重复执行的配置包括指定Kubeflow Pipelines 副本所需的参数和运行触发器。可以在任何实验中启用重复运行，也可以配置定期启动运行配置的新副本。支持在Kubeflow Pipelines 用户界面中启用或禁用重复运行，支持指定最大并发运行数。

可以使用以下两种类型的运行触发器。

· 定期：基于时间间隔（如每1 小时或每90 分钟）的定期运行。

· Cron：指定的Cron 可以调度运行，与Linux 系统的Cron 概念类似。

#### Kubeflow Pipelines 的架构

![image-20210624160922805](assets/image-20210624160922805.png)

#### Pipelines SDK

Pipelines SDK 是Kubeflow Pipelines 的主要组成部分，用于完成Pipelines 的创建、管理和监控等。


#### Pipeline开发

1. 单个节点开发好后如何调试？需要配置节点运营依赖的镜像，而开发时可能在Notebook开发环境基础上安装了新的依赖包。
2. Pipeline如何调试？


2. 模型服务部署，与KServe结合

### Kubeflow Operator 自定义资源

#### Kubernetes CRD

### KFServing

有的机器学习框架自带服务发布模块，例如，TensorFlow 的TFServing 可以快速地发布服务，为什么还需要KFServing 呢？

- 不同的机器学习框架训练出来的模型格式不同，不能用其他机器学习框架发布服务，如不能用TF Serving 发布PyTorch 模型的服务。在不同的平台上，用户需要使用不同的服务发布模块，有的机器学习框架甚至没有服务发布模块

- 机器学习框架自带的服务发布模块不能提供升级、回退、灰度发布、金丝雀发布、AB 测试等功能，很难在实际生产环境中使用。
  
  例如，发布一个新的服务，按照百分比让业务逐渐运行到新的模型上，如果没有问题，则替代旧的服务；如果有问题，则及时回退

专门用于机器学习服务发布的系统还有很多，如Seldon，但KFServing 的特别之处在于KFServing 是基于Kubernetes CRD（自定义资源）运行的，可以为大部分机器学习框架（如TensorFlow、XGBoost、PyTorch 等）提供高性能的模型服务。

KFServing 封装了自动扩展、网络、运行状况检查和服务器配置等复杂的操作，为机器学习模型部署提供了很多便利且高端的功能，如**GPU AutoScaling**、**Scale to Zero**、**Canary Rollouts** 等；还提供了其他功能，如异常值检测、预测记录等。

通过提供开箱即用的预测、预处理、后处理和可解释性，简化生产中模型推理服务运维。

![KFServing](assets/kfserving.png)

KFServing 是基于Istio 和Knative 运行的。

Istio，官方的定义是“连接、安全加固、控制和观察服务的开放平台”

#### Service Mesh

在微服务使用多年后，人们发现需要独立地抽象出一层逻辑网络，专门用于微服务通信与治理策略的落地，使应用只关心业务，将服务治理的相关工作全部交给这一层逻辑网络处理。添加“服务治理逻辑”层（Service Mesh）后的网络架构如下图：

![image-20210625172852546](assets/image-20210625172852546.png)

Service Mesh 的功能主要有拦截、统计、缓存、分发、跳板、注入等。**可以将Service Mesh 看作分布式的微服务代**理。

在传统模式下，微服务代理一般是集中式的单独的服务器，所有请求都要先经过微服务代理处理，再流入或转发到实际的后端。而在Service Mesh中，微服务代理变成了分布式的，它常驻在应用程序的身边（最常见的是Kubernetes Sidecar 模式，在每个应用的Pod 中都运行着一个微服务代理，负责流量相关的工作），应用程序的所有与流量相关的工作都被微服务代理接管，这个微服务代理就能发展成分布式拓扑结构。Service Mesh 的架构如图 所示。

![image-20210625173036867](assets/image-20210625173036867.png)

Service Mesh 位于应用程序的Sidecar 容器中，同一个Sidecar 容器可以有多个副本在每个应用程序的Sidecar 容器中运行。来自单个服务的所有传入和传出的网络流量均通过Sidecar 容器的代理完成微服务之间的流量管理、遥测数据收集及策略的执行等。从某种意义上来说，服务对于网络是无感知的，只能感知所附加的Sidecar 容器的代理。将网络依赖抽象成Sidecar容器，就是Sidecar 模式工作的本质。

在Service Mesh 中，**DataPlane** 的作用是处理网格内服务间的通信，并且实现服务发现、负载均衡、流量管理、健康检查等功能；**Control Plane** 的作用是管理和配置Sidecar 容器，从而执行策略并收集遥测（telemetry）。

#### Istio 的架构

Istio 是Service Mesh 发展最成功的应用之一，Istio 使用Sidecar 模式，支持主流通信协议HTTP、gRPC、WebSocket 和TCP，适用于容器或虚拟机环境（特别是Kubernetes）

![image-20210625173403112](assets/image-20210625173403112.png)

- Proxy：代理。Istio 的代理系统采用的是Lyft 团队贡献的Envoy，Envoy 是一个使用C++开发的高性能代理。Proxy 以Sidecar 的形式和应用程序运行在同一个Pod中，通过修改Iptables 来代理应用程序的所有传入和传出的流量。Envoy 还有一些其他功能，如**动态服务发现、负责均衡和熔断**、HTTP/2 & gRPC 代理、**基于百分比流量拆分的灰度发布**（这个功能在KFServing 中重度使用）、TLS 终止、健康检查等。
- Mixer：混合器。Mixer混合了各种策略及后台数据采集或遥测系统的适配器，从而实现了前端Proxy 与后台系统的隔离与汇合。Mixer 是一个灵活的插件模型，它的一端连着Envoy，从Envoy 中获取流量属性，根据自定义的属性匹配规则对流量进行处理；它的另一端连着日志、监控、遥测等系统，用于获取我们想要的数据或结果。
- Pilot：中文是领航的意思。Pilot 可以接收系统管理员发出的指令或规则，遥控所有Envoy 的行为。Pilot 是为我们提供配置智能路由（如A/B 测试、金丝雀发布等）、弹性（超时、重发、熔断等）等功能的管理系统，它提供了一系列API，允许运维人员指定一系列高级的流量管理规则。
- Galley：目前这个组件的作用是验证用户编写的Istio API 配置。这个组件后续会逐步接管获取配置、处理和分配等工作，如从Kubernetes 的etcd 中获取Kubernetes集群信息。
- Citadel：中文是堡垒的意思。顾名思义，Citadel 是安全的屏障，它管理着Kubernetes集群的密钥和证书，是Kubernetes 集群的安全部门。例如，在建立跨网络通信时，Citadel 可以根据密钥和证书，自动对数据进行加密、解密等操作。

通过对Istio 进行架构分析，我们已经对其有了初步的了解。现在我们来看官方对Istio 的定义：连接、安全加固、控制和观察服务的开放平台。这里的“连接”是指自动进行服务发布、负载均衡、流量控制等，“安全加固”是指Sidecar 可以对数据进行加密、解密等操作，“控制”是指用户可以配置各种规则（如RBAC 授权、白名单、Rate Limit、Quota 等），“观察”是指用户可以观察流量情况和监控Kubernetes 集群问题等，“开放”是指Istio 是开源的。

#### Knative 的架构

Knative 是一套简单易用的Serverless 架构方案，建立在Kubernetes 和Istio之上（不完全依赖于Istio），具有Kubernetes 提供的容器管理功能（如Deployment、ReplicaSet和Pod 等）及Istio 提供的网络管理功能（如Ingress、LoadBalancer、VirtualService 等）。

Knative 主要由Build、Serving 和Eventing 共3 个核心组件构成。

- Build：构建系统，**将用户定义的代码和应用构建成Docker 镜像**。Knative Build是基于现有的Kubernetes 能力之上提供的一套标准化、可移植、可复用的Docker镜像构建方式，它可以通过Kubernetes 自定义资源（CRD）实现。使用KnativeBuild可以自定义一个完整的Docker 镜像构建流程。例如，使用Knative Build 获取、构建和打包代码。Build 的构建模块在新版的Knative 中已经被删除了，如果需要实现类似的功能，推荐使用Kubeflow Fairing。
- Serving：服务系统，用于配置应用的路由、升级策略、自动扩容、自动缩容等。
- Events：事件系统，用于自动完成事件的绑定和触发。

#### Knative Serving

Knative Serving 的核心功能是使应用运行起来，从而提供服务。Knative Serving 的核心功能包括以下几点。

- 支持蓝绿发布功能、回滚功能。
- 监控应用的请求，并且自动扩容和缩容。
- 自动启动和销毁容器。
- 根据名字生成网络访问相关的Service、Ingress 等对象。

![image-20210625174355945](assets/image-20210625174355945.png)

- Configuration：应用的最新配置，即应用目前期望的状态，对应Kubernetes 的容器管理。每次应用升级都会更新Configuration，而Knative 也会保留历史版本的记录（图8-5 中的Revision）。**结合流量管理，Knative 可以使多个不同的版本共同提供服务，方便蓝绿发布和滚动升级**。
- Route：应用的路由规则，即进来的流量访问应用的方法，对应Istio 的流量管理（VirtualService）。
- Service：Knative 自定义的CRD，它的全称是services.serving.knative.dev。控制Route 和Configuration 就能实现Service 的所有功能，但Knative 更推荐使用Service 管理，因为它会自动协助管理Route 和Configuration。
- Revision：历史版本的Configuration 记录，每个Revision 对应一组配置的定义。 Knative Serving 的具体流程如图8-6 所示。

![image-20210625174224550](assets/image-20210625174224550.png)

每个Revision 对应一组Deployment，Deployment 是Kubernetes 的资源，可以用于管理Pod 的生命周期。Pod 会自动汇报Metrics 数据给Autoscaler，**Autoscaler会根据请求量和资源使用情况修改Deployment 的Replicas 数量**，从而实现自动扩容和缩容。

Serverless 的一个重要特点是它会Scale to Zero，也就是在没有流量访问应用时，它会自动删除所有相关的Pod，这里可以设置Pod 数量的最小值。例如，设置Pod 数量的最小值为1，那么即使长时间没有流量访问，也不会删除所有Pod，会至少保留一个Pod。如果在默认配置下，将所有Pod 删除，此时有业务需求了，谁来负责处理呢？这里就由Activator发挥作用了。当某个Revision 中的Pod 缩容到0 时，Route 的流量会指向Activator。

Activator 在接收请求之后会自动启动Pod，然后将流量转发过去。Route 对象对应Istio 的DestinationRoute 和VirtualService，可以**决定访问应用的流量的路由分配情况。**

### KFServing 的架构分析

KFServing 的架构包括两部分，分别是Data Plane 和Control Plane。Control Plane 主要负责管理模型的生命周期，而Data Plane 主要负责在模型部署完成后进行模型间的数据交互。

![image-20210628101737731](assets/image-20210628101737731.png)

在模型在Kubernetes 集群中发布服务后，用户的预测请求首先被Kubernetes 集群组件接收，在Kubernetes 集群级别进行负载均衡（这一步是Kubernetes 自身行为，是可选的）。

用户的请求首先会被Istio 的Ingress Gateway 接收，Route 的流量指向Activator，Activator 在收到请求后会自动启动Pod，然后将流量转发过去。如果发现此服务的Pod数为0（如果长时间没有用户请求，Knative 会删除所有相关的Pod，在有用户请求时，快速恢复Pod 或根据请求数量增加Pod 数量），则根据Control Plane 中定义的canaryTraffic的比例（在InferenceService spec 中定义）转发给Default Traffic 路由或Canary Traffic 路由。

在很多用户场景中，可能只有Default Traffic，即当canaryTrafficPercent的值为0 时，所有请求都会转发给Default Traffic 路由。Orchestrator 会对请求进行编排处理，在进行预测前，需要预先对接收的数据进行处理，如将人眼可以识别的图片转换为机器识别的二进制文件，然后发送给真正的Serving 进行预测。这些组件会异步执行，最后由Orchestrator 汇总，返回统一的结果。

KFServing支持Knative Pod Autoscaler (KPA) 和 Kubernetes’ Horizontal Pod Autoscaler (HPA)两种缩放方式。

**Knative Pod Autoscaler (KPA)**

- Part of the Knative Serving core and enabled by default once Knative Serving is installed.
- Supports scale to zero functionality.
- Does not support CPU-based autoscaling.

**Horizontal Pod Autoscaler (HPA)**

- Not part of the Knative Serving core, and must be enabled after Knative Serving installation.
- Does not support scale to zero functionality.
- Supports CPU-based autoscaling.

#### KFServing Data Plane

![image-20210628103247954](assets/image-20210628103247954.png)

在 KFServing Data Plane 的架构中，由Transformer、Explainer、Predictor三个模块共同协作完成一个预测请求。Predictor 是必须的，是整个系统的核心，用于响应用户的预测请求，其他两个是可选的。KFServing 计划在以后的版本中支持更多组件，如异常值检测组件。KFServing 在所有机器学习框架中都使用标准化的预测工作流程。KFServing 社区正在积极开发V2 Date Plane 以提高性能（如使用GRPC）

- Explainer 提供模型解释。用户可以定义自己的模型解释代码或镜像，KFServing可以使用相关的Endpoint 对其进行配置。对于常见的用户场景案例，KFServing提供了类似于Alibi 的现成Explainer，用户可以直接使用。
- Transformer 使用户可以在预测和解释工作流程之前定义预处理和后期处理步骤。对于常见的用户场景案例，KFServing 提供常见的Transformer，如Feast。

==具体实践中如何使用？什么时候在哪儿定义Transformer、Explainer、Predictor的逻辑呢？==

定义`InferenceService` spec

```yaml
apiVersion: "serving.kubeflow.org/v1alpha2"
kind: "InferenceService"
metadata:
  name: "bert-large"
spec:
  default:
    transformer:
      custom:
        container:
          name: kfserving-container
          image: gcr.io/kubeflow-ci/kfserving/bert-transformer:latest
          resources:
            limits:
              cpu: "1"
              memory: 1Gi
            requests:
              cpu: "1"
              memory: 1Gi
          command:
            - "python"
            - "-m"
            - "bert_transformer"
          env:
            - name: STORAGE_URI
              value: "gs://kfserving-samples/models/triton/bert-transformer"
    predictor:
      triton:
        runtimeVersion: 20.03-py3 # Higher triton version does not work with KFS 0.4
        resources:
          limits:
            cpu: "1"
            memory: 16Gi
          requests:
            cpu: "1"
            memory: 16Gi
        storageUri: "gs://kfserving-samples/models/triton/bert"
```

**KFServing 支持两种Endpoint，分别是Default Endpoint 和Canary Endpoint，允许用户根据百分比控制路由。**在一般情况下，用户只需定义Canary Endpoint 的业务路由比例，剩余的业务会被分配到Default Endpoint 中。Canary Endpoint 是可选的，如果没有配置Canary Endpoint，则全部业务会被分配到Default Endpoint中，为蓝绿发布；如果配置了Canary Endpoint，则为金丝雀发布。这里涉及服务发布的两个重要的方式，分别为蓝绿发布和金丝雀发布。

- 蓝绿发布是最常见的一种零宕机的服务发布方式，目的是减少在服务发布过程中服务停止的时间。蓝绿发布的原理很简单，就是通过冗余解决问题。在通常情况下，生产环境需要两组配置，一组是Active 的生产环境配置（绿配置），一组是Inactive 的生产环境配置（蓝绿配置）。
  
  在用户访问时，只会让用户访问Active 的服务器集群。如果在绿配置中运行当前生产环境中的应用，则发布旧版本应用（Version1）；如果在蓝绿配置中运行当前生产环境中的应用，则发布新版本应用（Version2），并且进行测试，如果测试没问题，就可以将负载均衡器、反向代理、路由存储于蓝绿配置中了。==运维人员手动切换？==随后需要监测新版本应用，即监测Version2 是否有故障和异常，如果运行良好，就可以删除Version1 中使用的资源了；如果运行出现了问题，可以通过负载均衡器快速回滚到绿配置中。==是自动回滚吗？==

- 金丝雀（Canary）发布，又称为灰度发布，该服务发布方式是一种平滑过渡的服务发布方式，是增量发布的一种。金丝雀发布是指在原有版本可用的情况下部署一个新版本应用作为“金丝雀”，用于测试新版本的性能和表现，从而在保障整体系统稳定的情况下，尽早发现、解决问题。

### Kubeflow Fairing

Kubeflow Fairing 是一个Python 库，旨在使数据科学家和机器学习工程师能够非常容易地将机器学习的代码构建为Docker 镜像，然后将其快速地部署到Kubernetes 集群中进行模型训练，最后根据模型发布服务。

Kubeflow Fairing 可以将构建的Docker 镜像部署为Kubernetes 集群中的Job 和Service，也可以将其部署为TFJob 和KFServing 类型等。

在将机器学习相关的代码进行预处理之后，将其打包成Docker 镜像，然后将这个Docker 镜像存储于Docker 仓库中，最后根据这个Docker 镜像，以及相关的参数和环境变量配置，在Kubernetes 集群或AI 平台（如Kubernetes Job或TFJob）上部署和运行应用。在模型训练完成后，可以直接利用TF Serving 或KFServing发布Service。

Kubeflow Fairing 的功能大致如下。

- 方便打包：将机器学习模型训练相关的代码及所依赖的包和代码打包成Docker镜像。
- 容易部署：根据构建的Docker 镜像，在指定的云平台（可以是混合云和公有云）上部署Job 来训练模型，并且将训练好的模型存储于指定位置，以便后续在部署Serving 时使用。
- 简化过程：数据科学家和机器学习工程师只需关注模型训练相关的代码，其他工作均由Fairing 完成，操作方便。

==既然已经有了机器学习模型训练的代码，何不直接运行，而是先打包成Docker 镜像，然后在Docker 容器中运行呢？==

这是因为绝大多数机器学习模型都需要很强大的硬件作支撑，在本地往往没有合适的GPU 或TPU 资源。如果部署到云端，借助强大的资源，机器学习的训练时间会大大减少；而且打包成Docker 镜像，通过修改参数或源数据可以再次快速地部署Job，方便数据科学家和机器学习工程师测试模型的性能和准确性等。Kubeflow Fairing 只需知道远端或后台的Kubernetes 集群的配置文件，就可以将机器学习模型一键式部署到Kubernetes 集群中进行训练，并且发布服务。使用Jupyter Notebook 或CLI 即可完成整个机器学习流程，无须运维人员登录远端或后台的Kubernetes 集群，很大程度上节省了数据科学家和机器学习工程师的时间和精力。

#### Create the InferenceService with HTTP

**部署**

Create an `InferenceService` yaml which specifies the framework `tensorflow` and `storageUri` that is pointed to a saved tensorflow model, by default it exposes a HTTP/REST endpoint.

```json
apiVersion: "serving.kubeflow.org/v1beta1"
kind: "InferenceService"
metadata:
  name: "flower-sample"
spec:
  predictor:
    tensorflow:
      storageUri: "gs://kfserving-samples/models/tensorflow/flowers"
```

Apply the `tensorflow.yaml` to create the `InferenceService`.

```shell
kubectl apply -f tensorflow.yaml 
```

**Canary Rollout，启动金丝雀部署**

Canary rollout is a great way to control the risk of rolling out a new model by first moving a small percent of the traffic to it and then gradually increase the percentage. To run a canary rollout, you can apply the `canary.yaml` with the `canaryTrafficPercent` field specified.

```json
apiVersion: "serving.kubeflow.org/v1beta1"
kind: "InferenceService"
metadata:
  name: "flower-example"
spec:
  predictor:
    canaryTrafficPercent: 20
    tensorflow:
      storageUri: "gs://kfserving-samples/models/tensorflow/flowers-2"
```

启动

```shell
kubectl apply -f canary.yaml 
```

验证结果

```sh
kubectl get isvc flower-sample
NAME            URL                                        READY   PREV   LATEST   PREVROLLEDOUTREVISION                   LATESTREADYREVISION                     AGE
flower-sample   http://flower-sample.default.example.com   True    80     20       flower-sample-predictor-default-n9zs6   flower-sample-predictor-default-2kwtr   7m15s
```

#### Kubeflow Fairing 的架构分析

Kubeflow Fairing 主要分为3 部分：预处理、构建和部署。

预处理Preprocessor 部分主要有3 种：Notebook、Function 和Python。

构建Builder 部分也有3 种：Append、Docker 和Cluster。

布置Deployer 部分比较多样化，包括Job、TFJob、Serving、KFServing 等。

Katib 可以负责超参调优

KFServing 可以负责模型发布和模型解释

tf-operator 项目负责在Kubernetes 云平台上进行分布式模型训练

### 疑问点

K8S中的Job、Operator概念是什么？

Argo是什么？解决什么问题的？
