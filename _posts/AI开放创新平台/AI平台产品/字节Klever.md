# 商业化版机器学习平台 Clever

基于多种深度学习和机器学习框架的机器学习平台，专注于为用户提供强大的硬件资源管理能力及高效的模型开发能力，赋能企业自主可控地定制智能模型

https://www.volcengine.cn/product/clever

产品架构

![image-20210105181854923](assets/image-20210105181854923.png)



# 开源版机器学习平台 Klever

Klever 是一个支持 OCI（Open Container Initiative）标准存储训练模型、支持在线模型服务部署的云原生机器学习平台。算法科学家可以使用 Klever 进行**模型管理**、**模型解析**、**模型转换**、**模型服务**，它已经解决了智能技术落地流程中的如下问题：

﻿

- 模型的管理和分发
- 模型解析和转换
- 在线模型服务部署和管理

==可谓OCI标准？==

### 系统架构

Klever 有四个自研发的组件，并依赖三个开源组件：

- **ormb**：模型打包、解压、上传、下载工具（[点击了解 ormb](https://mp.weixin.qq.com/s?__biz=MzkzMzE2ODg1MQ==&mid=2247489161&idx=1&sn=8f3b62e65dd209642b0602de52d8949f&chksm=c251c535f5264c239c5e16f630d9f798000651e59e7d65647313f87168231098d76a198cf3c3&token=1912743217&lang=zh_CN&scene=21#wechat_redirect)）
- **model-registry**：模型仓库及模型服务 API 管理层
- **modeljob-operator**：ModelJob controller，管理模型解析、模型转换任务
- **klever-web**：前端组件
- **Istio**：开源服务网格组件，模型服务通过 Istio 对外暴露模型服务地址，实现模型服务按内容分流和按比例分流
- **Harbor**：模型底层存储组件，对模型配置和模型文件进行分层存储
- **Seldon Core**：开源模型服务管理的 Seldon Deployment CRD 的 controller，通过 SeldonDeployment CR 实现模型服务的管理

![img](assets/508d9850dbba8dc4f8430764e3af0944-9838046.png)

实现的是从模型仓库到模型服务的自动化管理，包括：

**模型管理**

- 开发的模型在团队内外、公司内外通过 ormb + Harbor 进行管理和分发
- 用户如果有现成的模型文件，但是不知道如何构建模型服务，那么可通过将模型导入系统，一键部署模型服务
- 用户可导入模型，获取模型的输入输出等模型内部信息

**模型服务**

- 支持简单模型服务和基于流量比例及内容分流的高级模型服务
- 用户可通过构建自定义镜像的方式支持自定义模型服务
- 支持 GPU 和 非 GPU 模式部署模型服务

## 模型管理

### ORMB 命令行管理

ORMB 是 Klever 下的一个命令行管理工具子项目，可以像 Docker 管理镜像一样管理模型。它支持 OCI 标准，可以对模型文件和模型属性进行分层存储管理。

==分层存储管理的好处是什么？==

## 模型解析与转换

﻿

Klever 通过自动 ModelJob CR 进行模型解析和模型转换任务的管理，模型解析任务需要设置模型的格式及模型的 URI，模型转换任务则需要设置模型源模型格式、目标模型格式及模型 URI。

模型解析和转换的执行通过自定义脚本的方式实现，每种类型的模型解析和模型转换任务都有对应的脚本，脚本在 github.com/kleveross/klever-model-registry/tree/master/scripts 下集中管理。解析内容主要包括 inputs、outputs、operators。任务通过 status 的 message 和 phase 字段可以返回给用户任务当前执行的状态，并在异常时返回异常信息。

### 支持的模型格式

﻿![img](assets/c4457c3d6f2edc8b0a18c3774d750166.png)





模型服务器（如[Nvidia Triton Inference Server](https://github.com/NVIDIA/triton-inference-server)、[ONNX Runtime](https://github.com/microsoft/onnxruntime) 等）可以被当做是底层的“运行时”，是不变的基础设施。模型服务器可以以 Docker 镜像的方式分发。而模型，可以类比为是在运行时上运行的脚本代码。它可以被模型服务器容器在运行时通过挂载的方式进入容器。这使得我们可以解耦模型服务器和模型本身，基础设施团队可以分发模型服务器镜像，而算法团队只需要分发模型即可。

[![img](assets/new.png)](https://github.com/kleveross/ormb/blob/master/docs/images/intro/new.png)

 ==可谓“运行时”？==





有没有可能做到离线批量推理和在线服务 统一预测逻辑？





为什么 TF Serving可以不需要推理脚本？

