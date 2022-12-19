云原生模型推理服务框架KServe

----
KServe是由谷歌、IBM、彭博社、Nvidia和Seldon合作开发的，是Kubernetes的开源云原生模型服务器。

高度可扩展、标准化的面向可信AI的运行在Kubernetes上的模型推理平台。

KServe支持Kubernetes上的无服务器（serverless）推理，并为TensorFlow、XGBoost、scikit learn、PyTorch和ONNX等通用机器学习（ML）框架提供高性能、高抽象接口，以满足生产中模型服务的部署和管理。

## 为什么选择KServe

* KServe是运行在Kubernetes上的标准模型推理平台，面向高度可扩展的使用场景。
* 提供高性能、标准化的跨ML框架的推理协议。
* 支持具有自动缩放功能的现代无服务器(serverless)推理工作负载，包括GPU上的缩放到零。
* 使用ModelMesh提供高可扩展性、density packing和智能路由
* 简单且可插拔的生产服务，用于生产ML服务，包括预测、前/后处理、监控和解释。
* 具有金丝雀部署、实验、集成和转换等高级部署能力。


## KServe基本概念

### 模型服务控制平面(Model Serving Control Plane)

KServe Control Plane：负责协调 InferenceService 自定义资源。 它为预测器、转换器、解释器创建了 Knative serverless 部署，以根据传入的请求工作负载启用自动缩放，包括在没有收到流量时缩小到零。启用原始部署模式后，控制平面会创建 Kubernetes 的 deployment, service, ingress、HPA 资源。

![图 2](./assets/2022-12_control-plane.png)  


#### 控制平面组件

- **KServe 控制器**：负责创建 service, ingress 资源、模型服务器容器和模型代理容器，用于请求/响应日志记录、批处理和模型拉取。
- **Ingress Gateway**：用于路由外部或内部请求的网关。


在 Serverless 模式下：

- Knative Serving 控制器：负责服务修订管理、创建网络路由资源、带有队列代理的 serverless 容器以暴露流量指标并强制执行并发限制。
- Knative Activator：恢复缩放到零的 Pod 并转发请求。
- Knative Autoscaler (KPA)：监视流向应用程序的流量，并根据配置的指标向上或向下扩展副本。

### 模型服务数据平面(Model Serving Data Plane)

InferenceService 数据平面架构由一个静态组件图组成，这些组件协调单个模型的请求。 集成、A/B 测试和多臂老虎机（Multi-Arm-Bandits）等高级功能应该共同组成 InferenceServices 。

![图 3](./assets/2022-12_pic_1671069320803.png)  

#### 基本概念

**组件**：每个端点由“预测器”、“解释器”和“转换器”多个组件组成。唯一必须要有的组件是预测器，它是系统的核心。随着 KServe 的发展，未来计划增加支持的组件的数量，以支持异常值检测等场景。

**预测器**：预测器是InferenceService的主力。它仅仅是一个模型和一个模型服务器，使其在网络端点可用。

**解释器**：解释器启用了一个可选的备用数据平面，除了预测之外还提供模型解释。用户可以定义自己的解释器容器，其中配置了相关的环境变量，如预测端点。对于常见的场景，KServe 提供了像 Alibi 这样的开箱即用的解释器。

**转    换器（Transformer）**：转换器使用户能够在预测和解释工作流之前定义预处理和后处理步骤。和解释器一样，它也配置了相关的环境变量。对于常见的场景，KServe 提供了开箱即用的转换器，例如：Feast。



#### 数据平面 (V1)

KServe 具有一个跨所有模型框架的标准化的预测工作流。

| API  | Verb | Path | Payload |
| ------------- | ------------- | ------------- | ------------- |
| Readiness| GET   | /v1/models/<model_name>          | Response:{"name": <model_name>, "ready": true/false}  |
| Predict  | POST  | /v1/models/<model_name>:predict  | Request:{"instances": []}  Response:{"predictions": []} |
| Explain  | POST  | /v1/models/<model_name>:explain  | Request:{"instances": []}  Response:{"predictions": [], "explainations": []}   ||

**Predict**
所有 InferenceServices 都使用 Tensorflow V1 HTTP API。

注意：只有 TensorFlow 模型支持signature_name和inputs字段。

**Explain**
与解释器一起部署的所有InferenceServices都支持标准化的解释API。该接口与Tensorflow V1 HTTP API 相同，只是添加了一个:explain verb。


#### 数据平面 (V2)
数据平面协议的V2版本解决了 V1 数据平面协议发现的几个问题，包括跨大量模型框架和服务的性能和通用性。

**Predict**

V2 协议提出了 HTTP/REST 和 GRPC API。 有关详细信息，请参阅[完整规范](https://kserve.github.io/website/0.9/modelserving/inference_api/)。


## 单模型服务

为常见的ML框架Scikit Learn、XGBoost、Tensorflow、PyTorch以及可插拔的自定义模型运行时提供在CPU/GPU上的单模型推理的无服务器部署。

如何做到的？如何支持自定义模型运行时？


![图 1](./assets/2022-12_pic_1671066638746.png)  


### 支持的模型框架/格式

KServe提供了一个简单的Kubernetes CRD，可以将单个或多个经过训练的模型部署到模型服务运行时，如TFServing、TorchServe、Triton推理服务器。此外，ModelServer是在KServe中使用 prediction v1协议实现的Python模型服务运行时，MLServer模型服务运行时实现prediction v2协议，支持REST和gRPC。

这些模型服务运行时能够提供开箱即用的模型服务，也可以选择为更复杂的使用场景构建自己的模型服务器。

KServe提供了基本的API原语，允许用户轻松地构建自定义模型服务运行时，用户可以使用其他工具（如BentoML）来构建自定义的模型服务镜像。


使用InfenceService部署模型后，KServe提供以下所有无服务器（serverless）功能。
- 自动缩放：缩放到零或从零开始扩容
- 基于请求的CPU/GPU自动缩放
- 修改管理(How,在哪儿体现)
- 优化的容器（哪些优化）
- 批处理
- 请求/响应日志记录
- 流量管理
- 基于AuthN/AuthZ的安全管理
- 分布式跟踪
- 开箱即用的指标
- 入口/出口(Ingress/Egress)控制



**支持的模型框架**

| Model Serving Runtime  | Exported model| Prediction Protocol | HTTP | gRPC | Versions | Examples |
| ------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- |
| [Triton Inference Server](https://github.com/triton-inference-server/server) | [TensorFlow,TorchScript,ONNX](https://github.com/triton-inference-server/server/blob/r21.09/docs/model_repository.md)| v2 | :heavy_check_mark: | :heavy_check_mark: | [Compatibility Matrix](https://docs.nvidia.com/deeplearning/frameworks/support-matrix/index.html)| [Torchscript cifar](triton/torchscript) |
| [TFServing](https://www.tensorflow.org/tfx/guide/serving) | [TensorFlow SavedModel](https://www.tensorflow.org/guide/saved_model) | v1 | :heavy_check_mark: | :heavy_check_mark: | [TFServing Versions](https://github.com/tensorflow/serving/releases) | [TensorFlow flower](./tensorflow)  |
| [TorchServe](https://pytorch.org/serve/server.html) | [Eager Model/TorchScript](https://pytorch.org/docs/master/generated/torch.save.html) | v1/v2 REST | :heavy_check_mark: | :heavy_check_mark: | 0.5.3 | [TorchServe mnist](./torchserve)  |
| [SKLearn MLServer](https://github.com/SeldonIO/MLServer) | [Pickled Model](https://scikit-learn.org/stable/modules/model_persistence.html) | v2 | :heavy_check_mark: | :heavy_check_mark: | 1.0.1 | [SKLearn Iris V2](./sklearn/v2)  |
| [XGBoost MLServer](https://github.com/SeldonIO/MLServer) | [Saved Model](https://xgboost.readthedocs.io/en/latest/tutorials/saving_model.html) | v2 | :heavy_check_mark: | :heavy_check_mark: | 1.5.0 | [XGBoost Iris V2](./xgboost)  |
| [SKLearn ModelServer](https://github.com/kserve/kserve/tree/master/python/sklearnserver) | [Pickled Model](https://scikit-learn.org/stable/modules/model_persistence.html) | v1 | :heavy_check_mark: | -- | 1.0.1 | [SKLearn Iris](./sklearn/v1)  |
| [XGBoost ModelServer](https://github.com/kserve/kserve/tree/master/python/xgbserver) | [Saved Model](https://xgboost.readthedocs.io/en/latest/tutorials/saving_model.html) | v1 | :heavy_check_mark: | -- | 1.5.0 | [XGBoost Iris](./xgboost/v1)  |
| [PMML ModelServer](https://github.com/kserve/kserve/tree/master/python/pmmlserver) | [PMML](http://dmg.org/pmml/v4-4-1/GeneralStructure.html) | v1 | :heavy_check_mark: | -- | [PMML4.4.1](https://github.com/autodeployai/pypmml) | [SKLearn PMML](./pmml)  |
| [LightGBM ModelServer](https://github.com/kserve/kserve/tree/master/python/lightgbm) | [Saved LightGBM Model](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.Booster.html#lightgbm.Booster.save_model) | v1 | :heavy_check_mark: | -- | 3.2.0 | [LightGBM Iris](./lightgbm)  |
| [Custom ModelServer](https://github.com/kserve/kserve/tree/master/python/kserve/kserve) | -- | v1 | :heavy_check_mark: | -- | -- | [Custom Model](custom/custom_model) |




### 多框架服务运行时

#### Nvidia Triton

TorchScript模型在Triton InferenceServices上的预测

虽然Python是许多需要动态性和易于迭代的场景的合适首选语言，但也有同样多的情况下，Python的这些特性是不利的。在生产环境，对低延迟有严格要求，C++通常是首选语言。

PyTorch提供了将现有的Python模型序列化表示，以使其能够像Triton推理服务器一样用C++加载和执行，而不依赖Python。主要步骤如下：

1. 将模型导出为Torchscript模型

2. 将训练的模型存储到模型仓库

3. 使用HTTP/gRPC进行推理

4. 添加转换器至推理服务中

Triton推理服务器期望张量作为输入数据，当用户以原始输入格式发送请求时，通常在进行预测调用之前需要预处理步骤。例如，图像的原始输入往往是base64编码的字符串。

可以在推理服务规范中为用户实现的前/后处理代码指定转换器组件。用户负责创建一个python类，该类从KServe Model基类扩展而来，该基类实现预处理处理程序，根据V2预测协议将原始输入格式转换为张量格式，然后转发给模型进行预测，后处理处理程序将原始预测响应转换为更用户友好的响应。


## ModelMesh

ModelMesh设计用于高规模、高密度和频繁变化的模型服务使用场景。ModelMesh智能地在内存中加载和卸载AI模型，以在对用户的响应速度和计算足迹(算力资源、能耗)之间达成智能权衡。

### 背景：模型部署的可扩展性问题

随着机器学习方法在组织中被越来越广泛地采用，有一种趋势是部署大量模型。例如：
- 新闻分类服务可以为每个新闻类别训练定制模型。
- 组织希望训练大量模型以保护数据隐私，因为隔离每个用户的数据和单独训练模型更安全。

虽然通过为每个场景构建模型，可以获得更好的推理准确性和数据隐私，但在Kubernetes集群上部署数千到数十万个模型更具挑战性。使用深度神经网络模型的场景越来越多。为了实现合理的延迟，这些模型最好在GPU上运行。然而，由于GPU是昂贵的资源，因此为许多基于GPU的模型提供服务的成本很高。

KServe的原始设计为每个推理服务部署一个模型。但是，在处理大量模型时，它的“一个模型，一个服务器”范式对Kubernetes集群提出了挑战。为了扩展模型的数量，我们必须扩展推理服务的数量，而这会快速达到集群的规模限制。

多模式服务旨在解决KServe将遇到的三类限制：

- 计算资源限制
- 最大Pod数量限制
- 最大IP地址数量限制


#### 计算资源限制

每个推理服务都有一定的资源开销，因为注入每个pod中会注入sidecars。这通常会为每个推理服务副本增加大约0.5个CPU和0.5G内存的资源。

例如，如果我们部署10个模型，每个模型都有2个副本，那么资源开销为10*2*0.5=10CPU和10*2*0.5=10GB内存。每个型号的资源开销为1CPU和1GB内存。使用当前方法部署许多模型将很快耗尽集群的计算资源。使用多模型服务，这些模型可以加载到一个推理服务中，那么每个模型的平均开销是0.1CPU和0.1GB内存。

对于基于GPU的模型，所需GPU的数量随着模型数量的增长而线性增长，这不符合成本效益。如果可以在一个支持GPU的模型服务器（如TritonServer）中加载多个模型，则集群中需要的GPU要少得多。

#### 最大Pod数量限制

Kubelet每个节点的最大pod数默认设置为110。根据Kubernetes的最佳实践，一个节点不应运行超过100个pod。假设每个InfenceService平均有4个pod（两个转换器副本和两个预测器副本），一个典型的50个节点的集群最多可以运行1000个模型，。

#### 最大IP地址数量限制

每个Kubernetes集群也有IP地址数量也有限制。推理服务中的每个pod都需要一个独立的IP。例如，假设每个推断服务平均有4个pod（两个转换器副本和两个预测器副本），一个拥有4096个IP地址的集群最多智能部署1024个模型。


### 使用ModelMesh进行多模型服务的好处

使用ModelMesh服务的多模型服务方案解决了上述三个限制。它降低了每个模型的平均资源开销，因此模型部署变得更加经济高效。而且，可以在集群中部署的模型数量将不再受到最大pod数量限制和最大IP地址数量限制。

使用ModelMesh的多模型服务是最近为增加KServe的可扩展性而添加的alpha功能。

#### ModelMesh总览

![图 4](./assets/2022-12_modelmesh.png)  


ModelMesh Serving是一个基于Kubernetes的平台，用于ML/DL模型的实时服务，针对高容量/密度使用场景进行了优化。根据这些模型的使用情况，通过对部署的Pod集群中的内存模型数据进行智能管理，最大限度地利用可用系统资源。

利用现有的第三方模型服务器，许多标准ML/DL模型格式得到了开箱即用的支持，例如：TensorFlow、PyTorch ScriptModule、ONNX、scikit learn、XGBoost、LightGBM、OpenVINO IR。还可以通过自定义运行时扩展以支持任意模型格式。

ModelMesh架构中包括一个控制器Pod和一个接受推理请求的服务，该控制器Pod协调一个或多个Kubernetes“模型运行时”Deployment，用于加载模型、服务化模型。跨越运行时pod的路由层确保在正确的时间将模型加载到正确的位置，并处理这些请求的转发。

模型数据本身是从一个或多个外部存储实例中提取的，在Secret中进行配置。目前只支持基于S3的对象存储（自我管理存储也是自定义运行时的一个选项），但不久将支持更多选项。

ModelMesh Serving使用了两种核心Kubernetes自定义资源类型：

- **ServingRuntime**：可为一种或多种特定模型格式提供服务的Pods模板。有三个“内置”运行时，涵盖了开箱即用的模型类型，也可以通过创建其他运行时来定义自定义运行时。

- **Predictor**： 这表示了一个使用特定模型提供预测的逻辑端点(endpoint)。Predictor规范指定模型类型、它所在的存储以及该存储中模型的路径。相应的端点是“稳定的”，并且在更新规范时将在不同的模型版本或类型之间无缝转换。
  
只有当有一个或多个定义的预测值需要时，才会启动与特定ServingRuntime对应的Pod。【现启动Pod，耗时太长如何处理？】

KServe v2数据平面API已经进行了标准化，以进行推理，这对于所有内置模型类型都是支持的。此版本的ModelMesh Serving仅支持此API的gRPC版本，REST支持即将到来。自定义运行时可以自由使用gRPC服务的API进行推理，包括KSv2 API。

可以通过创建名为model-serving-config的ConfigMap来设置系统范围的配置参数。


#### ModelMesh组件

##### 核心组件

- ModelMesh Serving：模型服务控制器

- ModelMesh：用于编排模型替换和路由的ModelMesh容器

##### 运行时适配器

- modelmesh-runtime-adapter:在每个模型服务容器中运行的容器，充当modelmesh和第三方模型服务器容器之间的中介。它还包含负责从存储中检索模型的“puller”逻辑

##### 模型服务运行时间

- triton-inference-server：NVIDIA的triton推理服务器

- seldon mlserver：基于Python的推理服务器

- openVINO-model-server：openVINO模型服务器


#### KServe与ModelMesh的集成

请注意，KServe与ModelMesh的集成仍处于alpha阶段，在ModelMesh上部署时，仍有一些功能（如转换器和解释器）尚不能使用。
ModelMesh Serving能够支持使用KServe的推理服务接口部署模型。

虽然ModelMesh Serving可以处理其原始的Predictor CRD和KServe InferenceService CRD，但仍有工作要做，以最终使KServe和ModelMesh在InferenceServices CRD的使用上趋同。



## 模型可解释性

提供ML模型检查和解释，KServe集成了Alibi、AI Explaibility 360和Captum等模型解释工具，以帮助对模型预测结果进行解释并衡量这些预测的可信度。

### 推理服务解释器(InferenceService Explainer)的基本概念

模型可解释性回答了一个问题：“为什么我的模型会对给定的实例做出这样的预测”。
- KServe与Alibi Explain集成，后者实现了一种黑盒算法，通过为给定实例生成大量类似的实例并发送到模型服务器以生成解释。
- KServe还集成了LF AI基金会孵化项目“AI Explainability 360（AIX360）”工具包，这是一个开源库，支持数据集和机器学习模型的可解释性。AI Explainability 360（AIX360） Python包包含一套全面的算法，涵盖不同维度的解释以及代理可解释性度量。除了原生算法，AIX360还提供LIME和Shap等算法。

#### Alibi Explain

Alibi Explain是一个开源Python库，旨在检查和解释机器学习模型。该库的重点是为分类和回归模型提供黑箱、白箱、局部和全局解释方法的高质量实现。

Alibi Explain帮助用户回答以下问题：

- 对于给定的预测，哪些特征是重要的或不重要的？
- 每个特征对模型的预测有何贡献？
- 预测结果的改变如何取决于特征输入？
- 为了获得您选择的新预测，您需要最少地更改哪些特征集？

![图 5](./assets/2022-12_Alibi-Explain.png)  

Alibi提供了一组被称为explainer的算法或方法。每个explainer都提供了一些关于模型的见解。给定训练模型的可用见解集取决于许多因素。例如,如果模型是一个回归模型，那么询问某个regresser的预测结果如何变化是有意义的。然而，询问获得一个新的类别预测所需的最小变化是没有意义的。通常，给定一个模型，Alibi提供的解释者受到以下约束：

- 模型处理的数据类型。每个explainer适用于以下一些或所有类型的数据：图像、表格或文本。
- 模型执行的任务。Alibi为回归或分类模型提供解释。
- 使用的模型类型。如神经网络模型和随机森林等。

#### KServe与Alibi Explain的集成

##### 图像数据Explainer

1. 使用Alibi Explainer创建推理服务

ymal文件示例:

```js
apiVersion: "serving.kserve.io/v1beta1"
kind: "InferenceService"
metadata:
  name: "cifar10"
spec:
  predictor:
    tensorflow:
      storageUri: "gs://seldon-models/tfserving/cifar10/resnet32"
      resources:
        requests:
          cpu: 0.1
          memory: 5Gi   
        limits:
          memory: 10Gi
  explainer:
    alibi:
      type: AnchorImages
      storageUri: "gs://seldon-models/tfserving/cifar10/explainer-py36-0.5.2"
      config:
        batch_size: "40"
        stop_on_first: "True"
      resources:
        requests:
          cpu: 0.1
          memory: 5Gi 
        limits:
          memory: 10Gi
```

##### 表格数据Explainer

1. 使用Alibi Explainer创建推理服务

ymal文件示例:
```js
apiVersion: "serving.kserve.io/v1beta1"
kind: "InferenceService"
metadata:
  name: "income"
spec:
  predictor:
    minReplicas: 1
    sklearn:
      storageUri: "gs://seldon-models/sklearn/income/model"
      resources:
        requests:
          cpu: 0.1
          memory: 1Gi
        limits:
          cpu: 1
          memory: 1Gi   
  explainer:
    minReplicas: 1
    alibi:
      type: AnchorTabular
      storageUri: "gs://seldon-models/sklearn/income/explainer-py37-0.6.0"
      resources:
        requests:
          cpu: 0.1
          memory: 1Gi
        limits:
          cpu: 1
          memory: 4Gi

```


##### 文本数据Explainer

1. 使用Alibi Explainer创建推理服务

ymal文件示例:
```js
apiVersion: "serving.kserve.io/v1beta1"
kind: "InferenceService"
metadata:
  name: "moviesentiment"
spec:
  predictor:
    minReplicas: 1
    sklearn:
      storageUri: "gs://seldon-models/sklearn/moviesentiment"
      resources:
        requests:
          cpu: 0.1
          memory: 1Gi       
        limits:
          cpu: 1
          memory: 1Gi         
  explainer:
    minReplicas: 1
    alibi:
      type: AnchorText
      resources:
        requests:
          cpu: 0.1
          memory: 6Gi
        limits:
          memory: 6Gi
```


#### AI Explainability 360（AIX360）

LF人工智能基金会孵化项目AI Explaibility 360工具包是一个开源库，支持数据集和机器学习模型的可解释性。AI Explaibility 360 Python包包含一套全面的算法，涵盖不同维度的解释以及代理可解释性度量。没有一种解释方法是最有效的。该工具包旨在将实验室的算法研究转化为金融、人力资本管理、医疗保健和教育等领域的实际实践。2020年7月，IBM将AI Explaibility 360迁移至LF AI。

主要特性：

- **10多种最先进的解释算法**
支持越来越多的可解释算法，包括： ProtoDash, Disentangled Inferred Prior VAE, Contrastive Explanations Method, Contrastive Explanations Method with Monotonic Attribute Functions, LIME, SHAP, Teaching AI to Explain its Decisions, Boolean Decision Rules via Column Generation (Light Edition), Generalized Linear Rule Models, and ProfWeight。

- **可解释性指标**
尽管最终决定解释质量的是消费者，但研究界已经提出了量化指标来代替解释性。提供的指标包括：Faithfulness和Monotonicity(单调性)。

- **工业应用**
提供了丰富的工业用例的教程和更深入、面向数据科学家的介绍。例如：信用卡审批、医疗支出、皮肤镜检查、健康和营养以及Proactive Retention等。


#### KServe与AIX360的集成

1. 使用AIX Explainer创建推理服务

ymal文件示例:

```js
apiVersion: "serving.kserve.io/v1beta1"
kind: "InferenceService"
metadata:
  name: "aix-explainer"
  namespace: default
spec:
  predictor:
    containers:
    - name: predictor
      image: aipipeline/rf-predictor:0.4.1
      command: ["python", "-m", "rfserver", "--model_name", "aix-explainer"]
      imagePullPolicy: Always
  explainer:
    aix:
      type: LimeImages
      config:
        num_samples: "100"
        top_labels: "10"
        min_weight: "0.01"

```


## 模型监控

支持有效载荷记录、异常值、对抗性和漂移检测，KServe集成了Alibi-detect、AI Fairness 360、Adversarial Robustness Toolbos（ART，对抗性鲁棒性工具箱）等，以帮助监控生产中的ML模型。

### 与Alibi Detector的集成

为了信任并可靠地执行模型预测，通过各种不同类型的检测器监控传入请求的分布至关重要。KServe将Alibi Detect与以下组件集成：

- **漂移检测器**检查传入请求的分布何时偏离诸如训练数据集的参考分布。
- **异常值检测器**标记不遵循训练分布的单个实例。

通过将KServe中可用的有效载荷日志与KNative中的有效载荷异步处理联系起来，以检测异常值。架构图如下：

![图 6](./assets/2022-12_alibi-detector.png)  

#### 应用示例

请参考：https://github.com/kserve/website/tree/main/docs/modelserving/detect


### AIF Bias Detector

AI Fairness 360是一个LF AI孵化项目，是一个可扩展的开源工具包，可以帮助用户在整个AI应用程序生命周期中检查、报告和减轻机器学习模型中的歧视和偏见。

#### 应用示例

请参考：https://github.com/kserve/website/tree/main/docs/modelserving/detect/aif/germancredit

### ART Adversarial Detector

ART提供了一些工具，使开发人员能够评估、防御和验证ML模型和应用程序以抵御对抗性威胁。除了提供设计对抗性攻击的能力外，它还提供了防御攻击的算法。

#### 应用示例
该示例使用KServe上的对抗性鲁棒性工具箱（ART），展示了对抗性修改的输入如何诱使模型错误预测，以突出模型对对抗性攻击的脆弱性。

改使用MNIST数据集，找到对抗性示例，这些示例可能会使模型错误地预测分类，从而显示模型对对抗性攻击的脆弱性。

请参考：https://github.com/kserve/website/tree/main/docs/modelserving/detect/art/mnist


## KServe推理图(服务编排)

### 提出动机
ML推理系统越来越大，越来越复杂，它通常由多个模型组成以进行一个完整预测。常见的用例是图像分类和自然语言处理管道。例如：
- 人脸识别流水线可能需要首先找到人脸区域，然后计算人脸的特征以匹配数据库；
- NLP管道需要首先运行文档分类，然后基于先前的分类结果进行下游命名实体检测。

KServe具有构建分布式推理图的独特优势：图路由器自动缩放、与独立推理服务的集成、用于链接多个模型的标准推理协议。KServe利用这些优势构建推理图，并使用户能够以声明性和可扩展的方式将复杂的ML推理管道部署到生产环境中。

### 相关概念

![图 7](./assets/2022-12_inference-graph.png)  

- **InferenceGraph(推理图)**
  它由路由Node(节点)列表组成，每个节点由一组路由Step(步骤)组成。每个步骤都可以路由到一个InferenceService(推理服务)或在图上定义的另一个节点，这使得推理图高度可组合。图形路由器部署在HTTP端点之后，可以根据请求量动态缩放。推理图支持四种不同类型的路由节点：Sequence, Switch, Ensemble, Splitter。

- **Sequence Node(序列节点)**
  它允许用户定义多个步骤，其中推理服务或节点作为序列中的路由目标。步骤按顺序执行，上一步骤的请求/响应可以根据配置作为输入传递到下一步骤。

- **Switch Node(交换机节点)** 
它允许用户定义路由条件，并选择要执行的步骤。如果该步骤与条件匹配，则一旦找到与条件匹配的第一个步骤，就会返回响应。如果没有匹配的条件，图形将返回原始请求。

- **Ensemble Node(集成节点)**
模型集成需要分别对每个模型进行评分，然后将结果组合成单个预测响应。可以使用不同的组合方法来生成最终结果。例如，多个分类树通常使用“多数投票”方法进行组合。多元回归树通常使用各种平均技术进行组合。

- **Splitter Node(拆分器节点)**
它允许用户使用加权分布将流量拆分到多个目标。


### 应用示例

#### 使用InferenceGraph部署一个图像分类服务管道

本示例演示如何使用InferenceGraph部署具有多个阶段的图像处理推理管道。该示例将两个模型链接起来，第一个模型是对图像是狗还是猫进行分类，如果是狗，则第二个模型进行犬种分类。

在InferenceGraph请求流中，使用base64格式对图像进行编码。首先将其发送到dog-cat-classifier模型中，如果模型预测是狗，则将dog-cat-classifier 推理服务的图像输入转发到下一阶段的模型，对狗的品种进行分类。

1. 分别训练dog-cat classification 和 dog breed classification模型

2. 将训练好的模型分别打包，并将对应的配置文件上传内置模型存储仓库

```sh
torch-model-archiver -f --model-name cat_dog_classification --version 1.0 \
--model-file cat_dog_classification_arch.py \
--serialized-file cat_dog_classification.pth \
--handler cat_dog_classification_handler.py \
--extra-files index_to_name.json --export-path model_store

torch-model-archiver -f --model-name dog_breed_classification --version 1.0 \
--model-file dog_breed_classification_arch.py \
--serialized-file dog_breed_classification.pth \
--handler dog_breed_classification_handler.py \
--extra-files index_to_name.json --export-path model_store
```

3. 将模型部署至KServe
   
```sh
kubectl apply -f - <<EOF
apiVersion: "serving.kserve.io/v1beta1"
kind: "InferenceService"
metadata:
  name: "cat-dog-classifier"
spec:
  predictor:
    pytorch:
      resources:
        requests:
          cpu: 100m
      storageUri: gs://kfserving-examples/models/torchserve/cat_dog_classification
---
apiVersion: "serving.kserve.io/v1beta1"
kind: "InferenceService"
metadata:
  name: "dog-breed-classifier"
spec:
  predictor:
    pytorch:
      resources:
        requests:
          cpu: 100m
      storageUri: gs://kfserving-examples/models/torchserve/dog_breed_classification
EOF

```

4. 当上一步的推理服务处于就绪状态后，进行推理图的部署，将两个模型服务链接起来以完成最终推理结果的输出
   
```sh
kubectl apply -f - <<EOF
apiVersion: "serving.kserve.io/v1alpha1"
kind: "InferenceGraph"
metadata:
  name: "dog-breed-pipeline"
spec:
  nodes:
    root:
      routerType: Sequence
      steps:
      - serviceName: cat-dog-classifier
        name: cat_dog_classifier # step name
      - serviceName: dog-breed-classifier
        name: dog_breed_classifier
        data: $request
        condition: "[@this].#(predictions.0==\"dog\")"
EOF

```

推理图定义了两个步骤，每个步骤都指向面部署的单个模型推理服务。这些步骤是按顺序执行的：它首先将图像作为请求发送到cat-dog-classifier模型，然后如果它被分类为第一个模型中的狗，则将其发送到dog-breed-classifier。

请注意，在数据字段中指定了\$request，以指示您要转发上一步的请求并将其作为输入发送到下一步。
条件是在第二步中指定的，因此只有当响应数据与定义的条件匹配时，才会将请求发送到当前步骤。当条件不匹配时，图形短路并返回上一步的响应。

有关如何写条件表达式，请参阅[gjson语法](https://github.com/tidwall/gjson/blob/master/SYNTAX.md)，目前KServe仅支持REST协议。


5. 推理图测试

在测试推理图之前，首先检查图是否处于就绪状态，然后获取发送请求的路由器url。
```sh
kubectl get ig  dog-breed-pipeline
NAME                 URL                                             READY   AGE
dog-breed-pipeline   http://dog-breed-pipeline.default.example.com   True    17h
```

然后发送猫、狗图像数据测试推理图
```sh
SERVICE_HOSTNAME=$(kubectl get inferencegraph dog-breed-pipeline -o jsonpath='{.status.url}' | cut -d "/" -f 3)
curl -v -H "Host: ${SERVICE_HOSTNAME}" http://${INGRESS_HOST}:${INGRESS_PORT} -d @./cat.json
{"predictions": ["It's a cat!"]}

curl -v -H "Host: ${SERVICE_HOSTNAME}" http://${INGRESS_HOST}:${INGRESS_PORT} -d @./dog.json
{"predictions": [{"Kuvasz": 0.9854059219360352, "American_water_spaniel": 0.006928909569978714, "Glen_of_imaal_terrier": 0.004635687451809645, "Manchester_terrier": 0.0011041086399927735, "American_eskimo_dog": 0.0003261661622673273}]}
```

可以看到，如果第一个模型将图像分类为狗，则会将图像数据发送到第二个模型，并进一步分类狗的品种，如果图像分类为猫，则推理图路由器返回第一个模型的响应。





