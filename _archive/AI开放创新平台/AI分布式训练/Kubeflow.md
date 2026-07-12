# Kubeflow简介

Kubeflow 是一个谷歌的开源项目，它将机器学习的代码像构建应用一样打包，使其他人也能够重复使用。是一个致力于使在K8S上部署机器学习流程变得简单、便捷和易扩展的项目。

kubeflow的最终目标：借助k8s，高效的完成基础设施层面的工作，解决机器学习工程化落地的问题，让AI工程师/科学家专注于算法和模型。

kubeflow的定位是“机器学习平台 on Kubernetes”。主要关注如下问题：

- 便捷的发布部署方式（以容器镜像方式）
- 便捷的参数配置方式（以环境变量方式将配置提供给job）
- 资源管理（支持CPU、内存、GPU的调度）

Kubeflow并不仅局限于Tensorflow，同时支持多种深度学习引擎：

- [Tensorflow](https://www.tensorflow.org/)（对应TFJob，[tf-operator](https://github.com/kubeflow/tf-operator)）
- [PyTorch](https://pytorch.org/)（对应PyTorchJob，[pytorch-operator](https://github.com/kubeflow/pytorch-operator)）
- [MXNet](https://mxnet.apache.org/)（对应MXJob，[mxnet-operator](https://github.com/kubeflow/mxnet-operator)）
- [MPI](https://www.open-mpi.org/)（对应MPIJob，[mpi-operator](https://github.com/kubeflow/mpi-operator)）
- [Chainer](https://chainer.org/)（对应ChainerJob，[chainer-operator](https://github.com/kubeflow/chainer-operator)）
- [Caffe2](https://caffe2.ai/)（对应Caffe2Job，[caffe2-operator](https://github.com/kubeflow/caffe2-operator)）

其中，Tensorflow是默认提供支持，其他引擎需在k8s上部署相应的operator。



## 实现原理简介

**1）背后机制原理**

kubeflow是借助Kubernetes的[operator](https://coreos.com/operators/)机制实现。

> An Operator is a method of packaging, deploying and managing a Kubernetes application. A Kubernetes application is an application that is both deployed on Kubernetes and managed using the Kubernetes APIs and kubectl tooling.
>
> Operator Framework包括operator SDK、operator生命周期管理、operator监控。

以TFJob为例。TFJob是一个k8s [Custom Resources](https://kubernetes.io/docs/concepts/extend-kubernetes/api-extension/custom-resources/)。除了k8s提供的Pod、Deployment、StatefulSet等标准类型的资源外，k8s允许自定义资源。资源的定义称为Custom Resource Definition，具体资源则称为Custom Resources。TFJob背后的逻辑实现是由tf-operator负责。tf-operator是一个operator，封装了与tensorflow相关的领域逻辑。tf-operator一直暗中观察TFJob，当TFJob发生变化时（CRUD等操作），tf-operator默默进行具体的处理（如容器部署配置等）。

> A *resource* is an endpoint in the [Kubernetes API](https://kubernetes.io/docs/reference/using-api/api-overview/) that stores a collection of [API objects](https://kubernetes.io/docs/concepts/overview/working-with-objects/kubernetes-objects/) of a certain kind; for example, the built-in *pods* resource contains a collection of Pod objects.
>
> A *custom resource* is an extension of the Kubernetes API that is not necessarily available in a default Kubernetes installation. It represents a customization of a particular Kubernetes installation. 
>
> Custom resources can appear and disappear in a running cluster through dynamic registration, and cluster admins can update custom resources independently of the cluster itself. Once a custom resource is installed, users can create and access its objects using [kubectl](https://kubernetes.io/docs/user-guide/kubectl-overview/), just as they do for built-in resources like *Pods*.

**2）对GPU的支持**

对GPU的支持是通过[nvidia-docker](https://github.com/NVIDIA/nvidia-docker)和[kubelet device plugin](https://github.com/NVIDIA/k8s-device-plugin)实现。

==vGPU的原理和控制机制？？==



## kubeflow与k8s集群自动扩缩容机制

在实际使用中，kubeflow可以结合k8s的集群自动扩缩容机制，起到提高效率、节省成本的效果。

流程说明如下：

1）工程师通过工具在k8s上创建TFJob。

2）tf-operator观察到TFJob，根据TFJob的配置自动创建若干worker和ps容器。

3）集群机器资源不够，容器处于Pending状态。==是否是只有满足了worker和ps的全部资源需求，才会启动所有的worker和ps，而不是当部分worker或ps一住处于pending状态？==

4）k8s [cluster-autoscaler](https://github.com/kubernetes/autoscaler/tree/master/cluster-autoscaler)观察到容器因资源不够而Pending后，启动自动扩容，根据预先配置创建新机器并加到集群中。

5）k8s scheduler将容器调度到新扩容出来的机器。

6）容器在新机器上启动—》tensorflow程序运行—》运行完毕—》容器自动退出。

7）k8s cluster-autoscaler观察到机器资源占用率降低到特定阈值，启动自动缩容，删除富余的机器。直到tensorflow所有worker均运行完毕，机器也全部被回收。

这种模式有如下的优点：

1）全程自动化，响应迅速。需要使用机器时，自动扩容出所需的机器。这比运维人员手动操作快，并且减轻了运维的工作负担。

2）随用随启，用完释放，节省成本。模型训练完毕后，机器自动释放。不会出现程序跑完后忘记关机而造成浪费的情况。

3）扩缩容的机器可以采用较便宜的竞价实例。若竞价实例在使用过程被回收，则Job会自动被调度到其他机器。

# Pipelines

**进一步研究：**

- 组件之间如何传递参数？

- Component的硬件资源(存储、CPU、内存)如何配置？

- 如何加入Pipeline支持的可视化组件，实现模型metric等的可视化？

- 如何与上游数据输入(特征中心/5K)、下游模型存储衔接

- 组件之间交换数据的缓存如何控制？

- 如何构建可服用的Component、Pipeline？

- 如何将组件、pipeline沉淀至库？如何从库里复用已有的组件/pipeline？

- 如何对Pipeline、Component的代码逻辑进行快速修改、编译为Pipeline？

- 如何将Pipeline的不同Component运行在不同执行环境（单机python、Spark集群）？

  



评述：

劣势：

未来定义灵活的pipeline，抽象出来了许多概念，需用户基于SDK去开发、封装，学习成本较大。需要定义不同类型的组件，将组件进行串连，组件的运行方式，资源等。

优势：

在代码中定义好组件以及组件的参数后，能在页面可视化地将流程图、需要配置的参数渲染出来，用户可之间在页面进行参数配置，且能进行版本的管理。

后续开发可视化组件时，自定义组件的实现方式可借鉴pipeline组件自定义方式。



Kubeflow Pipelines是一个基于Docker容器构建、部署便捷、易扩展的机器学习工作流的平台。将机器学习中的应用代码按照流水线的方式编排，形成**可复用的工作流**。并提供平台，帮助编排、部署、管理这些端到端机器学习工作流。

 Pipelines平台包含：

- 管理、跟踪experiments、jobs、runs的用户界面
- 调度多步骤机器学习工作流的引擎
- 定义、操作pipelines和conponents的SDK
- 使用SDK与系统交互的notebooks

Kubeflow Pipelines的目标

- 端到端的编排：简化机器学习工作的编排
- 简单的试验：使尝试大量的ideas和技术变得简单，管理多种试验
- 复用：使复用pipelines和conponents快速创建端到端的解决方案变得简单，无需每次重建

### 核心概念

#### **Pipeline**

pipeline是对机器学习工作流的描述，包括工作流中所有的组件、在图上组建之间如何连接。pipeline的配置包括运行pipeline时输入的定义以及各个组件输入、输出的定义。

运行一个pipeline时，系统会根据工作流（pipeline）中的步骤（components）启动一个或多个Kubernetes Pods。Pod启动容器，容器启动用户定义的程序。

开发好pipeline后，用户在Kubeflow Pipelines UI可以上传或分享pipeline。

**Component**

pipeline component 是机器学习工作流（pipeline）中运行的一个步骤，是代码的集合，例如数据预处理、数据转换、模型训练等等。一个组件（component）类似于一个函数，因为它有名字、参数、返回值和主体。

##### **Component code**

每个组件的代码包含以下内容：

- **Client code**
- **Runtime code:**

##### 组件定义

组件的定义包括以下部分：

- **Metadata:** name, description, etc.
- **Interface:** input/output specifications (name, type, description, default value, etc).
- **Implementation:** A specification of how to run the component given a set of argument values for the component’s inputs. The implementation section also describes how to get the output values from the com

##### 容器化组件

组件需打包为Docker镜像。组件代表了容器中的具体程序或entry point。

pipeline中的各个组件独立执行，不是同一个进程，所以不能直接共享内存数据。组件之前需要传输的数据必须被序列化才能在分布式网络中传输，然后在下游组件中使用时进行反序列化。

#### Graph

graph是pipeline运行时执行过程在 Kubeflow Pipelines UI 中的可视化表示。

各节点右上角图标指示了其运行状态：running, succeeded, failed, or skipped

![](assets/pipelines-xgboost-graph.png)



#### Experiment

experiment是一个工作空间，在工作空间中可以尝试不同的pipeline配置。也可以使用experiment将runs组织为不同的逻辑组。 Experiments可以包含任意的runs，包括递归的runs。

#### Run and Recurring Run

一个run是指pipeline的单次执行。 Runs由用户所尝试的所有experiments的不可改变的日志组成，采用了self-contained的设计，允许重现。可以通过在Kubeflow Pipelines UI查看它的详情页跟踪一个run的进度，详情页中可以看到运行时graph、输出构件、每个步骤的运行日志。

一个recurring run是指pipeline的重复运行。recurring run的配置包含单个pipeline中定义的所哟参数值的副本和一个run trigger。用户可以在任何一个experiment启动一个recurring run，这样会周期性地启动run配置一个新的副本。在Kubeflow Pipelines UI中可以启动或取消recurring run。用户也可以定义并行运行时最大并发数量，从而限制runs启动的数量。这在pipeline需要长时间运行或频繁触发运行时很有用。

#### Run Trigger

 run trigger是一个告诉系统recurring run configuration何时启动新的run的标识（flag）。

目前支持一下run trigger类型：

- Periodic: for an interval-based scheduling of runs (for example: every 2 hours or every 45 minutes).
- Cron: for specifying `cron` semantics for scheduling runs

#### Step

step是pipeline中某个组件的一次执行。step是component的一个实例，就像run是pipeline的一个实例。在复杂的pipeline中，component可以以循环的方式执行多次或if/else方式条件分支方式执行。

#### Output Artifact

一个*output artifact* 是pipeline组件产生的一个输出，Kubeflow Pipelines UI可以理解并以丰富的可视化方式显示出来。在pipeline组件中包含output artifact有助于run的性能评估、快速决策制定或多个runs之间的比较。artifact也有助于理解pipeline中不同的组件如何工作。

output artifact可以是数据的普通文本显示或者丰富的交互式可视化。

### Pipeline 的组件

![image.png](assets/f10451d2cac2d5950924d8baf4ef2776.png)

核心模块

- MySQL： 用于存储Pipeline/Run 等元数据。
- Backend： 一个由go编写的后端，提供kubernetes ApiServer 风格的Restful API。处理前端以及SDK发起的操作请求。 Pipeline/Experiment 之类的请求会直接存入MySQL元数据。和Run 相关的请求除了写入MySQL以外还会通过APIServer 同步操作Argo实例。
- CRD Controller： Pipeline 基于Argo扩展了自己的CRD [ScheduledWorkflow](https://github.com/kubeflow/pipelines/blob/master/backend/src/crd/pkg/apis/scheduledworkflow/v1alpha1/types.go)， CRD Controller 中会主要监听ScheduledWorkflow和Argo 的Workflow 这两个CRD变化。处理定期运行的逻辑。
- Persistence Agent： 和CRD Controller 一样监听Argo Workflow变化，将Workflow状态同步到MySQL 元数据中。它的主要职责是实时获取工作流的运行结果。
- Web UI：提供界面操作。 从Backend 中读取元数据，将流水线过程和结果可视化，获取日志，发起新的任务等。

其它模块

 Pipeline提供了一系列工具，帮助更好构建流水线。

- SDK， 用于定义pipeline和component，编译为一个argo yaml模板，可以在界面上导入成pipeline。
- CLI 工具，替代Web UI，调用Backend Api 管理流水线
- Jupyter notebook。 可以在notebook中编写训练代码，也可以在notebook中通过sdk管理Pipeline

### Pipeline SDK

### 操作Kuberneres资源

在pipeline中通过Kubeflow Pipeline组件来动态地操作Kubernetes资源。

ResourceOp



# 分布式模型训练

### 面临痛点

面对训练数据、模型规模的增大，单台机器难以满足需求。为了提升训练速度，需要将tensorflow分布式的运行在多台机器上。大部分深度学习框架本身支持分布式训练，但实践中存在一些问题。

1）配置、部署麻烦。以分布式tensorflow为例，tf集群中每个job的配置各不相同，每当集群配置发生变化时（如机器扩缩容），就要将所有机器的配置改动一遍。因此，如何方便的进行配置必须解决。

2）在基础设施层面的运维难度高。开始训练前如何快速启动大量机器？训练过程中，竞价实例被回收，导致某个Job运行被中止了，怎么办？训练完成如何快速释放大量机器？

3）超大的模型在单机上容纳不下。

4）训练速度慢，难以满足AI产品落地的时效性要求。



### 功能需求

1. 简单、易用性。一键式提交分布式模型训练任务。
2. 灵活性。
3. 
4. 
5. 支持大规模模型的分布式训练（Parameter Server模式或其它更优模式）
   （1）短期内可基于CPU集群进行分布式训练，后期需GPU集群
   （2）分布式训练各节点数据的可获取性、网络IO性能

视觉需求

\1.    pytorch 3.0+  自定义镜像目前已经支持

\2.    数据集管理，数据集，接口，授权，共享。 还没标注的  这个可以看情况做一个简单版

\3.    GPU单机多卡计算 V100   看预算，审批

\4.    存储readonly 快速存储，IO需求大 SSD

\5.    开发人员7人，大家可以类似钼媒其他团队， 走专属资源的方式即可	



推荐算法的需求—PS需求（非GPU分布式）

\1.  异步更新支持，速度问题

\2.    通信优化空间

\3.    docker镜像

\4.    embedding



###  tf-operator

kubeflow 旨在支持多种机器学习框架运行在 K8S 上，比如 tensorflow, pytorch, caffee 等常见框架。它通过提供对应的 operator，基于 K8S 的 Pod/Service 等基础资源为框架提供与之相配的更高层次的资源。比如 tf-operator 为 tensorflow 提供了 TFJob 资源，以满足 tensorflow 分布式训练的资源和拓扑需求，最终达到一键拉起分布式机器学习集群的效果。

tensorflow 支持如下三种分布式策略：

- MirroredStrategy：适用于单机多卡的训练场景，功能有限，不在本文讨论范围内。
- ParameterServerStrategy：用于多机多卡场景，主要分为 worker 节点和 PS 节点，其中模型参数全部存储在 PS 节点，worker 在每个 step 计算完梯度后向 PS 更新梯度，蘑菇街当前使用这种方案。
- CollectiveAllReduceStrategy：用于多机多卡场景，通过 [all-reduce](https://github.com/baidu-research/baidu-allreduce/blob/master/collectives.cu#L156) 的方式融合梯度，只需要 worker 节点，不需要 PS(parameter server) 节点，从另外一个角度说，该节点既充当 worker 角色，又充当 PS 角色。该方案是带宽优化的，具有性能好，可扩展性强的特点，是 tensorflow 未来推荐的方案。

以 ParameterServerStrategy 为例，一个分布式训练集群至少需要两种类型的节点：PS 和 worker。由于在训练中需要 worker 一个节点来评估效果和保存 checkpoint，因此单独把该节点作为 chief(或者叫 master) 节点。通常情况下，一个集群需要多个 worker 节点，多个 PS 节点，一个 chief 节点。所有 worker 节点的 CPU/内存/GPU等资源配置完全相同，所有 PS 节点的 CPU/内存等资源配置也相同。

1）从资源拓扑角度出发，如果能够提供一种 K8S 资源，用户可以基于该资源定义 PS/worker/chief 的数量和规格，用户就可以一键式创建分布式集群，大大简化了分布式集群的部署和配置。tf-operator 定义了 [TFJob 资源](https://github.com/kubeflow/tf-operator/blob/master/tf_job_design_doc.md)，用户可以借助 tf-operator 在 K8S 上一键拉起分布式训练集群。

2）从 tensorflow 分布式训练的使用方式出发，用户在启动每个节点的任务时，需要传入集群所有节点的网络信息。这意味着分布式训练集群的每个节点需要预先知道所有其它节点的网络地址信息，即要求服务发现功能。tf-operator 基于 K8S headless service，完美的提供了服务发现功能。

简化分布式TensorFlow工作负载的部署。 通过Operator，Kubeflow能够自动化的配置 master服务器，工作服务器和参数化服务器配置。 

部署 tf-operator 后，我们需要在 K8S 创建对应的 [TFJob CRD](https://kubernetes.io/docs/concepts/extend-kubernetes/api-extension/custom-resources/)。之后就可以创建 TFJob 资源，如下样例定义了一个具有 10 个 worker，4 个 ps，1 个 chief 的分布式训练集群。从 TFJob 参数不难发现，它对ParameterServerStrategy 和 CollectiveAllReduceStrategy 这两种策略方式都支持，只是在 CollectiveAllReduceStrategy 场景下，无需要设置 PS 资源。

```json
apiVersion: "kubeflow.org/v1alpha1"
kind: "TFJob"
metadata:
  name: "example-job"
spec:
  replicaSpecs:
    - replicas: 1
      tfReplicaType: CHIEF 
      template:
        spec:
          containers:
            - image: gcr.io/tf-on-k8s-dogfood/chief_sample:latest
              name: tensorflow
          restartPolicy: OnFailure
    - replicas: 10
      tfReplicaType: WORKER
      template:
        spec:
          containers:
            - image: gcr.io/tf-on-k8s-dogfood/worker_sample:latest
              name: tensorflow
          restartPolicy: OnFailure
    - replicas: 4
      tfReplicaType: PS
      template:
        spec:
          containers:
            - image: gcr.io/tf-on-k8s-dogfood/ps_sample:latest
              name: tensorflow
```

Tf-operator 启动后，通过 list-watch 不断的监听 TFJob 资源相关事件，当收到创建 TFJob 事件时，tf-operator 依次创建 PS/Worker/Chief(Master) Replica 资源。以 PS Replica 为例，根据 replicas 数量依次创建等同数量的 pod，并为每个 pod 创建 headless service。此外，它还生成 TF_CONFIG 环境变量，**这个环境变量记录了所有 pod 的域名和端口，最终在创建 pod 时候注入到容器中**，从而使得在进行分布式训练时pod之间可以正常通信，免去传统方式中需用户指定分布式节点域名和端口、并在各节点启动任务的麻烦。

# [arena](https://github.com/kubeflow/arena)

github地址：https://github.com/kubeflow/arena

https://github.com/kubeflow/tf-operator/blob/master/examples/v1/dist-mnist/tf_job_mnist.yaml

Arena 是一个命令行工具，可供数据科学家轻而易举地运行和监控机器学习训练作业，并便捷地检查结果。目前，它支持单机/分布式深度学习模型训练。在实现层面，它基于 Kubernetes、helm 和 Kubeflow。但数据科学家可能对于 kubernetes 知之甚少。

简而言之，Arena 的目标是让数据科学家感觉自己就像是在一台机器上工作，而实际上还可以享受到 GPU 集群的强大力量。

## arena client

- [arena completion](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_completion.md) - output shell completion code for the specified shell (bash or zsh)

- [arena data](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_data.md) - manage data.

- [arena delete](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_delete.md) - delete a training job and its associated pods

- [arena get](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_get.md) - display details of a training job

- [arena list](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_list.md) - list all the training jobs

- [arena logs](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_logs.md) - print the logs for a task of the training job

- [arena logviewer](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_logviewer.md) - display Log Viewer URL of a training job

- [arena prune](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_prune.md) - prune history job

- [arena serve](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_serve.md) - Serve a job.

  - [arena serve delete](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_serve_delete.md) - delete a serving job and its associated pods

  - [arena serve list](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_serve_list.md) - list all the serving jobs

  - [arena serve tensorflow](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_serve_tensorflow.md) - Submit tensorflow serving job to deploy and serve machine learning models.

    ```sh
          --command string           the command will inject to container's command.
          --cpu string               the request cpu of each replica to run the serve.
      -d, --data stringArray         specify the trained models datasource to mount for serving, like <name_of_datasource>:<mount_point_on_job>
          --enableIstio              enable Istio for serving or not (disable Istio by default)
      -e, --envs stringArray         the environment variables
          --exposeService            expose service using Istio gateway for external access or not (not expose by default)
          --gpus int                 the limit GPU count of each replica to run the serve.
      -h, --help                     help for tensorflow
          --image string             the docker image name of serve job, and the default image is tensorflow/serving:latest (default "tensorflow/serving:latest")
          --imagePullPolicy string   the policy to pull the image, and the default policy is IfNotPresent (default "IfNotPresent")
          --memory string            the request memory of each replica to run the serve.
          --modelConfigFile string   Corresponding with --model_config_file in tensorflow serving
          --modelName string         the model name for serving
          --modelPath string         the model path for serving in the container
          --port int                 the port of tensorflow gRPC listening port (default 8500)
          --replicas int             the replicas number of the serve job. (default 1)
          --restfulPort int          the port of tensorflow RESTful listening port (default 8501)
          --servingName string       the serving name
          --servingVersion string    the serving version
          --versionPolicy string     support latest, latest:N, specific:N, all
    ```

  - [arena serve traffic-split](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_serve_traffic-split.md) - Adjust traffic routing dynamically for tfserving jobs

- [arena submit](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_submit.md) - Submit a job.

  - [arena submit horovodjob](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_submit_horovodjob.md) - Submit horovodjob as training job.

  - [arena submit mpijob](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_submit_mpijob.md) - Submit MPIjob as training job.

  - [arena submit standalonejob](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_submit_standalonejob.md) - Submit StandaloneJob as training job. And it will be deprecated soon, please use tfjob instead.

  - [arena submit tfjob](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_submit_tfjob.md) - Submit TFJob as training job.

    Options:

    ```sh
          --ChiefCpu string           the cpu resource to use for the Chief, like 1 for 1 core.
          --ChiefMemory string        the memory resource to use for the Chief, like 1Gi.
      -a, --annotation stringArray    the annotations
          --chief                     enable chief, which is requried for estimator.
          --chiefPort int             the port of the chief.
          --cleanTaskPolicy string    How to clean tasks after Training is done, only support Running, None. (default "Running")
      -d, --data stringArray          specify the datasource to mount to the job, like <name_of_datasource>:<mount_point_on_job>
          --dataDir stringArray       the data dir. If you specify /data, it means mounting hostpath /data into container path /data
      -e, --env stringArray           the environment variables
          --evaluator                 enable evaluator, which is optional for estimator.
          --evaluatorCpu string       the cpu resource to use for the evaluator, like 1 for 1 core.
          --evaluatorMemory string    the memory resource to use for the evaluator, like 1Gi.
          --gpus int                  the GPU count of each worker to run the training.
      -h, --help                      help for tfjob
          --image string              the docker image name of training job
          --logdir string             the training logs dir, default is /training_logs (default "/training_logs")
          --name string               override name
          --ps int                    the number of the parameter servers.
          --psCpu string              the cpu resource to use for the parameter servers, like 1 for 1 core.
          --psImage string            the docker image for tensorflow workers
          --psMemory string           the memory resource to use for the parameter servers, like 1Gi.
          --psPort int                the port of the parameter server.
          --rdma                      enable RDMA
          --retry int                 retry times.
          --syncImage string          the docker image of syncImage
          --syncMode string           syncMode: support rsync, hdfs, git
          --syncSource string         syncSource: for rsync, it's like 10.88.29.56::backup/data/logoRecoTrain.zip; for git, it's like https://github.com/kubeflow/tf-operator.git
          --tensorboard               enable tensorboard
          --tensorboardImage string   the docker image for tensorboard (default "registry.cn-zhangjiakou.aliyuncs.com/tensorflow-samples/tensorflow:1.5.0-devel")
          --workerCpu string          the cpu resource to use for the worker, like 1 for 1 core.
          --workerImage string        the docker image for tensorflow workers
          --workerMemory string       the memory resource to use for the worker, like 1Gi.
          --workerPort int            the port of the worker.
          --workers int               the worker number to run the distributed training. (default 1)
          --workingDir string         working directory to extract the code. If using syncMode, the $workingD	
    ```

- [arena top](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_top.md) - 检查 Kubernetes 集群内的可用 GPU 资源.

- [arena version](https://github.com/AliyunContainerService/arena/blob/master/docs/cli/arena_version.md) - Print version information



#### 需梳理的问题：

1. k8s [cluster-autoscaler](https://github.com/kubernetes/autoscaler/tree/master/cluster-autoscaler)在KuAI平台的使用体现在哪些地方？哪些地方应该加入k8s [cluster-autoscaler](https://github.com/kubernetes/autoscaler/tree/master/cluster-autoscaler)机制进行优化？

2. arena 提交tf-job之外的任务，以不同的并行框架执行不同学习框架的训练任务。

3. 验证arena是否解决了gang scheduling问题，是如何解决的？K8S是如何解决？

   [kube-batch](https://github.com/kubernetes-sigs/kube-batch)：A batch scheduler of kubernetes for high performance workload, e.g. AI/ML, BigData, HPC
   
4. 代码中定义和不定义集群，各节点之间是如何协作的？

   

5. tf-operator中分布式训练ps、worker之间参数更新是如何进行的，同步还是异步？需要作为参数配置提取外层。

6. 分布式训练评测实验设计

   - 

7. 



#### 简化模型构建、训练、部署的环节、流程。

流程是不是一个典型、通用的流程。

一、

画像

5k数据加工

KuAI模型训练

模型部署

二、

automl，结合特征库、画像系统

三、

Kubeflow pipeline 工作流的小幅度修改、复用

spss

四、

特征库沉淀、每个环节有限的几个模型

#### 产品化



特征系统

1. 特征加工的时间粒度是什么？每月？
2. 如何选择特征对应的时间范围？id(phone / pin)的范围如何确定？
3. 推送的特征如何更新？





