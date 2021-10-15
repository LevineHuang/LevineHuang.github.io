

#### 20200602

参会人员：王志、王兴鹏、张龙、 黄绿君

1. 分布式单节点模式训练的模型与之前用其它框架训练的模型在相同测试集上效果基本一致，auc分别为0.700和0.698，满足要求。
2. 分布式训练（同步通信模式）KuAI团队正研究、测试中，预计本周五联合钼媒团队进行测试、验证（若进度有问题，提前反馈沟通）。
3. 双方就模型分布式训练优化算法、IO效率进行了初步交流、讨论，这部分方案需进一步调研再讨论，现阶段优先级放低。

下周计划：

1. 分布式训练（同步通信模式）流程打通后，KuAI团队、钼媒团队分别从平台性能、业务效果两个维度对分布式训练能力进行评测实验设计与评测，评测先从小范围几个点展开。



1. 训练结果符合预期。用相同的一批数据测试单机版tf搭建的模型与之前用的其他框架测试的auc效果对比基本一致，auc 0.700 vs 0.698。

2. 确认测试、对比方法，实验设计？

   - 业界模型选取、公开数据集
   - 业务效果、性能

   

   单机、分布式：

   - 时间每个epoch
   - 相同的epoch，达到的模型效果

   

   

2. 同步、异步？

   先跑一个overfit，epoch

   定制化IO设计，op、数据prefetch

   

   业务结果效果、扩展效率

优化算法：

- layer wise 部分层做梯度更新 梯度 / norm
- local 梯度，积累到一定数量或 阈值 / norm



infer



下一步：

- 实验方案设计



模型工程团队-



平台方 提供 增值 建议服务

### 

异步分布式训练(2台物理机)流程打通

任务运行状态、Pod运行日志查看、任务终止





容错、回滚的单位：epoch、batch数 打点保存

CI/CD

模型训练：AB test、实验

gAUC Qcure



单机模式

 no ps， no worker

分布式模式

- ps、worker
- worker

## 分布式AI计算需求

1. 深度学习框架方面

   如支持tensorflow、pytorch、caffee等主流深度学习框架的模型分布式训练和推理

2. 并行方式方面

   数据并行、模型并行、混合并行

   因为模型并行各个部分存在一定的依赖，规模伸缩性差（意思是不能随意增加 GPU 的数量），在实际训练中用的不多。而数据并行，则各部分独立，规模伸缩性好，实际训练中更为常用，提速效果也更好。

3. 分布式策略方面

   分布式任务调度分发、消息通信。

   tensorflow和pytorch自带的分布式后端，Horovod、Dask等

   容错

4. 性能方面

   数据IO、节点之间消息通信效率

   Horovod 随着规模增大，性能损失远小于 TensorFlow，基本是线性增加的。

5. 资源方面

   vGPU、异构
   
6. 简单、易用，代码修改量小，易扩展

7. 分布式训练任务编排、集群规模属性配置





大规模分布式深度学习模型训练平台搭建及优化；

分布式计算平台资源利用率和性能；

分布式系统性能调优，精简硬件资源需求

分布式基础技术的积累、前沿技术、业界标准规范研究和落地

自动进行并行工作的最优决策，比如数据并行或者模型并行等等

针对于大的或者小batch size，都有非常良好的可扩展性，而且能够选择最优的消息通讯算法来减少消息通讯的量





## 分布式训练加速技术

分布式训练加速是一个系统工程，需要从软硬件两方面协同来考虑，仅单一的调优手段无法达到期望的加速效果。

- 从硬件角度（芯片、硬件设计）考虑分布式训练架构，如系统的整体计算规格、网络带宽、高速缓存、功耗、散热等因素，充分考虑计算和通信的吞吐量关系，以实现计算和通信时延的隐藏。

- 软件设计需要结合高性能硬件特性，充分利用硬件高速网络实现高带宽分布式通信，实现高效的数据集本地数据缓存技术，通过训练调优算法，如混合并行，梯度压缩、卷积加速等技术，实现分布式训练系统软硬件端到端的高效协同优化，实现多机多卡分布式环境下训练加速。

衡量分布式深度学习的加速性能时，主要有如下2个重要指标：

- 吞吐量，即单位时间内处理的数据量。
- 收敛时间，即达到一定的收敛精度所需的时间。

吞吐量一般取决于服务器硬件（如更多、更大FLOPS处理能力的AI加速芯片，更大的通信带宽等）、数据读取和缓存、数据预处理、模型计算（如卷积算法选择等）、通信拓扑等方面的优化。除了低bit计算和梯度（或参数）压缩等，大部分技术在提升吞吐量的同时，不会造成对模型精度的影响。为了达到最短的收敛时间，需要在优化吞吐量的同时，对调参方面也做调优。调参不到位会导致吞吐量难以优化，当batch size超参不足够大时，模型训练的并行度就会相对较差，吞吐量难以通过增加计算节点个数而提升。

对用户而言，最终关心的指标是收敛时间，如何缩短训练收敛时间呢？在数据读取和预处理方面，通过利用多级并发输入流水线使得数据 IO 不会成为瓶颈；在模型计算方面，对上层模型提供半精度和单精度组成的混合精度计算，通过自适应的尺度缩放减小由于精度计算带来的损失；在超参调优方面，采用动态超参策略（如 momentum、batch size等）使得模型收敛所需epoch个数降到最低；在底层优化方面，代码、加速硬件与通信计算库相结合，使得分布式加速进一步提升。

### 分布式AI计算的消息传递方式

Scatter：它作用是将一段数组的不同部分发给所有的进程。

Broadcast：它的作用只是将相同的信息发给所有的进程。

Gather：它的作用和Scatter的正好相反。它的作用是从所有的进程中将每个进程的数据都集中到一个进程中，同样根据进程的编号，对数组元素进行排序。

All-Gather：它的作用是将所有的数据聚合到每个进程中。

Reduce：它的作用是将每个进程中的数据进行规约操作，并把规约出来的结果发送到其中一个进程。

All-Reduce：它的作用是将规约出来的结果发送给所有的进程。

![image-20200511155215191](assets/image-20200511155215191.png)

#### Patameter Server Mode

在这种模式下，把计算机节点分成两个部分，一部分是Patameter Server，另一部分是Worker。每一个进程既可以是Patameter Server，也可以是Worker。而且两者数目的比例可以根据自己的需求进行决定的。Worker是用来训练数据计算梯度，并把数据发送到Patameter Server进行后续的聚合操作。

#### All-Reduce Mode

在这种模式下，所有的进程都是Worker，并且它们会通过All-Reduce这样的方式来平均梯度、更新结果，并把它们的结果发给所有的节点。通常来讲，这一种模式在目前的分布式AI计算领域下面更受欢迎。

### 分布式训练策略



## 分布式训练开源工具

### Tensorflow

分布式训练策略：

- 可配置加速设备(GPUs)、集合通信方式(Ring、NCCL、Auto)

![image-20200519113510811](assets/image-20200519113510811.png)

同步、异步

### Pytorch

DataParallel：单进程，多线程，仅适用于单机多卡模式，数据并行

DistributedDataParallel：适用于单机/多机多卡模式，数据并行和模型并行

支持的通信后端：

- Gloo
- MPI
- NCCL

### Kubeflow

TF-Job、Pytorch-Job

tf-operator中分布式训练，是采用的同步还是异步的方式？

定义了三个组件：

master：每个job必须有一个master。 master将协调workers之间的训练操作执行。

worker：一个job可以有0到N名workers。 每个worker进程都运行相同的model，为PS（Parameter Server）提供处理参数。

PS：一个job可以有0到N个Parameter Server。 Parameter Server可以跨多台计算机扩展model。

https://www.tensorflow.org/deploy/distributed



### Horovod

- 大规模图像识别分布式训练优化实战探讨

https://mooc.yanxishe.com/open/course/751

https://www.infoq.cn/article/J4ry_9bsfbcNkv6dfuqC

![512-GPU Benchmark](assets/38965607-bf5c46ca-4332-11e8-895a-b9c137e86013.png)

### BytePS

BytePS是一个高性能通用的分布式训练框架。支持TensorFlow，Keras，PyTorch和MXNet，可以跑在TCP和RDMA（Remote Direct Memory Access，远程直接内存访问）网络上。BytePS的性能比现有的开源分布式训练框架都好很多，例如，在流行的公有云上，用相同数量的GPU，BytePS的训练速度是Horovod+NCCL的两倍。

为了证明，我们测试两个模型：VGG16（通信敏感）和Resnet50（计算敏感），两个模型都是用fp32训练。[
](https://github.com/NVIDIA/nccl)我们使用Tesla V100 16GB GPU，并且设置每个GPU的batch size为64。训练机器是云上的虚拟机，每台机器8个GPU，并且开着NVLink。机器之间用20Gbps的TCP/IP网络互连。

BytePS的性能比Horovod+NCCL在Resnet50上好44%，在VGG16上好100%。

![img](assets/403326-20190702145927745-801341903.png) 

**BytePS的性能为什么可以比Horovod好这么多？**

一个主要的原因是，**BytePS弃用了MPI，基于云和共享集群设计**。 

MPI产生于HPC，适用于同质硬件构建的一个集群，以及跑单个任务。但是，云（或者大量共享集群）就不一样了。

这让我们重新思考最好的通信策略。简而言之，**BytePS只在机器内部使用NCCL，而重新实现了机器之间的通信**。 

**BytePS还集成了很多加速技术**，如分层策略，pipelining，张量分区，NUMA-aware本地通信，基于优先级的调度等等。

BytePS的局限性

BytePS目前不支持纯的CPU训练。以下特性还没支持：

稀疏模型训练。

异步训练。

容错。

Straggler-mitigation。

 

### ray

https://www.infoq.cn/article/distributed-framework-for-AI-applications-ray

### dask



### ElasticDL：弹性分布式深度学习系统

蚂蚁金服2019年9月开源。



### Rapids

### TensorRT

### apex

Amp: Automatic Mixed Precision

是什么？加速的原理是什么？如何使用？加速的效果如何？

英伟达维护的在Pytoch中进行流水线混合精度和分布式训练的工具。仅需修改3行代码，即可利用apex.amp进行混合精度训练。

### 混合精度



## AI平台分布式训练解决方案

- 基于Kubeflow TFJob，在K8S集群上运行分布式或非分布式的Tensorflow任务
  - 可灵活配置CPU、GPU设备类型与数量
  - 可灵活配置分布式集群的规模
  - 相对固定的分布式策略 (PS)
- 用户自己在代码中控制
  - 深度学习框架内置的分布式策略，
  - 单机多卡提交简单
  - 多级多卡需在各个节点提交分布式训练任务
  - 资源分配问题
  - CPU分布式如何
- Horovod、BytePS等

### ModelArts高性能分布式训练

https://support.huaweicloud.com/productdesc-modelarts/modelarts_01_0014.html

- 自动混合精度训练（充分发挥硬件计算能力）
- 动态超参调整技术（动态 batch size、image size、momentum 等）
- 模型梯度的自动融合、拆分
- 基于BP bubble自适应的计算，通信算子调度优化
- 分布式高性能通信库（nstack、HCCL）
- 分布式数据-模型混合并行
- 训练数据压缩、多级缓存

### 阿里云

https://help.aliyun.com/document_detail/52692.html

### Azure 上深度学习模型的分布式训练

![分布式深度学习的体系结构](assets/distributed_dl_architecture.png)

https://docs.microsoft.com/zh-cn/azure/architecture/reference-architectures/ai/training-deep-learning



### 腾讯

https://cloud.tencent.com/edu/learning/course-1578-11004



### Lambda平台分布式训练

疑问：

1. ps、worker的cpu、内存资源配置目前是后台定死的，能否开放给用户自定义？
2. 要在仓库中把xndocker加到项目中，否则没有权限拉代码。可能代码安全问题，有无其它解决方案，比如用户上传文件？
3. 模型训练数据读取、模型文件存储的流程是怎样的？
4. worker节点读取训练数据IO效率如何？ -- 可以使用SSD
5. 对Pytorch、Caffee等深度框架的支持计划
6. 预估时长 控制训练时间的原理，超过设置时长会怎么样？--目前该参数没有起作用
7. 是否支持模型训练任务的定期启动、上游作业触发启动？ -- 暂不支持，需KuAI实现



1. 流水线Pipeline模型CICD

   

==方案做成PPT，作为讨论的基础==

基于Arena进行分布式模型训练任务的提交和管理。

底层资源、环境管理、任务调度和GPU调度分配



## 训练加速

### 混合精度训练

### large batch训练

### 梯度压缩

rapids 英伟达官方加速包







参考链接：

https://github.com/bytedance/byteps