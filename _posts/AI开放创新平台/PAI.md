## [PAI-DLC云原生深度学习训练平台](https://help.aliyun.com/document_detail/165137.html)

PAI-DLC（Deep Learning Containers）是基于阿里巴巴容器服务ACK（Alibaba Cloud Container Service for Kubernetes）的深度学习训练平台，提供灵活、稳定、易用和极致性能的深度学习训练环境。

PAI-DLC融合了PAI在深度学习方面的框架和网络优化技术，实现了近线性扩展的分布式计算能力。128卡的并行计算加速比达到了100以上。在千万图像数据集、数十万分类场景下，训练性能是开源框架的8倍以上。针对互联网行业的搜索、推荐、广告和信息流等场景，PAI-DLC支持千亿样本、百亿特征， 数千节点并行训练的能力，训练性能是开源框架的5倍以上。

### 架构设计

![img](assets/p120791.png)

<center>PAI-DLC架构图<center/>

- 深度学习容器集群管理
- 在容器集群基于2中方式进行训练任务的管理

### 训练任务管理

支持两种训练任务管理方式。

- PAI-DLC Dashboard可视化界面：仅支持管理官方公共镜像的TensorFlow类型任务
- Arena命令行工具：管理Tensorflow、Pytorch等多种类型的任务

#### 基于Arena命令行工具管理训练任务

1. 本地安装Arena命令行工具

2. 在本地$HOME/.kube/config中配置ACK集群的Config信息，远程向ACK集群提交任务

3. 任务提交
   
   - 单机任务
     
     ```sh
     arena submit tf \
     --name=pai-deeplearning-test-oss \
     --image=registry.cn-shanghai.aliyuncs.com/pai-dlc/pai-tensorflow-training:1.12-cpu-py2 \
     --data=pai-deeplearning-oss:/training_dir/ \ ## 将ACK集群创建的PVC(pai-deeplearning-oss,存储训练数据和代码)挂载到训练Pod的/training_dir目录
     "python /training_dir/code/main.py --max_steps=10000 --data_dir=/training_dir/data/"  ## Pod执行的命令。
     ```
     
     训练数据和代码、训练输出均存储于oss中。
   
   - 分布式任务
     
     ```sh
     arena submit tf \
     --name=pai-deeplearning-dist-test-nas \
     --workers=2 \  ## 采用默认的硬件资源配置
     --worker-image=registry.cn-shanghai.aliyuncs.com/pai-dlc/pai-tensorflow-training:1.12-cpu-py2 \
     --ps=1 \
     --ps-image=registry.cn-shanghai.aliyuncs.com/pai-dlc/pai-tensorflow-training:1.12-cpu-py2 \
     --data=pai-deeplearning-nas:/training_dir/ \
     "python /training_dir/code/dist-main.py --max_steps=10000 --data_dir=/training_dir/data/"
     ```
   
   - GPU分布式任务
     
     ```sh
     arena submit tf \
     --name=pai-deeplearning-gpu-dist-test-oss \
     --gpus=1 \  ## 单个Worker的GPU卡数。该参数取值(gpus*workers??)不能大于单个ACK GPU节点的最大卡数。
     --workers=2 \
     --worker-image=registry.cn-shanghai.aliyuncs.com/pai-dlc/pai-tensorflow-training:1.12-gpu-py2 \
     --ps=1 \
     --ps-image=registry.cn-shanghai.aliyuncs.com/pai-dlc/pai-tensorflow-training:1.12-cpu-py2 \
     --data=pai-deeplearning-nas:/training_dir/ \
     "python /training_dir/code/dist-main.py --max_steps=10000 --data_dir=/training_dir/data/"
     ```

   ==为什么支持分别配置ps和worker的镜像？是否要求两者的镜像是否必须一样？是在什么场景下需要配不同的镜像？==

   资源配置校验：gpus*workers不大于当前可用GPU卡数；CPU、内存资源配置的校验类似，应考虑当前可用资源是否满足该任务各节点所需的资源总量。-- gang schedule

   用户进行ps、chief、worker的配置时可能存在与自己代码所需配置不匹配的情况。

#### 基于可视化界面方式管理训练任务

**配置训练任务基本信息**

- 仅支持管理官方公共镜像的TensorFlow类型任务。

- 兼容单机和分布式训练，(要求训练代码本身能够单机、分布式运行)

- 用户配置ps、worker的数量，==如何确保与用户代码中分布式策略所需的节点类型一致呢？==

![image-20200706091836191](assets/image-20200706091836191.png)

**配置执行任务的实例数量**

- 如果执行单机任务，可以默认使用**Worker**。

- 如果执行分布式任务，可以单击**Worker**后的**添加任务类型**，选择**PS**, PS类型节点不能使用GPU。

- **PS**和**Worker**的镜像需要保持一致（TensorFlow版本和Python版本需要保持一致，CPU和GPU资源可以不同）

- 配置**CPU（核数）**、**内存**及**GPU（卡数）**, **GPU（卡数）==* worker数量==**不能大于ACK集群的GPU卡数

![img](assets/p127178.png)

**配置代码存储位置和执行命令**

- 如果代码存储在仓库，则选中**代码仓库**，并配置**仓库地址**和**分支**。由于PAI-DLC会将代码下载至工作路径/workspace，所以需要用户有代码仓库的访问权限，从git仓库根据用户填写的用户名/密码拉取训练代码，不需要像lambda一样在git仓库中添加xndoker用户。
- 如果代码存储在ACK集群挂载的存储卷，则选中**云存储挂载**。同时，在**选择存储卷声明**列表中，选择ACK集群挂载的存储卷。

![image-20200706092637164](assets/image-20200706092637164.png)

- 训练日志路径只是为了传递给训练监控的Tensorboard。==重复配置，也不能与代码中的日志输出路径进行校验。==

**配置可选参数**

训练数据、训练好的模型等，存储在什么地方？

- **环境变量**：以键值对方式配置的环境变量，可以作为参数在代码中引用。
- **存储配置**：如果将训练数据存储在ACK集群挂载的存储卷中，可以将读取数据的逻辑写到代码中。 为了提高代码灵活性，PAI-DLC Dashboard支持在页面绑定ACK集群挂载的存储卷，**将训练数据存储地址作为参数，传入任务执行的入口函数**。

#### **任务列表**

查看任务详细信息

![任务列表](assets/p127182.png)

### 产品优势

- 支持数据并行、模型并行及混合并行的分布式方案。
- 支持添加已有的ACK集群。
- 兼容社区Kubernetes接口，可以使用已有的镜像文件提交训练。
- 在ACK内部署的训练管理控制台PAI-DLC Dashboard，支持通过可视化方式提交任务及监控任务进度。
- 支持通过Arena（容器团队基于Kubernetes环境开发的一个适配AI的命令行工具）和Kubectl（Kubernetes集群的命令行工具）等方式提交、管理及查看任务。
- 支持实时查看集群内GPU资源利用率，您可以更好地规划训练任务。

![分布式框架](assets/p120797.png)

- **GPU共享调度**
  
  在部分场景下，单个任务并不能完全使用整块GPU设备的计算和存储资源，通过GPU共享调度框架实现多个容器运行在同一个GPU设备上
  
  运行在同一个GPU上的多个容器能够按照自己申请的资源使用量运行，避免因为其资源用量超标影响同一个GPU上的其他容器的正常工作
  
  Nvidia vGPU、MPS，和vCUDA方案，都为更小颗粒度的使用GPU提供了可能。
  
  阿里云开发了昊天cGPU方案。共享GPU（昊天cGPU方案）通过自主研发的宿主机内核驱动， 实现对Nvidia GPU的底层nv驱动更有效的利用。共享GPU功能如下：
  
  - 更加开放：适配开源标准的Kubernetes和Nvidia Docker方案。
  - 更加简单：优秀的用户体验。AI应用无需重编译，无需构建新的容器镜像进行cuda库替换。
  - 更加稳定：针对Nvidia设备的底层操作更加稳定和收敛，而CUDA层的API变化多端，同时一些Cudnn非开放的API也不容易捕获。
  - 完整隔离：同时支持GPU的显存和算力隔离。