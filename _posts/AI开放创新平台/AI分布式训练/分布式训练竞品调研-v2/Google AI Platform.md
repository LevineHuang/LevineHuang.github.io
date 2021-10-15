### 产品介绍

1. AI Platform：您可以使用 AI Platform 大规模训练机器学习模型、在云端托管经过训练的模型，以及使用模型预测新数据。

2. 大规模训练

   1. 使用TF-CONFIG获取分布式训练详细信息

      1. 运行训练作业时，AI Platform Training 会在作业中的每个虚拟机实例上设置一个名为 `TF_CONFIG` 的环境变量。在每个虚拟机上运行的训练代码可以使用 `TF_CONFIG` 环境变量访问训练作业的详细信息及其运行的虚拟机角色。

      2. TF-CONFIG格式（https://cloud.google.com/ai-platform/training/docs/distributed-training-details）

         1. AI Platform Training 在每个训练作业的每个虚拟机上设置 `TF_CONFIG` 环境变量，以满足 [TensorFlow 对分布式训练要求的规范](https://www.tensorflow.org/guide/distributed_training#setting_up_tf_config_environment_variable)。然而，AI Platform Training 还在 `TF_CONFIG` 环境变量中设置超出 TensorFlow 要求的其他字段。
         2. ![image-20200623105340642](assets/image-20200623105340642.png)
         3. 对于[自定义容器训练作业](https://cloud.google.com/ai-platform/training/docs/containers-overview)，AI Platform Training 设置了一个名为 `CLUSTER_SPEC` 的其他环境变量，其格式与 `TF_CONFIG` 类似，但有几个重要区别。详细了解 [`CLUSTER_SPEC` 环境变量](https://cloud.google.com/ai-platform/training/docs/distributed-training-containers#about-cluster-spec)。

      3. TF-CONFIG使用示例

         1. ![image-20200623105617306](assets/image-20200623105617306.png)

         2. ==chief与master配置==

            ![image-20200623105836234](assets/image-20200623105836234.png)

      4. 何时使用TF-CONFIG

         1. 仅在 TensorFlow 的分布策略和 AI Platform Training 的标准超参数调节工作流程都不适用于您的作业的情况下，才能访问 `TF_CONFIG` 环境变量。(?)

         2. 如要使用 TensorFlow 执行分布式训练，请使用 [`tf.distribute.Strategy` API](https://www.tensorflow.org/guide/distributed_training)。我们尤其建议您将 Keras API 与 [`MultiWorkerMirroredStrategy`](https://www.tensorflow.org/guide/distributed_training#multiworkermirroredstrategy) 结合使用，或者，如果您[为作业指定参数服务器](https://cloud.google.com/ai-platform/training/docs/machine-types)，那么将 Keras API 与 [`ParameterServerStrategy`](https://www.tensorflow.org/guide/distributed_training#parameterserverstrategy) 结合使用。不过请注意，TensorFlow 目前仅为这些策略提供实验性支持。

            这些分布策略使用 `TF_CONFIG` 环境变量为训练作业中的每个虚拟机分配角色，并促进虚拟机之间的通信。您无需直接在训练代码中访问 `TF_CONFIG` 环境变量，因为 TensorFlow 会为您处理。

            如果要自定义运行训练作业的不同虚拟机的行为方式，仅需直接解析 `TF_CONFIG` 环境变量

3. 使用容器进行分布式训练https://cloud.google.com/ai-platform/training/docs/using-containers#distributed_training_with_custom_containers

   1. 借助自定义容器，您可以使用任何支持分布的机器学习框架进行分布式训练。虽然此处使用的术语是以 TensorFlow 的分布式模型为基础，但您可以使用其他任何具有类似分布式结构的机器学习框架。例如，[MXNet 中的分布式训练](https://mxnet.apache.org/api/faq/distributed_training)使用调度器、工作器和服务器。这与 AI Platform Training 自定义容器的分布式训练结构相对应；后者使用主实例、工作器和参数服务器
   2. 训练集群的结构
      1. 如果您使用 AI Platform Training 运行分布式训练作业，则需要在训练集群中指定多个机器（节点）。训练服务会为您指定的机器类型分配资源。给定节点上正在运行的作业称为副本。在分布式训练中，系统会根据分布式 TensorFlow 模型，为训练集群中的每个副本分配一个角色或任务：
         - **主实例工作器**：您只能将一个副本指定为主实例工作器（也称为[主工作器](https://cloud.google.com/ai-platform/training/docs/distributed-training-details#chief-versus-master)）。这项任务可管理其他任务，并报告作业的整体状态。
         - **工作器**：您可以将一个或多个副本指定为工作器。这些副本执行您在作业配置中为它们指定的工作。
         - **参数服务器**：可以将一个或多个副本指定为参数服务器。这些副本会存储模型参数，并协调工作器之间的共享模型状态。
         - **评估程序**：您可以将一个或多个副本指定为评估器。这些副本可用于评估您的模型。如果您使用的是 TensorFlow，请注意 TensorFlow 通常要求您只能使用一个评估器。
      2. API映射（？）：您可以为训练集群中的机器分配四种不同角色，这些角色对应于您可以在 [`TrainingInput`](https://cloud.google.com/ai-platform/training/docs/reference/rest/v1/projects.jobs#traininginput)（表示训练作业的输入参数）中指定的四个字段

4. 训练模型具体流程

   1. 概要步骤

      1. 创建 Python 模型文件
         1. 添加代码，以从 Cloud Storage 下载您的数据供 AI Platform Training 使用
         2. 添加代码，以在 AI Platform Training 完成模型训练后，将模型导出并保存到 Cloud Storage
      2. 准备训练应用软件包
      3. 提交训练作业

   2. 具体进行（使用XGBoost进行训练）

      1. 准备工作

         1. 设置GCP项目

            1. ![image-20200623112619331](assets/image-20200623112619331.png)
            2. 设置环境
               1. 支持macOS本地设置环境，或者在 Cloud Shell 的远程环境中设置环境（Cloud Shell 显示在 **CLOUD SHELL** 标签页面上，可在 macOS、Linux 和 Windows 系统中使用。Cloud Shell 可帮助您快速体验 AI Platform Training，但不适用于持续性的开发工作）
               2. ![image-20200623113000835](assets/image-20200623113000835.png)

         2. 安装框架

            ![image-20200623113123915](assets/image-20200623113123915.png)

         3. 设置Cloud Storage存储分区![image-20200623113344542](assets/image-20200623113344542.png)

         4. 创建Python模型文件

            1. 导包设置

            2. 从Cloud Storage下载数据![image-20200623113537932](assets/image-20200623113537932.png)

            3. 添加模型代码

               您可以利用模型训练代码，执行一些基本步骤：

               - 定义和加载数据
               - 将分类特征转换为数字特征
               - 使用 scikit-learn 流水线提取数字特征
               - 将模型导出并保存到 Cloud Storage：如果您要使用模型文件请求通过 AI Platform Prediction 进行在线预测，请确保[将模型文件命名为 `model.pkl`、`model.joblib` 或 `model.bst`](https://cloud.google.com/ai-platform/prediction/docs/exporting-for-prediction#booster)。

            4. 创建训练应用软件包![image-20200623113941138](assets/image-20200623113941138.png)

            5. 提交训练作业

               1. 使用 [`gcloud ai-platform jobs submit training`](https://cloud.google.com/sdk/gcloud/reference/ai-platform/jobs/submit/training) 提交训练作业

               2. 指定训练作业参数https://cloud.google.com/ai-platform/training/docs/training-xgboost#specify_training_job_parameters

                  ![image-20200623114244666](assets/image-20200623114244666.png)

            6. 查看训练日志（可选）<img src="assets/image-20200623114400802.png" alt="image-20200623114400802" style="zoom:200%;" />

   3. 具体进行（使用Tensorflow estimator进行训练和预测）

      1. 设置并测试云环境
      2. 下载代码
      3. 在本地开发和验证训练应用
         1. 在云端运行训练应用之前，请先在本地运行。 本地环境提供高效的开发和验证工作流，让您可以快速迭代。在本地调试应用时，您也不必为云资源付费。
         2. 获取训练数据
         3. 安装依赖项
         4. 运行本地训练作业
         5. 以分布式模式运行本地训练作业![image-20200623125117162](assets/image-20200623125117162.png)
      4. 设置云存储分区
      5. 在云端运行单实例训练作业![image-20200623125358414](assets/image-20200623125358414.png)
      6. 在云端运行分布式训练https://cloud.google.com/ai-platform/docs/getting-started-tensorflow-estimator#cloud-train-dist![image-20200623125524912](assets/image-20200623125524912.png)
         1. 检查日志
         2. 超参数调节
      7. 部署模型进行预测

   4. 在云端使用GPU训练模型https://cloud.google.com/ai-platform/training/docs/using-gpus#adjusting_training_code_to_utilize_gpus

### 个人总结

谷歌云AI平台包含独立的训练模块文档，虽然模型训练只是AI全流程中的一环，但模型训练中是全流程的核心环节，其中包含众多知识点。AI Platform Training 将 TensorFlow、scikit-learn、XGBoost 和自定义容器的强大功能和灵活性带到了云端，让我们可以借助 Google Cloud 的资源，使用 AI Platform Training 来训练机器学习模型。谷歌AI platform training目录结构如下：![image-20200623131230965](assets/image-20200623131230965.png)![image-20200623131303614](assets/image-20200623131303614.png)

![image-20200623131405357](assets/image-20200623131405357.png)![image-20200623131423507](assets/image-20200623131423507.png)



