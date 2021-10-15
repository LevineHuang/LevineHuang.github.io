### 产品介绍

1. 逻辑实现

   1. UCloud AI Train分布式训练采用Parameter Server和Worker Server混部的方法，所有计算节点均由GPU物理云主机组成。PS 仅使用CPU进行计算，Worker Server则同时使用GPU和CPU进行计算，PS 和 Worker的比例为1:1

   2. 训练结构

      ![image-20200619153635034](assets/image-20200619153635034.png)

   3. UAI Train平台支持Tensorflow和MXNet框架的分布式训练

      1. Tensorflow分布式训练
         1. 使用estimator接口
         2. 使用tf.train.Server接口
      2. MXNet分布式训练

2. 用户使用

   1. 上传训练数据
   2. 打包镜像
   3. 创建Train训练任务
   4. 获取训练结果

### 优缺点

1. 优点
   1. 性能较强：支持1机4卡P40节点
   2. 支持自持自动配置Tensorflow和MXNet分布式训练集群，用户可一键发起分布式训练
   3. 操作简单
   4. 并支持GPU资源的按需租售服务，同时该平台上还可执行多机多卡的分布式训练任务
2. 缺点
   1. UAI-Train仅支持UFS作为数据的存储

### 个人疑惑

1. PS和Worker采用混合部署的方式部署，PS使用纯CPU计算，Worker使用GPU+CPU计算

### 产品化思考