Horovod是Uber 开源的一个面向Tensorflow、Keras、Pytorch和MXNet的分布式深度学习模型训练框架，旨在使分布式深度学习更快速，更易于使用。

单GPU的模型训练脚本很容易扩展到多GPU卡的并行训练。需解决两方面的问题：

- 尽可能减少代码的修改，并易于启动分布式训练任务
- 尽可能高的分布式训练扩展效率

Uses advanced algorithms & can leverage features of high-performance networks (RDMA, GPUDirect).



#### Ring-Allreduce

![image-20200806085805889](assets/image-20200806085805889.png)

Patarasuk, P., & Yuan, X. (2009). Bandwidth optimal all-reduce algorithms for clusters of workstations. Journal of Parallel and Distributed Computing, 69(2), 117-124. doi:10.1016/j.jpdc.2008.09.002

####  Hierarchical Algorithms

 $ HOROVOD_HIERARCHICAL_ALLREDUCE=1 horovodrun ... $ HOROVOD_HIERARCHICAL_ALLGATHER=1 horovodrun ... ● Contributed by NVIDIA & Amazon ● First allreduce locally, then allreduce across nodes in parallel ○ Each worker responsible for a different chunk of the buffer ● Speeds up training for very large cluster setups ○ Homogenous nodes (same # GPUs) ○ Many GPUs per node

![image-20200806091816176](assets/image-20200806091816176.png)

![image-20200806091833782](assets/image-20200806091833782.png)

#### Adaptive Summation

https://horovod.readthedocs.io/en/latest/adasum_user_guide_include.html

将DNN模型训练拓展到多GPU时总是出现收敛退化问题。这是因为使用更大的batch size后，梯度被平均，每个example的学习率就更小了。

为了解决这个问题，通常会将学习率成倍扩大，但又会导致模型参数发散问题。

**AdaSum是如何解决这两个相互矛盾的问题的呢？**

Adaptive Summation或AdaSum是一种新颖的算法，旨在提供深度学习模型数据并行分布式训练速度。训练加速有以下几种方式：

- 在一些情况下在取得相同精度的情况下减少训练step数
- 允许扩展到更多的训练worker而无需调整学习率，且保障收敛的稳定性
- AdaSum能够与Horovod、Pytorch/Tensorflow一起使用

| 几乎平行                                                     | 垂直                                                         | 夹角                                                         |
| ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| ![_images/abc4d31f19a315321553564e2225615b.png](assets/abc4d31f19a315321553564e2225615b.png) | ![_images/173cffdbdc89620287996ac28ca4a9ae.png](assets/173cffdbdc89620287996ac28ca4a9ae.png) | ![_images/d9b318cc2d8c16fe4ade2fa73ad83ec6.png](assets/d9b318cc2d8c16fe4ade2fa73ad83ec6.png) |
|                                                              |                                                              | ![_images/afa201b07a16fb29829dd8390aa0cc07.png](assets/afa201b07a16fb29829dd8390aa0cc07.png) |



平均梯度

平均delta，那么每个worker可以采用自己的学习率？



#### Horovod Stack

![image-20200806090933676](assets/image-20200806090933676.png)

#### 学习率调整

Recommend linear scaling of learning rate: 

-  LR_N = LR_1 * N
- Smooth warm-up for the first K epochs

```python
opt = tf.train.MomentumOptimizer(lr=0.01 * hvd.size())
opt = hvd.DistributedOptimizer(opt)
```

为什么需要调整，理论依据是什么？

- Facebook paper: ○ Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour, link: arxiv.org/abs/1706.02677

- Yang You, Igor Gitman, Boris Ginsburg in paper “Large Batch Training of Convolutional Networks” demonstrated scaling to batch of 32K examples (arxiv.org/abs/1708.03888) 

  Use per-layer adaptive learning rate scaling

- Google published a paper “Don't Decay the Learning Rate, Increase the Batch Size” (arxiv.org/abs/1711.00489) arguing that typical learning rate decay can be replaced with an increase of the batch size

#### 数据获取方式

Random sampling may cause some records to be read multiple times in a single epoch, while others not read at all

In practice, both approaches typically yield same results

#####  Partitioning

Shuffle the dataset ● Partition records among workers ● Train by sequentially reading the partition ● After epoch is done, reshuffle and partition again

注意：make sure that all partitions contain the same number of batches, otherwise the training will reach deadlock

![image-20200806091602814](assets/image-20200806091602814.png)

##### Random Sampling

Shuffle the dataset ● Train by randomly reading data from whole dataset ● After epoch is done, reshuffle

![image-20200806091641491](assets/image-20200806091641491.png)

#### Tensor Fusion

 $ HOROVOD_FUSION_THRESHOLD=67108864 HOROVOD_CYCLE_TIME=5 horovodrun ... 

● Batch tensors together during allreduce 

● Fusion Threshold: size of batching buffer (in bytes) 

● Cycle Time: wait time between sending batches (in milliseconds)





#### Auto Tuning with Bayesian Optimization

Use HOROVOD_AUTOTUNE=1 to find the best Horovod parameters

![image-20200806092009349](assets/image-20200806092009349.png)

#### Gradient Compression

FP16 allreduce 

○ hvd.DistributedOptimizer(..., compression=hvd.Compression.fp16) 

○ Reduces arithmetic computation on GPU 

○ Reduces network utilization 

● Not auto-selected by Auto-tuning since it may affect model convergence 

● More techniques coming - contribution welcome!



#### [Horovod Timeline](https://github.com/horovod/horovod#id16)

https://github.com/horovod/horovod/blob/master/docs/timeline.rst

与Tensorflow的Profile的区别与联系是什么？适用场景有什么区别？



