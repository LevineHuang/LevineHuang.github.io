![image-20200726114324907](/Users/levine/Library/Application Support/typora-user-images/image-20200726114324907.png)



![image-20200726114507246](/Users/levine/Library/Application Support/typora-user-images/image-20200726114507246.png)



![image-20200726114556444](/Users/levine/Library/Application Support/typora-user-images/image-20200726114556444.png)



![image-20200726114659707](/Users/levine/Library/Application Support/typora-user-images/image-20200726114659707.png)



![image-20200726114829335](assets/image-20200726114829335.png)



![image-20200726114944894](assets/image-20200726114944894.png)



![image-20200726115046856](assets/image-20200726115046856.png)



![image-20200726115126306](assets/image-20200726115126306.png)



![image-20200726115224364](assets/image-20200726115224364.png)



![image-20200726115350898](assets/image-20200726115350898.png)



![image-20200726115535034](assets/image-20200726115535034.png)

![image-20200726115654616](assets/image-20200726115654616.png)



超级定点造成了哪些影响？再对应分析解决方法

![image-20200726115945934](assets/image-20200726115945934.png)



![image-20200726120029766](assets/image-20200726120029766.png)



![image-20200726120145627](assets/image-20200726120145627.png)



![image-20200726120336454](assets/image-20200726120336454.png)



![image-20200726120423277](assets/image-20200726120423277.png)



易用性：端到端的完成学习

高性能：

生态：三驾马车





总结：mindspore相对于tensorflow而言，优势可以很容易实现高阶微分，可以实现自动并行。



路飞: 去年有尝试angel，扩展性还不错，但是会有经常的gc情况，导致性能不稳定，现在有改进么，听起来是把tensorflow集成进去了作为运行时了？分布式之后模型准确率如auc相对于之前有下降吗？

目前开源已经是3.0版本了，更新了很多feature，也解决了很多不稳定的问题，欢迎试用。DL-PS on angel c++模式是集成通用的一些框架作为运行时，分布式实现之后准确率的问题主要是看算法层面，需要进行一些超参优化，但是看结果上看基本上跟单机结果没有什么不同





拎牛克斯: angel性能一般，主要还是jvm副作用太大 训练引擎内核必须是cpp rust这样的语言

对于矩阵相乘进行性能优化，可以采用包括使用SIMD指令、多线程和Cache访问优化等方法。在不同的平台上，业界早已经有了比较成熟的高效矩阵相乘的实现，例如MKL，OpenBLAS，clBLAS，cuBLAS等。从性能的角度看，目前JVM上还没有与以上这些相媲美的实现。所以，一种玩法是通过JNI调用这些native的库。Angel数学库支持用Blas库来加速稠密矩阵乘法，当然，Angel没有直接通过JNI来调用Blas相关接口，而是使用了netlib封装。默认情况下，netlib会首先尝试加载计算节点上的Blas本地动态链接库，如果加载失败，则会退回到java版本的实现。



