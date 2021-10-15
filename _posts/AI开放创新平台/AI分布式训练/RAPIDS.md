### 调研要点

1. Rapids是什么，是用来解决什么问题的？

2. Rapids的加速效果如何？
   - 对数据预处理的加速效果
   - 对XGB模型训练的加速效果
   - 对TF模型训练的加速效果
   - 对Pytorch模型训练的加速效果

3. 其它平台是如何集成Rapids加速技术的？

4. KuAI平台如何集成Rapids加速技术？用户如何便捷地使用？
5. 如何量化集成Rapids加速技术后为平台用户创造的价值？



使用RAPIDS加速库，加速数据科学和机器学习任务，提高计算资源的使用效率。

RAPIDS，全称Real-time Acceleration Platform for Integrated Data Science，是NVIDIA针对数据科学和机器学习推出的GPU加速库。



RAPIDS的新库将提供类似于Scikit Learn和Pandas的 Python 接口



为什么GPU加速如今变得越来越重要？这种转变的两个主要驱动因素是：

\1. 世界每年的数据量都在翻倍。

\2. 由于量子领域的限制，摩尔定律即将结束。



RAPIDS如何将数据分析速度提高到原来的50倍？

#### 如何使用

[07_Introduction_to_XGBoost](https://github.com/rapidsai/notebooks-contrib/blob/branch-0.14/getting_started_notebooks/intro_tutorials/07_Introduction_to_XGBoost.ipynb)

[08_Introduction_to_Dask_XGBoost](https://github.com/rapidsai/notebooks-contrib/blob/branch-0.14/getting_started_notebooks/intro_tutorials/08_Introduction_to_Dask_XGBoost.ipynb)

[cuml_benchmarks](https://github.com/rapidsai/notebooks-contrib/blob/branch-0.14/intermediate_notebooks/benchmarks/cuml_benchmarks.ipynb)

to extensively benchmark all of the single GPU cuML algorithms against their skLearn counterparts, while also providing the ability to find and verify upper bounds. 

[GTC_tutorial_instructor](https://github.com/rapidsai/notebooks-contrib/blob/branch-0.14/conference_notebooks/GTC_SJ_2019/GTC_tutorial_instructor.ipynb)

hands on RAPIDS tutorial presented at San Jose's GTC 2019. It contains all the demonstrated solutions.

[Part 2.2 Train XGBoost & MLP](https://github.com/rapidsai/notebooks-contrib/blob/branch-0.14/conference_notebooks/KDD_2019/plasticc/Part_2-2_Train_XGBoost_&_MLP.ipynb)

shows the RAPIDS speedup of the the RAPIDS.ai team's model that placed 8/1094 in the PLAsTiCC Astronomical Classification competition.

https://medium.com/rapids-ai/accelerating-deep-learning-recommender-systems-by-15x-using-rapids-fastai-and-pytorch-b50b4d8568d1





#### 评估GPU对于XGBoost, LightGBM, Catboost算法的加速效果

https://github.com/RAMitchell/GBM-Benchmarks



平台定位

现状

指标

产品架构

技术架构

困难挑战

发展规划

演示

