## VCR Leaderboard

### 视觉常识推理（Visual Commonsense Reasoning，VCR）进展

#### VCR简介

视觉理解远远超出了对象识别(如图像分类、目标检测等)范围。瞥一眼图像，我们可以毫不费力地想象超出像素范围的世界：例如，我们可以推断人们的行为、目标和精神状态。尽管这项任务对人类来说很容易，但对于当今的视觉系统而言却是极为困难的，需要对世界有更高层次的认知和常识性推理。

视觉常识推理是指，给定有关图像的具有挑战性的问题，机器必须正确回答，且能够提供合理的理由来证明其回答。

#### VCR任务描述

VCR有两个不同的子任务：

问题解答（Question Answering，Q-> A）：在此设置中，向模型提供一个问题，模型须从四个选项中选择最佳答案， 四个选项中只有一个是正确的。
答案合理性（Answer Justification，QA-> R）：在此设置中，向模型提供一个问题以及正确的答案，模型须从四个选项中选择最佳理由来证明其合理性。

将这两个部分与Q-> AR度量指标结合起来，即，只有模型能够正确回答并选择正确的理由，才判定为正确回答问题。 根据准确性（accuracy，％）指标来评估模型。

任务示例如下所示：

![img](assets/VCR-0000000216-581da9d9_ccHlrxk.jpg)

#### VCR Learderboard

leaderboard地址：https://visualcommonsense.com/leaderboard/

从leaderboard上65个模型的评估指标来看，准确度从2018年11月的17.2%稳步提升到了2021年5月的71.4%，但离人类的评测准确率85.0%仍有较大差距。



![image-20210527093224678](assets/image-20210527093224678.png)

#### VCR相关数据集

[VCR](https://paperswithcode.com/dataset/vcr)：https://paperswithcode.com/dataset/vcr
[COCO](https://paperswithcode.com/dataset/coco)：https://paperswithcode.com/dataset/coco
[Visual Question Answering](https://paperswithcode.com/dataset/visual-question-answering)：https://paperswithcode.com/dataset/visual-question-answering
[SNLI](https://paperswithcode.com/dataset/snli)：https://paperswithcode.com/dataset/snli
[BookCorpus](https://paperswithcode.com/dataset/bookcorpus)：https://paperswithcode.com/dataset/bookcorpus
[TVQA](https://paperswithcode.com/dataset/tvqa)：https://paperswithcode.com/dataset/tvqa
[TGIF-QA](https://paperswithcode.com/dataset/tgif-qa)：https://paperswithcode.com/dataset/tgif-qa

