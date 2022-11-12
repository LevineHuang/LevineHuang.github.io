### Notebook训练的模型如何进行版本管理、代码溯源？

#### 保存模型

模型只有保存为特定版本后，才可以执行检验，校验通过后可以将其发布到模型仓库。

要保存的模型文件需存储在/home/work/PretrainedModel目录下。模型支持版本管理功能，在保存时可以生成新版本也可以覆盖已有的且尚未部署的模型版本，每个版本的模型都可以独立部署。在保存模型时也可以将训练模型的代码一并保存。代码支持版本管理功能。

限制：每个模型版本中保存的模型文件大小上限为1.5GB。每个代码版本中保存的文件大小上限为150M。

1. 单击Notebook页面左侧工具栏中的“生成模型版本”。
2. 在“保存模型”对话框中配置模型属性，如下所示：

<img src="https://bce.bdstatic.com/doc/ai-cloud-share/BML/image_1a4c510.png" title="" alt="image.png" data-align="center">

 生成新版本：生成一个新的模型版本，版本号由系统自动生成，若当前最高版本为Vn，则新生成版本为Vn+1。注意需要保存模型网络结构文件、参数文件以及标签文件（如：label.txt）。

- AI框架：即生成模型时使用的Paddle版本。

- 代码版本：即生成模型时使用的代码版本。
3. 单击“下一步”，选择要保存的模型文。当前项目文件为PreitraindModel目录下的文件列表。因此，要保存的模型文件需存储在/home/work/PretrainedModel目录下
   
   <img src="https://bce.bdstatic.com/doc/ai-cloud-share/BML/image_05491b4.png" title="" alt="image.png" data-align="center">

4. 单击“生成”，完成模型保存。在Notebook列表中，可在对应Notebook操作栏中的模型发布列表中查看保存的模型。
   
   ![](/Users/huanglvjun/02-Levine/LevineHuang.github.io/_posts/assets/2022-04-10-18-12-01-image.png)

如何将Notebook中开发的模型部署发布到模型仓库以及部署为在线服务呢？

#### 配置模型

在发布前需要先对已保存的模型配置相应的出入参及数据处理逻辑，从而保证后续模型可被部署。

1. 在模型发布列表中，单击已保存模型所在行的“配置”，如下所示：
   
   - 可以备注模型效果、超参的信息，方便后续查阅
   
   - 选择模型文件
   
   - 关联训练该模型的代码库版本（需提前在Notebook中保存代码版本，方可在此处直接关联）
   
   ![](/Users/huanglvjun/02-Levine/LevineHuang.github.io/_posts/assets/2022-04-10-18-28-08-image.png)

2. 配置输入参及数据预处理逻辑的脚本。
   
   - 该脚本用于将选择的模型文件发布成模型服务。
   - 用户可以通过修改PredictWrapper的preprocess和postprocess方法来实现自定义的请求预处理和预测结果后处理。
   - **当提交该脚本时，系统会根据用户选择的模型文件和脚本内容，来验证是否可以启动模型服务**，只有验证通过，才可以进行模型效果校验以及将模型发布到模型仓库。

<img title="" src="file:///Users/huanglvjun/02-Levine/LevineHuang.github.io/_posts/assets/2022-04-10-18-31-56-image.png" alt="" data-align="center">

验证通过后，可以将模型发布到模型仓库中，并自动关联模型仓库中对应的版本。

<mark>模型校验或者发布模型服务时，如何知道该模型依赖什么样的软件环境才能正常运行呢？</mark>

<img src="file:///Users/huanglvjun/02-Levine/LevineHuang.github.io/_posts/assets/2022-04-10-18-39-04-image.png" title="" alt="" data-align="center">
