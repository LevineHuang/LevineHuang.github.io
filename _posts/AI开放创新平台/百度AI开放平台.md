人工智能开放平台的搭建旨在打造从源头技术创新到产业技术创新的人工智能产业链和多方协同创新的生态环境。

# 国内外AI开放平台

## 百度AI开放平台

### 开放能力

包括对外开放提供的技术能力、行业能力、解决方案和部署方案。技术能力涵盖语音技术、图像技术、文字识别、人脸与人体识别、视频技术、AR与VR、自然语言处理、知识图谱、数据智能等领域的能力。

#### 技术能力

##### 语音技术

![image-20200307101129052](assets/image-20200307101129052.png)

##### 图像技术

![image-20200307100632680](assets/image-20200307100632680.png)

##### 文字识别

![image-20200307100656584](assets/image-20200307100656584.png)

##### 人脸与人体识别

![    ](assets/image-20200307100730105.png)

##### 视频技术

###### [视频内容分析](https://ai.baidu.com/tech/video/vca)

通过多维AI技术，对视频进行智能分析，输出视频内容的泛标签，从而提高搜索准确度和用户推荐视频的曝光量。

![image-20200307102458358](assets/image-20200307102458358.png)

应用场景：视屏内容检索、视频个性化推荐等场景。

- 视频内容检索
  
  通过视频内容分析技术，快速为视频生成热门标签，解决视频缺乏关键词无法露出的问题，提升用户检索体验。

- 视频个性化推荐
  
  通过视频内容分析技术，自动抽取视频内容标签，有效解决新视频冷启动推荐问题，实现个性化推荐，增加视频曝光。

产品架构：

![image-20200307104204651](assets/image-20200307104204651.png)

###### [视频内容审核](https://ai.baidu.com/tech/video/vcr)

对视频中的语音、文字、图像进行多维检测，及时发现涉黄、涉暴、政治敏感、广告、违禁品等风险内容，同时支持自定义视频黑库，基于视频指纹技术实现视频对比。识别准确率高，实时跟进最新政策，大幅减少人工审核。

![image-20200307102825365](assets/image-20200307102825365.png)

应用场景：

- 直播平台内容审核
  
  应用视频内容审核服务，针对直播场景，实时的对语音、文字、画面等进行内容检测和审核，实现对主播内容的有效监管，控制业务风险。

- UGC短视频审核
  
  UGC(User Generated Content，用户生成内容)短视频平台每天有大量用户上传的视频内容，通过使用视频内容审核，实现快速检测和过滤违规内容，大大减少人工审核的工作量。

产品设计：

![image-20200307104314009](assets/image-20200307104314009.png)

###### [视频封面选取](https://ai.baidu.com/tech/video/vcs)

通过对视频内容的理解，基于深度学习自动截取视频中的精彩片段或单张画面作为视频封面，提升视频的点击率和用户体验

- 封面质量分析
  
  对抽取出的若干片段或单张画面进行质量分析，挑选出清晰度高、画面优质的片段或帧，作为封面

- 封面内容相关性
  
  基于视频内容理解技术，读懂视频，输出最具代表性、内容相关性强的封面

- 封面精彩度
  
  对视频中的人脸、声音、字幕等元素，与理解的视频内容进行识别、比对，输出内容精彩的高质量封面

应用场景：

为直播平台、视频播放平台、自媒体等提供视频封面选取服务。

- 视频静态封面
  
  基于对视频内容的充分理解，输出最具代表性的优质精彩封面，便于用户快速定位目标视频，提升视觉和检索体验。

- 视频动态封面
  
  通过分析视频中的质量、精彩程度、内容相关度，提取为Webp格式的4-8秒片段作为动态封面，吸引用户眼球，提升视频点击率。

- 动态GIF缩略图、均匀间隔缩略图、等分时长缩略图

产品设计：

![image-20200307104621662](assets/image-20200307104621662.png)

###### [视频对比检索](https://ai.baidu.com/tech/video/vcc)

根据图片检索其所属源视频，输出图片中源视频中出现的时间点；同时，根据视频检索包含相同片段的视频，并输出重叠时间起止点和重复率。

应用场景：

- 以图搜影
  
  区别于文本搜影，基于指定图像，快速查询其所属哪部影视剧，以及出现的时间点，帮助用户更便捷的搜索感兴趣的影视剧，提高用户体验 

- 以影搜影
  
  基于指定短视频，快速查询其所属哪部完整影视剧，以及出现的时间片段，方便用户查询感兴趣影视剧

- 视频去重
  
  基于指定短视频，快速查询与其包含相同片段的短视频，用于视频去重，防止不同用户上传相同视频，保护版权，或规避违规视频传播

##### [增强现实(AR)](https://ar.baidu.com/home)

构建虚实互联的基础设施，变革人机交互的创新体验。例如，在泛教育领域，应用AR技术“活化”传统出版行业，联合知名出版社演绎IP故事、科普内容，以立体形象的展现激活孩子的想象力；结合3D识别跟踪等能力，为工业、医学等领域的教学带来更加高效直观的方式。在古迹复原方面，利用计算机视觉技术与AR技术的交叉融合，深度理解景区场景，基于视觉定位与增强（VPAS）系统实现环境识别与虚拟场景的覆盖、大场景物理世界的交互，可广泛应用于文化遗址的AR复建、大场景重构等。

###### [AR内容平台](https://ar.baidu.com/content#/)

AR内容制作和发布管理的一站式开放平台，帮助开发者高效制作并分发AR内容。

###### [3D肢体关键点检测跟踪](https://ai.baidu.com/tech/body/skeleton-sdk)

通过普通单目摄像头输入RGB图像，输出人体16个核心关键点的三维坐标信息，实时检测跟踪并精准估算人体三维姿态。

应用场景：

- 体育训练及康复
  
  通过摄像头捕捉追踪人体在一段时间内的姿势变化，检测人体姿态是否达到预期的角度、幅度、速度，辅助健身锻炼、体育训练、舞蹈练习、康复训练等应用

- 虚拟形象
  
  通过真人驱动，让虚拟形象具备类比真人的肢体动作，并支持与3D人脸特效、手势识别等功能结合应用，让虚拟形象更加灵活生动，可用于虚拟IP驱动、肢体驱动类游戏、远程授课或播报等场景

###### [3D物体实时精准跟踪](https://ai.baidu.com/tech/ar/tracking-sdk)

输入跟踪物体的3D模型，并设定初始识别姿态后，可快速完成3D模型注册；模型注册后即可实现模型虚拟信息与实物的精准匹配，支持日常生活、工业环境下的丰富纹理或弱纹理的三维物体实时跟踪。

应用场景：

- 新型营销工具
  
  将传统产品说明信息以AR形式立体呈现，将产品的亮点特性与产品自身及周围环境融合，实现可视化交互，可用于汽车4S店、小型家电卖场等线下零售场景，帮助销售人员更加直观地展示商品卖点，为顾客带来更具象的创新体验，提升购买决策效率和销售成单率

- 工业维修培训
  
  帮助建立工业标准化AR维修、培训方案，对设备及零部件进行3D识别跟踪，深度解构产品组成、演示工程原理，降低对一线操作人员的批量化指导成本，有效提升生产效率和操作准确率

##### [虚拟现实](https://ai.baidu.com/tech/vr)VR开放平台

VR视频、全景图片、iMAX影院和VR直播等一站式VR开发集成平台，提供从硬件拍摄、推流、分发、播放等全套VR直播解决方案，支持VR场景下的3D直播和全景直播。

###### [VR视频](https://ai.baidu.com/tech/vr)

![image-20200307134352064](assets/image-20200307134352064.png)

###### [全景图片](https://ai.baidu.com/tech/vr)

全景图片的VR渲染、标注、漫游、人机交互等， 全景图片广泛应用于旅游、房地产、展馆、教育、汽车、电商等领域。

##### 自然语言处理

![image-20200307100821053](assets/image-20200307100821053.png)

##### 知识图谱

###### [知识理解](https://ai.baidu.com/tech/cognitive)

基于知识图谱丰富的数据体系，对文本语义中实体、概念等进行深度理解解析。

- [实体标注](https://ai.baidu.com/tech/cognitive/entity_annotation)
  
  结合上下文，识别文本中的实体并将其关联到百科知识库中的唯一实体对象，同时输出实体在当前上下文最合适的上位概念，以达到对文本中的实体进行辨别的作用

- [汉语检索](https://ai.baidu.com/tech/cognitive/hanyu)
  
  融合需求识别与理解、知识推理与计算等AI认知层技术，基于百度汉语知识图谱积累的汉语字典及问答能力，提供汉语领域的知识检索服务

- [知识问答](https://ai.baidu.com/tech/kg/wenda)
  
  通过海量数据，对用户需求深层次、知识化理解，并结合知识查询、推理、计算等多种技术，精准满足用户需求。为用户提供多领域、细粒度的知识问答服务

###### [事件图谱](https://ai.baidu.com/tech/kg/event_graph)

提供不同粒度的事件图谱底层技术。

- [资讯事件判别](https://ai.baidu.com/tech/kg/event_graph/news_cls)
  
  通过对资讯内容的深度分析，自动判断该文本中是否包含事件描述，并给出相关事件信息置信度，同时支持对判别结果进行自定义过滤与筛选。常用于优质资讯筛选、新闻识别等事件监测场景。

- [事件名抽取](https://ai.baidu.com/tech/kg/event_graph/event_name_extract)
  
  通过对资讯标题与正文的理解，自动抽取出事件名、事件名简短核心，并给出候选事件名、置信度值，可广泛用于事件类型定义、结构化事件模型建设与应用，用于新闻个性化推荐、文章聚合、内容检索等场景。

- [事件属性抽取](https://ai.baidu.com/tech/kg/event_graph/extract)
  
  从资讯的标题与正文中，抽取事件发生时间、地点、参与者、触发词等事件属性，通过事件归一属性判断，输出对应置信度分值，及时发现热点事件与异常事件，提升风控质量与营销效率。

- [事件相似度判别](https://ai.baidu.com/tech/kg/event_graph/similarity)
  
  基于预训练语义模型，自动化计算两个事件间的相似度，判别两个事件是同一事件的概率，输出对应的置信度分值，同时支持对判别结果进行自定义过滤与筛选。可应用于事件去重、聚类等场景，例如通过该结果优化新闻推荐算法，减少相似新闻推荐比例，优化推荐效果。

###### [知识图谱Schema](https://ai.baidu.com/tech/kg/schema)

知识图谱Schema是指定义知识图谱数据模型及用以描述物理世界的词汇体系规范结构化数据的表达。知识图谱Schema对W3C RDF/RDFS进行封装，提供支持类继承、属性多态的面向对象描述体系，在此之上，以schema.org为基础修改、扩展定义适合中文环境的的词汇体系。该Schema目前主要用来规范内外部合作方的结构化数据交换，以及作为知识图谱构建、知识计算、知识推理的核心数据结构。

###### [图数据库](https://ai.baidu.com/tech/kg/bgraph)

商业图数据库 BGraph 支持业界流行 Property Graph 模型和Gremlin语言（并进行扩展），在检索和实时深度连接分析上具有极高的性能。BGraph 具有高可用性，提供复制和分片技术进行分布式扩展，支持批量加载和实时更新，从而构建基于图数据库的企业级应用，实时分析关联数据，挖掘数据价值。

##### 数据智能

![image-20200307100851013](assets/image-20200307100851013.png)

#### 行业能力

##### [智能农业](https://ai.baidu.com/tech/agriculture)

基于大数据、物联网、云-边协同计算以及机器学习、深度学习算法和框架等产品技术，针对智能农业地块识别、作物模型构建、病虫害识别、无人机植保、智能农机、智能分拣、农产品溯源、智能养殖等场景，提供针对相应场景的能力集合。

- [智能农业地块识别](https://ai.baidu.com/tech/agriculture)：基于遥感数据，实现农业耕地地块数字化，可极大降低人力成本，提高处理效率
- [农作物生长预测](https://ai.baidu.com/tech/agriculture)：通过高效准确机器识别，在种植过程中实时关注作物的生长情况，预测作物生长期及产量
- [农作物病虫害识别](https://ai.baidu.com/tech/agriculture)：通过多维数据建立预警模型，极大提高对关键病害虫的识别效率及及时性
- [水果智能分拣](https://ai.baidu.com/tech/agriculture)：通过多维数据建立特定品类的水果品级分级模型，自动根据设置的水果品级进行分拣处理
- [农产品溯源](https://ai.baidu.com/tech/agriculture)：通过区块链技术实现更有效的食品链追溯，提高发生食品安全事故时的处理能力和效率
- [作物生长影响因素智能调节](https://ai.baidu.com/tech/agriculture)：通过多维数据建立农作物生长影响因素模型，实现实时的光、温、水、气、肥调节
- [无接触牲畜估重](https://ai.baidu.com/tech/agriculture)：基于视觉技术及所构建的不同类别牲畜模型库，对主要经济牲畜进行非接触的估重
- [特殊牲畜活体识别](https://ai.baidu.com/tech/agriculture)：基于视觉、声音等多维数据，对牲畜养殖中的特殊活体（如母猪、种牛等）进行活体识别
- [养殖场景活体资产盘点](https://ai.baidu.com/tech/agriculture)：基于视觉技术，精准识别特定范围内的猪、牛、羊、鸡等养殖只数，快速实现数量盘点
- [特殊牲畜关键行为识别](https://ai.baidu.com/tech/agriculture)：基于视觉、声音等多维数据，进行活体关键行为识别（如发情期、特殊疾病等）
- [养殖场景智能环控](https://ai.baidu.com/tech/agriculture)：通过对养殖场景下的多维数据进行综合分析建模，智能调整养殖牲畜的生长环境适宜程度
- [农业场景数字化能力](https://ai.baidu.com/tech/agriculture)：提供农业关键环节软硬件一体化AIoT产品，打通数据采集、传输、存储、标注、预处理

##### [智能工业](https://ai.baidu.com/tech/industry)

基于大数据、物联网、云-边协同计算以及机器学习、深度学习算法和框架等产品技术，针对智能工业生产安全监控、智能质检、智能分拣、工艺参数优化、预测性维护、无人驾驶工程机械等场景，提供针对相应场景的能力集合。

- [键盘外观检测](https://ai.baidu.com/tech/industry)：在制造和组装键盘流水线中，自动识别键盘组装后的合格性，包括缺件、错装、正常三类

- [木地板外观检测](https://ai.baidu.com/tech/industry)：在生产线上自动检测木地板的外观瑕疵，包括毛面、棘爪、腐朽、虫眼等瑕疵

- [工业喷油嘴瑕疵检测](https://ai.baidu.com/tech/industry)：在生产线上对工业喷油器阀座的外观瑕疵进行自动检测

- [纺织品针检检测](https://ai.baidu.com/tech/industry)：在纺织品产品进行检针的过程中，对X光拍照结果进行自动识别，检测断针、金属小物件等

- [塑料瓶外观检测](https://ai.baidu.com/tech/industry)：在生产线上自动检测各类包装塑料瓶外观缺陷，包括污点、划痕、裂缝、标签错位、歪斜

- [医药说明书检测](https://ai.baidu.com/tech/industry)：在生产线上自动检测各类医药产品说明书，包括油污、字迹不清、版面错位、印刷错误缺陷

- [玻璃瓶尺寸检测](https://ai.baidu.com/tech/industry)：在生产线上对玻璃瓶的瓶口、瓶颈、瓶身的尺寸进行实时自动检测，以及分级分类

- [户外远距离人体车辆识别](https://ai.baidu.com/tech/industry)：对油田、工地等开放式工作场所中，距摄像头较远的人体、车辆进行识别，预防安全事件

- [户外远红外人体车辆识别](https://ai.baidu.com/tech/industry)：对油田、工地等开放式工作场所中，夜间的人体、车辆进行识别，预防安全事件

- [SMK电子元器件瑕疵检测](https://ai.baidu.com/tech/industry):对SMK电子元器件的表面裂纹瑕疵进行自动识别

- [LED贴膜瑕疵检测](https://ai.baidu.com/tech/industry):家电、电子设备等产品上的LED贴膜，对LED贴膜上的字母、文字、图案上的细微瑕疵进行自动识别

- 硅晶片晶圆瑕疵检测：对硅半导体晶片晶圆上的刻蚀、暗裂等瑕疵进行自动检测

#### 场景方案

![image-20200307101407392](assets/image-20200307101407392.png)

#### 部署方案

包括设备端、服务端、软硬件一体化部署等方案。

![image-20200307101426174](assets/image-20200307101426174.png)

### 开放平台

#### [飞桨PaddlePaddle](https://www.paddlepaddle.org.cn/)

百度自主研发的源于产业实践的开源深度学习平台

#### [AI Studio](https://aistudio.baidu.com/)

基于百度深度学习平台飞桨的一站式AI开发平台

#### [EasyDL可视化模型训练与服务平台](https://ai.baidu.com/easydl/)

一站式定制高精度AI模型

#### [语音自训练平台](https://ai.baidu.com/tech/smartasr)

零代码自助训练语言模型，提升业务领域识别率

#### [iOCR自定义模板文字识别](https://ai.baidu.com/tech/iocr)

自助定制专属模板，实现海量单据卡证的结构化识别

#### [对话定制与服务平台UNIT](https://ai.baidu.com/tech/unit)

智能对话系统定制平台，快速拥有对话交互能力

#### [智能创作平台](https://ai.baidu.com/tech/intelligentwriting)

提供自动创作和辅助创作的能力，提升内容创作效率

- 自动创作
  
  通过接入数据、配置专属写作模板，快速实现批量和自动生成文章的能力。支持聚合写作、关键词创作等多种内容自动生成能力

- 辅助创作
  
  可从素材发现、创作工具角度，提供热点发现、事件脉络、热词分析、文本纠错、用词润色、文本审核、文章分类、文章标签等技术

- 多模态创作
  
  提供包括图文、视频内容在内的多模态自动创作能力，快速实现文本到视频、视频到文本的多种内容创作能力，全面赋能内容创作

#### [内容审核平台](https://ai.baidu.com/solution/censoring)

通过界面化的操作，提升审核效率，降低人工成本。对色情、暴恐违禁、政治敏感、推广、低俗辱骂、低质灌水等文本内容进行识别，配合用户自定义黑白名单一站式解决文章内容、用户评论的审核问题

#### [EasyEdge端计算模型生成平台](https://ai.baidu.com/easyedge/home)

快捷生成端计算模型及封装SDK

#### [智能视频监控开发平台](https://ai.baidu.com/solution/cvpaas)

针对视频监控场景，提供丰富的预置AI技能

### 行业应用

#### 智能工业

[L4级量产园区自动驾驶](http://apollo.auto/parksolution_cn.html)
[工厂安全生产监控](https://ai.baidu.com/solution/factory)
[智能边缘BIE](https://cloud.baidu.com/product/bie.html)
[工业智能质检 新品](https://ai.baidu.com/solution/defectdetect)
[AR汽车展示](https://ar.baidu.com/car)

#### 智能零售

[门店智能顾客管理 新品](https://ai.baidu.com/solution/monitor_indoor)
[人脸会员识别](https://ai.baidu.com/solution/faceidentify)
[智能货柜](https://ai.baidu.com/solution/cabinet)
[自助结算台](https://ai.baidu.com/solution/cashier)
[线下门店陈列洞察 新品](https://ai.baidu.com/solution/display)
[百度智客](http://di.baidu.com/product/stj?castk=LTE%3D)
[大数据泛零售行业方案 新品](http://di.baidu.com/solution/retail?castk=LTE%3D)
[AR商品包装展示](https://ar.baidu.com/aimarket)

#### 企业服务

[人脸核身](https://ai.baidu.com/solution/faceprint)
[人脸闸机](https://ai.baidu.com/solution/facegate)
[人脸考勤](https://ai.baidu.com/solution/faceattendance)
[呼叫中心语音解决方案](https://ai.baidu.com/solution/bsic)
[行业知识图谱解决方案](https://ai.baidu.com/solution/kgaas)
[内容审核解决方案](https://ai.baidu.com/solution/censoring)
[智能客服解决方案](https://ai.baidu.com/unit/v2/static/service)
[智能办公解决方案](https://ai.baidu.com/unit/v2/static/work)
[服务机器人解决方案](https://ai.baidu.com/unit/v2/static/robot)

#### 智能政务

[百度数智政务解决方案](http://di.baidu.com/solution/government?castk=LTE%3D)
[平安城市视频分析方案](https://ai.baidu.com/solution/ivs)
[人脸核身](https://ai.baidu.com/solution/faceprint)

#### 智能教育

[人脸闸机](https://ai.baidu.com/solution/facegate)
[人脸考勤](https://ai.baidu.com/solution/faceattendance)
[人脸核身](https://ai.baidu.com/solution/faceprint)
[课堂专注度分析](https://ai.baidu.com/solution/class)
[AR教育行业解决方案](https://ar.baidu.com/education)

#### 智能农业

#### 信息服务

[语音搜索解决方案](https://ai.baidu.com/solution/bmvs)
[虚拟真人助理](https://ai.baidu.com/solution/virtualassistant)
[AR娱乐互动解决方案](https://ar.baidu.com/interactive)

#### 智能园区

[人脸闸机](https://ai.baidu.com/solution/facegate)
[人脸会场签到](https://ai.baidu.com/solution/facesignIn)
[平安城市视频分析方案](https://ai.baidu.com/solution/ivs)
[服务机器人](https://ai.baidu.com/solution/servicerobot)
[机器人平台ABC Robot](https://cloud.baidu.com/product/abc-robot.html)
[L4级量产园区自动驾驶](http://apollo.auto/parksolution_cn.html)
[AR景区行业解决方案](https://ar.baidu.com/attraction)

#### 智能硬件

[机器人导航和视觉](https://ai.baidu.com/solution/roboticvision)
[语音搜索解决方案](https://ai.baidu.com/solution/bmvs)
[AR智能设备解决方案](https://ar.baidu.com/aidevice)

#### 智能医疗

[医学文本结构化](https://ai.baidu.com/solution/mtp)
[智能分诊](https://ai.baidu.com/solution/aifenzhen)

### AI市场

![image-20200307170335075](assets/image-20200307170335075.png)

### 参考资料

https://ai.baidu.com/

![image-20200122211815165](assets/image-20200122211815165.png)

## 自动驾驶平台——百度

“自动驾驶国家开放平台”主要基于百度Apollo平台,是一个以百度技术为依托,对外提供开放、完整、安全的软硬件和服务平台,帮助开发者搭建完整的自动驾驶系统。2019年8月百度Apollo无人车通过长沙测试,完成了全国首例L3、L4等级别车型的高速场景自动驾驶车路协同演示。至此,百度L4级别自动驾驶城市道路测试里程已经正式突破200万公里, 百度的阿波罗开放平台合作方超过120余家,覆盖产业链各个环节,包括整车厂,零部件厂商、出行服务商、初创企业、通信企业、高校和地方政府等。厦门金龙、宝马、戴姆勒均与Apollo平台进行了合作,“阿波罗”已在北京雄安、深圳、福建平潭、湖北武汉、日本京都等地开展商业化运营。

**国家基因组科学数据中心**

城市大脑平台——阿里云

医疗影像平台——腾讯

智能语音平台——科大讯飞

智能视觉平台——上汤集团

视觉计算平台——上海依图网络科技有限公司

营销智能平台——上海明略人工智能（集团）有限公司

基础软硬件平台——华为技术有限公司

普惠金融平台——中国平安保险（集团）股份有限公司

视频感知平台——杭州海康威视数字技术股份有限公司

智能供应链平台——北京京东世纪贸易有限公司

图像感知平台——北京旷视科技有限公司

安全大脑平台——北京奇虎科技有限公司

智慧教育平台——北京世纪好未来教育科技有限公司

智能家居平台——北京小米移动软件有限公司

## 新一代人工智能开放科研教育平台

新一代人工智能开放科研教育平台（以下简称“智新平台”）是在中华人民共和国教育部指导下，微软亚洲研究院联合北京大学、中国科学技术大学、西安交通大学和浙江大学率先发起建设的，服务中国人工智能领域科研与教育事业的合作平台体系。

秉承着开放互通是基础、服务科研和教育是核心、共享共赢是未来的理念，智新平台面向中国高校提供计算平台、算法与工具、数据和课程这四大核心资源和服务，开展联合科研、课程共建、师资培训、实习实训和国际交流等各项合作，旨在构建开放、开源的中国人工智能科技创新与教育合作体系，助力中国新一代人工智能领域科研成果的迸发，促进高端科技人才的培养与共享科教生态的建立。

http://quickai.jd.com/#/index
