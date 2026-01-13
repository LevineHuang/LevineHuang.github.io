# Best LLMOps Tools

https://slashdot.org/software/llmops/

## DCAI

斯坦福联合苏黎世联邦理工举办了一个为期 2 天的 Data Centric AI Workshop
https://zhuanlan.zhihu.com/p/435894738

DCBench:https://www.datacentricai.cc/benchmark/

## 数据管理

[DVC](https://github.com/iterative/dvc)

# LLM Apps Are Mostly Data Pipelines

https://meltano.com/blog/llm-apps-are-mostly-data-pipelines/

### 数据标注

https://github.com/HumanSignal/label-studio/
https://labelstud.io/blog/create-a-high-quality-rlhf-dataset/

https://github.com/xtreme1-io/xtreme1

![](images/Xtreme1.webp)
https://medium.com/multisensory-data-training/xtreme1-rlhf-annotation-tooling-42b352bd509b

## FLowise

在LangchainJS基础上打造的开源的UI可视化工具，用于自定义LLM工作流，便捷的构建LLM应用。

为什么需要这么一个工具，是为了解决什么痛点问题呢？

构建LLM应用的典型流程是什么，包含哪些组件？

## Langflow

Langflow是制作LangChain流原型的简单方法。提供拖拽功能快速轻松进行实验，而内置的聊天界面有助于实时交互。它提供了编辑prompt参数、创建chain和agent、跟踪思维过程和导出LangChain流的选项。

Langflow基于react-flow设计。

体验地址：https://huggingface.co/spaces/Logspace/Langflow

GitHub地址：https://github.com/logspace-ai/langflow

文档地址：https://langflow.org/getting-started/installation

## langchain

吴恩达 x LangChain《基于LangChain的大语言模型应用开发》
https://juejin.cn/post/7248599585735114789

https://juejin.cn/post/7250669238419439673

## 训练、微调

https://github.com/hiyouga/LLaMA-Efficient-Tuning

https://github.com/OptimalScale/LMFlow

## 大模型评估

https://github.com/MLGroupJLU/LLM-eval-survey

PromptBench：https://github.com/microsoft/promptbench

## 大模型推理

### TensorRT-LLM

https://github.com/NVIDIA/TensorRT-LLM


https://github.com/NVIDIA/FasterTransformer

### OpenLLM

1. 内置大量开源的LLM模型和模型对应的运行时
2. 一行命令即可将LLM发布为服务，开放出RESTful API或gRPC，并可通过WebUI、CLI、Python/Javascrip客户端和任何HTTP和客户端进行访问
3. 支持与LangChain、BenToML和Hugging Face等集成，将LLM模型与其他模型、服务组装，构架按用户自己的AI应用
4. 能够自动生成LLM服务的容器镜像，或通过BentoCloud部署为serverless端点
5. 通过bitsandbytes、GPTQ等量化技术，降低推理时的计算、内存开销
6. 借助vLLM支持请求batching处理，提高总吞吐量
7. LLM模型微调（即将支持）

### vLLM

面向LLM的高吞吐量、内存高效利用推理服务引擎。

- 使用PagedAttention进行注意力机制中key、value内存的高效管理
- 支持对请求进行batching处理
- 使用不同的decoding算法，如parallel sampling, beam search等，提高吞吐量
- 对CUDA kernel进行了优化
- 张量并行分布式推理
- 流式输出

### LightLLM

## 服务监控 & 可观测性

Awesome-LLOps:https://github.com/tensorchord/Awesome-LLMOps#observability

## 商业化产品

https://www.fiddler.ai/llmops
