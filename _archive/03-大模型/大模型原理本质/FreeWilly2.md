---
title: "击败LLaMA2，Stability AI开源新模型FreeWilly2登顶开源大模型排行榜"
date: 2026-06-22
author: "黄绿君"
draft: false
tags: [llm-fundamentals]
---

# 击败LLaMA2，Stability AI开源新模型FreeWilly2登顶开源大模型排行榜

![图 4](images/2023-07-24_pic_1690192421870.png)  
排行榜地址：https://huggingface.co/spaces/HuggingFaceH4/open_llm_leaderboard

7月21日，Stability AI 和 CarperAI 实验室发布开源大语言模型FreeWilly1 和 FreeWilly2。

这两个模型在不同的基准测试中都表现出了卓越的推理能力。 FreeWilly1 利用原始的 LLaMA 65B 基础模型，并使用标准 Alpaca 格式的监督微调 (SFT) 通过新的综合生成的数据集进行了仔细微调。 FreeWilly2 利用 LLaMA2 70B 基础模型在某些任务上达到了与 GPT-3.5 相媲美的性能。


当前，虽然 FreeWilly1 和 FreeWilly2 都是开放获取的，但与 LLaMA 2 不同，它们是以非商业许可的形式发布的，仅可用于研究目的。


## 数据生成与采集

数据生成过程与微软论文《Orca: Progressive Learning from Complex Explanation Traces of GPT-4》描述的类似，但来源却有所不同。

数据集变体包含 60万个数据点（大约是原始 Orca 论文使用的数据集大小的 10%），是在来自于Enrico Shippole创建的以下数据集基础上，通过使用高质量指令来提示语言模型创建的：

- COT Submix Original
- NIV2 Submix Original
- FLAN 2021 Submix Original
- T0 Submix Original

通过这种方法，Stability AI使用了一个较简单的LLM模型生成了50万个样本，再使用一个更复杂的LLM模型生成了额外的10万个样本。

为了进行公平比较，Stability AI对数据集进行了精心筛选，并删除了来源于评估基准的样本。
尽管训练样本量仅为原始Orca论文的十分之一，但由此生成的FreeWilly模型，不仅在各种基准测试中都表现出色，而且也验证了合成生成数据集方法的可行性。

## 训练过程

FreeWilly模型的训练是受到了微软论文《Orca: Progressive Learning from Complex Explanation Traces of GPT-4》的直接启发。

模型是通过对上述数据集进行监督微调来学习的，以混合精度 (BF16) 进行训练，并使用 AdamW 进行优化。 主要超参数设置如下：

![图 3](images/2023-07-24_pic_1690180759083.png)  

模型下载地址：
https://huggingface.co/stabilityai/FreeWilly2



## 模型性能评估

在性能评估方面，Stability AI的研究人员采用了EleutherAI的lm-eval-harness，并加入了AGIEval。
从结果来看，FreeWilly在很多方面都表现出色，包括复杂的推理、理解语言的微妙之处，以及回答与专业领域相关的复杂问题（如法律和数学问题解决）。

**Open LLM基准**

FreeWilly 的结果由 Stability AI 研究人员评估，并由 Hugging Face 于 2023 年 7 月 21 日独立复现，并发布在他们的排行榜中。

![图 0](images/2023-07-24_pic_1690180285966.png)  

**GPT4ALL基准（0-shot）**
![图 1](images/2023-07-24_pic_1690180362857.png)  


**AGI评估（0-shot）**
![图 2](images/2023-07-24_%24%7Bfilename%7D.png)  



## 使用示例 

FreeWilly需采用以下prompt格式：
```sh
### System:
This is a system prompt, please behave and help the user.

### User:
Your prompt here

### Assistant
The output of FreeWilly2

```

FreeWilly模型使用示例：

加载FreeWilly2的tokenizer和模型，拼接组合prompt，使用tokenizer对prompt进行处理，喂给模型得到生成结果，并借助tokenizer进行反省解码得到最终结果。

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

tokenizer = AutoTokenizer.from_pretrained("stabilityai/FreeWilly2", use_fast=False)
model = AutoModelForCausalLM.from_pretrained("stabilityai/FreeWilly2", torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="auto")
system_prompt = "### System:\nYou are Free Willy, an AI that follows instructions extremely well. Help as much as you can. Remember, be safe, and don't do anything illegal.\n\n"

message = "Write me a poem please"
prompt = f"{system_prompt}### User: {message}\n\n### Assistant:\n"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
output = model.generate(**inputs, do_sample=True, top_p=0.95, top_k=0, max_new_tokens=256)

print(tokenizer.decode(output[0], skip_special_tokens=True))


```



