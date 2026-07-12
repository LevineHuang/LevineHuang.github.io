---
title: "如何从数据中获取洞见？"
date: 2026-06-22
author: "黄绿君"
draft: false
---

数据来源similarweb
单位: 万PV/月
![](images/Agent2C.png)


 agents store 

 构建AI Agent，从您的内部知识库和数据中获得见解，并在几分钟内做出决策。

 ![图 0](images/2023-09-16_pic_1694815473828.png)  

通过将其中一个或多个工具拼接在一起，开发人员可以创建人工智能代理AI Agent来解决复杂的任务。
工具的范围可能包括：

1. Data sources connector
2. Any ML optimization model
3. Any LLM, including GPT-3.5, GPT-4, Llama 2, Claude, etc.
4. A code executor
5. A document Retriever
6. Any other agents deployed in the platform


## 如何从数据中获取洞见？

### Data LLM



每个组织都有大量的数据，但从中找到可行的见解总是一个挑战。

尽管长期以来，实现这些见解的民主化一直是一个遥远的梦想，但生成型人工智能的发展为实现这一梦想提供了一条充满希望的途径。

当前最先进的大型语言模型可能够理解用户提出的问题，获取回答问题所需的正确表，生成查询以从数据仓库中提取结果，并像数据分析师一样对其进行汇总。

由于整个数据库不能作为大型语言模型的上下文。因此，需要一种类似于检索增强生成（RAG）的技术，但用于查询数据仓库，用户用自然语言向Data LLM Agent提出一个问题，它会完成剩下的工作，就像个人数据分析师或分析师团队一样为你提供结果。有了这一点，任何团队成员，无论其技术专业知识如何，无论是营销人员还是产品经理，都可以立即提取客户数据报告，如“过去一周中的注册用户数量”、“在xx地区的客户数量”等。


![图 1](images/2023-09-16_pic_1694815753148.png)  


Data LLM主要流程：

在使用Data LLM Agent之前，需要进行设置，包括创建一个AI Agent项目，提供对数据仓库的访问权限，只需单击几下鼠标即可。AI Data LLM代理连接到您的数据仓库，并提取有关表的元数据，并存储在文档检索器中。一旦设置好，DataLLM代理就可以使用了，并且可以响应用户的查询。当Data LLM代理接收到查询时，它执行一系列步骤：

首先，Data LLM Agent查询文档检索器，并获取回答问题所需的相关表及其元数据
其次，Agent借助LLM（OpenAI、Claude、Palm、Llama2、NSQL等）为数据仓库生成SQL查询以回答问题
第三，Agent使用连接器查询数据仓库并获取相关数据
最后，Agent使用LLM来总结结果，以回答用户提出的问题并作出回复




![图 2](images/2023-09-16_pic_1694817145727.png)  



关键难点在于：
- 理解用户自然语言诉求，生成高性能SQL。
- 库表的元数据质量要高，LLM拿到查询结果才能从业务角度进行数据分析、给出见解。

 