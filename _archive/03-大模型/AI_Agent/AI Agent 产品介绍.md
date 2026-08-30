---
title: "VoiceFlow"
date: 2026-06-22
author: "黄绿君"
draft: false
tags: [AI-Agent, agent-tools]
---

商汤AI Agent,任务规划和工具使用能力
https://mp.weixin.qq.com/s/afvI2ieoLP-pcifXQMAyUQ

清华：AgentBench
将LLM作为智能体进行评估

https://www.voiceflow.com/

zelin

fastGPT

Dify

## VoiceFlow

## GenWorlds

### 多智能体存在的空间：World

World是什么，如何定义？（可能叫Space更合适）

World是由一定范围内所有对象、对象的状态与执行的动作构成的虚拟空间。包含：

- Agents
- Objects
- World的属性

World确保每个Agent能够收到关于World状态、附近的实体、Agent可获取的与World进行交互的事件的通知。

World可以有多个，具有不同的类型。

以下是一个World定义的示例，包括World中通信的Simulation Socket、World的描述和位置、World中包含的Objects，World中包含的Agent。

```
world_definition:
  base_args:
    websocket_url: ws://localhost:7456/ws
  world:
    id: world
    class: genworlds.worlds.world_2d.world_2d.World2D
    name: All-In Podcast
    description: The four "besties" discuss any topic you want.
    locations:
    - roundtable
    objects:
    - id: mic1
      ...
    agents:
    - id: jason_calacanis
...
```

### 多智能体之间的通信通道：Simulation Socket

World中的Agent如何通信？如何与环境交互？

“Simulation Socket” 是一个 websocket server，是 World 中对象通信的核心骨架，允许World中的对象通过发送事件（event）来相互通信；同时，也支持外部的前端或其他服务与World进行连接，或者在外部的服务器上运行Agent。

[](websocket.webp)

### GenWorld中的智能体

GenWorlds中的Agent是建立在LangChain之上的自主实体，它们感知周围环境并做出决策以实现用户设定的特定目标。

Agent通过Simulation Socket服务器发送事件来与其环境交互。他们动态地了解World和周围的Object，弄清楚如何利用这些Object来实现他们的目标。

Agent可以是多种多样的，只要他们能够理解World中的通信协议（交流语言），与World通信。

[](genworld-agent1.webp)
