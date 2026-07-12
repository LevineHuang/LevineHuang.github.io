wenxiang

新中枢是什么？

对应多个Agent



知识库：
- 精准问答库
- 普通知识库


精准问答
QQ问答

量化后：对效果的影响怎么样


知识库召回：在多大的数据量上测试的

分段问题、数据清洗问题

分段的逻辑：


设计编排Agent功能：基于SOP？
- 


生成切断报告？目的是什么？

QQ

数据质量：目前状态，发现有问题，就解决。 -- 如何事先评估数据的质量？
分段：

#### 召回
1）向量召回
M3E做召回，粗排，刚开始段落的embedding与query无关。
BGE短文本 
长文本排序：decoder，开源的gpt，7B模型，100个。筛出top100后，联合query一起计算embedding，计算相关性。用于解决上下文问题，同时过滤掉一部分噪声。

精排：加离线特征。

如果直接用大模型排：上下文过长，耗资源问题。

2）ES召回
性能不好，秒级。


https://gamma.app/public/-tu3f34odakxeobj?mode=doc



CUDA_VISIBLE_DEVICES=0 python src/train_bash.py \
    --stage sft \
    --model_name_or_path LLaMA2-7B \
    --do_train \
    --dataset alpaca_gpt4_en \
    --template default \
    --finetuning_type lora \
    --lora_target q_proj,v_proj \
    --output_dir path_to_sft_checkpoint \
    --overwrite_cache \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --lr_scheduler_type cosine \
    --logging_steps 10 \
    --save_steps 1000 \
    --learning_rate 5e-5 \
    --num_train_epochs 1.0 \
    --plot_loss \
    --fp16



