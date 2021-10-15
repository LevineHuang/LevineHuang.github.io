## 什么是词嵌入？

Embedding

Embedding在数学上表示一个maping, f: X -> Y， 也就是一个function，其中该函数是injective（就是我们所说的单射函数，每个Y只有唯一的X对应，反之亦然）和structure-preserving (结构保存，比如在X所属的空间上X1 < X2,那么映射后在Y所属空间上同理 Y1 < Y2)。那么对于word embedding，就是将单词word映射到另外一个空间，其中这个映射具有injective和structure-preserving的特点。

通俗的翻译可以认为是单词嵌入，就是把X所属空间的单词映射为到Y空间的多维向量，那么该多维向量相当于嵌入到Y所属空间中，一个萝卜一个坑。

word embedding，就是找到一个映射或者函数，生成在一个新的空间上的表达，该表达就是word representation。

数学上的概念，从一个空间映射到另外一个空间，保留基本属性。

语义：girl和woman虽然用在不同的年龄上，但指的都是女性。

复数：word和words仅仅是单数和复数的差别。

时态：buy和bought表达的都是“买”，但发生的时间不同。



word2vec的核心是神经网络，采用 CBOW（Continuous Bag-Of-Words，即连续的词袋模型）和 Skip-Gram 两种模型，将词语映像到同一坐标系，输出为数值型向量的方法。
$$
\begin{equation} 
\begin{pmatrix} 
the \\ 
cat \\ 
sat \\ 
on \\ 
the \\ 
mat \\ 
\end{pmatrix} 
= 
\begin{pmatrix} 
1 & 0 & 0 & 0 & 0 \\ 
0 & 1 & 0 & 0 & 0 \\ 
0 & 0 & 1 & 0 & 0 \\ 
0 & 0 & 0 & 1 & 0 \\ 
1 & 0 & 0 & 0 & 0 \\ 
0 & 0 & 0 & 0 & 1 
\end{pmatrix} 
\end{equation}
$$


word2vec，出现了phrase2vec, sentence2vec和doc2vec

one-hot[^one-hot]存在的问题

- ​
- ​



skip-gram[^word2vec]

![](imgs/Word2Vec-softmax.jpg)





参考资料

[^1]: <https://www.analyticsvidhya.com/blog/2017/06/word-embeddings-count-word2veec/>
[^2]:<https://blog.idejie.com/2017/07/15/word-embedding/>
[^3]:<https://www.zhihu.com/question/32275069>
[^4]: <https://www.jiqizhixin.com/articles/2018-12-10-8> “从Word Embedding到Bert模型”
[^4]:<https://mp.weixin.qq.com/s/Kydh-Xcw6UNUbyxq5Q9QZw> “NLP领域最优秀的8个预训练模型”
[^5]:<https://zhuanlan.zhihu.com/p/53099098> “自然语言处理中的Transformer和BERT”



[^word2vec]: Efficient Estimation of Word Representation in Vector Space
[^one-hot]: one-hot

http://adventuresinmachinelearning.com/word2vec-tutorial-tensorflow/

**Efficient Estimation of Word Representation in Vector Space**

[Tomas Mikolov论文简评：从Word2Vec到FastText](https://blog.csdn.net/m0epNwstYk4/article/details/79124801)