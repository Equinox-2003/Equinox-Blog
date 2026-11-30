---
title: "QueryFlow"
description: "查询应该随着多跳推理动态改变"
date: 2026-11-18T19:05:01+08:00
lastmod: 2026-11-18T19:05:01+08:00
draft: false

categories:
  - Knowledge Graph
tags:
  - LLM
  - GNN

toc: true
math: true
mermaid: true
cover: https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795000267388_image.png
---

<!--more-->





## 零、写在前面

最近几乎不怎么读论文了，这个应该是 2 周前读的一篇论文了，感觉做的很扎实，效果也很好。严肃学习一下。





## 一、标题

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795000267388_image.png)

来源：arxiv

> 写这篇博客的时候是 2026.11.18，这篇论文应该是 WWW2027 在投



## 二、背景与动机

### 2.1. 任务：多跳问答中的“完备证据集恢复”
在网页内容挖掘和事实核查中，多跳检索增强生成（Multi-Hop RAG）需要跨多个相互关联的文档寻找支撑事实。与单跳问答不同，多跳问题依赖于分布在多个实体相关页面中的链式事实（Reasoning Chain）。
* **核心痛点**：哪怕检索出了大部分相关文档，只要**漏掉推理链条上的最后一块拼图（互补证据）**，LLM 就无法完成闭环推理。因此，作者指出：**多跳检索本质上是一个“证据集恢复问题”（Evidence-set Recovery Problem）**，目标是在有限的检索预算 $k$ 内，完整找回支撑问题的所有文档集合 $D^*(x)$（即追求高 **Full Recall@k, FR@k**，而不仅仅是平均召回率 Recall@k）。

### 2.2 现有方法的三大局限
1. **单轮稠密检索（Single-round Dense Retrieval，如 DPR、ColBERTv2）**：将候选文档独立地与原始问题 $q_0$ 进行语义匹配。对于那些“只有发现中间事实后才显现出相关性”的互补文档，它们与原始问题的直接字面/语义相似度极低，极易被漏检。
2. **基于文本历史的迭代检索（Iterative Retrieval，如 MDR、IRCoT）**：通过将已检索段落或中间推理文本拼接到下一轮查询中来引导后续搜索。但这种方式将跨文档的实体关系隐式地留在文本历史中，不仅缺乏显式的拓扑结构引导，而且多轮调用 LLM 改写查询会带来高昂的延迟和 Token 开销。
3. **固定查询的图检索器（Fixed-Query Graph Retrievers，如 GFM-RAG）**：利用实体关系图（Entity Graph）显式建模跨文档连接，并通过图神经网络（GNN）进行条件消息传递。**但它们存在一个致命缺陷：在 GNN 逐层更新实体表征 $H_l$ 的过程中，控制消息传递的查询条件始终固定为初始问题 $q_0$**。

### 2.3 直观案例说明

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795007622346_image.png)

* **原始问题 $Q_0$**：*“《霍比特人》（The Hobbit）的作者出生在哪里？”*
* **第 1 跳（Round 1）**：从种子实体 `The Hobbit` 出发，沿着边 `written by` 传播，成功定位到中间核心实体 `J.R.R. Tolkien`（托尔金）。
* **第 2 跳（Round 2）的分歧**：
  * **固定查询状态（$q_0$ 不变）**：由于 $q_0$ 仍然包含强烈的“书籍/作者”语义，在下一层传播时，它会继续偏爱与原问题直接相关的边（例如沿着 `wrote` 找到托尔金写的另一本书 `The Lord of the Rings`），导致检索偏离剩余的信息需求。
  * **自适应演化的查询状态（$q_0 \to q_1$）**：一旦图上下文累积了“`The Hobbit` 的作者是 `J.R.R. Tolkien`”这一中间事实，剩余的信息需求就应当转移为 *“托尔金出生在哪里？”*（即图中的 $Q_1$）。更新后的查询状态 $q_1$ 会抑制 `wrote` 关系，激活 `born in` 关系，从而顺着图找到终点实体 `Bloemfontein`（布隆方丹），完成整个证据链闭环。

### 2.4. 核心贡献
作者提出将多跳图检索建模为**证据表征（Entity Representations $H_l$）与查询条件（Query State $q_l$）的耦合演化（Coupled Evolution）**：
* 在相邻的 GNN 传播层之间，利用注意力机制汇总全图累积的实体上下文，通过门控循环单元（GRU）动态更新共享的潜在查询状态 $q_l$。
* 演化后的查询状态通过**边界反馈（Boundary Feedback）**和**关系反馈（Relation Feedback）**两个接口反向控制下一层的图消息传递，最终在不增加任何在线 LLM API 调用的前提下，大幅提升完整证据集的恢复率。





## 二、Related Work

论文从三个维度梳理了前人工作并明确了 QueryFlow 的定位：

1. **基于相关性的检索（Relevance-based Retrieval）**：
   * 包括双塔稠密检索（DPR、Contriever）、token级晚期交互（ColBERT、ColBERTv2）、查询扩展（HyDE）、层次化索引树（RAPTOR）等。
   * **局限**：打分条件在单轮匹配中静态不变，无法根据中间发现调整检索方向。
2. **迭代与自适应检索（Iterative & Adaptive Retrieval）**：
   * 包括多跳稠密编码（MDR）、浓缩检索（Baleen）、查询重写（Query Rewriting）以及推理与检索交织的方法（IRCoT、Self-RAG、Adaptive-RAG、DRAGIN）。
   * **局限**：反馈信号通过自然语言文本传递，跨文档的实体拓扑关系未被显式利用，且依赖生成式循环导致推理耗时高。
3. **基于图的检索（Graph-based Retrieval）**：
   * **知识图谱补全（KG Completion）**：如 TDN、QDN、IME 等专注于预测缺失实体或边，而图检索的目标是对源文档进行排序以恢复支撑证据。
   * **图索引扩散与子图/路径搜索**：如 GraphRAG（社区摘要）、LightRAG、HippoRAG 2（个性化 PageRank 扩散）、G-Retriever、DALK、PathRAG、ToG / FastToG（LLM 在图上做束搜索）、LinearRAG。
   * **可学习的神经图检索器**：基于 NBFNet（Neural Bellman-Ford Networks）的思想，GFM-RAG 在固定查询下传播实体相关性并映射回文档；D-RAG 针对 KGQA 更新指令。**QueryFlow 的创新在于首次将循环潜在查询演化与 GNN 证据传播深度耦合，专门攻克多跳文档级完备证据集的恢复问题。**





## 三、方法详解

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795007994718_image.png)

QueryFlow 的整体架构由四个核心阶段组成：**证据图构建与查询接地** $\to$ **查询条件化的证据传播** $\to$ **图条件化的查询演化** $\to$ **文档读出与端到端学习**。

### 3.1 Evidence Graph & Query Grounding
* **图与关联矩阵定义**：给定文档语料库 $D$，离线抽取构建实体图 $G = (V, E, \mathcal{R})$，其中 $V$ 为实体集合，$E$ 为带关系类型 $r \in \mathcal{R}$ 的有向边集合。定义一个二值**实体-文档关联矩阵（Incidence Matrix）** $A \in \{0, 1\}^{|V| \times |D|}$，若实体 $i$ 出现在文档 $j$ 中，则 $A_{ij} = 1$，否则为 $0$。
* **初始化**：使用冻结的预训练文本编码器（`all-mpnet-base-v2`，768维）提取问题 $x$ 的嵌入 $e_x$ 和每种关系 $r$ 的嵌入 $e_r$，再通过可学习的线性投影层 $\phi_q, \phi_r$ 映射到统一的 $d=512$ 维空间。设 $m_x \in \{0, 1\}^{|V|}$ 为问题接地掩码（Question Grounding Mask，问题中提及的种子实体对应位置为 $1$，其余为 $0$）：
  $$q_0 = \phi_q(e_x) \in \mathbb{R}^d, \quad R^0(r) = \phi_r(e_r) \in \mathbb{R}^d$$
  $$H_0(i) = m_x(i) q_0 \in \mathbb{R}^d$$
  即：与问题直接相连的种子实体初始状态为 $q_0$，图中所有其他实体初始状态为零向量 $\mathbf{0}$。

> 这里有一个点就是，考虑 worst case，命中 0 个实体怎么办？论文的做法是采用向量相似度选 top-k 个激活。
>
> 那这个时候其实可以认为退化为了稠密向量检索了。
>
> 个人觉得或许可以试试计算一下 attention，选 top-k，然后激活值也不一定非得像论文设置为0或1，完全可以采取 [0, 1] 内的实数。

### 3.2 Query-Conditioned Evidence Propagation
在 GNN 的第 $l$ 层（共 $L=6$ 层），上一层输出并演化后的共享查询状态 $q_{l-1} \in \mathbb{R}^d$ 通过两个反馈接口控制图上的信息流：

1. **边界反馈（Boundary Feedback）**：
   $$B_l(i) = m_x(i) q_{l-1}$$
   注入位置依然锁定在初始种子实体（由 $m_x$ 决定），但注入的内容随 $q_{l-1}$ 动态刷新。这保证了起始锚点能够源源不断地向图中注入最新的查询演化状态。
2. **关系反馈（Relation Feedback）**：
   利用当前查询状态 $q_{l-1}$ 生成一个跨关系共享的特征级门控向量 $\gamma_{l-1} \in (0, 1)^d$，对基础关系嵌入 $R^0(r)$ 进行按元素调制（Elementwise Modulation），随后通过第 $l$ 层专属的两层 MLP $\psi_l$（含 ReLU）：
   $$\gamma_{l-1} = \sigma(W_r q_{l-1} + b_r)$$
   $$\bar{R}_l(r) = \psi_l\left(R^0(r) \odot \gamma_{l-1}\right)$$
   **作用**：如果当前查询状态 $q_{l-1}$ 需要寻找“出生地”，门控 $\gamma_{l-1}$ 就会放大与地理位置相关的特征维度，从而改变边传递消息的属性。
3. **关系消息传递（Relational Message Passing）**：
   采用 NBFNet 框架与 DistMult 消息函数。对于实体 $i$，聚合其所有入边邻居 $(j, r) \in \mathcal{N}(i)$ 的消息并与边界输入相加：
   $$u_{l,i} = B_l(i) + \sum_{(j,r) \in \mathcal{N}(i)} H_{l-1}(j) \odot \bar{R}_l(r)$$
   然后将上一层实体状态 $H_{l-1}(i)$ 与聚合消息 $u_{l,i}$ 拼接，经过线性变换、层归一化 $\text{LN}_l$、ReLU 激活以及残差连接，得到第 $l$ 层的实体表征：
   $$t_{l,i} = W_l [H_{l-1}(i); u_{l,i}] + c_l$$
   $$H_l(i) = H_{l-1}(i) + \text{ReLU}(\text{LN}_l(t_{l,i}))$$

### 3.3 图条件化的查询演化 (Graph-Conditioned Query Evolution)
在前 $L-1$ 层（即 $l < L$），当实体表征更新为 $H_l$ 后，模型收集全图上下文来演化查询状态 $q_{l-1} \to q_l$：

1. **查询条件化的全图摘要（Query-conditioned Graph Summary）**：
   以 $q_{l-1}$ 为 Query，对全图所有实体 $i \in V$ 的新状态 $H_l(i)$ 计算缩放点积注意力权重 $a_{l,i}$，并加权求和得到固定维度的图摘要向量 $z_l \in \mathbb{R}^d$：
   $$a_{l,i} = \frac{\exp\left(H_l(i)^\top q_{l-1} / \sqrt{d}\right)}{\sum_{j \in V} \exp\left(H_l(j)^\top q_{l-1} / \sqrt{d}\right)}, \quad z_l = \text{LN}_{\text{sum}}\left(\sum_{i \in V} a_{l,i} H_l(i)\right)$$
2. **门控循环状态转移（Gated Recurrent Transition）**：
   使用一个跨层共享参数的 `GRUCell` 融合图摘要 $z_l$ 与旧查询状态 $q_{l-1}$ 得到候选状态 $\widetilde{q}_l$，并额外引入一个精细的特征级转移门控 $g_l$ 来控制更新幅度 $\Delta_l$：
   $$\widetilde{q}_l = \text{GRUCell}(z_l, q_{l-1})$$
   $$g_l = \sigma\left(W_g [q_{l-1}; z_l] + b_g\right)$$
   $$\Delta_l = g_l \odot (\widetilde{q}_l - q_{l-1})$$
   最后引入标量超参数 $\alpha \in [0, 1]$（默认 $\alpha = 1$；当 $\alpha = 0$ 时完全退化为固定查询模型）并进行层归一化：
   $$q_l = \begin{cases} q_{l-1}, & \alpha = 0 \\ \text{LN}_q(q_{l-1} + \alpha \Delta_l), & 0 < \alpha \le 1 \end{cases}$$

### 3.4 文档读出与模型训练 (Document Readout & Learning)
1. **实体相关性打分（锚定初始查询 $q_0$）**：
   经过 $L$ 层传播后，将每个实体的最终状态 $H_L(i)$ 与**初始查询 $q_0$** 拼接，通过两层 MLP 输出实体的相关性得分（Logit）$s_i$：
   $$s_i = \text{MLP}([H_L(i); q_0])$$
   *注：为什么这里用 $q_0$ 而不是最终的 $q_L$？作者在消融实验中证明，中间演化出的 $q_1 \dots q_{L-1}$ 已经通过消息传递将多跳上下文塑造进了最终的实体表征 $H_L(i)$ 中；最终打分时锚定原始问题 $q_0$ 可以防止查询漂移（Query Drift），确保高分实体忠实于原问题。*
2. **实体到文档的逆文档频率读出（Entity-to-Document Readout）**：
   先通过 $\text{softplus}$ 将实体的 logit 转化为非负贡献值 $v_i = \log(1 + \exp(s_i))$。
   统计每个实体在语料库中出现的文档频次（Document Frequency）$f_i = \sum_{j=1}^{|D|} A_{ij}$，赋予逆文档频率权重 $w_i^{\text{doc}} = f_i^{-1}$（若 $f_i=0$ 则为 $0$），聚合得到每篇文档 $j$ 的最终得分 $d_j$：
   $$d_j = \sum_{i \in V} A_{ij} w_i^{\text{doc}} v_i = \sum_{i \in V: A_{ij}=1} \frac{v_i}{f_i}$$
   **原理**：由于 $\sum_{j=1}^{|D|} d_j = \sum_{i \in V: f_i > 0} v_i$，该机制保证了每个实体的总相关性质量 $v_i$ 守恒。如果一个冷门关键实体只出现在 1 篇文档中，这篇文档独享其全部得分 $v_i$；如果一个高频通用实体（如“美国”）出现在 1000 篇文档中，每篇文档只能分到 $v_i / 1000$，巧妙抑制了常见实体带来的噪声。最后取 $d_j$ 最高的 Top-$k$ 文档作为检索结果 $\widehat{D}_k(x)$。
3. **实体级监督损失函数**：
   训练仅在实体级别进行（文档聚合仅在推理阶段执行）。将支撑文档中包含的实体标记为正样本集 $P = \{i : y_i = 1\}$，其余为负样本集 $N = \{i : y_i = 0\}$。令 $p_i = \sigma(s_i)$：
   * **列表交叉熵损失（Listwise CE）**：使正样本实体占据尽可能高的归一化概率质量：
     $$\pi_i = \frac{p_i}{\sum_{j \in V} p_j + \varepsilon}, \quad \mathcal{L}_{\text{ListCE}} = -\frac{1}{|P|} \sum_{i \in P} \log(\pi_i + \varepsilon)$$
   * **困难负样本加权的二元交叉熵（Weighted BCE）**：正样本权重均匀为 $|P|^{-1}$；负样本根据当前预测 logit 通过温度 $T=0.2$ 的 Softmax 动态加权（带梯度截断 $\text{sg}$），迫使模型重点打压当前排名靠前的困难负样本（Hard Negatives）：
     $$\omega_i = \begin{cases} |P|^{-1}, & i \in P \\ \text{sg}\left(\frac{\exp(s_i / T)}{\sum_{j \in N} \exp(s_j / T)}\right), & i \in N \end{cases}, \quad \mathcal{L}_{\text{BCE}} = \frac{\sum_{i \in V} \omega_i \ell_i}{\sum_{i \in V} \omega_i}$$
   * **总损失**：
     $$\mathcal{L}_x = 0.3 \mathcal{L}_{\text{BCE}} + 0.7 \mathcal{L}_{\text{ListCE}}$$

---

## 四、 数据前向计算示例（由 Gemini4 Argon High 生成）

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795007622346_image.png)

为了直观理解 QueryFlow 是如何通过张量运算实现“发现中间实体 $\to$ 改变查询语义 $\to$ 激活下一跳关系 $\to$ 找齐互补文档”的，我们用论文 Figure 1 的例子构造一个**极简数值前向推演**（设定特征维度 $d=2$，网络层数 $L=2$，预算 $k=2$）。

### 4.1 场景设定与输入张量
* **问题 $x$**：*“Where was the author of The Hobbit born?”*（《霍比特人》的作者出生在哪里？）
* **特征维度物理意义约定（$d=2$）**：
  * **第 1 维**：代表 **“文学/著作/作者身份（Authorship）”** 语义。
  * **第 2 维**：代表 **“人物传记/出生地（Birthplace）”** 语义。
* **语料库 $D$（共 3 篇文档）**：
  * $D_1$（金标支撑文档 1）：*"The Hobbit was written by J.R.R. Tolkien."*
  * $D_2$（金标支撑文档 2）：*"J.R.R. Tolkien was born in Bloemfontein."*
  * $D_3$（干扰文档）：*"J.R.R. Tolkien also wrote The Lord of the Rings."*
* **实体图 $G$（4 个实体节点，3 条有向边）**：
  * 实体集合 $V$：$v_1 = \text{The Hobbit}$， $v_2 = \text{J.R.R. Tolkien}$， $v_3 = \text{The Lord of the Rings}$， $v_4 = \text{Bloemfontein}$。
  * 边集合 $E$：
    * $e_{1 \to 2}$：$(v_1 \xrightarrow{r_1:\text{author}} v_2)$
    * $e_{2 \to 3}$：$(v_2 \xrightarrow{r_2:\text{wrote}} v_3)$
    * $e_{2 \to 4}$：$(v_2 \xrightarrow{r_3:\text{born\_in}} v_4)$
* **实体-文档关联矩阵 $A \in \{0,1\}^{4 \times 3}$ 与文档频次 $f_i$**：
  * $v_1$（The Hobbit）仅在 $D_1$ 出现 $\implies A_{1,:} = [1, 0, 0]$，频次 $f_1 = 1 \implies w_1^{\text{doc}} = 1.0$
  * $v_2$（Tolkien）在 $D_1, D_2, D_3$ 均出现 $\implies A_{2,:} = [1, 1, 1]$，频次 $f_2 = 3 \implies w_2^{\text{doc}} = 1/3 \approx 0.33$
  * $v_3$（Lord of the Rings）仅在 $D_3$ 出现 $\implies A_{3,:} = [0, 0, 1]$，频次 $f_3 = 1 \implies w_3^{\text{doc}} = 1.0$
  * $v_4$（Bloemfontein）仅在 $D_2$ 出现 $\implies A_{4,:} = [0, 1, 0]$，频次 $f_4 = 1 \implies w_4^{\text{doc}} = 1.0$

---

### 4.2 步骤一：初始化 (Initialization, $l=0$)
1. **初始查询与基础关系向量**（经 $\phi_q, \phi_r$ 投影后）：
   * 初始查询 $q_0 = [1.0, \; 0.2]^\top$（此时模型首先聚焦于第 1 维：弄清楚“谁是《霍比特人》的作者”，第 2 维“出生地”暂时处于次要唤醒状态）。
   * 基础关系嵌入：
     * $R^0(r_1:\text{author}) = [1.0, \; 0.0]^\top$（纯著作权关系）
     * $R^0(r_2:\text{wrote}) = [1.0, \; 0.0]^\top$（纯著作权关系）
     * $R^0(r_3:\text{born\_in}) = [0.0, \; 1.0]^\top$（纯出生地关系）
2. **接地掩码与初始实体状态 $H_0$**：
   * 问题中只出现了 `The Hobbit`（$v_1$），故接地掩码 $m_x = [1, 0, 0, 0]^\top$。
   * 根据 $H_0(i) = m_x(i) q_0$：
     $$H_0(v_1) = [1.0, \; 0.2]^\top, \quad H_0(v_2) = [0, \; 0]^\top, \quad H_0(v_3) = [0, \; 0]^\top, \quad H_0(v_4) = [0, \; 0]^\top$$

---

### 4.3 步骤二：第 1 层图传播 (Layer 1 Propagation, 使用 $q_0$)
1. **边界反馈**：
   $$B_1(v_1) = q_0 = [1.0, \; 0.2]^\top, \quad B_1(v_2)=B_1(v_3)=B_1(v_4) = [0, \; 0]^\top$$
2. **关系反馈**：
   * 依靠 $q_0 = [1.0, \; 0.2]^\top$ 计算门控 $\gamma_0 = \sigma(W_r q_0 + b_r)$。由于 $q_0$ 第 1 维高，假设算出的门控为 $\gamma_0 = [0.9, \; 0.1]^\top$（开启第 1 维“作者”通道，抑制第 2 维）。
   * 简化起见设 $\psi_1$ 为恒等映射，则调制后的第 1 层关系特征为：
     $$\bar{R}_1(r_1:\text{author}) = [1.0, 0.0]^\top \odot [0.9, 0.1]^\top = [0.9, \; 0.0]^\top$$
     $$\bar{R}_1(r_2:\text{wrote}) = [0.9, \; 0.0]^\top, \quad \bar{R}_1(r_3:\text{born\_in}) = [0.0, \; 0.1]^\top$$
3. **消息传递与聚合（公式 4）**：
   * 只有 $v_1$ 的上一层状态 $H_0(v_1) \neq \mathbf{0}$，因此只有从 $v_1$ 出发的边 $e_{1 \to 2}$ 能产生非零邻居消息：
     * **对于 $v_1$**：无入边，$u_{1, v_1} = B_1(v_1) = [1.0, \; 0.2]^\top$。
     * **对于 $v_2$（Tolkien）**：收到来自 $v_1$ 沿 $r_1(\text{author})$ 的消息：
       $$u_{1, v_2} = B_1(v_2) + H_0(v_1) \odot \bar{R}_1(r_1) = [0, 0]^\top + [1.0, 0.2]^\top \odot [0.9, 0.0]^\top = [0.9, \; 0.0]^\top$$
     * **对于 $v_3, v_4$**：由于 $H_0(v_2) = [0, 0]^\top$，暂未收到任何消息，$u_{1, v_3} = u_{1, v_4} = [0, \; 0]^\top$。
4. **实体状态更新（公式 5）**：
   * 当信号到达 $v_2$（Tolkien）时，线性层 $W_1$ 结合 $v_2$ 自身作为“人物实体”的上下文特征，激活其人物属性。经过更新后得到第 1 层实体状态 $H_1$：
     $$H_1(v_1) = [1.0, \; 0.2]^\top \quad (\text{种子书籍已确认})$$
     $$H_1(v_2) = [0.8, \; 0.9]^\top \quad (\text{成功定位作者 Tolkien，且唤醒人物传记维度！})$$
     $$H_1(v_3) = [0.0, \; 0.0]^\top, \quad H_1(v_4) = [0.0, \; 0.0]^\top$$

---

### 4.4 步骤三：第 1 层后的查询演化 (Query Evolution: $q_0 \to q_1$)
现在模型完成了第 1 跳，看看 QueryFlow 如何把“找到了托尔金”转化为新的查询条件：
1. **计算全图注意力摘要（公式 6–7）**：
   * 用 $q_0 = [1.0, \; 0.2]^\top$ 对 $H_1$ 计算内积得分（设 $\sqrt{d} \approx 1.414$）：
     * $H_1(v_1)^\top q_0 = 1.0 \times 1.0 + 0.2 \times 0.2 = 1.04$
     * $H_1(v_2)^\top q_0 = 0.8 \times 1.0 + 0.9 \times 0.2 = 0.98$
     * $H_1(v_3)^\top q_0 = 0, \quad H_1(v_4)^\top q_0 = 0$
   * Softmax 归一化后，注意力权重集中在已激活的 $v_1$ 和新发现的 $v_2$ 上：$a_{1, v_1} \approx 0.36, \; a_{1, v_2} \approx 0.34, \; a_{1, v_3} = 0.15, \; a_{1, v_4} = 0.15$。
   * 加权求和并归一化得到图摘要 $z_1 = [0.63, \; 0.38]^\top$（包含了刚发现的 $v_2$ 的高第 2 维特征）。
2. **门控循环更新（公式 8–9，$\alpha=1$）**：
   * `GRUCell(z_1, q_0)` 识别出第 1 维（找作者）需求已在图摘要 $z_1$ 中得到满足，因此遗忘门衰减第 1 维，同时强化尚未完成的第 2 维（找出生点）。
   * 经过转移门控 $g_1$ 与层归一化 $\text{LN}_q$ 后，得到**演化后的查询状态 $q_1$**：
     $$q_1 = [0.1, \; 1.0]^\top$$
   * **对比**：查询向量从 $q_0 = [1.0, \; 0.2]^\top$（找书的作者）成功演变为 $q_1 = [0.1, \; 1.0]^\top$（找该人物的出生地）！

---

### 5. 步骤四：第 2 层图传播 (Layer 2 Propagation, 使用演化后的 $q_1$)
到了第 2 层，正是**固定查询**与 **QueryFlow** 分道扬镳的关键时刻：
1. **关系反馈的戏剧性转变（公式 3）**：
   * 输入演化后的 $q_1 = [0.1, \; 1.0]^\top$，关系门控变为 **$\gamma_1 = [0.1, \; 0.9]^\top$**（关闭第 1 维“著作”通道，全力开启第 2 维“出生地”通道）！
   * 调制后的第 2 层关系嵌入为：
     $$\bar{R}_2(r_2:\text{wrote}) = [1.0, 0.0]^\top \odot [0.1, 0.9]^\top = [0.1, \; 0.0]^\top \quad (\text{被强烈抑制！})$$
     $$\bar{R}_2(r_3:\text{born\_in}) = [0.0, 1.0]^\top \odot [0.1, 0.9]^\top = [0.0, \; 0.9]^\top \quad (\text{被强烈激活！})$$
2. **从中间实体 $v_2$（Tolkien）向外传播消息（公式 4）**：
   * **流向干扰实体 $v_3$（The Lord of the Rings，沿 $r_2:\text{wrote}$）**：
     $$u_{2, v_3} = H_1(v_2) \odot \bar{R}_2(r_2) = [0.8, 0.9]^\top \odot [0.1, 0.0]^\top = [0.08, \; 0.0]^\top \quad (\text{几乎无信号})$$
   * **流向目标实体 $v_4$（Bloemfontein，沿 $r_3:\text{born\_in}$）**：
     $$u_{2, v_4} = H_1(v_2) \odot \bar{R}_2(r_3) = [0.8, 0.9]^\top \odot [0.0, 0.9]^\top = [0.0, \; 0.81]^\top \quad (\text{强信号注入！})$$
     *(注：如果是 $\alpha=0$ 的固定查询模型，此时仍用 $\gamma_0=[0.9, 0.1]^\top$，会导致 $u_{2, v_3}=[0.72, 0]^\top$ 远大于 $u_{2, v_4}=[0, 0.09]^\top$，从而错误召回《指环王》而漏掉出生地！)*
3. **最终实体状态 $H_2$**：
   $$H_2(v_1) = [1.1, \; 0.5]^\top, \quad H_2(v_2) = [0.9, \; 1.0]^\top, \quad H_2(v_3) = [0.1, \; 0.0]^\top, \quad H_2(v_4) = [0.2, \; 1.2]^\top$$

---

### 6. 步骤五：实体打分与文档读出 (Scoring & Document Readout)
1. **实体打分与 Softplus 转换（公式 10–11）**：
   将 $H_2(i)$ 与初始查询 $q_0$ 送入打分 MLP 得到 logit $s_i$，并求 $v_i = \log(1 + \exp(s_i))$：
   * $v_1$（The Hobbit）：$s_1 = 2.0 \implies v_1 = 2.13$
   * $v_2$（J.R.R. Tolkien）：$s_2 = 1.8 \implies v_2 = 1.95$
   * $v_3$（Lord of the Rings）：$s_3 = -2.0 \implies v_3 = 0.13$
   * $v_4$（Bloemfontein）：$s_4 = 2.2 \implies v_4 = 2.31$
2. **逆文档频率加权聚合算文档分（公式 12）**：
   回忆各实体的逆文档频率权重：$w_1^{\text{doc}}=1, \; w_2^{\text{doc}}=1/3 \approx 0.33, \; w_3^{\text{doc}}=1, \; w_4^{\text{doc}}=1$。
   * **文档 $D_1$（含 $v_1, v_2$）**：
     $$d_1 = 1.0 \times v_1 + \frac{1}{3} \times v_2 = 2.13 + 0.33 \times 1.95 = \mathbf{2.78}$$
   * **文档 $D_2$（含 $v_2, v_4$）**：
     $$d_2 = \frac{1}{3} \times v_2 + 1.0 \times v_4 = 0.33 \times 1.95 + 2.31 = \mathbf{2.96}$$
   * **文档 $D_3$（含 $v_2, v_3$）**：
     $$d_3 = \frac{1}{3} \times v_2 + 1.0 \times v_3 = 0.33 \times 1.95 + 0.13 = \mathbf{0.78}$$
     *(可以看到，尽管干扰文档 $D_3$ 包含了高分核心人物 `Tolkien` ($v_2$)，但由于 $v_2$ 在 3 篇文档中都出现，其贡献被稀释为 $1/3$，而 $D_2$ 独享了终点实体 `Bloemfontein` ($v_4$) 的全部高分，从而稳居第一！)*
3. **最终排序与输出**：
   排名为 $D_2 (2.96) > D_1 (2.78) \gg D_3 (0.78)$。取 Top-$2$ 返回 $\widehat{D}_2(x) = \{D_2, D_1\}$，完美覆盖金标支撑集 $D^*(x) = \{D_1, D_2\}$（此时 $\text{R@2} = 100\%, \text{FR@2} = 1.0$），交由 LLM 生成正确答案 `Bloemfontein`！

---

## 五、 实验

### 5.1 实验设置

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795016506481_image.png)

* **benchmark**：
  1. **2WikiMultiHopQA**：1,000 条问题，检索库 9,594 篇文档（基于 Wikidata 显式多跳推理路径）。
  2. **HotpotQA**：1,000 条问题，检索库 9,811 篇文档（包含桥接和实体对比问题）。
  3. **MuSiQue**：1,003 条问题，检索库 11,666 篇文档（由单跳问题严格合成的 2~4 跳问题，严防捷径推理，难度极高）。
  4. **ConcurrentQA**：1,600 条问题，检索库 2,840 篇文档（跨公共与私有异构数据分布）。
* **训练集与零样本迁移**：从 2Wiki、HotpotQA、MuSiQue 训练集各采样 20,000 条（共 60,000 条）训练 GNN 和查询控制器（单张 A100 GPU，学习率 $10^{-5}$）。注意：**ConcurrentQA 完全未参与训练，属于零样本跨分布测试（Out-of-Distribution）**。
* **评价指标**：
  * **检索指标**：文档级召回率 **R@k**（Recall@$k$）与完全召回率 **FR@k**（Full Recall@$k$，当且仅当该问题所需的**全部**支撑文档都进入 Top-$k$ 时记为 1，否则为 0）。
  * **问答生成指标**：统一使用 `Qwen3.5-9B` 生成答案，评测 **LLM-Acc**（LLM 裁判判定准确率）和 **Contain**（答案包含标准化金标字符串的比率）。

### 4.2 七大核心研究问题 (RQ1–RQ7) 实验结论

#### RQ1：端到端下游问答生成表现如何？

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795016587094_image.png)

* **全面领先 14 个基线**：QueryFlow 在四个数据集上的宏平均 **LLM-Acc 达到 0.696，Contain 达到 0.642**。
* 相比最强的图基线 **LinearRAG**（ICLR 2026），LLM-Acc 提升 **+8.0 个百分点**（0.696 vs 0.616），Contain 提升 **+6.9 个百分点**。
* 相比固定查询图检索基线 **GFM-RAG**（NeurIPS 2025），LLM-Acc 大幅提升 **+11.6 个百分点**（0.696 vs 0.580），Contain 提升 **+5.6 个百分点**。
* 在 2WikiMultiHopQA 上，QueryFlow 的 LLM-Acc 高达 **0.829**（比 LinearRAG 高出 15.0 个百分点）；在零样本未见过的 ConcurrentQA 上达到 **0.732**（比 LinearRAG 高出 7.0 个百分点）。

#### RQ2：多跳证据集检索能力如何？
| 方法                 |   Macro R@10 (%)    |   Macro FR@10 (%)   |   Macro R@30 (%)    |   Macro FR@30 (%)   | R@10 - FR@10 差距 (pp) |
| :------------------- | :-----------------: | :-----------------: | :-----------------: | :-----------------: | :--------------------: |
| ColBERTv2            |        71.20        |        46.91        |        78.63        |        58.37        |         24.29          |
| HippoRAG 2           |        74.29        |        51.38        |        80.95        |        61.59        |         22.91          |
| GFM-RAG              | $\underline{76.95}$ | $\underline{61.98}$ | $\underline{81.41}$ | $\underline{68.15}$ |  $\underline{14.97}$   |
| **QueryFlow (本文)** |      **81.93**      |      **70.38**      |      **87.12**      |      **77.78**      |       **11.55**        |
| *相比 GFM-RAG 提升*  |       *+4.98*       |       *+8.40*       |       *+5.70*       |       *+9.63*       |     *-3.42 (更优)*     |

* **核心发现 1（FR@k 的增幅远大于 R@k）**：QueryFlow 在 FR@10 和 FR@30 上的提升（+8.40 和 +9.63 pp）明显大于在平均召回率 R@10 和 R@30 上的提升（+4.98 和 +5.70 pp）。这证明了自适应查询演化的最大价值在于**找齐推理链条中缺失的最后一块互补证据**，将“部分召回”转化为“完全召回”。
* **核心发现 2（平均召回率 vs 完备恢复的辩证关系）**：在极具挑战的 MuSiQue 数据集上，HippoRAG 2 的 R@10（64.42%）略高于 QueryFlow（61.60%），但 QueryFlow 的 **FR@10（37.82%）却显著高于 HippoRAG 2（31.11%）**，且下游问答准确率也大幅领先（0.439 vs 0.291）。这有力地证明了：**单靠平均召回率 R@k 无法衡量多跳证据的完备性，FR@k 才是决定下游多跳推理成败的关键指标**。

#### RQ3：查询演化强度 $\alpha$ 的影响是什么？

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795016633729_image.png)

* 在不重新训练模型的情况下，固定模型参数，仅在推理时调节公式 (9) 中的查询更新步长 $\alpha \in \{0, 0.25, 0.5, 0.75, 1.0\}$。
* 随着 $\alpha$ 从 $0$（完全固定查询）增加到 $1.0$（完整演化），Macro R@10 从 76.66% 单调上升至 81.93%（**+5.27 pp**），Macro FR@10 从 61.78% 单调上升至 70.38%（**+8.59 pp**）。
* 在 ConcurrentQA 上，开启 $\alpha=1$ 相比 $\alpha=0$ 带来了高达 **+15.51 pp** 的 FR@10 暴涨！

#### RQ4：各模块消融实验表现如何？

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795016673770_image.png)

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795016693659_image.png)

* **去掉查询演化（w/o query evolution, $\alpha=0$）**：FR@10 暴跌 **8.60 pp**（70.38% $\to$ 61.78%）。
* **去掉边界反馈（w/o boundary feedback）**：FR@10 下降 **4.73 pp**（至 65.65%）。说明在种子实体处持续注入演化后的查询状态至关重要。
* **去掉关系反馈（w/o relation feedback）**：FR@10 下降 **3.44 pp**（至 66.94%）。说明动态门控边关系特征能有效引导邻居消息转换。
* **用最终查询 $q_L$ 替代初始查询 $q_0$ 进行打分（Readout with $q_L$）**：FR@10 下降 **1.82 pp**（至 68.56%）。验证了“用演化查询指导过程传播、用初始查询锚定最终打分”这一设计的合理性。
* **文档读出方式消融（Appendix C Table 8）**：对全图所有实体进行逆文档频率聚合（默认，FR@10 = 70.38%）显著优于仅选 Top-20 实体（67.79%）或基于 MMR 多样性筛选 Top-20 实体（67.84%），说明保留全图长尾实体的软贡献有助于捕获互补证据。

#### RQ5：不同证据集大小（跳数难度）下的恢复能力如何？

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795016746245_image.png)

* 按每个问题所需的金标文档数量 $|D^*(x)| \in \{1, 2, 3, 4\}$ 分组对比 QueryFlow 与 GFM-RAG 的 FR@10：
  * 需要 1 篇文档：+2.27 pp
  * 需要 2 篇文档（$n=3,842$）：+6.38 pp
  * 需要 3 篇文档（$n=312$）：+9.62 pp
  * **需要 4 篇文档（$n=398$，最难的多跳问题）**：从 32.16% 飙升至 50.25%，**净增 +18.09 个百分点**！
* **成对结果分析（Paired Outcomes）**：在全部 4,596 个测试问题中，QueryFlow 成功找齐了 434 个 GFM-RAG 未能找齐的问题，同时保留了 GFM-RAG 已找齐问题中的 **97.0%**（2,805 / 2,891），净增 348 个完全恢复的问题。

#### RQ6：不同检索预算 $k$ 下的表现如何？

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795016773310_image.png)

* QueryFlow 在极小文档预算下就能达到基线在大预算下的效果：QueryFlow 的 **FR@5（62.63%）已经超过了 GFM-RAG 的 FR@10（61.98%）**；QueryFlow 的 **FR@10（70.38%）更是超过了 GFM-RAG 的 FR@30（68.15%）**。这意味着我们可以向 LLM 输入更少的文档上下文，同时获得更完整的证据链。

#### RQ7：时间效率与 Token 成本如何？

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1795016826992_image.png)s

* **在线检索与问答耗时**：QueryFlow 仅需 **0.580 ks**，而 GFM-RAG 需要 5.96 ks（**耗时降低 90.3%**），HippoRAG 2 需要 1.36 ks（降低 57.3%），ToG 需要 1.19 ks（降低 51.2%）。
* **在线 Token 消耗**：QueryFlow 仅消耗 **3.59M** tokens，比 GFM-RAG（5.44M）**减少 34.1%**，比 ToG（12.7M）减少 71.7%。
* **原因剖析**：传统的迭代/图搜索方法（如 ToG）需要在每一跳调用 LLM 来决定下一步或重写查询；而 QueryFlow 的查询演化完全在 GNN 内部的潜在张量空间（Latent Tensor Space）通过矩阵运算完成，**图检索阶段实现了零 LLM API 调用**。





## 六、总结

本文提出了 **QueryFlow**，一个将“循环查询状态演化”与“图神经网络证据传播”紧密耦合的多跳图检索框架。它打破了以往神经图检索器在多层消息传递中保持查询条件静态不变的局限，通过**查询条件化的全图注意力摘要 + GRU 门控转移**动态修订共享查询状态，并借助**边界反馈**与**关系反馈**实时调控下一跳的搜索方向。在四大权威多跳 QA 数据集上，QueryFlow 在检索完备度（FR@10 提升 8.40 pp）、下游问答准确率（LLM-Acc 提升 8.0~11.6 pp）以及在线推理效率上均取得了显著突破。

总的来说做的很扎实也很亮眼：

1. **评价视角的精准切入**：明确区分了平均召回率（R@k）与完备召回率（FR@k），用极具说服力的实验数据（特别是按支撑集大小分组的 +18.09 pp 提升和 R-FR 差值分析）证明了多跳 RAG 的核心瓶颈在于“补齐最后一块短板”。
2. **“过程演化 + 终点锚定”的巧妙解耦**：在 GNN 中间层让 $q_l$ 自由演化以探索互补路径，但在最后一层实体打分时重新锚定回初始查询 $q_0$（$\text{MLP}([H_L(i); q_0])$），既赋予了模型多跳自适应转向的能力，又巧妙避免了多跳迭代常见的语义漂移（Semantic Drift）问题。
3. **无生成开销的隐空间自适应（Latent Query Evolution）**：证明了多跳检索中的“查询改写/状态更新”不一定需要昂贵的 LLM 文本生成，在 512 维的连续隐空间中用轻量级 GRU 配合图注意力摘要，不仅速度极快，而且可以进行端到端梯度训练。这对于工业界落地低延迟、低成本的 GraphRAG 系统具有极高的参考价值。



~~严肃学习（~~









