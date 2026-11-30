---
title: "[CH07]Improving GRPO for reinforcement learning"
description: "完整的 GRPO 实现"
date: 2026-11-16T14:34:14+08:00
lastmod: 2026-11-16T14:34:14+08:00
draft: false

categories:
  - Reasoning From Scratch
tags:
  - LLM
  - RLHF
  - RLVR

toc: true
math: true
mermaid: true
cover: https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1790353663827_image.png
---

<!--more-->





## 一、Improving GRPO for Reinforcement Learning

### 1.1 改进 GRPO

这次要加入之前的 GRPO 实现省略了 **KL 损失项**，以及一些 trick。

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1794813085148_image.png)

### 1.2 GRPO 性能指标

第 6 章跑了一个很短的 GRPO 训练循环，一次短 run 可以看到类似这样的输出：

```
[Step 1/50] loss=-0.0000 reward_avg=0.000 avg_resp_len=5.5
[Step 2/50] loss=-0.0000 reward_avg=0.000 avg_resp_len=6.8
[Step 3/50] loss=0.3592 reward_avg=0.250 avg_resp_len=7.8
[Step 4/50] loss=2.7401 reward_avg=0.250 avg_resp_len=56.5
[Step 5/50] loss=3.3214 reward_avg=0.500 avg_resp_len=251.2
# ...
```

我们可以跑一次 GPRO 训练

```python
from pathlib import Path
import requests

def download_from_github(rel_path, out=None):
    github_raw_base = ( #A
        "https://raw.githubusercontent.com/rasbt/"
        "reasoning-from-scratch/refs/heads/main/"
    )

    rel_path = Path(rel_path)
    #B
    out = Path(out) if out is not None else Path(rel_path.name)

    if out.exists(): #C
        size_kb = out.stat().st_size / 1e3
        print(f"{out}: {size_kb:.1f} KB (cached)")
        return out

    #D
    r = requests.get(github_raw_base + rel_path.as_posix())
    r.raise_for_status()

    out.write_bytes(r.content)
    size_kb = out.stat().st_size / 1e3
    print(f"{out}: {size_kb:.1f} KB")
```

```python
download_from_github(
    "ch06/02_rlvr_grpo_scripts_intro/rlvr_grpo_original_no_kl.py"
)
```

然后可以跑一次：

```bash
python rlvr_grpo_original_no_kl.py \
--steps 500 \
--max_new_tokens 1024
```

```text
✓ qwen3/qwen3-0.6B-base.pth already up-to-date
[Step 1/500] loss=-0.0000 reward_avg=0.000 tok/sec=13.3 avg_resp_len=6.4
[Step 2/500] loss=-0.3649 reward_avg=0.125 tok/sec=13.7 avg_resp_len=6.6
[Step 3/500] loss=10.0437 reward_avg=0.125 tok/sec=32.2 avg_resp_len=33.6
[Step 4/500] loss=-0.0000 reward_avg=0.000 tok/sec=10.0 avg_resp_len=2.8
[Step 5/500] loss=-0.0000 reward_avg=0.000 tok/sec=35.8 avg_resp_len=95.8
[Step 6/500] loss=6.6892 reward_avg=0.500 tok/sec=36.5 avg_resp_len=257.9
[Step 7/500] loss=-0.0000 reward_avg=0.000 tok/sec=31.7 avg_resp_len=697.1
[Step 8/500] loss=4.7342 reward_avg=0.625 tok/sec=33.2 avg_resp_len=124.5
[Step 9/500] loss=-0.0000 reward_avg=0.000 tok/sec=22.5 avg_resp_len=577.0
[Step 10/500] loss=-0.0000 reward_avg=0.000 tok/sec=33.9 avg_resp_len=378.4
[Step 11/500] loss=-0.0000 reward_avg=1.000 tok/sec=25.1 avg_resp_len=227.1
[Step 12/500] loss=-0.0000 reward_avg=0.000 tok/sec=34.6 avg_resp_len=342.1
[Step 13/500] loss=-0.0000 reward_avg=0.000 tok/sec=30.2 avg_resp_len=196.8
[Step 14/500] loss=-0.0000 reward_avg=1.000 tok/sec=36.5 avg_resp_len=235.2
[Step 15/500] loss=-0.0000 reward_avg=1.000 tok/sec=29.3 avg_resp_len=170.9
[Step 16/500] loss=-0.0000 reward_avg=1.000 tok/sec=30.8 avg_resp_len=270.1
```

然后就要对这次训练做一些检查了。

先搓一个绘图函数：

```python
import csv
import matplotlib.pyplot as plt

def moving_average(values, window_fraction=0.25):
    window_size = max(1, int(window_fraction * len(values)))
    smoothed = []

    for i in range(len(values)):
        start_idx = max(0, i - window_size + 1)
        window_mean = sum(values[start_idx : i + 1]) / (i - start_idx + 1)
        smoothed.append(window_mean)

    return smoothed

def plot_grpo_metrics(csv_path, columns, save_as=None):
    data = {name: {"steps": [], "values": []} for name in columns}

    with Path(csv_path).open(newline="") as f: #B
        reader = csv.DictReader(f)
        for row in reader:
            if not row or not row.get("step"):
                continue

            step = int(row["step"]) #C

            for name in columns:
                value_str = row.get(name)
                if value_str:
                    data[name]["steps"].append(step)
                    data[name]["values"].append(float(value_str))

    #D
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(6, 4))
    axes = axes.ravel()

    for i, name in enumerate(columns):
        steps = data[name]["steps"]
        values = data[name]["values"]

        if not values: #E
            fig.delaxes(axes[i])
            continue

        if name == "eval_acc": #F
            axes[i].bar(steps, values, width=20)
        else:
            axes[i].plot(steps, values, alpha=0.4)
            axes[i].plot(steps, moving_average(values))

        axes[i].set_ylabel(name)

    for j in (2, 3):
        if axes[j] in fig.axes:
            axes[j].set_xlabel("Step")

    plt.tight_layout()
    if save_as is not None:
        plt.savefig(save_as)
    plt.show()
```

| 标注 | 含义                                                         |
| ---- | ------------------------------------------------------------ |
| `#A` | 平滑掉噪声信号，以便看出训练过程中的长期趋势                 |
| `#B` | 打开并读取 CSV 日志文件                                      |
| `#C` | 用训练步数作为所有指标共享的 x 轴                            |
| `#D` | 创建一个固定的 2×2 网格，好把 loss、奖励、响应长度等并排展示 |
| `#E` | 跳过数据里不存在的指标                                       |
| `#F` | 评估准确率用柱状图，因为我们没有每一步的数据                 |

绘制一下：

```python
plot_grpo_metrics(
    "ch06_rlvr_grpo_original_no_kl_metrics.csv",
    columns=["loss", "reward_avg", "avg_response_len", "eval_acc"]
)
```

![2997bef3-701b-4963-941b-c01225ad3f06.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1794814585477_2997bef3-701b-4963-941b-c01225ad3f06.png)

**平均响应长度**起初应该上升，同时伴随准确率改善，
不过在**第 400 步之前**的后期出现了一次明显的下滑。
与预训练相比，**loss 数值本身信息量较小，主要起一个"健全性检查"的作用**。整体而言 loss 应当保持相对稳定。

**平均奖励**也应当随时间上升。原则上，平均奖励达到 1.00 意味着**所有采样出来的响应都是对的**，但它同时也意味着**训练信号消失了**。到了那个点，继续训练大概率没什么用，提前停止可以省下时间和资源。

最后，**在外部目标任务上的表现**（这里用 MATH-500 准确率衡量）应当改善。
但这次训练，准确率一开始是上升的，但随后开始下降，这**指向了训练过程中的问题和不稳定**。

总的来说，这次训练**早期见效很快，但大约 50 步之后收益就开始递减**。

一个可能的原因是**底层算法本身在长程跑时不太稳定**。另一种可能的解释是**后面的训练样本更难**，但这解释不了评估准确率的下降，因为评估准确率是**每 50 步在同一批 500 个 MATH-500 测试样本上算出来的**。

### 1.3 更高级的 GRPO 性能指标

除了上面这一小组用于监控 GRPO 训练的基础指标，还有若干额外指标对**理解训练动态**很有用，

#### 1.3.1 Advantage

作为 GRPO 算法的一部分，我们会计算所谓的**优势（advantages）**。除了它们在损失计算里的角色，这些数值对**分析和理解训练动态**同样有用。

我们计算 Advantage 的两个统计量，样本均值以及标准差：
$$
\text{adv\_avg} = \frac{1}{N} \sum_{i=1}^{N} A_i \quad \text{以及} \quad \text{adv\_std} = \sqrt{\frac{1}{N-1} \sum_{i=1}^{N} (A_i - \bar{A})^2}
$$


```python
import torch

def compute_advantage_stats(rewards_list):
    #A
    rewards = torch.tensor(rewards_list)
    advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4)

    #B
    adv_avg = advantages.mean().item()
    adv_std = advantages.std().item()

    return advantages, adv_avg, adv_std
```

| 标注 | 含义                                                         |
| ---- | ------------------------------------------------------------ |
| `#A` | 下面的奖励和优势，正是我们在 GRPO 里**本来就已经在算**的东西 |
| `#B` | 现在，我们额外再算出它的平均值（mean）和标准差（std）        |

#### 1.3.2 Entropy

熵衡量模型在生成下一个 token 时**有多不确定**。**高熵**意味着概率分散在很多可能的 token 上，这会鼓励探索。**低熵**意味着大部分概率集中在单个 token 上，模型变得越来越确定（deterministic）。
它也可能是在提示**训练崩塌**——模型不再探索，只是反复产出同样的输出。

我们写一个函数来计算 logprob 和 平均熵：

```python
def sequence_logprob_and_entropy(model, token_ids, prompt_len):
    #A
    logits = model(token_ids.unsqueeze(0)).squeeze(0).float()
    logprobs = torch.log_softmax(logits, dim=-1)

    targets = token_ids[1:]
    selected = logprobs[:-1].gather(1, targets.unsqueeze(-1)).squeeze(-1)

    #B
    selected_answer_logprobs = selected[prompt_len - 1:]
    logp_all_steps = torch.sum(selected_answer_logprobs)

    #C
    all_answer_logprobs = logprobs[:-1][prompt_len - 1:]
    if all_answer_logprobs.numel() == 0: #D
        entropy_all_steps = logp_all_steps.new_tensor(0.0)
    else:
        #E
        all_answer_probs = torch.exp(all_answer_logprobs)
        #F
        plogp = all_answer_probs * all_answer_logprobs
        #G
        step_entropy = -torch.sum(plogp, dim=-1)
        #H
        entropy_all_steps = torch.mean(step_entropy)

    return logp_all_steps, entropy_all_steps
```

#### 1.3.3 绘制新的 GRPO 指标

因为要计算新的指标，所以要对之前的训练脚本进行修改。

新版：

```python
download_from_github(
    "ch07/03_rlvr_grpo_scripts_advanced/7_3_plus_tracking.py"
)
```

然后再跑一次训练，绘图看一下：

![6b67385f-191c-411e-9ea8-7efcec2b5e8a.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1794816495805_6b67385f-191c-411e-9ea8-7efcec2b5e8a.png)

advantage 均值一直为0是预期结果。

advantage 的标准差则更有信息量。**训练早期方差相对较高**，说明模型产出的 rollout 质量跨度很大。
随着时间推移，advantage 标准差**逐渐下降并稳定下来**，意味着 rollout 之间的质量变得更接近。
关键在于：**只要 advantage 标准差保持非零且相对稳定（即数值不要大幅波动），就还有可用的学习信号，训练就还在发生。**

接下来看熵。**训练早期熵相对较低且相当平坦**，说明模型的行为在很大程度上是确定性的。

在实践中，**提高采样温度**会让 rollout 更多样，但它**不改变模型自身的底层熵**。

在训练后期，**大约第 200 步之后**，熵有相当明显的上升。这意味着下一个 token 的概率更分散了，模型行为更接近随机。**非常低的熵**也可能是崩塌的征兆——模型反复产出相同或极为相似的输出。

在本轮中，把熵和**上升的平均奖励**、**没有消失的优势标准差**放在一起看，说明这仍然是**某种程度上的健康探索**，而不是崩塌。这也和前面 MATH-500 评估准确率**保持在 30%–40% 区间**相吻合——不算好，但也没接近零。

### 1.4 策略裁剪

Clip（裁剪）策略比率在 PPO 中就已经有了。作用是**限制过大的模型权重更新**，让训练更稳定，尤其是在**长时间**运行时。我们理想中想看到的，是**模型性能不再像前面那样明显下滑**。

#### 1.4.1 计算裁剪后的策略比率

**裁剪后的策略比率**衡量的是：当前策略（也就是正在被训练的那个 LLM）相对于它**自己的一个早期版本**变化了多少。

在之前我们这样计算 loss：
$$
L_{PG} = -\frac{1}{N} \sum_{i=1}^{N} A_i \sum_{t=1}^{T_i} \log p_W \left( y_t^{(i)} \mid y_{<t}^{(i)}, x^{(i)} \right)
$$
在 PPO 论文中的带Clip的定义是这样的：
$$
L^{\text{CLIP}}(\theta) = - \mathbb{E}_{t} \left[ \min \left( r_t(\theta) \hat{A}_t, \text{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon) \hat{A}_t \right) \right]
$$
于是我们改进后的式子可以写成：
$$
L^{\text{CLIP}}(\theta) = - \frac{1}{N} \sum_{i=1}^{N} \min \left( r_i(\theta) A_i, \text{clip}(r_i(\theta), 1 - \epsilon, 1 + \epsilon) A_i \right)
$$


我们可以这样计算 advantate：

```python
# ...     #A

#B
rewards = torch.tensor([1., 1., 0., 0.])

#C
logprobs = torch.tensor([-7.9243, -20.1546, -16.6130, -23.3677])

advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4)

pg_loss = -(advantages.detach() * logprobs).mean()
print("Policy gradient loss:", pg_loss)
```

| 标注 | 含义                              |
| ---- | --------------------------------- |
| `#A` | 计算 rollout 的代码为简洁起见省略 |
| `#B` | 计算奖励                          |
| `#C` | 计算序列 logprob                  |



然后加入clip计算loss：

```python
adv = advantages.detach()             #A

unclipped = ratio * adv
clipped = clipped_ratio * adv

obj = torch.where(
    adv >= 0, #B
    torch.minimum(unclipped, clipped), #C
    torch.maximum(unclipped, clipped), #D
)

clipped_pg_loss = -torch.mean(obj)
policy_ratio = torch.mean(ratio)

print("Clipped policy gradient loss:", clipped_pg_loss)
print("Policy ratio:", policy_ratio)

给出带梯度裁剪的latex
```

#### 1.4.2 clip 策略比率训练

改进后的训练脚本：

```python
download_from_github(
    "ch07/03_rlvr_grpo_scripts_advanced/7_4_plus_clip_ratio.py"
)
```

```bash
uv run 7_4_plus_clip_ratio.py \
    --steps 500 \
    --max_new_tokens 1024
```

然后绘图：

```python
plot_grpo_metrics(
    "7_4_plus_clip_ratio_metrics.csv",
    columns=["loss", "reward_avg", "avg_response_len", "eval_acc"]
)
```

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1794817621112_image.png)

与之前的训练相比，**使用裁剪策略比率的训练确实更稳定**：在 **400 步左右**那个位置，平均奖励和评估准确率**都看不到下降**。

### 1.5 KL 散度

KL 是 **Kullback–Leibler divergence（KL 散度）** 的缩写，它衡量**当前策略**（也就是正在被训练的 LLM）**偏离参考策略多少**，参考策略通常是**训练开始时的那个原始模型**。

KL 项充当一种**约束**（技术上叫**正则项，regularizer**），它抑制过大的更新，让模型保持在原始行为附近，从而防止剧烈的或不稳定的变化。
这和我们前面引入的**裁剪策略比率**密切相关：

- 用裁剪策略比率，我们限制了**单个更新步**能有多大；
- KL 项则是控制模型变化幅度的**另一种机制**。
- **裁剪策略比率更侧重于限制每一步之间的变化，而 KL 项通常用来在整条训练轨迹上更长期地控制变化。**

关于 KL 散度：https://equinox.wiki/post/math/kl%E6%95%A3%E5%BA%A6/

#### 1.5.1实现 KL 散度

然后在 GRPO 损失计算里加入 KL 项

```python
import copy

kl_coeff = 0.0       #A

if kl_coeff: #B
    ref_model = copy.deepcopy(model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False
else:
    ref_model = None


def compute_grpo_loss_with_kl(
    model,
    ref_model, #C
    # ...
    kl_coeff=0.02, #D
):
    roll_logps, roll_ref_logps, roll_rewards, samples = [], [], [], []
    # ...

    for _ in range(num_rollouts):
        token_ids, prompt_len, text = sample_response(
        # ...
        )

        if kl_coeff: #E
            with torch.no_grad():
                ref_logp = sequence_logprob(
                    ref_model, token_ids, prompt_len
                )
        else:
            ref_logp = None

        reward = reward_rlvr(text, example["answer"])

        roll_rewards.append(reward)
        roll_logps.append(logp)
        if kl_coeff:
            roll_ref_logps.append(ref_logp)

        # ...

    rewards = torch.tensor(roll_rewards, device=device)
    advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4)

    logps = torch.stack(roll_logps)
    if kl_coeff:
        ref_logps = torch.stack(roll_ref_logps).detach()

    pg_loss = -(advantages.detach() * logps).mean()


    if kl_coeff: #F
        kl_loss = kl_coeff * torch.mean(logps - ref_logps)
    else:
        kl_loss = torch.tensor(0.0, device=logps.device)


    loss = pg_loss + kl_loss #G
```

#### 1.5.2 用 KL loss 训练

新的训练脚本：

```python
download_from_github(
    "ch07/03_rlvr_grpo_scripts_advanced/7_5_plus_kl.py"
)
```

```python
uv run 7_5_plus_kl.py \
    --steps 500 \
    --max_new_tokens 1024
```

然后绘图：

```python
plot_grpo_metrics(
    "7_5_plus_kl_metrics.csv",
    columns=["loss", "reward_avg", "avg_response_len", "eval_acc"]
)
```

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1794819010261_image.png)

可以看到，**头 50 步把模型性能从略高于 15% 的准确率明显提升到了大约 40%**。
随后我们看到**一次彻底崩塌**：损失值爆炸，平均奖励趋向 0。与此伴随的是**评估准确率也崩向 0%**。

手工检查生成的响应可以发现，模型最终开始产出**无意义的文本和随机 token**，比如 `"framework.raises Self profess(import"`。

出现这种行为有几个可能原因。

**第一**，KL 项是用**答案 token 上求和的 logprob** 计算的，也就是 `kl_loss = kl_coeff * mean(new_logps - ref_logps)`。
结果就是，**更长的序列天然导致更大的 KL 值**。

这可能**无意中鼓励非常长的输出**——我们确实观察到响应长度在增长——并因此让训练失稳。

**第二**，一旦奖励在**第 200 步左右崩塌到 0**，KL 项就成了**唯一剩下的梯度信号来源**。当所有奖励都是零时，优势也是零，于是策略梯度损失不再贡献任何梯度。但 KL 项仍然活跃，并开始**主导**更新。

这意味着 KL 损失项会把模型推向**更高的熵和接近均匀的 token 分布**，这同时解释了**日益随机的输出**和**跌到 0.0% 的评估准确率**。

其实也可以把其他评估指标也画出来，例如 `"policy_ratio"`、`"adv_avg"`、`"adv_std"`、`"entropy_avg"`，**确认熵变得非常大**。

虽然 KL 项是 GRPO 算法的标准组成部分，但**这两年多篇工作报告说，模型不带 KL 项反而训练得更好**。
例子包括 **Dr. GRPO、Olmo 3 和 DeepSeek-V3.2**，它们都观察到**减小或省略 KL 项时稳定性或性能有所提升**。

> 另一种思路是：**不删掉 KL 项，而是想办法让带 KL 的训练更稳**。有几种做法。
>
> **第一**，把 `kl_coeff` 从 `0.02` 调小（例如 `0.001`）以削弱 KL 惩罚，
>
> **第二**，既然我们看到响应长度一直在增长直到撞上上限，另一个选项是**对序列 logprob 做长度归一化**——除以生成的 token 数，从而近似"平均每 token 的 logprob"。这可以削弱"靠加长响应来累积更大绝对 logprob 差"的动机。
>
> **第三**，用一个**基于重要性采样的重加权 KL 项**，这是 DeepSeek-V3.2 提出的。
> 把
>
> ```python
> kl_loss = kl_coeff * torch.mean(logps - ref_logps)
> ```
>
> 换成
>
> ```python
> kl_loss = (
>     kl_coeff * torch.mean(torch.exp(new_logps - old_logps)
>     * (new_logps - ref_logps)
> )
> ```
>
> 这里，重要性权重 `torch.exp(new_logps - old_logps)` 用来**修正"rollout 是由旧策略生成的"这件事**，它会**下调**当前策略很少会产出的样本、**上调**当前策略常产出的样本。
>
> **最后**，我们可以**加一个小的格式奖励**，防止优势全部塌到零。

### 1.6 加入显式的格式奖励

到目前为止，训练模型时我们只用了一种可验证奖励：**答案正确性奖励**。在实践中，这已经足够用 RLVR 训练出推理模型了。

但另一种也很常见的做法是使用**一个或多个辅助奖励**，例如一个**格式奖励**，用来检查生成的答案是否遵循了某些格式规范。

#### 1.6.1 使用 `<think>` token

一些推理模型，例如 **DeepSeek-R1** 和 **Qwen3**，会用到 `<think>` 和 `</think>` 这两个特殊 token。这些 `<think>` token 是**普通的文本 token**，用来标记模型中间推理的**开始和结束**。

**先加载 base 模型的 tokenizer：**

```python
from reasoning_from_scratch.ch02 import get_device
from reasoning_from_scratch.ch03 import load_model_and_tokenizer

device = get_device()
model, tokenizer_base = load_model_and_tokenizer(
    which_model="base",
    device=device,
    use_compile=False
)
```

```python
print(tokenizer_base.encode("<think>"))
```

输出是 `[13708, 766, 29]`，这意味着 tokenizer 把 `<think>` token **拆成了若干子词 token**，说明 `<think>` **不在**这个 tokenizer 的词表里。

我们可以用它们把 `<think>` 加进去：

```python
tokenizer_base._tok.add_special_tokens(
  ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
)
```

```python
print(tokenizer_base.encode("<think>"))
print(tokenizer_base.encode("</think>"))
```

输出是单个 token `[151667]` 和 `[151668]`。

**然后 加载 reasoning 模型的 tokenizer：**

```python
from reasoning_from_scratch.qwen3 import Qwen3Tokenizer
from reasoning_from_scratch.qwen3 import download_qwen3_small

download_qwen3_small(
    kind="reasoning", tokenizer_only=True, out_dir="qwen3"
)

tokenizer_path = Path("qwen3") / "tokenizer-reasoning.json"
tokenizer = Qwen3Tokenizer(tokenizer_file_path=tokenizer_path)
```

```python
print(tokenizer.encode("<think>"))
print(tokenizer.encode("</think>"))
```

和用 `tokenizer_base` 时一样，这返回 `[151667]` 和 `[151668]`。

我们写一个函数：**当 `<think>` 和 `</think>` 都出现在输出里、且顺序正确时返回 1.0，否则返回 0.0**：

```python
def reward_format(
    token_ids,
    prompt_len,
    start_think_id=151667,
    end_think_id=151668,
):
    try:
        gen = token_ids[prompt_len:].tolist()
        return float(
            gen.index(start_think_id) < gen.index(end_think_id)
        )
    except ValueError:
        return 0.0
```

然后在 GRPO 损失函数里加入格式奖励：

```python
def compute_grpo_loss_plus_format_reward(
    # ...
    format_reward_weight=1.0, #A
):
    # ...

        logp = sequence_logprob(model, token_ids, prompt_len)
        rlvr_reward = reward_rlvr(text, example["answer"])

        #B
        format_reward = reward_format(token_ids, prompt_len)        # NEW
        reward = rlvr_reward + format_reward_weight * format_reward # NEW

    # ...
```

| 标注 | 含义                                                         |
| ---- | ------------------------------------------------------------ |
| `#A` | 一个设置参数，让我们能调节格式奖励相对于已有正确性奖励的**幅度** |
| `#B` | 新增的格式奖励两行，把之前的奖励改成由**正确性奖励 + 格式奖励**共同构成 |

**然后 为 `<think>` token 更新后的提示词渲染函数：**

```python
def render_prompt_with_think_tokens(prompt):
    template = (
        "You are a helpful math assistant.\n"
        "When solving the problem, first write your reasoning inside <think> and </think> tags.\n"
        "Then write the final result on a new line in the exact format:\n"
        "\\boxed{ANSWER}\n\n"
        f"Question:\n{prompt}\n\nAnswer:"
    )
    return template
```

#### 1.6.2 训练模型输出 `<think>` token

准备一下新版的训练脚本：

```python
download_from_github(
    "ch07/03_rlvr_grpo_scripts_advanced/7_6_plus_format_reward.py"
)
```

运行：

```bash
uv run 7_6_plus_format_reward.py \
    --steps 500 \
    --max_new_tokens 1024
```

绘图：

```python
plot_grpo_metrics(
    "7_6_plus_format_reward_metrics.csv",
    columns=["loss", "reward_avg", "avg_response_len", "eval_acc"]
)
```

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1794820421904_image.png)

模型起初在改善，但随后**评估准确率开始变差，而平均奖励大致保持不变**。评估准确率的下降，看起来与模型在那之后产出的**响应长度变短**相关。

我们进一步看一下别的指标：

```python
plot_grpo_metrics(
    "7_6_plus_format_reward_metrics.csv",
    columns=["reward_avg", "format_reward_avg", "adv_std", "entropy_avg"],
)
```

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1794820515484_image.png)

对模型性能下降的一种可能解释是：
**模型仅仅因为遵循了 `<think>` 标签格式，就拿到了太多的奖励**。换句话说，**模型没有把足够的精力放在答案正确性上**（见 `reward_avg`）。

缓解办法之一，是**降低格式奖励的强度**，例如把默认的 `format_reward_weight` 从 `1.0` 降到 `0.1`。
另一个选项是把格式奖励做成**条件化的**，即**只有当答案也正确时才给予**。在当前设置下，格式奖励**不管答案对不对都会发**。

#### 1.6.3 更多 GRPO 版本和 trick

就 RLVR + GRPO 而言，我们已经学到：**可调整的地方非常多**。除了改动学习率、最大响应长度、提示词格式这类基本设置之外，
还有近乎无穷的设置与改动可以尝试，
其中**把某一个改动、或少数几个改动彻底探索清楚，就足以成为一个小型研究团队花上一个月甚至一年的研究课题**。

算法会继续变化和演进，这是意料之中的事。但**理解它背后的基本原理和总体思路**很重要——只有懂了基础，才能真正理解并欣赏这些改进。

**DeepSeek-R1 成功之后的几个月里**，许多研究者提出了对原版 GRPO 算法的改动，同时改善了**训练稳定性**和**最终性能**。
下面是从 **DAPO、Dr. GRPO、DeepSeek-V3.2 等**工作中挑选的一份清单：

1. Zero gradient signal filtering（零梯度信号过滤）— *DAPO*
2. Active sampling（主动采样）— *DAPO*
3. Switch from sequence- to token-level loss（从序列级损失换成 token 级损失）— *DAPO*
4. No KL loss（不要 KL 损失）— *DAPO 与 Dr. GRPO*
5. Clip higher（往上多裁一点）— *DAPO*
6. Truncated importance sampling（截断重要性采样）— *VERL*
7. No standard deviation normalization（不做标准差归一化）— *Dr. GRPO*
8. KL tuning with domain-specific KL strengths; zero for math（按领域设置 KL 强度，数学取零）— *DeepSeek-V3.2*
9. Reweighted KL（重新加权的 KL）— *DeepSeek-V3.2*
10. Off-policy sequence masking（离策略序列掩码）— *DeepSeek-V3.2*
11. Keep sampling mask for top-p / top-k（保留 top-p / top-k 的采样掩码）— *DeepSeek-V3.2*
12. Keep original GRPO advantage normalization（保留原版 GRPO 的优势归一化）— *DeepSeek-V3.2*
13. Per-reward group-wise normalization before aggregation（每个奖励先在组内归一化再聚合）— *GDPO*
14. Sequence-level importance sampling and clipping（序列级重要性采样与裁剪）— *GSPO*
15. Clip importance-sampling weights rather than token updates（裁重要性权重，而不是裁 token 更新）— *CISPO*





## 二、REFERENCE

[Build a Reasoning Model (From Scratch)，Sebastian Raschka](https://www.manning.com/books/build-a-reasoning-model-from-scratch?utm_source=raschka&utm_medium=affiliate&utm_campaign=book_raschka2&a_aid=raschka&a_bid=4c3c5398&chan=mm_github)

[reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch/tree/main)

















