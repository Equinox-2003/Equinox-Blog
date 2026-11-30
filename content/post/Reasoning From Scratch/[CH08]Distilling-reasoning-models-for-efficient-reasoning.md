---
title: "[CH08]Distilling Reasoning Models for Efficient Reasoning"
description: "为什么国模说话一股gpt味（bushi）"
date: 2026-11-30T14:29:31+08:00
lastmod: 2026-11-30T14:29:31+08:00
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





## 零、写在前面

让能力更强的**教师模型**生成推理轨迹和答案，再让较小的**学生模型**学习这些输出。

这条路线通常比从零对小模型做强化学习更省资源。





## 一、Distilling Reasoning Models for Efficient Reasoning

### 1.1 推理任务中的模型蒸馏

模型蒸馏（model distillation）是指：用较大的 LLM，也就是**教师模型**生成的输出，训练较小的 LLM，也就是**学生模型**。

对于推理模型，教师输出通常不只包含最终答案，还包含通向答案的**中间推理轨迹**（reasoning trace）。学生要学习的是“在给定问题下，如何逐步推理并给出最终结果”。

#### 1.1.1 为什么需要蒸馏

最强的推理模型往往非常大，直接开发、部署和调用都很昂贵。例如，DeepSeek-R1 有 6,710 亿参数，远超大多数实践者本地硬件所能承受的规模。

DeepSeek-R1 团队通过蒸馏这个 6,710 亿参数的教师模型，得到了更小的模型变体。我们遵循同样的基本思想，但把规模缩小到可以操作的范围：

- **教师模型**：DeepSeek-R1；额外还比较 Qwen3 235B-A22B 生成的训练数据。
- **学生模型**：Qwen3 0.6B base model。
- **训练方式**：硬蒸馏，即用教师生成的 token 作为监督目标。
- **硬件规模**：完整蒸馏训练约需 15 GB GPU 显存。

DeepSeek-R1 论文的结论：在其实验设置中，蒸馏得到的小模型可以优于用强化学习单独训练的相近规模模型。这里的关键是：**小模型获得了强教师已经总结出的高质量推理行为，而不必完全依靠自己从奖励信号中摸索。**



#### 1.1.2 硬蒸馏、软蒸馏与混合蒸馏

![e925f9ce-318f-4ef9-9220-805c858b47b9.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1796024997625_e925f9ce-318f-4ef9-9220-805c858b47b9.png)

> *硬蒸馏用教师生成的 token 训练学生；软蒸馏用教师的完整输出分布训练学生。*

##### 1.1.2.1 纯硬蒸馏（hard distillation）

教师生成文本，学生直接拟合这些文本 token。每个位置上，目标类别就是教师实际选中的

下一个 token。

用公式表达，给定问题提示 `x`、教师目标序列 `y = (y₁, ..., yₙ)`，硬蒸馏最小化：
$$
\mathcal{L}_{\text{hard}}

= -\frac{1}{n}\sum_{t=1}^{n}

\log p_{\text{student}}(y_t \mid x, y_{<t})
$$
硬蒸馏本质上就是**在合成数据上做监督微调**（supervised fine-tuning，SFT）。它也是 DeepSeek-R1 较小蒸馏模型采用的方式。

纯硬蒸馏最大的实践优势是：**只需要教师生成的文本，不需要教师 logits。**

##### 1.1.2.2 纯软蒸馏（soft distillation）

学生不只学习教师选中的那个 token，还要学习教师在**整个词表上的概率分布**。训练目标通常是最小化学生分布与教师分布之间的 KL 散度（Kullback–Leibler divergence）。

软蒸馏提供的信息更丰富：它不仅告诉学生“教师选了什么”，还告诉学生“教师认为哪些备选 token 也合理”。但它要求训练时能够访问教师的 logits 或 log-probabilities。

##### 1.1.2.3 硬蒸馏与软蒸馏结合

这种经典知识蒸馏同时使用两类监督：

- 用教师实际输出 token 计算硬目标损失；
- 用教师完整输出分布计算软目标损失。

#### 1.1.3 三种方式的实践比较

| 方式        | 学生需要学习什么       | 是否需要教师 logits | 数据存储成本           |
| ----------- | ---------------------- | ------------------- | ---------------------- |
| 纯硬蒸馏    | 教师实际生成的 token   | 否                  | 低，保存文本即可       |
| 纯软蒸馏    | 教师在整个词表上的分布 | 是                  | 高，需保存大量概率分布 |
| 硬 + 软蒸馏 | 实际 token 与完整分布  | 是                  | 高                     |

### 1.2 为推理蒸馏生成数据集

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1796026468259_image.png)

第一步是准备训练数据。学生模型仍然是 **Qwen3 0.6B base model**。

训练问题来自 MATH 训练划分中的 **12,000 道数学题**。这些题目与 MATH-500 评估集不重叠。

区别在于监督信号从哪里来：

- **RLVR**：采样多条学生回答，用验证器把最终答案与标准答案比较，得到奖励。
- **蒸馏**：把问题交给已有推理模型 DeepSeek-R1，收集它的回答作为目标序列。

也就是说：

- RLVR 的训练信号来自“**学生答案 vs. 标准答案**”。
- 蒸馏的训练信号来自“**学生答案 vs. 教师答案**”。

#### 1.2.1 离线生成教师数据

蒸馏的一个实际优势是：**教师数据可以在训练学生之前一次性生成并保存。**

为全部 12,000 道题生成教师回答可能耗时且耗资源。作者已经用 OpenRouter 托管的 671B DeepSeek-R1 预先生成数据集，API 费用约 **50 美元**。因此学习本章时不必重新生成数据，直接加载现成文件即可。

如果希望复现数据生成过程，补充材料位于：https://github.com/rasbt/reasoning-from-scratch/tree/main/ch08/02_generate_distillation_data。

### 1.3 加载用于蒸馏的 MATH 训练数据

本节加载上一节提到的 DeepSeek-R1 蒸馏数据。每条样本包含：

- 数学问题；
- 推理轨迹；
- 最终答案。

后两者共同构成监督微调的目标。

```python
import json
import requests
from pathlib import Path


def load_distill_data(
    local_path=None,
    partition="deepseek-r1-math-train",
    save_copy=True,
):
    if local_path is None:
        local_path = f"{partition}.json"
    local_path = Path(local_path)

    url = (
        "https://huggingface.co/datasets/rasbt/math_distill"
        "/resolve/main/data/"
        f"{partition}.json"
    )
    backup_url = (
        "https://f001.backblazeb2.com/file/reasoning-from-scratch/"
        f"MATH/{partition}.json"
    )

    if local_path.exists():  # A
        with local_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        size_kb = local_path.stat().st_size / 1e3
        print(f"{local_path}: {size_kb:.1f} KB (cached)")
        return data

    assert partition in (
        "deepseek-r1-math-train",
        "deepseek-r1-math500",
        "qwen3-235b-a22b-math-train",
        "qwen3-235b-a22b-math500",
    )

    try:  # B
        r = requests.get(url, timeout=30)
        r.raise_for_status()
    except requests.RequestException:
        print("Using backup URL.")
        r = requests.get(backup_url, timeout=30)
        r.raise_for_status()

    data = r.json()

    if save_copy:  # C
        with local_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        size_kb = local_path.stat().st_size / 1e3
        print(f"{local_path}: {size_kb:.1f} KB")

    return data


math_train = load_distill_data()
print(f"Dataset size: {len(math_train)}")
```

| 标注 | 含义                                               |
| ---- | -------------------------------------------------- |
| `#A` | 本地已有缓存就直接读取，避免重复下载。             |
| `#B` | 优先从 Hugging Face 下载，请求失败时使用备份地址。 |
| `#C` | 将数据保存为本地 JSON，下次运行可跳过下载。        |

可以抽一条看看：

```python
from pprint import pprint

pprint(math_train[4])
```

```text
{
    "gtruth_answer": "6",
    "message_content": "Sam worked \\( x \\) days and did...",
    "message_thinking": "Okay, let's see. Sam was hired for 20 days...",
    "problem": "Sam is hired for a 20-day period...",
}
```

然后我们需要格式化教师回答：

`format_distilled_answer` 将推理轨迹包在 `<think>...</think>` 中，随后追加最终回答。

```python
def format_distilled_answer(entry):
    content = str(entry["message_content"]).strip()
    if not content:
        raise ValueError("Missing non-empty 'message_content' field.")

    thinking = str(entry["message_thinking"]).strip()
    return f"<think>{thinking}</think>\n\n{content}"


print(format_distilled_answer(math_train[4]))
```

```text
<think>Okay, let's see. Sam was hired for 20 days. Each day he works, he earns
$60...So answer is 6 days not worked.</think>
Sam worked \( x \) days and did not work \( y \) days. We know:...
Sam did not work \(\boxed{6}\) days.
```

> **`<think>` 标签不是蒸馏的必要条件。** 它们的作用是显式分隔推理轨迹与最终回答，使输出更容易解析。例如界面可以隐藏冗长推理，只向用户展示标签外的最终回答。

数据集带有标准答案，因此可以先评估 DeepSeek-R1 在这批训练题上的表现。

```python
from reasoning_from_scratch.ch07 import download_from_github

_ = download_from_github(
    "ch03/02_math500-verifier-scripts/evaluate_json.py"
)
```

然后在终端运行：

```bash
uv run evaluate_json.py \
  --json_path "deepseek-r1-math-train.json" \
  --gtruth_answer gtruth_answer \
  --generated_text message_content
```

```text
Accuracy: 90.6% (10871/12000)
```

### 1.4 构造训练样本

现在把原始 JSON 样本转换为模型可以直接消费的训练样本。主要工作包括：

1. 统一格式化提示与答案；
2. 将文本转换成 token ID；
3. 保存 token 序列及提示长度；
4. 过滤过长样本；
5. 划分训练集与验证集。

#### 1.4.1 为什么蒸馏要提前 token 化

RLVR 中，每个训练样本通常只采样一次，随后就丢弃，所以可以在训练过程中即时准备。
**蒸馏不同：同一批学生会反复学习多个 epoch。**因此，更高效的做法是：

- 只格式化和 token 化一次；
- 保存处理后的样本；
- 在每个 epoch 中重复使用。

教师数据收集完成后，蒸馏通常比 RLVR 更容易迭代，这也是一个重要实践原因。

#### 1.4.2 加载 Qwen3 reasoning tokenizer

```python
from reasoning_from_scratch.qwen3 import (
    download_qwen3_small,
    Qwen3Tokenizer,
)


def load_reasoning_tokenizer(local_dir="qwen3"):
    download_qwen3_small(
        kind="reasoning", tokenizer_only=True, out_dir=local_dir
    )

    tokenizer_path = Path(local_dir) / "tokenizer-reasoning.json"
    tokenizer = Qwen3Tokenizer(
        tokenizer_file_path=tokenizer_path,
        apply_chat_template=True,
        add_generation_prompt=True,
        add_thinking=True,
    )

    return tokenizer


tokenizer = load_reasoning_tokenizer()
```

- `tokenizer_only=True`：只下载 tokenizer，不下载模型权重。
- `apply_chat_template=True`：使用 Qwen3 聊天模型风格的提示包装。
- `add_generation_prompt=True`：在助手回答前加入起始标记。
- `add_thinking=True`：为推理模型的思考阶段配置相应模板行为。

可以看一眼格式：

```python
prompt = "Sam is hired for a 20-day period..."
prompt_ids = tokenizer.encode(prompt)
decoded_prompt = tokenizer.decode(prompt_ids)
print(decoded_prompt)
```

```text
<|im_start|>user
Sam is hired for a 20-day period...<|im_end|>
<|im_start|>assistant
```

其中：

- `<|im_start|>user` 标记用户消息开始；
- `<|im_end|>` 标记当前消息结束；
- `<|im_start|>assistant` 标记助手回答开始。

#### 1.4.3 格式化并 token 化整个数据集

`build_examples` 分三步：

1. 渲染并 token 化提示；
2. 格式化并 token 化教师答案；
3. 拼接两部分，记录提示长度，供后面计算答案区域损失使用。

```python
from reasoning_from_scratch.ch03 import render_prompt


def build_examples(data, tokenizer):
    examples = []
    skipped = 0

    for entry in data:
        try:
            # A
            prompt = render_prompt(entry["problem"])
            prompt_ids = tokenizer.encode(prompt)

            # B
            target_answer = format_distilled_answer(entry)
            answer_ids = tokenizer.encode(
                target_answer, chat_wrapped=False
            )

            # C
            token_ids = (
                prompt_ids + answer_ids + [tokenizer.eos_token_id]
            )

            if len(token_ids) < 2:
                skipped += 1
                continue

            # D
            examples.append({
                "token_ids": token_ids,
                "prompt_len": len(prompt_ids),
            })
        except (KeyError, TypeError, ValueError):
            # E
            skipped += 1

    return examples, skipped


examples, skipped = build_examples(math_train, tokenizer)

print("Number of examples:", len(examples))
print("Number of skipped examples:", skipped)
```

| 标注 | 含义                                   |
| ---- | -------------------------------------- |
| `#A` | 将问题渲染为聊天提示。                 |
| `#B` | token 化教师推理轨迹与最终答案。       |
| `#C` | 合并提示、答案和 EOS。                 |
| `#D` | 保存提示长度，后续损失忽略提示 token。 |
| `#E` | 跳过格式错误、字段缺失等样本。         |

#### 1.4.4 过滤并划分数据集

token 化后还要检查序列长度、过滤过长样本，并留出一小部分验证数据，

写一个计算样本长度的接口：

```python
def compute_length(examples, answer_only=False):
    lengths = []
    for ex in examples:
        total = len(ex["token_ids"])
        length = total - ex["prompt_len"] if answer_only else total
        lengths.append(length)

    avg_len = round(sum(lengths) / len(lengths))

    shortest_len = min(lengths)
    longest_len = max(lengths)
    shortest_idx = lengths.index(shortest_len)
    longest_idx = lengths.index(longest_len)

    print(f"Average: {avg_len} tokens")
    print(f"Shortest: {shortest_len} tokens (index {shortest_idx})")
    print(f"Longest: {longest_len} tokens (index {longest_idx})")

```

再写一个过滤过长样本的接口：

```python
def filter_examples_by_max_len(examples, max_len=2048):
    filtered_examples = [
        s for s in examples
        if len(s["token_ids"]) <= max_len
    ]

    print("Original:", len(examples))
    print("Filtered:", len(filtered_examples))
    print("Removed:", len(examples) - len(filtered_examples))

    return filtered_examples


filtered_examples = filter_examples_by_max_len(
    examples, max_len=2048
)
```

然后划分一下训练集和验证集：

```python
import random

rng = random.Random(123)
rng.shuffle(filtered_examples)

train_examples = filtered_examples[25:]
val_examples = filtered_examples[:25]

print("Number of train examples:", len(train_examples))
print("Number of validation examples:", len(val_examples))
```

```text
Number of train examples: 6670
Number of validation examples: 25
```

### 1.5 加载预训练模型

数据准备完成后，开始真正的蒸馏训练。首先加载预训练的 Qwen3 base model，

先加载 model：

```python
import torch

from reasoning_from_scratch.ch02 import get_device
from reasoning_from_scratch.ch03 import (
    load_model_and_tokenizer,
)

device = get_device()

model, _ = load_model_and_tokenizer(
    which_model="base",
    device=device,
    use_compile=False,
)
```

### 1.6 计算训练损失与验证损失

接下来实现蒸馏的训练信号：**答案区域上的交叉熵损失**。同一计算也会用于验证集，以监控训练进展。

交叉熵对深度学习读者并不陌生。在普通分类中，目标类别通常是一个离散标签；在 LLM 中，每个位置的“类别”就是词表中的下一个 token。

我们可以计算平均负 log-probability：

```python
from reasoning_from_scratch.ch06 import sequence_logprob

token_ids = train_examples[5730]["token_ids"]
prompt_len = train_examples[5730]["prompt_len"]

tok = torch.tensor(token_ids, dtype=torch.long, device=device)

with torch.no_grad():
    seq_logprob = sequence_logprob(model, tok, prompt_len)
    num_answer_tokens = tok.numel() - prompt_len
    avg_logprob = -seq_logprob / num_answer_tokens

print(f"Average logprob: {avg_logprob:.2f}")
```

```text
Average logprob: 1.68
```

PyTorch 的 `cross_entropy` 能完成同样的核心计算，而且效率更高。

```python
# A
input_ids = tok[:-1].unsqueeze(0)
target_ids = tok[1:]
logits = model(input_ids).squeeze(0)

# B
first_answer_logit_idx = max(prompt_len - 1, 0)
answer_logits = logits[first_answer_logit_idx:]
answer_targets = target_ids[first_answer_logit_idx:]

# C
with torch.no_grad():
    ce_mean_direct = torch.nn.functional.cross_entropy(
        answer_logits, answer_targets
    )

print(f"Cross-entropy: {ce_mean_direct:.2f}")
```

```text
Cross-entropy: 1.68
```

然后定义一下单样本蒸馏损失：

```python
def compute_example_loss(model, example, device):
    token_ids = example["token_ids"]
    prompt_len = example["prompt_len"]

    # A
    input_ids = torch.tensor(
        token_ids[:-1], dtype=torch.long, device=device
    ).unsqueeze(0)
    target_ids = torch.tensor(
        token_ids[1:], dtype=torch.long, device=device
    )

    logits = model(input_ids).squeeze(0)

    # B
    answer_start = max(prompt_len - 1, 0)
    answer_logits = logits[answer_start:]
    answer_targets = target_ids[answer_start:]

    # C
    loss = torch.nn.functional.cross_entropy(
        answer_logits, answer_targets
    )
    return loss


# D
with torch.no_grad():
    loss = compute_example_loss(
        model, train_examples[5730], device
    )

print(f"Loss: {loss:.2f}")
```

```text
Loss: 1.68 
```

| 标注 | 含义                               |
| ---- | ---------------------------------- |
| `#A` | 构造右移一位的输入—目标对。        |
| `#B` | 忽略提示位置，只保留蒸馏答案区域。 |
| `#C` | 计算交叉熵。                       |
| `#D` | 验证封装函数与前面结果一致。       |

然后写一个接口计算多个样本平均损失：

```python
@torch.no_grad()
def evaluate_examples(model, examples, device):
    was_training = model.training
    # A
    model.eval()
    total_loss = 0.0
    num_examples = 0

    # B
    for example in examples:
        loss = compute_example_loss(model, example, device)
        total_loss += loss.item()
        num_examples += 1

    # C
    if was_training:
        model.train()

    # D
    return total_loss / num_examples


# E
train_loss = evaluate_examples(
    model, train_examples[:3], device
)
print(f"Train loss (3 examples): {train_loss:.2f}")

val_loss = evaluate_examples(
    model, val_examples[:3], device
)
print(f"Validation loss (3 examples): {val_loss:.2f}")
```

| 标注 | 含义                             |
| ---- | -------------------------------- |
| `#A` | 临时切换到评估模式。             |
| `#B` | 累加每个样本的损失。             |
| `#C` | 若之前处于训练模式，计算后恢复。 |
| `#D` | 返回样本级平均损失。             |
| `#E` | 用小样本子集快速检查当前损失。   |

```text
Train loss (3 examples): 0.98
Validation loss (3 examples): 1.02
```

### 1.7 实现蒸馏训练循环

数据和损失都准备好后，进入训练loop。

写一个蒸馏训练 loop：

```python
import time


def train_distillation(
    model,
    train_examples,
    val_examples,
    device,
    epochs=2,
    lr=5e-6,
    grad_clip_norm=None,
    seed=123,
    log_every=50,
    checkpoint_dir="checkpoints",
    csv_log_path=None,
):
    # A
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()

    total_steps = epochs * len(train_examples)
    global_step = 0
    rng = random.Random(seed)

    if csv_log_path is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        csv_log_path = f"train_distill_metrics_{timestamp}.csv"
    csv_log_path = Path(csv_log_path)

    # B
    for epoch in range(1, epochs + 1):
        # C
        epoch_examples = list(train_examples)
        rng.shuffle(epoch_examples)

        # D
        for example in epoch_examples:
            global_step += 1

            # E
            optimizer.zero_grad()

            # F
            loss = compute_example_loss(model, example, device)

            # G
            loss.backward()

            # H
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), grad_clip_norm
                )

            # I
            optimizer.step()

            # J
            if log_every and global_step % log_every == 0:
                val_loss = evaluate_examples(
                    model=model,
                    examples=val_examples,
                    device=device,
                )
                model.train()
                print(
                    f"[Epoch {epoch}/{epochs} "
                    f"Step {global_step}/{total_steps}] "
                    f"train_loss={loss.item():.4f} "
                    f"val_loss={val_loss:.4f}"
                )
                append_csv_metrics(
                    csv_log_path=csv_log_path,
                    epoch_idx=epoch,
                    total_steps=global_step,
                    train_loss=loss.item(),
                    val_loss=val_loss,
                )

        # K
        ckpt_path = save_checkpoint(
            model=model,
            checkpoint_dir=checkpoint_dir,
            step=global_step,
            suffix=f"epoch{epoch}",
        )

        print(f"Saved checkpoint to {ckpt_path}")
    return model


def save_checkpoint(model, checkpoint_dir, step, suffix=""):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"-{suffix}" if suffix else ""
    ckpt_path = (
        checkpoint_dir /
        f"qwen3-0.6B-distill-step{step:05d}{suffix}.pth"
    )
    torch.save(model.state_dict(), ckpt_path)
    return ckpt_path


def append_csv_metrics(
    csv_log_path,
    epoch_idx,
    total_steps,
    train_loss,
    val_loss,
):
    if not csv_log_path.exists():
        csv_log_path.write_text(
            "epoch,total_steps,train_loss,val_loss\n",
            encoding="utf-8",
        )
    with csv_log_path.open("a", encoding="utf-8") as f:
        f.write(
            f"{epoch_idx},{total_steps},{train_loss:.6f},"
            f"{val_loss:.6f}\n"
        )
```

| 标注 | 训练步骤                              |
| ---- | ------------------------------------- |
| `#A` | 初始化 AdamW 优化器；模型已提前加载。 |
| `#B` | 遍历训练 epoch。                      |
| `#C` | 每个 epoch 开始时打乱训练样本。       |
| `#D` | 遍历当前 epoch 的样本。               |
| `#E` | 清空上一轮梯度。                      |
| `#F` | 计算当前样本的交叉熵损失。            |
| `#G` | 反向传播梯度。                        |
| `#H` | 可选：裁剪过大梯度，提高稳定性。      |
| `#I` | 更新模型参数。                        |
| `#J` | 定期在验证集上评估并记录指标。        |
| `#K` | 每个 epoch 结束时保存检查点。         |

跑一个示例看一下：

```python
torch.manual_seed(0)  # A

train_distillation(
    model,
    train_examples=train_examples[:10],  # B
    val_examples=val_examples[:10],      # B
    device=device,
    epochs=2,
    lr=5e-6,
    grad_clip_norm=1.0,  # C
    seed=123,
    log_every=5,
    csv_log_path="train_distill_metrics.csv",
)

# A 固定 PyTorch 随机种子，便于复现这个短演示
# B 只用很小的子集，让 notebook 运行保持轻量
# C 与第 6 章一致，使用梯度裁剪
```

```text
[Epoch 1/2 Step 5/20] train_loss=0.9648 val_loss=0.9082
[Epoch 1/2 Step 10/20] train_loss=0.9844 val_loss=0.8871
Saved checkpoint to checkpoints/qwen3-0.6B-distill-step00010-epoch1.pth
[Epoch 2/2 Step 15/20] train_loss=0.8008 val_loss=0.8707
[Epoch 2/2 Step 20/20] train_loss=0.7148 val_loss=0.8586
Saved checkpoint to checkpoints/qwen3-0.6B-distill-step00020-epoch2.pth
```

尽管只有 10 个训练样本，验证损失仍从 0.9082 降到 0.8586。
更重要的是，验证损失在独立留出样本上下降，提供了“并非只记住训练样本”的初步信号。

每个 epoch 保存检查点，便于：

- 中断后继续实验；
- 比较不同训练阶段；
- 在 MATH-500 上分别评估。

### 1.8 评估蒸馏模型

先跑一下完整流程：

```python
from reasoning_from_scratch.ch07 import download_from_github

download_from_github(
    "ch08/04_train_with_distillation/distill.py"
)
```

```bash
uv run distill.py \
  --data_path deepseek-r1-math-train.json \
  --validation_size 25 \
  --epochs 3 \
  --lr 1e-5 \
  --max_seq_len 2048 \
  --use_think_tokens \
  --grad_clip 1.0
```

绘制一下loss；

```python
import csv
import matplotlib.pyplot as plt


def plot_distill_metrics(csv_path="train_distill_metrics.csv"):
    total_steps, train_losses, val_losses, epoch_bounds = (
        [], [], [], {}
    )

    # A
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            step = int(row["total_steps"])
            epoch = int(row["epoch"])
            total_steps.append(step)
            train_losses.append(float(row["train_loss"]))
            val_losses.append(float(row["val_loss"]))
            epoch_bounds.setdefault(epoch, [step, step])[1] = step

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(total_steps, train_losses, label="train_loss", alpha=0.3)
    ax.plot(total_steps, val_losses, label="val_loss")
    ax.set_xlabel("Total Steps")
    ax.set_ylabel("Loss")
    ax.legend()

    # B
    epoch_axis = ax.secondary_xaxis("bottom")
    epoch_axis.spines["bottom"].set_position(("outward", 45))
    epochs = sorted(epoch_bounds)
    epoch_axis.set_xticks(
        [
            (epoch_bounds[epoch][0] + epoch_bounds[epoch][1]) / 2
            for epoch in epochs
        ]
    )
    epoch_axis.set_xticklabels(epochs)
    epoch_axis.set_xlabel("Epoch")

    plt.tight_layout()
    plt.show()


plot_distill_metrics("deepseek-r1-2048_distill_metrics.csv")
```

| 标注 | 含义                                     |
| ---- | ---------------------------------------- |
| `#A` | 从 CSV 读取并绘制训练、验证损失。        |
| `#B` | 增加第二横轴，在 step 轴下方显示 epoch。 |

![image.png](https://8504cc9c.cloudflare-imgbed-8qo.pages.dev/file/1796030304965_image.png)

- 浅蓝色 `train_loss`：当前训练样本在当前 step 的损失，波动大。
- 橙色 `val_loss`：小型固定留出验证集上的损失，更平滑，更适合判断总体进展。

验证损失先快速下降，然后逐渐变平，说明：

1. 学生确实从教师数据中学到了东西；
2. 初始阶段收益明显；
3. 后续训练的边际收益递减。

可以尝试更大的学习率或不同学习率调度，我们得到的这条曲线整体健康。训练损失也可以像验证损失一样在固定子集上计算，但会增加训练开销；对于判断蒸馏进展，验证损失更值得关注。

然后可以测一下 MATH-500：

```python
download_from_github(
    "ch03/02_math500-verifier-scripts/evaluate_math500.py"
)
```

```bash
uv run evaluate_math500.py \
  --dataset_size 500 \
  --which_model reasoning \
  --max_new_tokens 4096 \
  --checkpoint_path \
  "run_11/checkpoints/distill/qwen3-0.6B-distill-step06682-epoch1.pth"
```

### 1.9 推理模型的未来方向

原书讨论了四个可能继续发展的方向。

**方向一：继续改进 training recipe**

在可预见的未来，一个总体模式仍然成立：

1. 开发更强的推理教师；
2. 收集高质量推理轨迹；
3. 蒸馏到更小的学生模型。

DeepSeek-R1 推广的训练配方还可能继续细化：

- 旗舰大模型使用 RLVR；
- 较小模型使用蒸馏，以追求计算效率。

> 现在的小模型也都越来越强了，比如 qwen 3.8 27B，可以期待一下 qwen4 27B：）

**方向二：推理时优化**

推理模型不应始终生成同样长的回答。

- 有些任务适合简短直接的回答；
- 有些任务需要更详细的多步推理。

因此，应用层可以更自动、更灵活地分配推理预算：

- 什么时候要求简短答案；
- 什么时候分配更多推理预算；
- 什么时候提前停止。

比如OpenAI 在 2025 年推出 GPT-5 时加入的 “auto” 模式，说明系统可以调节推理投入与推理轨迹长度。

> 这类工作这两年倒是挺多的，各家的 agent 产品也都有类似的功能了。比如 agy 的 Orchestrator

**方向三：改进 RLVR 的奖励生成**

当前很多 RLVR 工作仍主要依赖最终答案奖励，尤其在数学和代码任务中。未来可以加入**过程奖励**，检查中间推理步骤，而不只看最终结果。

原书认为，过程奖励可能提供更丰富的训练信号，帮助学生形成更可靠的推理策略。例如 DeepSeek-Math-V2 论文展示了在训练中评判整个回答可以改善推理表现：
https://arxiv.org/abs/2511.22570。

**方向四：推理模型作为智能体引擎**

推理模型还可能成为更大智能体应用的核心引擎，例如编程智能体与工具调用系统。此时模型不只需要解一道数学题，还要：

- 制定计划；
- 调用工具；
- 从失败中恢复；
- 协调较长工作流。

因此，奖励设计也需要超越“数学答案正确”与“代码答案正确”，扩展到：

- 工具使用是否成功；
- 信息检索是否有效；
- 是否遵守政策；
- 多步骤工作流是否完成。

这会进一步推动**多奖励训练**：同时优化多个目标，而不是只依赖一个正确性分数。蒸馏仍会很重要，因为它可以把这些复杂行为从昂贵的大系统迁移到更小、更便宜、甚至可本地运行的模型中。





## 二、REFERENCE

[Build a Reasoning Model (From Scratch)，Sebastian Raschka](https://www.manning.com/books/build-a-reasoning-model-from-scratch?utm_source=raschka&utm_medium=affiliate&utm_campaign=book_raschka2&a_aid=raschka&a_bid=4c3c5398&chan=mm_github)

[reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch/tree/main)























