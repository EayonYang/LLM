# 从本地 GPT 理解 KV Cache 和 FlashAttention

本项目的 `LLM_test-v1.ipynb` 从历史 token 的平均值推到了自注意力的加权和。接到 [gpt.py](gpt.py) 的 `CausalSelfAttention.forward` 里，就是 `c_attn → Q/K/V → QKᵀ → 因果掩码 → softmax → 乘 V`。KV Cache 问的是「**下一轮有哪些输入可以直接复用？」FlashAttention 问的是「这一轮的加权和怎样分块算完？**」

## KV Cache 复用历史 K 和 V

### 为什么因果注意力允许缓存

把 token 理解成一句话中依次到来的字。Q 描述当前位置要找什么，K 描述每个位置如何被匹配，V 则是匹配后可汇入结果的信息。生成时，新 token 加在句尾。由于因果掩码，旧位置原来只能看自己和更早的位置，句尾变长也不会改变它能看到的内容。每层都遵守这一点，所以**在推理模式、权重固定且位置编号不变时，旧位置各层的 K、V 可以继续使用**。新一轮只需要新位置发起查询，历史 Q 所对应的输出已经算过了。[Transformers 的缓存说明](https://huggingface.co/docs/transformers/en/cache_explanation)

假设 prompt 是 `[A, B, C]`，模型接下来生成 `D`、`E`。

| 调用 | 这次送进模型的 token | 每层可用的 K、V | 用哪个位置预测 |
| --- | --- | --- | --- |
| Prefill | A、B、C | 现算 A、B、C | C 的 logits 预测 D |
| 第一次 Decode | D | 缓存 A、B、C，现算 D | D 的 logits 预测 E |
| 第二次 Decode | E | 缓存 A、B、C、D，现算 E | E 的 logits 预测下一个 token |

本例模型有 3 层、3 个头、每头 16 维。单条提示词长度为 3 时，**每层**的 K 和 V 分别是 `[1, 3, 3, 16]`。输入 D 后，每层的 Q 是 `[1, 3, 1, 16]`，K、V 则分别是 `[1, 3, 4, 16]`。所以注意力分数是 `[1, 3, 1, 4]`。新 token 仍要给所有可见的历史位置打分。

### 两个必须对齐的位置

在 [kv_cache.py](kv_cache.py) 里，从 `forward_with_cache` 读到 `_cached_attention`。缓存是一组逐层的 `(K, V)`，`torch.cat(..., dim=-2)` 沿 token 维追加。假设已经缓存 3 个 token，这次一次输入 D、E。

- `wpe` 必须取绝对位置 `3, 4`，它们在完整前缀里就是第 4、5 个位置。
- 注意力分数矩阵只有 2 行、5 列，需从原下三角掩码取第 3、4 行（从 0 数）。矩阵应当长成下面这样。

```text
        A B C D E
Q(D)    1 1 1 1 0
Q(E)    1 1 1 1 1
```

本项目的 `GPT.generate` 把超过 `block_size=128` 的输入裁成最近 128 个 token，再从位置 0 开始编号。窗口一旦向右移动，保留下来的 token 的绝对位置变了，深层表示也曾依赖被移出的 token。为了和原来生成逻辑一致，`generate_with_cache` 用新窗口重建缓存。直接从缓存头部删掉一个 K、V 会让这个 GPT 算出不同的结果。

### 省下哪些计算

设当前前缀长度为 `T`，每头维度为 `d`。只看单层单头的 attention，一次整段重算的矩阵乘法约为 `O(T²d)`，使用缓存后单 token Decode 约为 `O(Td)`。缓存路径也省去了旧位置重复计算的投影和 MLP。Prefill 仍需要处理整段 prompt。

代价是每层要存两份随序列变长的张量。普通多头注意力的缓存字节数是 `2 × 层数 × batch × 头数 × T × d × 每元素字节数`。按当前模型的 128 个位置和 FP32 算，单条序列的 K、V 张量约占 144 KiB。这份实现每轮用 `torch.cat` 复制并追加历史，便于观察形状。把缓存预先分配好，再按当前位置写入，可以去掉每轮拼接产生的复制。[Transformers 的缓存策略](https://huggingface.co/docs/transformers/en/kv_cache)

## FlashAttention 分块计算同一个加权和

### 为什么不能每块各做一次 Softmax

原实现先算出完整的 `[batch, heads, T, T]` 分数，再做掩码、Softmax 和 `@ V`。对于某一行 Q，Softmax 的分母是**所有可见 key**的指数之和。只拿这一行的一部分 key 做 Softmax，会给每一块分配总和为 1 的权重。把这些结果相加会改变注意力。

分块时，每个 query 只要记三样东西。设该行已经看过的分数为 `sᵢ`，相应的向量为 `vᵢ`。

| 代码变量 | 记录的量 |
| --- | --- |
| `running_max` | 当前最大分数 `m = max(sᵢ)` |
| `running_sum` | 以 `m` 为基准的分母 `ℓ = Σ exp(sᵢ − m)` |
| `running_value` | 同一基准下的向量分子 `u = Σ exp(sᵢ − m) · vᵢ` |

来了一块新分数时，先取新最大值 `m′ = max(m, max(本块分数))`。之前的统计是按旧基准 `m` 算的，所以旧的 `ℓ` 和 `u` 都乘上 `exp(m − m′)`，再加上本块按 `m′` 算的贡献。所有块结束后输出 `u / ℓ`。分子、分母里的 `exp(−m′)` 会相消，得到原来对整行做 Softmax 再乘 V 的结果。[FlashAttention 论文第 3 节](https://arxiv.org/pdf/2205.14135)

拿一行数字手算。第一块的分数是 `[0, 0]`，对应的 V 是 `[2, 4]`。此时 `m=0, ℓ=2, u=6`。第二块的分数是 `ln(2)`，对应的 V 是 `8`。新最大值让旧统计乘上 `1/2`，得到 `ℓ′ = 2×0.5+1 = 2` 和 `u′ = 6×0.5+8 = 11`，输出 `5.5`。完整 Softmax 的三个权重是 `[1/4, 1/4, 1/2]`，加权结果也是 `5.5`。

### 从公式读到代码

打开 [flash_attention.py](flash_attention.py) 的 `online_causal_attention`。外层循环拿一个 Q 块，内层依次拿 K、V 块。整块都在未来时可以跳过，同一块内再按绝对行列位置屏蔽未来。每个 Q 块处理完后输出对应行的结果。代码在训练模式下把 dropout 应用在分子里的权重上，分母仍用完整权重和，和原实现对 Softmax 权重做 dropout 的含义一致。

GPU 上的 FlashAttention 把这些步骤融合进内核，将当前分块留在片上存储，减少在 GPU 显存（HBM）和片上存储之间读写大矩阵。因果注意力依旧要处理约一半的 QK 配对，计算量的阶仍是 `O(T²d)`。真正变化的是中间结果的存取，GPU 版反向传播还会用保存的逐行统计重算局部注意力，省去为反向保存整张概率矩阵。[FlashAttention 论文第 3 节](https://arxiv.org/pdf/2205.14135)

这里的 `online` 路径演示数学和分块，Python 循环会调度多次 PyTorch 操作，普通 autograd 负责保存反向需要的中间量。切换到 `sdpa` 路径时，PyTorch 根据设备、dtype 和形状选内核。为了兼容你已有的 checkpoint，模型仍持有原来预先注册的 `bias` 掩码缓冲区。新路径自行处理因果掩码。[PyTorch 的 SDPA 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

## 对照实验

在项目根目录下，激活项目环境后运行。

```bash
python -B -m 2_PreTrain.kv_cache
python -B -m 2_PreTrain.flash_attention
```

KV Cache 演示比较分段输入后的 logits 和整段 logits，再比较贪心生成的 token。FlashAttention 演示在同一套权重上依次运行原实现、在线 Softmax 和 CPU 上的 SDPA，输出全模型 logits 的最大误差。不同的累加顺序可能产生浮点舍入差异。

有支持的 CUDA 设备时，可以用以下代码只允许 SDPA 选择 FlashAttention 后端。输入不受该后端支持时，这个调用会报错，方便确认后端是否跑通。[PyTorch 的 SDPA 后端选择](https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html)

```python
from importlib import import_module
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from utils import load_checkpoint

model, tok, _ = load_checkpoint("2_PreTrain/checkpoint/local-best.pt", device="cuda")
model = model.half()
flash = import_module("2_PreTrain.flash_attention")
flash.enable_flash_attention(model, implementation="sdpa")
ids = torch.tensor([tok.encode("Hello, world")], device="cuda")
with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    logits, _ = model(ids)
```

可以用这两个问题检查理解。为什么只给一行 `Q(D)` 时，普通从左上角开始的 `1 × 4` 下三角掩码会算错？它只会留住 A，而 D 应该能看 A 到 D。为什么第二块的分数增大时，`running_sum` 和 `running_value` 都要缩放？它们必须换到同一个指数基准，最后相除才对应完整 Softmax。实际系统可以在 Prefill 里用融合 attention 处理整个 prompt，再用 KV Cache 服务后续 Decode。这两种优化对应生成的两个独立问题。
