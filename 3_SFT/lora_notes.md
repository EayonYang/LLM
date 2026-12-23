# 从现有 SFT 理解 LoRA 微调

在 `LLM_test.ipynb` 的 SFT 部分，先加载预训练权重，再用 `SFTDataset → Trainer → GPT` 做 next-token prediction。LoRA 可以接在同一条链上。数据、label 移位和交叉熵照常运行，变化发生在优化器能更新的参数上。

预训练的 `CausalLMDataset` 和 SFT 的 `SFTDataset` 在训练时都把真实历史 token 作为输入，这就是 Teacher Forcing。SFT 还会把 prompt 对应的目标设为 `-1`，让交叉熵只监督回答与 EOS 的预测。实际生成时，模型才把自己刚输出的 token 放回前缀。把这三件事分开想，就能看清 LoRA 要回答的问题是「同一个训练目标允许调整哪些权重？」

## 在本项目的 QKV 投影上加一条分支

本项目的 GPT 用 `block.attn.c_attn` 把 48 维隐藏向量变成 144 维，再切成 Q、K、V 三段。假设我们把原权重记作 `W₀`，原 bias 记作 `b`。LoRA 冻结这两项，添加一个更新量。

```text
ΔW = (α / r) · B A
y  = W₀x + b + (α / r) · B(Ax)
```

按 PyTorch 的 `[out_features, in_features]` 约定，`W₀` 的形状是 `[144, 48]`。取 `r=4` 时，A 是 `[4, 48]`，B 是 `[144, 4]`。直观上，A 从 48 个输入特征里提取 4 个组合，B 再把这 4 个数分配到 144 个输出方向。每一行的权重增量都由 A 的 4 行线性组合而成，所以 `rank(ΔW) ≤ 4`。基座矩阵仍保有原本的秩，低秩约束只作用于更新量。这一点体现了 LoRA 的假设。预训练已经学到许多可复用的表示，下游任务可以尝试通过少量更新方向调整这些表示。[LoRA 论文第 4 节](https://arxiv.org/html/2106.09685#S4)

| 参数 | 每层数量 |
| --- | ---: |
| 原 QKV 投影的权重 `W₀` | `144 × 48 = 6,912` |
| LoRA 新增的 A、B | `4 × 48 + 144 × 4 = 768` |

模型 3 层合计训练 2,304 个参数。相对加入 LoRA 后的整个模型，这是约 0.0237%。本例对融合的 QKV 投影用一组 A、B，所以 Q、K、V 的增量共享 A 提取的 4 个方向。`alpha=8`、`rank=4` 让分支缩放因子等于 2。Rank 控制更新量最多有几个独立方向，Alpha 参与控制分支的幅度。

## 初始化和梯度

[lora.py](lora.py) 的 `LoRALinear.forward` 做两次窄矩阵投影，无需在每次前向先构造完整的 `ΔW`。初始化时 A 随机、B 为 0，所以 `BA=0`。这保证刚插入 LoRA、关闭 dropout 时，输出与加载的基座一致。[LoRA 论文第 4.1 节](https://arxiv.org/html/2106.09685#S4.SS1)

设 `G = ∂loss/∂ΔW`，`s = α/r`。链式法则给出 `∂loss/∂A = s · BᵀG` 和 `∂loss/∂B = s · GAᵀ`。首步 B 为 0，因此 A 的梯度为 0。随机初始化的 A 允许 B 首步获得梯度。B 更新后，梯度就可以继续传给 A。若把两者同时设为 0，两条路径的首步梯度都会为 0。

`LoRAGPT` 给每层的 `c_attn` 加分支，用 `requires_grad_(False)` 冻结基座，给 AdamW 只传 A/B。冻结的计算仍在前向里，梯度也能经过冻结层传回前面层的分支。因此参数梯度、优化器状态和适配器文件可以很小，训练仍要加载基座，并为反向保存所需的激活值。

## 运行一次训练并观察

在项目根目录下，激活项目环境后运行。

```bash
python -B -m 3_SFT.lora
```

演示使用 `2_PreTrain/checkpoint/local-best.pt` 和现有的 `3_SFT/data`。它先比较插入前后的 logits，再用一批真实 SFT 样本更新一次参数。观察这三项。

1. 插入后、训练前的 logits 逐元素一致，说明增量从零开始。
2. B 的首步梯度范数大于 0，A 的梯度范数为 0，第一层基座权重的梯度为 `None`。
3. 更新后，分支形式与合并后的 Linear 输出在浮点容差内一致。

这一个 batch 用来理解权重怎样更新。要判断训练是否对任务有帮助，可以沿用Notebook 里的两种观察，比较留出样本的 teacher-forcing loss 和 `generate_answer` 的实际续写。

在 Notebook 里继续做训练时，可以在创建 `Trainer` 之前，把刚从预训练 checkpoint 加载的 `sft_model` 包起来。数据加载和生成接口都沿用原流程。传给构造器的 GPT 会在内存中装上分支，如果要并排比较原模型，可以另外加载一份基座。

```python
from importlib import import_module
LoRAGPT = import_module("3_SFT.lora").LoRAGPT
sft_model = LoRAGPT(sft_model, rank=4, alpha=8)
```

用新建的 `Trainer` 调用 `.train()` 即可。原 Notebook 的保存回调和 `load_checkpoint` 对应普通 GPT 的完整权重。LoRA 训练结果用下节的接口保存到单独的文件。

## 保存和合并

`model.adapter_state_dict()` 返回 A、B 的 CPU 副本。若要保存适配器，用 `torch.save(model.adapter_state_dict(), adapter_path)`，同时记下基座 checkpoint、rank 和 alpha。从同一个基座重新构建 `LoRAGPT` 后，用 `model.load_adapter_state_dict(torch.load(adapter_path, weights_only=True))` 恢复。alpha 决定缩放，单独保存的 A、B 张量里不含这个值。

线性运算满足 `W₀x + s·B(Ax) = (W₀ + s·BA)x`。因此部署固定任务时，可把 `merged_weight()` 返回的矩阵交给普通 Linear，沿用原 bias，前向只需一次投影。需要在多个任务之间切换时，可以保留基座并分别存各任务的 A、B。[LoRA 论文第 4.1 节](https://arxiv.org/html/2106.09685#S4.SS1)

把 LoRA 接回另外两个实现时，你可以顺着一层计算检查三者的分工。LoRA 改变 `c_attn` 的权重，因此会影响 Q、K、V 的数值。KV Cache 在固定权重下复用已经算出的历史 K、V。FlashAttention 分块完成这些 Q、K、V 的注意力运算。如果换了 LoRA 适配器，之前的 K、V 应随新权重重新计算。
