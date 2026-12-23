# 从 SFT 起点比较四种学习信号

[返回项目](../README.md) · [实验复盘](../docs/experiments.md) · [运行入口](run.py)

这里把复制单词作为最小任务。给定 `Repeat the word.` 和一个输入，观察候选分布或整段生成如何变化。每次运行从同一份 SFT 权重重新初始化。默认数据按算法分目录存放，训练词和留出词有差异，结果不能直接用于算法排名。

| 方法 | 学习信号与实现 | 可核对的输出 |
| --- | --- | --- |
| [DPO](dpo.py) | 对已有的正负回答计算对数概率差，再减去冻结参考模型的差。比较加入空回答负例前后的变化。 | [首步 A/B](../docs/runs/dpo.txt) |
| [REINFORCE](reinforce.py) | 按奖励加权采样回答的对数概率。每批只更新一次，零奖励批跳过更新。 | [一步运行](../docs/runs/reinforce.txt) |
| [PPO](ppo.py) | 每个训练 prompt 用一个标量估计预期奖励。对同批数据按新旧概率比裁剪更新，再加入参考策略的 KL 约束。 | [一步运行](../docs/runs/ppo.txt) |
| [GRPO](grpo.py) | 对同一输入采样一组回答，按组内均值和标准差构造优势。若奖励完全相同，奖励产生的优势为零，KL 项仍可能参与更新。 | [24 步与留出评估](../docs/runs/grpo.txt) |

## 从仓库根目录运行

先按[复现指南](../docs/reproduce.md)生成 `3_SFT/checkpoint/sft-best.pt`。可通过 `--checkpoint` 指定同格式文件。

```bash
python -m 4_RL.run --method dpo --steps 1
python -m 4_RL.run --method reinforce --steps 1
python -m 4_RL.run --method ppo --steps 1
python -m 4_RL.run --method grpo --mode candidates --steps 24
```

首步 DPO 的策略和参考模型相同，margin 应为零，损失接近 ln 2，即 0.6931。训练后还要检查贪心生成、首步 EOS 概率以及回答相对空串的分数。正负回答的相对差改善，并不能排除模型倾向直接结束。

## 两种任务模式

- `candidates` 从 [task.json](data/grpo/task.json) 读取训练和留出输入。每个词必须编码为一个 token。模型只在候选集合内选择一个动作，候选中一直包含留出词。
- `text` 从对应目录的 `train.jsonl` 和 `held_out.jsonl` 读取样本，使用完整词表生成，默认对去除首尾空白后的字符串做精确匹配。可试 `python -m 4_RL.run --method grpo --mode text --steps 1 --group-size 4`。小模型可能整组都拿零分，应先看实际采样文本。

DPO 使用独立的偏好对，不走这两种在线采样路径。共用的回答打分、掩码与轨迹处理见 [common.py](common.py)，任务和评估见 [tasks.py](tasks.py)。`--save-dir` 导出用于推理的模型，不包含精确续训所需的优化器和 critic 状态。
