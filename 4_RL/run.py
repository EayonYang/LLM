"""统一入口：python -m 4_RL.run --method dpo（从项目根目录运行）。"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch

from utils import load_checkpoint
from . import dpo, grpo, ppo, reinforce
from .common import load_policy
from .tasks import CopyTask, TextTask, exact_match

RL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = RL_DIR.parent
METHODS = ("dpo", "reinforce", "ppo", "grpo")


@dataclass(frozen=True)
class Config:
    method: str = "dpo"
    checkpoint: Path = PROJECT_DIR / "3_SFT" / "checkpoint" / "sft-best.pt"
    data_dir: Path | None = None
    mode: str = "candidates"
    device: str = "cpu"
    seed: int = 1337
    steps: int | None = None
    group_size: int = 12
    learning_rate: float = 1e-4
    max_new_tokens: int = 8
    beta: float = 0.1
    update_epochs: int = 3
    clip_eps: float = 0.2
    kl_beta: float = 0.02


@dataclass
class Experiment:
    config: Config
    policy: torch.nn.Module
    reference: torch.nn.Module | None
    tokenizer: object
    checkpoint_info: dict


@dataclass
class Run:
    policy: torch.nn.Module
    history: list
    method: str


@dataclass
class PreferenceData:
    train_pairs: list
    eos_pairs: list
    held_out: list


def load_experiment(config):
    """第 1 步：每个实验从同一份 SFT checkpoint 起步。"""
    if config.method not in METHODS or config.mode not in {"candidates", "text"}:
        raise ValueError("请指定支持的方法和任务模式。")
    if (config.steps is not None and config.steps < 1
            or config.group_size < 1 or config.max_new_tokens < 1 or config.learning_rate <= 0):
        raise ValueError("steps、group_size、max_new_tokens 和 learning_rate 必须为正。")
    torch.manual_seed(config.seed)
    # REINFORCE 的目标里没有参考项，不多加载一份权重。
    policy, reference, tokenizer, info = load_policy(
        config.checkpoint, device=config.device, with_reference=config.method != "reinforce",)
    print(f"{config.method.upper()} | SFT 起点：{config.checkpoint}（第 {info.get('epoch', '?')} 轮）")
    return Experiment(config, policy, reference, tokenizer, info)


def prepare_data(experiment, *, reward_fn=exact_match):
    """第 2 步：DPO 读取偏好对；在线方法读取各自任务的数据。"""
    config = experiment.config
    directory = Path(config.data_dir) if config.data_dir is not None else RL_DIR/"data"/config.method
    if config.method == "dpo":
        train_pairs = dpo.load_pairs(directory/"train.jsonl")
        extra_file = directory/"eos_negative.jsonl"
        eos_pairs = dpo.load_pairs(extra_file) if extra_file.is_file() else []
        held_out = dpo.load_pairs(directory/"held_out.jsonl")
        # 把空字符也当作训练数据
        train_inputs = {(row["instruction"], row["input"])
                        for row in train_pairs + eos_pairs}
        if any((row["instruction"], row["input"]) in train_inputs for row in held_out):
            raise ValueError("DPO 的留出 prompt 不能参与训练。")
        return PreferenceData(train_pairs, eos_pairs, held_out)

    if config.mode == "text":
        # 从全词表生成多 token回答
        return TextTask(
            experiment.tokenizer, directory/"train.jsonl",
            directory/"held_out.jsonl", max_new_tokens=config.max_new_tokens, reward_fn=reward_fn,)
    device = next(experiment.policy.parameters()).device
    return CopyTask(experiment.tokenizer, device, directory/"task.json")


def train_experiment(experiment, data):
    """第 3 步：同一调用入口，算法本身仍各自保留独立的 train()。"""
    config = experiment.config
    policy, reference, tokenizer = experiment.policy, experiment.reference, experiment.tokenizer
    if config.method == "dpo":
        options = {"steps": config.steps or 24,
                   "learning_rate": config.learning_rate,
                   "beta": config.beta}
        variants = [("dpo-baseline", policy, data.train_pairs)]
        if data.eos_pairs:
            # 两组从同一 checkpoint 独立加载，B 组不在 A 的训练结果上继续。
            second, _, _ = load_checkpoint(config.checkpoint,
                                           device=config.device)
            variants.append(("dpo-with-eos", second, data.train_pairs + data.eos_pairs))
        results = {}
        for name, model, pairs in variants:
            print(f"\n{name}")
            history = dpo.train(model, reference, tokenizer, pairs, **options)
            results[name] = Run(model, history, config.method)
        return results

    options = {"steps": config.steps or 9, "group_size": config.group_size,
               "learning_rate": config.learning_rate}
    if config.method == "reinforce":
        history = reinforce.train(policy, data, **options)
    else:
        algorithm = ppo if config.method == "ppo" else grpo
        history = algorithm.train(
            policy, reference, data, update_epochs=config.update_epochs,
            clip_eps=config.clip_eps, kl_beta=config.kl_beta, **options,
        )
    return {f"{config.method}-{config.mode}": Run(policy, history, config.method)}


def evaluate_experiment(experiment, data, runs):
    """第 4 步：同时看训练信号和留出集行为，避免只看 loss。"""
    config = experiment.config
    baseline = experiment.reference
    if baseline is None:
        # REINFORCE 训练不需要参考策略；评估时才读取 SFT 作对照。
        baseline, _, _ = load_checkpoint(config.checkpoint, device=config.device)
    models = {"SFT": baseline, **{name: run.policy for name, run in runs.items()}}
    results = {}
    for name, model in models.items():
        print(f"\n{name}")
        probe = None
        if config.method == "dpo":
            probe = dpo.inspect_answer(model, experiment.tokenizer, data.train_pairs[0],
                                       max_new_tokens=config.max_new_tokens)
            print(f"训练样本 {data.train_pairs[0]['input']!r}："
                  f"logP(正)={probe['chosen_logp']:.2f} "
                  f"logP(负)={probe['rejected_logp']:.2f} "
                  f"logP(空)={probe['eos_logp']:.2f} | 首 token={probe['first_token']!r} "
                  f"| 生成={probe['generated']!r}")
            print(f"  正−负={probe['chosen_logp'] - probe['rejected_logp']:.2f} | "
                  f"正−空={probe['chosen_logp'] - probe['eos_logp']:.2f} | "
                  f"首步 P(EOS)={probe['first_eos_p']:.3g}")
            rows = []
            for pair in data.held_out:
                row = dpo.inspect_answer(model, experiment.tokenizer, pair,
                                         max_new_tokens=config.max_new_tokens)
                rows.append({"input": pair["input"], "expected": pair["chosen"],
                             "answer": row["generated"], "reward": float(row["exact_match"])})
        else:
            rows = [data.evaluate(model, example) for example in data.eval_examples]

        for row in rows:
            suffix = f" | P(正确候选)={row['p_correct']:.3f}" if "p_correct" in row else ""
            print(f"留出 {row['input']!r} | 目标={row['expected']!r} "
                  f"| 回答={row['answer']!r} | reward={row['reward']:.3f}{suffix}")
        mean_reward = sum(row["reward"] for row in rows) / len(rows)
        print(f"留出平均奖励：{mean_reward:.3f}")
        results[name] = {"probe": probe, "held_out": rows, "mean_reward": mean_reward}
    return results


def save_runs(experiment, runs, directory):
    """第 5 步（可选）：只保存策略权重，兼容现有 load_checkpoint。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    info = experiment.checkpoint_info
    saved = []
    for name, run in runs.items():
        path = directory / f"{name}-last.pt"
        torch.save({
            "model_backend": info["model_backend"],
            "model_config": info["model_config"],
            "tokenizer_config": info["tokenizer_config"],
            "model_state_dict": run.policy.state_dict(),
            "rl_method": run.method,
            "rl_variant": name,
            "rl_steps": len(run.history),
        }, path)
        print(f"已保存：{path}")
        saved.append(path)
    return saved


def main():
    parser = argparse.ArgumentParser(description="从 SFT checkpoint 跑 DPO 或在线 RL")
    parser.add_argument("--method", choices=METHODS, default="dpo")
    parser.add_argument("--checkpoint", type=Path, default=Config.checkpoint)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--mode", choices=("candidates", "text"), default="candidates",
                        help="仅对在线方法生效：单步候选或多 token 文本")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--group-size", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--beta", type=float, default=0.1, help="DPO 的参考差缩放系数")
    parser.add_argument("--update-epochs", type=int, default=3, help="PPO/GRPO 每批样本的更新次数")
    parser.add_argument("--clip-eps", type=float, default=0.2, help="PPO/GRPO 的概率比裁剪幅度")
    parser.add_argument("--kl-beta", type=float, default=0.02, help="PPO/GRPO 的参考 KL 权重")
    parser.add_argument("--save-dir", type=Path)
    args = parser.parse_args()
    values = vars(args)
    save_dir = values.pop("save_dir")
    experiment = load_experiment(Config(**values))
    data = prepare_data(experiment)
    runs = train_experiment(experiment, data)
    evaluate_experiment(experiment, data, runs)
    if save_dir is not None:
        save_runs(experiment, runs, save_dir)


if __name__ == "__main__":
    main()
