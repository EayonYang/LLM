from math import isfinite
from pathlib import Path

import torch

from utils import get_device, CfgNode


class Trainer:
    """训练接收 (input_ids, targets) 并返回 (logits, loss) 的 GPT。"""

    @staticmethod
    def get_default_config():
        """返回一份可独立修改的训练配置。"""
        C = CfgNode()
        # device to train on
        C.device = 'auto'
        # dataloder parameters
        C.num_workers = 4
        # optimizer parameters
        C.max_iters = None
        C.batch_size = 64
        C.learning_rate = 3e-4
        C.betas = (0.9, 0.95)
        C.weight_decay = 0.1 # only applied on matmul weights
        C.grad_clip = 1.0
        C.epochs = 3
        return C


    def __init__(self, model, train_loader, val_loader, train_config=None):
        self.config = train_config if train_config is not None else self.get_default_config()
        self.device = (get_device(self.config.device))
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = self.model.configure_optimizers(self.config)

    def train_one_epoch(self):
        """遍历一次训练集并更新模型参数。"""
        return self._run_epoch(self.train_loader, training=True)

    def evaluate(self, loader=None):
        """默认评估验证集，也可以传入其他 DataLoader。"""
        previous_mode = self.model.training
        try:
            return self._run_epoch(
                self.val_loader if loader is None else loader, training=False)
        finally:
            self.model.train(previous_mode)

    def _run_epoch(self, loader, *, training):
        self.model.train(training)
        total_loss = 0.0
        total_tokens = 0

        with torch.set_grad_enabled(training):
            for input_ids, targets in loader:
                num_tokens = (targets != -1).sum().item()
                if num_tokens == 0:
                    continue
                input_ids = input_ids.to(self.device)
                targets = targets.to(self.device)

                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                _, loss = self.model(input_ids, targets)
                if training:
                    loss.backward()
                    if self.config.grad_clip is not None:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.config.grad_clip)
                    self.optimizer.step()

                total_loss += loss.item() * num_tokens
                total_tokens += num_tokens

        if total_tokens == 0:
            raise ValueError("DataLoader 未提供任何有效的目标 token。")
        return total_loss / total_tokens

    def train(self, *, on_epoch_end=None):
        """运行完整训练；可选回调接收 (trainer, metrics)。"""
        if self.config.epochs < 1:
            raise ValueError("epochs 必须至少为 1。")

        history = []
        for epoch in range(1, self.config.epochs + 1):
            train_loss = self.train_one_epoch()
            val_loss = self.evaluate()
            metrics = {"epoch": epoch, "train_loss": train_loss,
                       "val_loss": val_loss}
            history.append(metrics)
            print(
                f"Epoch {epoch}/{self.config.epochs} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")
            if on_epoch_end is not None:
                on_epoch_end(self, metrics)

        return history


def make_save_best(path, model_settings, tokenizer_settings=None, *, model_backend="local"):
    """创建验证损失下降时写入 checkpoint 文件的回调。"""
    path = Path(path)
    if path.is_dir():
        raise IsADirectoryError(f"请指定checkpoint文件，例如 {path/'best.pt'}")
    path.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    def save_best(trainer, metrics):
        nonlocal best_val_loss
        val_loss = metrics["val_loss"]
        if not isfinite(val_loss) or val_loss >= best_val_loss:
            return

        torch.save(
            {
                "model_state_dict": trainer.model.state_dict(),
                "model_backend": model_backend,
                "model_config": model_settings,
                "tokenizer_config": tokenizer_settings,
                "epoch": metrics["epoch"],
                "val_loss": val_loss,
            },
            path,
        )
        best_val_loss = val_loss
        print(f"已保存第 {metrics['epoch']} 轮，val_loss={val_loss:.4f}")
    return save_best
