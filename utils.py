
import os
import sys
import json
import random
from ast import literal_eval
from importlib import import_module
from pathlib import Path
import numpy as np
import torch

from tokenizer import get_tokenizer

# -----------------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def setup_logging(config):
    """ monotonous bookkeeping """
    work_dir = config.system.work_dir
    # create the work directory if it doesn't already exist
    os.makedirs(work_dir, exist_ok=True)
    # log the args (if any)
    with open(os.path.join(work_dir, 'args.txt'), 'w') as f:
        f.write(' '.join(sys.argv))
    # log the config itself
    with open(os.path.join(work_dir, 'config.json'), 'w') as f:
        f.write(json.dumps(config.to_dict(), indent=4))


def get_device(device="auto"):
    """仅在 auto 时选择设备；显式传 cpu/cuda/mps 就按调用方要求运行。"""
    if device not in (None, "auto"):
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CfgNode:
    """ a lightweight configuration class inspired by yacs """
    # TODO: convert to subclass from a dict like in yacs?
    # TODO: implement freezing to prevent shooting of own foot
    # TODO: additional existence/override checks when reading/writing params?

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def __str__(self):
        return self._str_helper(0)

    def _str_helper(self, indent):
        """ need to have a helper to support nested indentation for pretty printing """
        parts = []
        for k, v in self.__dict__.items():
            if isinstance(v, CfgNode):
                parts.append("%s:\n" % k)
                parts.append(v._str_helper(indent + 1))
            else:
                parts.append("%s: %s\n" % (k, v))
        parts = [' ' * (indent * 4) + p for p in parts]
        return "".join(parts)

    def to_dict(self):
        """ return a dict representation of the config """
        return { k: v.to_dict() if isinstance(v, CfgNode) else v for k, v in self.__dict__.items() }

    def merge_from_dict(self, d):
        self.__dict__.update(d)

    def merge_from_args(self, args):
        """
        update the configuration from a list of strings that is expected
        to come from the command line, i.e. sys.argv[1:].

        The arguments are expected to be in the form of `--arg=value`, and
        the arg can use . to denote nested sub-attributes. Example:

        --model.n_layer=10 --trainer.batch_size=32
        """
        for arg in args:

            keyval = arg.split('=')
            assert len(keyval) == 2, "expecting each override arg to be of form --arg=value, got %s" % arg
            key, val = keyval # unpack

            # first translate val into a python object
            try:
                val = literal_eval(val)
                """
                need some explanation here.
                - if val is simply a string, literal_eval will throw a ValueError
                - if val represents a thing (like an 3, 3.14, [1,2,3], False, None, etc.) it will get created
                """
            except ValueError:
                pass

            # find the appropriate object to insert the attribute into
            assert key[:2] == '--'
            key = key[2:] # strip the '--'
            keys = key.split('.')
            obj = self
            for k in keys[:-1]:
                obj = getattr(obj, k)
            leaf_key = keys[-1]

            # ensure that this attribute exists
            assert hasattr(obj, leaf_key), f"{key} is not an attribute that exists in the config"

            # overwrite the attribute
            print("command line overwriting config attribute %s with %s" % (key, val))
            setattr(obj, leaf_key, val)


def load_checkpoint(path, device="auto", strict=True):
    """加载本项目保存的 GPT checkpoint，返回 (model, tokenizer, checkpoint)。

    本地 GPT 和 Transformers GPT-2 共用 checkpoint 字段，由 model_backend
    决定用哪种模型类重建。外部只含权重的任意 .pt 文件不包含这些信息。
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到 checkpoint 文件：{path}")

    # 先在 CPU 上读取权重和配置，重建并校验通过后再放到目标设备。
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = {"model_backend", "model_config", "model_state_dict", "tokenizer_config"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError(f"{path} 不是本项目的 checkpoint，需包含 {sorted(required)}")
    if not isinstance(checkpoint["tokenizer_config"], dict) or not checkpoint["tokenizer_config"]:
        raise ValueError(f"{path} 没有可重建 tokenizer 的配置。")

    backend = checkpoint["model_backend"]
    saved_config = checkpoint["model_config"]
    tok = get_tokenizer(**checkpoint["tokenizer_config"])

    # 词表大小是必要条件；具体的 token ID 映射由原 tokenizer 配置恢复。
    if tok.vocab_size != saved_config["vocab_size"]:
        raise ValueError(
            f"Tokenizer 词表大小 {tok.vocab_size} 和模型 {saved_config['vocab_size']} 不一致。"
        )

    if backend == "local":
        GPT = import_module("2_PreTrain.gpt").GPT
        config = GPT.get_default_config()
        config.merge_from_dict(saved_config)
        model = GPT(config)
    elif backend in {"hf", "hf_random", "hf_pretrained"}:
        from transformers import GPT2Config, GPT2LMHeadModel

        HFGPT = import_module("2_PreTrain.hf_gpt").HFGPT
        # .pt 已经有权重；这里只用 config 创建结构，无需再从 Hub 下载模型。
        model = HFGPT(GPT2LMHeadModel(GPT2Config.from_dict(saved_config)))
    else:
        raise ValueError(f"不支持的 model_backend：{backend!r}")

    result = model.load_state_dict(checkpoint["model_state_dict"], strict=strict)
    if not strict and (result.missing_keys or result.unexpected_keys):
        print(f"部分参数未匹配：{result}")
    model.to(get_device(device)).eval()
    return model, tok, checkpoint
