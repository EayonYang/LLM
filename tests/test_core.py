"""CPU checks with tiny random weights. No downloads or saved checkpoints."""
from importlib import import_module
from pathlib import Path
import unittest

import torch

from data_loader import CausalLMDataset, SFTDataset, collate_sft, IGNORE_INDEX, format_prompt
from tokenizer import get_tokenizer

GPT = import_module("2_PreTrain.gpt").GPT
cache = import_module("2_PreTrain.kv_cache")
flash = import_module("2_PreTrain.flash_attention")
LoRALinear = import_module("3_SFT.lora").LoRALinear
ROOT = Path(__file__).resolve().parents[1]


class TrainingChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1337)

    def test_shift(self):
        dataset = CausalLMDataset(torch.arange(9), 4)
        self.assertEqual(len(dataset), 2)
        x, y = dataset[1]
        self.assertEqual(x.tolist(), [4, 5, 6, 7])
        self.assertEqual(y.tolist(), [5, 6, 7, 8])

    def test_sft_mask_and_eos(self):
        tok = get_tokenizer("char", text="".join(map(chr, range(128))))
        eos = tok.vocab_size
        dataset = SFTDataset(ROOT / "3_SFT/data/train.jsonl", tok, 128, eos)
        x, y = dataset[0]
        prompt = tok.encode(format_prompt("Repeat the word.", "Crown"))
        self.assertEqual(x[:len(prompt)].tolist(), prompt)
        self.assertTrue((y[:len(prompt)-1] == IGNORE_INDEX).all())
        self.assertEqual(y[len(prompt)-1:].tolist(), tok.encode("Crown") + [eos])
        _, padded = collate_sft([dataset[0], dataset[1]], pad_id=eos)
        for i in range(2):
            self.assertTrue((padded[i, len(dataset[i][1]):] == IGNORE_INDEX).all())

    def test_lora_first_gradient_and_merge(self):
        layer = LoRALinear(torch.nn.Linear(8, 12), rank=2, alpha=4)
        x = torch.randn(4, 8)
        torch.testing.assert_close(layer(x), layer.base(x), rtol=0, atol=0)
        layer(x).square().mean().backward()
        self.assertIsNone(layer.base.weight.grad)
        self.assertEqual(layer.lora_A.grad.norm().item(), 0)
        self.assertGreater(layer.lora_B.grad.norm().item(), 0)
        with torch.no_grad():
            layer.lora_B.add_(layer.lora_B.grad, alpha=-0.1)
        merged = torch.nn.functional.linear(x, layer.merged_weight(), layer.base.bias)
        torch.testing.assert_close(layer(x), merged)

    @torch.inference_mode()
    def test_attention_and_cache(self):
        cfg = GPT.get_default_config()
        cfg.model_type, cfg.vocab_size, cfg.block_size = "gpt-nano", 32, 8
        model = GPT(cfg).eval()
        x = torch.randint(0, 32, (2, 7))
        expected, _ = model(x)
        prefix, past = cache.forward_with_cache(model, x[:, :3])
        tail, _ = cache.forward_with_cache(model, x[:, 3:], past)
        torch.testing.assert_close(torch.cat([prefix, tail], dim=1), expected)
        # Generation crosses the absolute position window.
        torch.testing.assert_close(cache.generate_with_cache(model, x, 4),
                                   model.generate(x, 4))
        for mode in ("online", "sdpa"):
            flash.enable_flash_attention(model, implementation=mode, tile_size=3)
            actual, _ = model(x)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
