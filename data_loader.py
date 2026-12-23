"""文本预训练的构造方式：该文件主要实现各种数据的加载"""


import pickle
import torch
from torch.utils.data import Dataset


### 1. 自定义数据集类1:数字排序任务的Dataset类

class SortDataset(Dataset):
    """ 
    Dataset for the Sort problem. E.g. for problem length 6:
    Input: 0 0 2 1 0 1 -> Output: 0 0 0 1 1 2
    Which will feed into the transformer concatenated as:
    input:  0 0 2 1 0 1 0 0 0 1 1
    output: I I I I I 0 0 0 1 1 2
    where I is "ignore", as the transformer is reading the input sequence
    """

    def __init__(self, split, length=6, num_digits=3):
        # 初始化，设置训练/测试集划分标志、输入序列的长度、词表大小
        assert split in {'train', 'test'}
        self.split = split           # 训练/测试集划分标志
        self.length = length         # 输入序列的长度
        self.num_vocab = num_digits # 词表大小
    
    def __len__(self):
        # 告诉 DataLoader 这个数据集有多大
        return 10000 # 
    
    def get_vocab_size(self):
        # 返回词表大小
        return self.num_vocab 
    
    def get_block_size(self):
        # the length of the sequence that will feed into transformer, 
        # containing concatenated input and the output, but -1 because
        # the transformer starts making predictions at the last input element
        # 返回模型需要处理的最大序列长度（拼接后长度减 1，因为是自回归预测）。
        return self.length * 2 - 1

    def __getitem__(self, idx):
        
        # 拒绝抽样+随机生成，获取样本
        while True:
            # 随机生成长度为 length的整数序列（取值范围 [0, num_vocab-1]）
            inp = torch.randint(self.num_vocab, size=(self.length,), dtype=torch.long)
            # 50%概率拒绝抽样，避免生成过多的唯一数字
            if torch.rand(1).item() < 0.5:
                if inp.unique().nelement() > self.length // 2:
                    # too many unqiue digits, re-sample
                    continue
            # 根据输入序列的哈希值，将25%的样本划分为测试集，其余为训练集
            # 划分结果完全由输入序列的内容本身决定，而不是由随机数或索引决定。#*划分是输入序列的确定性函数
            h = hash(pickle.dumps(inp.tolist()))
            inp_split = 'test' if h % 4 == 0 else 'train' # designate 25% of examples as test
            if inp_split == self.split:
                break # ok
        
        # 目标值y，输入序列inp的排序结果
        sol = torch.sort(inp)[0]

        # 拼接输入序列inp和目标值sol，形成一个新的张量cat
        cat = torch.cat((inp, sol), dim=0)

        # 将cat张量分为输入x和目标y，x是cat的前length-1个元素，y是cat的后length-1个元素
        x = cat[:-1].clone()
        y = cat[1:].clone()
        # 把y的前length-1个位置设为-1，只需要预测排序的结果，不需要原始的输入序列
        y[:self.length-1] = -1
        return x, y



#### 2. 自定义数据集类2:next token prediction #*预训练文本数据集构建类
#! GPT式因果语言建模 

class CausalLMDataset(Dataset):
    def __init__(self, tokens, sequence_size):
        if sequence_size <= 0:
            raise ValueError("sequence_size 必须大于 0。")
        if len(tokens) < sequence_size + 1:
            raise ValueError(f"当前集合至少需要 {sequence_size + 1} 个 token。")
        self.tokens = tokens
        self.sequence_size = sequence_size

    def __len__(self): # 样本数batch
        # 每个样本需要 sequence_size + 1 个 token。
        # 相邻样本的起点相隔 sequence_size。
        return (len(self.tokens) - 1) // self.sequence_size

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.sequence_size
        # 多取一个 token，用来构造最后一个位置的目标。
        chunk = self.tokens[start:start + self.sequence_size + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


#### 3. 自定义数据集类3:掩码语言模型任务 #*预训练文本数据集构建类
#! BERT式掩码语言建模,待修改
class MaskedTextDataset(Dataset):
    """ 
    Dataset for masked language modeling. It reads in a text file and encodes it into integers.
    """

    def __init__(self, data_path, block_size, mask_prob=0.15):
        # 初始化，读取文本文件并进行编码
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = f.read()
        self.chars = sorted(list(set(self.data)))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        self.block_size = block_size
        self.mask_prob = mask_prob
        self.data_encoded = torch.tensor([self.stoi[c] for c in self.data], dtype=torch.long)

    def __len__(self):
        # 返回数据集的长度
        return len(self.data_encoded) - self.block_size

    def __getitem__(self, idx):
        # 获取一个样本，返回输入x和目标y
        x = self.data_encoded[idx:idx+self.block_size].clone()
        y = x.clone()
        
        # 随机掩码一些位置
        mask_indices = torch.rand(x.size()) < self.mask_prob
        x[mask_indices] = self.stoi['[MASK]']  # 假设 '[MASK]' 是词表中的掩码标记
        
        return x, y
    


#### 4. 自定义数据集类4:SFT任务 #*SFT微调数据集构建类

import json
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

IGNORE_INDEX = -1

def format_prompt(instruction, input_text=""):
    # instruction和input构造模型在推理时真正会看到的文本
    prompt = f"Instruction: {instruction}\n"
    if input_text:
        prompt += f"Input: {input_text}\n"
    return prompt + "Answer:\n"

class SFTDataset(Dataset):  #`SFTDataset` 提供监督目标
    def __init__(self, path, tok, block_size, eos_id):
        # 把标准回答和结束符接到prompt后面，做成 next-token 样本；
        # 模型学会两件事：1.看到Answer: 后预测下一个token，2.以及回答完整后预测结束符。
        
        self.samples = []

        with path.open(encoding="utf-8") as file:
            for line_no, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                row = json.loads(line)
                # 输入构建：instruction+上下文input
                prompt = format_prompt(row["instruction"], row.get("input", ""))
                prompt_ids = tok.encode(prompt)
                # label构建：将输出作为label并且获取token id
                answer_ids = tok.encode(row["output"].strip())

                if not answer_ids:
                    raise ValueError(f"{path}:{line_no} 回答不能为空")
                # 
                ids = torch.tensor(prompt_ids + answer_ids + [eos_id], 
                                   dtype=torch.long)
                if ids.numel() - 1 > block_size:
                    raise ValueError(f"{path}:{line_no} 超过 block_size={block_size}")

                labels = ids.clone()
                labels[:len(prompt_ids)] = IGNORE_INDEX

                input_ids = ids[:-1]
                targets = labels[1:]
                self.samples.append((input_ids, targets))

        if not self.samples:
            raise ValueError(f"{path} 没有可训练的样本")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]
    
def collate_sft(batch, pad_id):
    # 负责把多条样本拼成一个 batch
    inputs, targets = zip(*batch)
    return (
        pad_sequence(inputs, batch_first=True, padding_value=pad_id),
        pad_sequence(targets, batch_first=True, padding_value=IGNORE_INDEX),)
    
    
    