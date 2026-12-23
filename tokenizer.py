"""项目根目录的导入入口：import tokenizer。"""

from importlib import import_module

implementation = import_module("1_tokenizer.tokenizer")
Tokenizer = implementation.Tokenizer
get_tokenizer = implementation.get_tokenizer
