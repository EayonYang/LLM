"""复用相邻 ToolAgent 的六个模块，原文件不需要改动。"""

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TOOL_AGENT_DIR = ROOT.parent / "ToolAgent"
# 原项目用 from Agent import ... 这种同目录导入，因此补上搜索路径。
# append 保持新目录优先，避免旧 main.py 遮住本例的 main.py。
sys.path.append(str(TOOL_AGENT_DIR))

from Agent import ToolAgent
from Environment import Environment
from Memory import Memory
from Model import Model
from Tools import MultiplyArgs, multiply, tool_list
