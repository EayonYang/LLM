"""This is the simplest possible example of how to use mini-SWE-agent with python bindings.
For a more complete example, see mini.py

主要实现逻辑：
- 输入task和model_name，
- 创建一个默认的智能体（DefaultAgent），
- 然后调用agent.run(task)进入ReAct循环，自动读代码、改代码、测试并解决问题。
"""

import logging
import os
from pathlib import Path

import typer
import yaml


# 从当前框架下导入包的根目录路径变量。Python 解释器会首先去寻找 minisweagent 这个文件夹，并自动、优先执行该文件夹下的 __init__.py 文件。因此，这里不仅是包的入口，也是整个框架的“全局初始化配置文件”。
# 导入公共接口,导入agent、model、environment模块
from minisweagent import package_dir
# 导入默认的智能体（Agent）控制流类，负责执行 ReAct 循环
from minisweagent.agents.default import DefaultAgent
# 导入本地运行环境类，负责在宿主机本地安全地执行命令（如运行测试、改代码）
from minisweagent.environments.local import LocalEnvironment
# 导入基于LiteLLM封装的大模型接口类，统一对接各种 LLM（如 OpenAI, Anthropic 等）
from minisweagent.models.litellm_model import LitellmModel


# 创建 Typer 命令行应用实例
app = typer.Typer()

@app.command() # Typer 的装饰器，把main函数注册为终端可执行的命令
def main(
    # 定义一个字符串类型的命令行选项，如果用户在终端运行命令时忘记带上 -t，终端会自动弹出一个交互式提示，问用户：“Task/problem statement是什么？”
    task: str = typer.Option(..., "-t", "--task",
                             help="Task/problem statement", show_default=False, prompt=True),

    # 定义模型名称选项。默认值优先从系统的环境变量 MSWEA_MODEL_NAME 中读取。
    model_name: str = typer.Option(
        os.getenv("MSWEA_MODEL_NAME"),
        "-m",
        "--model",
        help="Model name (defaults to MSWEA_MODEL_NAME env var)",
        prompt="What model do you want to use?",
    ),) -> DefaultAgent:

    # 配置 Python 的日志系统，将日志级别设为 DEBUG（最详细级别），这样在终端可以看清大模型的每一次请求、返回以及命令执行的底层细节。
    logging.basicConfig(level=logging.DEBUG)

    # 搭建默认的agent，组装了模型+environment+四个模块
    agent = DefaultAgent(
        LitellmModel(model_name=model_name), # 初始化模型接受提示词
        LocalEnvironment(), # 初始化本地沙箱，准备在本地执行bash命令
        **yaml.safe_load(Path(package_dir / "config" / "default.yaml").read_text())["agent"], # 利用 pathlib 精准定位到框架内置的默认配置文件。read_text读取yml文本内容，然后用yaml.safe_load解析为Python字典，最后取出agent配置部分传给DefaultAgent，**利用Python的字典解包（Kwargs Unpacking）将配置项作为关键字参数传给 DefaultAgent。
    )
    # 让智能体带着用户输入的 task 进入 ReAct 循环，开始自动读代码、改代码、测试并解决问题。
    agent.run(task)
    return agent # 返回实例化的 agent 对象


if __name__ == "__main__":
    app()
