
import os
import platform
import signal
import subprocess
from typing import Any

from pydantic import BaseModel

from minisweagent.exceptions import Submitted
from minisweagent.utils.serialize import recursive_merge


# 当Agent决定在终端跑一条命令（如 pytest 或 git status）时，就是由这个模块在本地操作系统中执行的。

class LocalEnvironmentConfig(BaseModel):
    cwd: str = ""  # 默认工作目录
    env: dict[str, str] = {} # 环境变量
    timeout: int = 30 # 单次命令执行的超时时间


class LocalEnvironment:
    def __init__(self, *, config_class: type = LocalEnvironmentConfig, **kwargs):
        """This class executes bash commands directly on the local machine."""
        # # 利用 Pydantic 动态校验并实例化配置
        self.config = config_class(**kwargs)

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        """Execute a command in the local environment and return the result as a dict."""
        command = action.get("command", "")
        cwd = cwd or self.config.cwd or os.getcwd()
        try:
            # 调用底层的 _run 函数在本地执行命令
            # os.environ | self.config.env将系统全局环境变量与用户定义的环境变量融合
            result = _run(command, cwd, os.environ | self.config.env, timeout or self.config.timeout)
            output = {"output": result.stdout, "returncode": result.returncode, "exception_info": ""}
        # 异常处理：如果命令执行出错或超时，优雅地捕获并把错误信息包装进字典返回给 Agent
        except Exception as e:
            raw_output = getattr(e, "output", None)
            raw_output = (
                raw_output.decode("utf-8", errors="replace") if isinstance(raw_output, bytes) else (raw_output or "")
            )
            output = {
                "output": raw_output,
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {e}",
                "extra": {"exception_type": type(e).__name__, "exception": str(e)},
            }
        self._check_finished(output)  # 检查任务是否已经完成并提交
        return output

    def _check_finished(self, output: dict):
        """Raises Submitted if the output indicates task completion."""
        lines = output.get("output", "").lstrip().splitlines(keepends=True)

        # 当大模型输出的第一行是 "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" 且命令执行成功（returncode==0）时，说明任务已经完成并提交了最终结果。
        if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and output["returncode"] == 0:
            submission = "".join(lines[1:])
            raise Submitted(
                {
                    "role": "exit",
                    "content": submission,
                    "extra": {"exit_status": "Submitted", "submission": submission},
                }
            )

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        # 将环境配置、操作系统平台信息（platform.uname()，如 Linux/Darwin、CPU 架构等）以及环境变量打包，让 Agent 在写提示词时能感知自己跑在什么系统上。
        return recursive_merge(self.config.model_dump(), platform.uname()._asdict(), os.environ, kwargs)

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }


def _run(command: str, cwd: str, env: dict[str, str], timeout: int) -> subprocess.CompletedProcess[str]:
    """Like subprocess.run, but kills the whole process group on timeout so no children are orphaned."""
    process = subprocess.Popen(
        command,
        shell=True,
        text=True,
        cwd=cwd,
        env=env,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=os.name == "posix", # 创建一个独立的进程组
    )
    try:
        stdout, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        # 命令行跑一个命令超时时可能会衍生出很多子进程，杀死“整个进程组”，防止孤儿进程！
        # 普通的 process.kill() 只能杀死最顶层的那个父进程；
        # 代码通过 start_new_session=True 创建一个独立的进程组，一旦超时，直接通过 os.killpg(process.pid, signal.SIGKILL) 一锅端，将整个进程组的所有子孙进程全部强行杀死！
        os.killpg(process.pid, signal.SIGKILL) if os.name == "posix" else process.kill()
        stdout, _ = process.communicate()
        raise subprocess.TimeoutExpired(command, timeout, output=stdout)
    return subprocess.CompletedProcess(command, process.returncode, stdout=stdout)
