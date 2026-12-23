from pathlib import Path

import yaml

from minisweagent import package_dir
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.test_models import DeterministicModel, make_output

config = yaml.safe_load(
    (Path(package_dir) / "config" / "mini.yaml").read_text()
)

model = DeterministicModel(
    outputs=[
        make_output(
            "先查看当前目录。",
            [{"command": "pwd"}],
            cost=0.0,
        ),
        make_output(
            "创建一个测试文件。",
            [{"command": "printf 'hello agent\\n' > agent_demo.txt"}],
            cost=0.0,
        ),
        make_output(
            "读取文件，验证创建成功。",
            [{"command": "cat agent_demo.txt"}],
            cost=0.0,
        ),
        make_output(
            "任务完成，提交结果。",
            [{
                "command": (
                    "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n"
                    "echo 离线复现成功"
                )
            }],
            cost=0.0,
        ),
    ],
    cost_per_call=0.0,
)

agent = DefaultAgent(
    model,
    LocalEnvironment(cwd="."),
    **config["agent"],
    output_path=Path("offline.traj.json"),
)

print(agent.run("演示 offline_demo Agent 的命令执行循环"))
